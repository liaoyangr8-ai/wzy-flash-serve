// wzy_engine_v2.cu -- Unified PP2 Engine:
//   1. Fused & Vectorized Multi-Row (W=1..8) Compute Backbone (Zero FP64)
//   2. 262,144 (256K) Context QSA 4-Head Sparse Indexer (top_k=2048) + INT8 Tiered KV Cache
//   3. Unlocked SM75 Tensor-Core (183 TFLOPS cublasGemmEx + Grouped Experts) Batched Chunked Prefill
//   4. Native MTP Speculative Decoding (<MODEL>/mtp Q2_0 Resident Experts + 114,452 CJK Draft Head)
#include "wzy_mtp.cuh"
#include "wzy_prefill_tc.cuh"
#include "wzy_suffix.cuh"
#include "strata/core/dflash2.hpp"
#include <csignal>
#include <cstring>
#include <fstream>
#include <algorithm>

static volatile sig_atomic_t g_cancel_req = 0;
static void on_sigusr1_cancel(int) { g_cancel_req = 1; }

static bool is_qsa_layer(int l) { return (l % 4) == 3; }

struct GenCfg {
    int max_new = 512;
    float temp = 0.0f;
    float top_p = 0.75f;
    int top_k = 15;
    float min_p = 0.02f;
    float rep_pen = 1.0f;
    float spec_min_p = 0.72f;
    int spec_k = 7;
    bool no_reuse = false;
    std::vector<int> stops = {248046, 248044};
};

static constexpr size_t REP_PEN_WINDOW = 512;
static constexpr float REP_PEN_EPS = 1e-5f;

// Build filtered target distribution over top_k / top_p / min_p; returns (ids, probs) summing to 1.0
static void build_target_dist(const float* logits, int nvocab, const GenCfg& cfg,
                              const std::vector<int>& history,
                              std::vector<int>& out_ids, std::vector<float>& out_probs) {
    out_ids.clear();
    out_probs.clear();
    const bool has_rep = (std::fabs(cfg.rep_pen - 1.0f) >= REP_PEN_EPS) && !history.empty();
    if (cfg.temp <= 1e-5f && !has_rep) {
        int best = 0;
        for (int v = 1; v < nvocab; ++v) if (logits[v] > logits[best]) best = v;
        out_ids.push_back(best);
        out_probs.push_back(1.0f);
        return;
    }

    static std::vector<float> buf;
    const float* src = logits;
    if (has_rep) {
        buf.assign(logits, logits + nvocab);
        const size_t start = history.size() > REP_PEN_WINDOW ? history.size() - REP_PEN_WINDOW : 0;
        static std::vector<uint8_t> seen;
        seen.assign(nvocab, 0);
        for (size_t i = start; i < history.size(); ++i) {
            const int id = history[i];
            if (id >= 0 && id < nvocab && !seen[id]) {
                seen[id] = 1;
                buf[id] = (buf[id] > 0.f) ? (buf[id] / cfg.rep_pen) : (buf[id] * cfg.rep_pen);
            }
        }
        src = buf.data();
    }
    if (cfg.temp <= 1e-5f) {
        int best = 0;
        for (int v = 1; v < nvocab; ++v) if (src[v] > src[best]) best = v;
        out_ids.push_back(best);
        out_probs.push_back(1.0f);
        return;
    }

    const int k = std::min(128, (cfg.top_k > 0 && cfg.top_k < nvocab) ? cfg.top_k : 64);
    float top_v[128];
    int top_i[128];
    int n_top = 0;
    float min_v = -1e30f;
    int min_pos = 0;
    for (int v = 0; v < nvocab; ++v) {
        const float x = src[v];
        if (n_top < k) {
            top_v[n_top] = x;
            top_i[n_top] = v;
            ++n_top;
            if (n_top == k) {
                min_v = top_v[0]; min_pos = 0;
                for (int j = 1; j < k; ++j) if (top_v[j] < min_v) { min_v = top_v[j]; min_pos = j; }
            }
        } else if (x > min_v) {
            top_v[min_pos] = x;
            top_i[min_pos] = v;
            min_v = top_v[0]; min_pos = 0;
            for (int j = 1; j < k; ++j) if (top_v[j] < min_v) { min_v = top_v[j]; min_pos = j; }
        }
    }
    // Insertion sort `n_top <= 128` elements descending in L1 cache!
    for (int i = 1; i < n_top; ++i) {
        const float xv = top_v[i];
        const int xi = top_i[i];
        int j = i - 1;
        while (j >= 0 && (top_v[j] < xv || (top_v[j] == xv && top_i[j] > xi))) {
            top_v[j + 1] = top_v[j];
            top_i[j + 1] = top_i[j];
            --j;
        }
        top_v[j + 1] = xv;
        top_i[j + 1] = xi;
    }

    const float inv_t = 1.0f / cfg.temp;
    const float mx = top_v[0] * inv_t;
    float probs[128];
    float sum = 0.f;
    for (int i = 0; i < n_top; ++i) {
        probs[i] = std::exp(top_v[i] * inv_t - mx);
        sum += probs[i];
    }
    for (int i = 0; i < n_top; ++i) probs[i] /= sum;
    const float p_max = probs[0];
    int keep = n_top;
    float cum = 0.f;
    for (int i = 0; i < n_top; ++i) {
        if (i > 0 && cfg.min_p > 0.f && probs[i] < cfg.min_p * p_max) { keep = i; break; }
        cum += probs[i];
        if (cfg.top_p > 0.f && cfg.top_p < 1.0f && cum >= cfg.top_p) { keep = i + 1; break; }
    }
    float psum = 0.f;
    for (int i = 0; i < keep; ++i) psum += probs[i];
    out_ids.resize(keep);
    out_probs.resize(keep);
    for (int i = 0; i < keep; ++i) {
        out_ids[i] = top_i[i];
        out_probs[i] = probs[i] / psum;
    }
}

static int draw_from_dist(const std::vector<int>& ids, const std::vector<float>& probs, std::mt19937& rng) {
    if (ids.size() == 1) return ids[0];
    std::uniform_real_distribution<float> dist(0.f, 1.f);
    float r = dist(rng);
    for (size_t i = 0; i < ids.size(); ++i) {
        r -= probs[i];
        if (r <= 0.f) return ids[i];
    }
    return ids.back();
}

// Exact lossless speculative verification against deterministic draft token `draft_tok` (q(draft_tok) = 1):
// Accepts `draft_tok` with probability p_target(draft_tok); if rejected, samples from norm(p_target \ {draft_tok})!
static bool verify_or_resample(const float* logits, int nvocab, const GenCfg& cfg,
                               const std::vector<int>& history, int draft_tok,
                               int& out_tok, std::mt19937& rng) {
    static std::vector<int> ids;
    static std::vector<float> probs;
    build_target_dist(logits, nvocab, cfg, history, ids, probs);
    if (ids.size() == 1) {
        out_tok = ids[0];
        return (draft_tok >= 0 && draft_tok == ids[0]);
    }
    static const int typ_rank_v = std::getenv("WZY_TYP_RANK") ? std::atoi(std::getenv("WZY_TYP_RANK")) : 1;
    static const float typ_margin_v = std::getenv("WZY_TYP_MARGIN") ? (float) std::atof(std::getenv("WZY_TYP_MARGIN")) : 0.0f;
    if (typ_rank_v > 1 && draft_tok >= 0) {
        const int rr = std::min(typ_rank_v, (int) ids.size());
        for (int i = 0; i < rr; ++i) {
            if (ids[i] != draft_tok) continue;
            if (i > 0 && typ_margin_v > 0.f) break;   // full-vocab path has no logits here: stay strict
            out_tok = draft_tok;
            return true;
        }
    }
    const int sampled = draw_from_dist(ids, probs, rng);
    if (draft_tok < 0) {
        out_tok = sampled;
        return false;
    }
    out_tok = sampled;
    return (draft_tok >= 0 && draft_tok == sampled);
}

// Zero-PCIe-D2H exact unbiased speculative verification & sampling using GPU-extracted descending Top-16 `(top_v, top_i)`!
static bool verify_or_resample_top16(const float* raw_top_v, const int* raw_top_i, const GenCfg& cfg,
                                     const std::vector<int>& history, size_t gen_start,
                                     int draft_tok, int& out_tok, std::mt19937& rng,
                                     int* slack_left = nullptr) {
    const int k = std::min(16, cfg.top_k > 0 ? cfg.top_k : 16);
    float top_v[16];
    int top_i[16];
    for (int i = 0; i < k; ++i) {
        top_v[i] = raw_top_v[i];
        top_i[i] = raw_top_i[i];
    }

    const size_t hlen = history.size();
    const bool use_rep = (std::fabs(cfg.rep_pen - 1.0f) >= REP_PEN_EPS);
    bool mod = false;
    if (use_rep && hlen > 0) {
        const size_t w0 = hlen > REP_PEN_WINDOW ? (hlen - REP_PEN_WINDOW) : 0;
        for (int i = 0; i < k; ++i) {
            const int tid = top_i[i];
            bool seen = false;
            for (size_t p = w0; p < hlen; ++p) {
                if (history[p] == tid) { seen = true; break; }
            }
            if (seen) {
                top_v[i] = (top_v[i] > 0.f) ? (top_v[i] / cfg.rep_pen) : (top_v[i] * cfg.rep_pen);
                mod = true;
            }
        }
    }
    // Optional heuristic: can alter legitimate repeated text and tool arguments.
    if (std::getenv("WZY_TANDEM_GUARD") && hlen > gen_start + 4) {
        const size_t gen_len = hlen - gen_start;
        const size_t max_L = std::min<size_t>(32, gen_len / 2);
        for (size_t L = 2; L <= max_L; ++L) {
            bool tandem = true;
            for (size_t m = 1; m <= L; ++m) {
                if (history[hlen - m] != history[hlen - L - m]) { tandem = false; break; }
            }
            if (tandem) {
                const int next_loop_tok = history[hlen - L];
                for (int i = 0; i < k; ++i) {
                    if (top_i[i] == next_loop_tok) { top_v[i] -= 6.0f; mod = true; }
                }
            }
        }
    }
    if (mod) {
        for (int i = 1; i < k; ++i) {
            const float v = top_v[i];
            const int id = top_i[i];
            int j = i - 1;
            while (j >= 0 && (top_v[j] < v || (top_v[j] == v && top_i[j] > id))) {
                top_v[j + 1] = top_v[j];
                top_i[j + 1] = top_i[j];
                --j;
            }
            top_v[j + 1] = v;
            top_i[j + 1] = id;
        }
    }
    // WZY_TYP_RANK>1: Medusa/vLLM-style "top-R acceptance" -- accept the drafted token when it lands
    // inside the target's top-R candidates instead of demanding an exact argmax / exact resample hit.
    // rank<=1 keeps the original, bit-exact speculative verification.
    static const int typ_rank = std::getenv("WZY_TYP_RANK") ? std::atoi(std::getenv("WZY_TYP_RANK")) : 1;
    // WZY_TYP_MARGIN: logit-margin guard. A non-argmax draft is only honoured while the target is
    // genuinely undecided about the top candidates (top_v[0] - top_v[i] <= margin). Where the target
    // is confident by a wide margin, only its argmax is accepted (bit-exact behaviour there).
    // UNIT: top_v[] comes straight from row_top16_multi_kernel, i.e. RAW logits -- temperature is NOT
    // divided out here (cfg.temp is only applied later, in the softmax below). So the effective
    // strictness of this knob is (margin / T): at T=0.3 a margin of 1.8 already means a second-place
    // probability ratio of e^-6 ~ 1/400, which effectively disables the whole feature. Calibrate by
    // measurement, not by intuition; 5.0 is the measured knee at T=0.3 (see README section 4).
    static const float typ_margin = std::getenv("WZY_TYP_MARGIN") ? (float) std::atof(std::getenv("WZY_TYP_MARGIN")) : 0.0f;
    // WZY_TYP_MAX_SLACK: per-window budget of sub-argmax acceptances. Once the budget is spent the
    // remaining rows of the same window fall back to strict argmax, so a draft cannot chain several
    // low-probability repetition tokens inside one window and drag the context into a loop.
    const int allow_rank = (slack_left == nullptr || *slack_left > 0) ? typ_rank : 1;
    if (allow_rank > 1 && draft_tok >= 0) {
        const int rr = std::min(allow_rank, k);
        for (int i = 0; i < rr; ++i) {
            if (top_i[i] != draft_tok) continue;
            if (i > 0) {
                if (typ_margin > 0.f && (top_v[0] - top_v[i]) > typ_margin) break;
                if (slack_left != nullptr) --(*slack_left);
            }
            out_tok = draft_tok;
            return true;
        }
    }
    if (cfg.temp <= 1e-5f) {
        out_tok = top_i[0];
        return (draft_tok >= 0 && draft_tok == top_i[0]);
    }
    const float inv_t = 1.0f / cfg.temp;
    const float mx = top_v[0] * inv_t;
    float probs[16];
    float sum = 0.f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp(top_v[i] * inv_t - mx);
        sum += probs[i];
    }
    for (int i = 0; i < k; ++i) probs[i] /= sum;
    const float p_max = probs[0];
    int keep = k;
    float cum = 0.f;
    for (int i = 0; i < k; ++i) {
        if (i > 0 && cfg.min_p > 0.f && probs[i] < cfg.min_p * p_max) { keep = i; break; }
        cum += probs[i];
        if (cfg.top_p > 0.f && cfg.top_p < 1.0f && cum >= cfg.top_p) { keep = i + 1; break; }
    }
    float psum = 0.f;
    for (int i = 0; i < keep; ++i) psum += probs[i];
    for (int i = 0; i < keep; ++i) probs[i] /= psum;
    if (keep == 1) {
        out_tok = top_i[0];
        return (draft_tok >= 0 && draft_tok == top_i[0]);
    }
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    float r = u01(rng);
    int sampled = top_i[keep - 1];
    for (int i = 0; i < keep; ++i) {
        r -= probs[i];
        if (r <= 0.f) { sampled = top_i[i]; break; }
    }
    out_tok = sampled;
    return (draft_tok >= 0 && draft_tok == sampled);
}

static void init_stage_weights_and_state(StageGpu& s, int dev, int lb, int le, int ctx_max,
                                         const Gguf& g, const std::vector<float>& h_cos, const std::vector<float>& h_sin) {
    s.dev = dev;
    s.l_begin = lb;
    s.l_end = le;
    s.ctx_max = ctx_max;
    s.has_ple = (lb <= 1 && 1 < le);
    s.has_head = (le == 48);
    CHECK(cudaSetDevice(dev));
    fill_tables_current_device();
    CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
    CHECK(cudaStreamCreateWithFlags(&s.abort_stream, cudaStreamNonBlocking));
    cublasCreate(&s.cublas);
    cublasSetStream(s.cublas, s.stream);
    cublasSetMathMode(s.cublas, CUBLAS_DEFAULT_MATH);

    s.L.resize(48);
    s.conv.resize(48);
    s.ssm.resize(48);
    s.n_qsa = 0;
    s.n_gdn = 0;

    for (int l = lb; l < le; ++l) {
        LayerW& w = s.L[l];
        w.qsa = is_qsa_layer(l);
        if (w.qsa) w.qsa_local = s.n_qsa++;
        else w.gdn_local = s.n_gdn++;

        char name[256];
        auto q = [&](const char* suffix) { std::snprintf(name, sizeof name, "blk.%d.%s", l, suffix); return name; };
        for (int h = 0; h < 2; ++h) {
            const char* pre = h == 0 ? "hc_attn_" : "hc_ffn_";
            std::snprintf(name, sizeof name, "blk.%d.%snorm.weight", l, pre);
            w.hc_norm[h] = up_f32(g, name);
            std::snprintf(name, sizeof name, "blk.%d.%sdown.weight", l, pre);
            w.hc_down[h] = up_bf_as_q8(g, name);
            std::snprintf(name, sizeof name, "blk.%d.%sup.weight", l, pre);
            w.hc_up[h] = up_bf_as_q8(g, name);
            std::snprintf(name, sizeof name, "blk.%d.%sinject.weight", l, pre);
            w.hc_inj[h] = up_bf(g, name);
        }
        if (!w.qsa) {
            if (s.tp_attn_split) {
                // WZY_TP (T2): head-parallel GDN.  This card keeps the FULL q/k projections (2*GQ rows)
                // and only its own value heads [h0, h0+ah_vh): local qkv = [q | k | v_slice] (contiguous
                // per part, so one multi-range pick builds it), gate/alpha/beta/dt/ssm_a/conv slice rows,
                // wout slices columns (its v dims), and the state tensors are sized for ah_vh heads.
                const int h0 = s.tp_ah0;
                const int lvh = s.ah_vh;
                const int qk = 2 * GQ;
                const int qfrom[2] = { 0, qk + h0 * ST };
                const int qcnt[2]  = { qk, lvh * ST };
                w.qkv = up_q8_rows_pick(g, q("attn_qkv.weight"), qfrom, qcnt, 2);
                w.wgate = up_q8_rows(g, q("attn_gate.weight"), h0 * ST, lvh * ST);
                w.wout = up_q8_cols(g, q("ssm_out.weight"), (h0 * ST) / 32, (lvh * ST) / 32);
                w.alpha = up_bf_rows(g, q("ssm_alpha.weight"), h0, lvh);
                w.beta = up_bf_rows(g, q("ssm_beta.weight"), h0, lvh);
                w.ssm_a = up_f32_rows(g, q("ssm_a"), h0, lvh, 1);
                w.dtb = up_f32_rows(g, q("ssm_dt.bias"), h0, lvh, 1);
                w.conv1d = up_f32_rows_pick(g, q("ssm_conv1d.weight"), 4, qfrom, qcnt, 2);
                w.ssm_norm = up_f32(g, q("ssm_norm.weight"));
                s.conv[l] = alloc0((size_t) s.ah_qkv * 3);
                s.ssm[l] = alloc0((size_t) s.ah_vh * ST * ST);
            } else {
                w.qkv = up_q8(g, q("attn_qkv.weight"));
                w.wgate = up_q8(g, q("attn_gate.weight"));
                w.wout = up_q8(g, q("ssm_out.weight"));
                w.alpha = up_bf(g, q("ssm_alpha.weight"));
                w.beta = up_bf(g, q("ssm_beta.weight"));
                w.ssm_a = up_f32(g, q("ssm_a"));
                w.dtb = up_f32(g, q("ssm_dt.bias"));
                w.conv1d = up_f32(g, q("ssm_conv1d.weight"));
                w.ssm_norm = up_f32(g, q("ssm_norm.weight"));
                s.conv[l] = alloc0((size_t) QKV * 3);
                s.ssm[l] = alloc0((size_t) VH * ST * ST);
            }
        } else {
            w.wq = up_q8(g, q("attn_q.weight"));
            w.wk = up_q8(g, q("attn_k.weight"));
            w.wv = up_q8(g, q("attn_v.weight"));
            w.wo = up_q8(g, q("attn_output.weight"));
            w.q_norm = up_f32(g, q("attn_q_norm.weight"));
            w.k_norm = up_f32(g, q("attn_k_norm.weight"));
            w.idx_q = up_bf(g, q("indexer.q_proj.weight"));
            w.idx_k = up_bf(g, q("indexer.k_proj.weight"));
            w.idx_qn = up_f32(g, q("indexer.q_norm.weight"));
            w.idx_kn = up_f32(g, q("indexer.k_norm.weight"));
        }
        w.g_inp = up_bf(g, q("ffn_gate_inp.weight"));
        w.s_gate_inp = up_bf(g, q("ffn_gate_inp_shexp.weight"));
        w.sh_gate = up_q8(g, q("ffn_gate_shexp.weight"));
        w.sh_up = up_q8(g, q("ffn_up_shexp.weight"));
        w.sh_down = up_q8(g, q("ffn_down_shexp.weight"));
    }

    // GDN verify window snapshots
    // WZY_TP (T2): snapshots follow the LOCAL GDN geometry (ah_qkv rows / ah_vh heads), which halves them
    // when the attention is head-split (~450 MiB per card back into the expert budget).
    s.conv_snaps = alloc0((size_t) s.n_gdn * MAX_W * s.ah_qkv * 3);
    s.ssm_snaps = alloc0((size_t) s.n_gdn * MAX_W * s.ah_vh * ST * ST);

    // 256K RoPE tables
    s.cos_tab = alloc(h_cos.size());
    s.sin_tab = alloc(h_sin.size());
    CHECK(cudaMemcpy(s.cos_tab.p, h_cos.data(), h_cos.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(s.sin_tab.p, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice));

    // 256K QSA Sparse Indexer + INT8 Tiered KV Cache
    const int max_b = ctx_max / IDX_BLK + 2;
    s.idx_tail   = alloc0((size_t) s.n_qsa * (IDX_BLK - 1) * IDX_DIM);
    s.idx_dead   = alloc0((size_t) s.n_qsa * IDX_DIM);
    s.idx_pooled = alloc0((size_t) s.n_qsa * MAX_IDX_BLOCKS * IDX_DIM);
    s.idx_scores = alloc0((size_t) MAX_BATCH * max_b);
    s.idx_tail_snaps = alloc0((size_t) s.n_qsa * MAX_W * (IDX_BLK - 1) * IDX_DIM);
    s.idx_dead_snaps = alloc0((size_t) s.n_qsa * MAX_W * IDX_DIM);
    s.idx_pool_snaps = alloc0((size_t) s.n_qsa * MAX_W * 2 * IDX_DIM);
    s.R_handoff = alloc0((size_t) MAX_W * HCD);
    CHECK(cudaMalloc(&s.sel_ids, (size_t) MAX_BATCH * IDX_TOPK * 4));
    CHECK(cudaMalloc(&s.sel_cnt, (size_t) MAX_BATCH * 4));

    CHECK(cudaMalloc(&s.vk_q, (size_t) s.n_qsa * KV_VRAM_RING * KVD));
    CHECK(cudaMalloc(&s.vv_q, (size_t) s.n_qsa * KV_VRAM_RING * KVD));
    CHECK(cudaMalloc(&s.vk_s, (size_t) s.n_qsa * KV_VRAM_RING * KV_SC_PER_CELL * 2));
    CHECK(cudaMalloc(&s.vv_s, (size_t) s.n_qsa * KV_VRAM_RING * KV_SC_PER_CELL * 2));
    CHECK(cudaMemset(s.vk_q, 0, (size_t) s.n_qsa * KV_VRAM_RING * KVD));
    CHECK(cudaMemset(s.vv_q, 0, (size_t) s.n_qsa * KV_VRAM_RING * KVD));
    CHECK(cudaMemset(s.vk_s, 0, (size_t) s.n_qsa * KV_VRAM_RING * KV_SC_PER_CELL * 2));
    CHECK(cudaMemset(s.vv_s, 0, (size_t) s.n_qsa * KV_VRAM_RING * KV_SC_PER_CELL * 2));

    if (ctx_max > KV_VRAM_RING) {
        const size_t q_bytes = (size_t) s.n_qsa * ctx_max * KVD;
        const size_t s_bytes = (size_t) s.n_qsa * ctx_max * KV_SC_PER_CELL * 2;
        s.host_kv_bytes = ((2 * q_bytes + 2 * s_bytes + 4095) / 4096) * 4096;
        void* hm = mmap(nullptr, s.host_kv_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (hm != MAP_FAILED && cudaHostRegister(hm, s.host_kv_bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
            s.host_kv_arena = (uint8_t*) hm;
            void* dp = nullptr;
            CHECK(cudaHostGetDevicePointer(&dp, hm, 0));
            uint8_t* dbase = (uint8_t*) dp;
            s.hk_q = (signed char*) dbase;
            s.hv_q = (signed char*) (dbase + q_bytes);
            s.hk_s = (unsigned short*) (dbase + 2 * q_bytes);
            s.hv_s = (unsigned short*) (dbase + 2 * q_bytes + s_bytes);
        } else {
            cudaGetLastError();
            if (hm != MAP_FAILED) munmap(hm, s.host_kv_bytes);
            std::fprintf(stderr, "[wzy-pp2] warning: host 256K KV pin declined on GPU%d, using VRAM ring\n", dev);
        }
    }

    // Multi-row [MAX_BATCH, ...] scratch + Unlocked Tensor-Core FP16 workspace
    s.R = alloc0((size_t) MAX_BATCH * HCD);
    s.R_pre_head = alloc0((size_t) MAX_BATCH * HCD);
    s.xn = alloc0((size_t) MAX_BATCH * HCD);
    s.lo = alloc0((size_t) MAX_BATCH * HCLR);
    s.mixed = alloc0((size_t) MAX_BATCH * NE);
    s.mixed2 = alloc0((size_t) MAX_BATCH * NE);
    s.inject = alloc0((size_t) MAX_BATCH * HC);
    s.block = alloc0((size_t) MAX_BATCH * NE);

    s.qkv = alloc0((size_t) MAX_BATCH * QKV);
    s.convout = alloc0((size_t) MAX_BATCH * QKV);
    s.z = alloc0((size_t) MAX_BATCH * GV);
    s.decay = alloc0((size_t) MAX_BATCH * VH);
    s.bt = alloc0((size_t) MAX_BATCH * VH);
    s.on = alloc0((size_t) MAX_BATCH * GV);

    s.qg = alloc0((size_t) MAX_BATCH * 2 * QD);
    s.kk = alloc0((size_t) MAX_BATCH * KVD);
    s.vv = alloc0((size_t) MAX_BATCH * KVD);
    s.attn = alloc0((size_t) MAX_BATCH * QD);
    s.idx_raw = alloc0((size_t) MAX_BATCH * IDX_DIM);
    s.q_idx = alloc0((size_t) MAX_BATCH * IDX_HEADS * IDX_DIM);

    s.slog = alloc0((size_t) MAX_BATCH * NEXP);
    s.sids = alloc0((size_t) MAX_BATCH * TOPK);
    s.swts = alloc0((size_t) MAX_BATCH * TOPK);
    s.res_swts = alloc0((size_t) MAX_BATCH * TOPK);
    s.sff = alloc0((size_t) MAX_BATCH * NFF);
    s.sup = alloc0((size_t) MAX_BATCH * NFF);
    s.tmp_ff = alloc0((size_t) MAX_BATCH * NFF);
    s.sshared = alloc0((size_t) MAX_BATCH * NE);
    s.sgate = alloc0((size_t) MAX_BATCH);

    s.parts = alloc0((size_t) MAX_BATCH * TOPK * NE);
    s.comb = alloc0((size_t) MAX_BATCH * NE);
    // WZY_TP (TP2 T1): all-reduced MoE output + lockstep flags (peer reads them over NVLink).
    s.tp_comb_out = alloc0((size_t) MAX_BATCH * NE);
    // WZY_TP (T2): the attention head-split needs [48..95] of the lockstep flag array plus a partial
    // output buffer.  Both are allocated ONLY when T2 is on, so the default (PP2) allocation sequence
    // -- and therefore the expert slot budget and the token stream -- stays byte-identical.
    const int tp_flag_n = s.tp_attn_split ? 96 : 48;
    CHECK(cudaMalloc(&s.d_tp_flag, tp_flag_n * 4));
    CHECK(cudaMemset(s.d_tp_flag, 0, tp_flag_n * 4));
    CHECK(cudaMalloc(&s.d_tp_ar_done, 48 * 4));
    CHECK(cudaMemset(s.d_tp_ar_done, 0, 48 * 4));
    if (s.tp_attn_split) s.tp_attn_part = alloc0((size_t) MAX_BATCH * NE);
    // WZY_GRAPH_STAGE0: the captured d_toks H2D copy reads a pinned host buffer (64 ints).  The
    // single-stream engine never allocated it, which is why the graph path was dead code here.
    if (std::getenv("WZY_GRAPH_STAGE0") != nullptr && std::atoi(std::getenv("WZY_GRAPH_STAGE0")) != 0)
        CHECK(cudaHostAlloc((void**) &s.h_toks_g, 64 * 4, cudaHostAllocMapped | cudaHostAllocPortable));
    CHECK(cudaMalloc(&s.d_tp_dbg, 48 * 4));        // WZY_TP_DUMP: per-layer checksum of the MoE output
    CHECK(cudaMemset(s.d_tp_dbg, 0, 48 * 4));
    s.ffact = alloc0((size_t) MAX_BATCH * TOPK * NFF);
    s.exsc = alloc0((size_t) MAX_BATCH * TOPK * 3);

    CHECK(cudaMalloc(&s.w_fp16, (size_t) 12288 * NE * sizeof(__half))); // 60 MiB (headq stays on gemm_q8p since head only runs on T <= MAX_W!)
    CHECK(cudaMalloc(&s.x_fp16, (size_t) MAX_BATCH * HCD * sizeof(__half)));

    const size_t AMAX = (size_t) MAX_BATCH * HCD;
    CHECK(cudaMalloc(&s.xq8, AMAX));
    CHECK(cudaMalloc(&s.xs8, (AMAX / 32 + 16) * 4));
    CHECK(cudaMalloc(&s.eq32, (size_t) MAX_BATCH * NE));
    CHECK(cudaMalloc(&s.es32, (size_t) (MAX_BATCH * NE / 32 + 16) * 4));
    CHECK(cudaMalloc(&s.eq16, (size_t) MAX_BATCH * NE));
    CHECK(cudaMalloc(&s.es16, (size_t) (MAX_BATCH * NE / 16 + 16) * 4));
    CHECK(cudaMalloc(&s.dq16, (size_t) MAX_BATCH * TOPK * NFF));
    CHECK(cudaMalloc(&s.ds16, (size_t) (MAX_BATCH * TOPK * NFF / 16 + 16) * 4));

    const int MAX_K = MAX_BATCH * TOPK;
    CHECK(cudaMalloc(&s.grp_slot, MAX_K * 4));
    CHECK(cudaMalloc(&s.grp_cnt, MAX_K * 4));
    CHECK(cudaMalloc(&s.grp_e, MAX_K * GRP_MAX * 4));
    CHECK(cudaMalloc(&s.d_ngroups, 4));

    if (s.has_ple) {
        s.ple_wk = up_bf(g, "blk.1.ple_key.weight");
        s.ple_wv = up_bf(g, "blk.1.ple_value.weight");
        s.ple_nk = up_f32(g, "blk.1.ple_norm_key.weight");
        s.ple_nq = up_f32(g, "blk.1.ple_norm_query.weight");
        s.ple_nc = up_f32(g, "blk.1.ple_norm_conv.weight");
        s.ple_cv = up_f32(g, "blk.1.ple_conv1d.weight");
        s.ple_hist = alloc0((size_t) HCD * PLE_HIST);
        s.ple_snaps = alloc0((size_t) MAX_W * HCD * PLE_HIST);
        s.d_ple_emb = alloc0((size_t) MAX_BATCH * NE);
        s.ple_q = alloc0((size_t) MAX_BATCH * HCD);
        s.ple_k = alloc0((size_t) MAX_BATCH * HCD);
        s.ple_v = alloc0((size_t) MAX_BATCH * NE);
        s.ple_gat = alloc0((size_t) MAX_BATCH * HCD);
        s.ple_n = alloc0((size_t) MAX_BATCH * HCD);
    }

    if (s.has_head) {
        s.headnorm = up_f32(g, "output_hc_norm.weight");
        s.head_down = up_bf_as_q8(g, "output_hc_down.weight");
        s.head_up = up_bf_as_q8(g, "output_hc_up.weight");
        s.headq = up_q8(g, "output.weight");
        s.hlogits = alloc0((size_t) MAX_W * NVOCAB);
        CHECK(cudaHostAlloc(&s.h_greedy_ids, MAX_W * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
        CHECK(cudaHostGetDevicePointer(&s.d_greedy_ids, s.h_greedy_ids, 0));
        CHECK(cudaHostAlloc(&s.h_top16_val, MAX_W * 16 * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable));
        CHECK(cudaHostGetDevicePointer(&s.d_top16_val, s.h_top16_val, 0));
        CHECK(cudaHostAlloc(&s.h_top16_id, MAX_W * 16 * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
        CHECK(cudaHostGetDevicePointer(&s.d_top16_id, s.h_top16_id, 0));
    }

    // Width-invariance probe buffer (WZY_DBG_TOPS) -- allocated for EVERY stage, mapped so the host
    // can read it after that stage's stream sync without an extra blocking copy.
    CHECK(cudaHostAlloc(&s.h_dbg_sel, (size_t) s.DBG_SEL_SLOTS * s.DBG_SEL_STRIDE * sizeof(unsigned int),
                        cudaHostAllocMapped | cudaHostAllocPortable));
    CHECK(cudaHostGetDevicePointer((void**) &s.d_dbg_sel, s.h_dbg_sel, 0));
    std::memset(s.h_dbg_sel, 0, (size_t) s.DBG_SEL_SLOTS * s.DBG_SEL_STRIDE * sizeof(unsigned int));

    // Stage A: per-stage handshake epoch (device memory; bumped in-stream at each window end).
    CHECK(cudaMalloc((void**) &s.d_epoch, 4));
    CHECK(cudaMemset(s.d_epoch, 0, 4));
    CHECK(cudaMalloc(&s.dpos, 4));
    CHECK(cudaMalloc(&s.dpos_rows, MAX_W * 4));         // tree verify: per-row logical RoPE positions
    CHECK(cudaMalloc(&s.d_win_mask, MAX_W * 4));        // tree verify: per-query-row ancestor bitmask
    CHECK(cudaMalloc(&s.d_par, MAX_W * 4));             // tree verify: per-row parent node
    CHECK(cudaMalloc(&s.dmisses, 4));
    CHECK(cudaMalloc(&s.d_hits, 4));
    CHECK(cudaMemset(s.d_hits, 0, 4));
    CHECK(cudaMalloc(&s.dslots, MAX_K * 4));
    CHECK(cudaMalloc(&s.mkey, 2048 * 4));
    s.h_mkey.resize(2048);
    CHECK(cudaMalloc(&s.d_lut, 48 * NEXP * 4));
    CHECK(cudaHostAlloc(&s.h_lut_pinned, 48 * NEXP * sizeof(int), cudaHostAllocPortable));
    s.h_lut.assign(48 * NEXP, -1);
    for (int i = 0; i < 48 * NEXP; ++i) s.h_lut_pinned[i] = -1;
    s.cold_freq.assign(48 * NEXP, 0);
    s.pending_promo.reserve(32);
    CHECK(cudaHostAlloc(&s.h_adapt_ref, 8192, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(s.h_adapt_ref, 0, 8192);
    CHECK(cudaHostGetDevicePointer(&s.d_adapt_ref, s.h_adapt_ref, 0));
    CHECK(cudaHostAlloc(&s.h_route_freq, 48 * NEXP * sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(s.h_route_freq, 0, 48 * NEXP * sizeof(uint32_t));
    CHECK(cudaHostGetDevicePointer(&s.d_route_freq, s.h_route_freq, 0));
    CHECK(cudaHostAlloc((void**) &s.h_skip_flag, 64, cudaHostAllocMapped | cudaHostAllocPortable));
    *s.h_skip_flag = 0;
    CHECK(cudaHostGetDevicePointer(&s.d_skip_flag, (void*) s.h_skip_flag, 0));
    CHECK(cudaHostAlloc(&s.h_cold_req, 48 * sizeof(ColdLayerReq), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset((void*) s.h_cold_req, 0, 48 * sizeof(ColdLayerReq));
    CHECK(cudaHostGetDevicePointer(&s.d_cold_req, (void*) s.h_cold_req, 0));
    for (int b = s.l_begin; b < s.l_end; ++b) {
        CHECK(cudaHostAlloc(&s.h_cold_out[b], (size_t) MAX_W * NE * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(s.h_cold_out[b], 0, (size_t) MAX_W * NE * sizeof(float));
        CHECK(cudaHostGetDevicePointer(&s.d_cold_out[b], s.h_cold_out[b], 0));
    }
}

static void alloc_stage_expert_vram(StageGpu& s) {
    CHECK(cudaSetDevice(s.dev));
    // DFlash2 feature tap (README 14): reserve the capture ring BEFORE the expert budget is derived from
    // free VRAM, so the pool yields a known number of slots instead of the allocation failing later.
    {
        static const bool dflash_on = std::getenv("WZY_DFLASH_CAP") != nullptr || std::getenv("WZY_DFLASH") != nullptr;
        if (dflash_on && s.dflash_feat == nullptr) {
            const int ring = s.dflash_ring;
            CHECK(cudaMalloc(&s.dflash_feat, (size_t) ring * 5 * NE * 4));
            if (std::getenv("WZY_DFLASH_SCORE") != nullptr || std::getenv("WZY_DFLASH_DUMP") != nullptr) {
                CHECK(cudaMalloc(&s.dflash_raw4, (size_t) s.dflash_raw4_ring * 5 * HCD * 4));
                CHECK(cudaMalloc(&s.dflash_ple4, (size_t) s.dflash_raw4_ring * HCD * 4));
                CHECK(cudaMalloc(&s.dflash_ple_pre, (size_t) MAX_W * HCD * 4));
            }
            s.dflash_on_effective = true;
        }
    }
    const size_t reserve_mib = std::getenv("WZY_RESERVE_MIB") ? std::atol(std::getenv("WZY_RESERVE_MIB")) : 150;
    size_t free_b = 0, total_b = 0;
    CHECK(cudaMemGetInfo(&free_b, &total_b));
    // DFlash2 drafter (README 14): pack 760 MB + q8_0 draft head 153 MB + K/V ring + logits ~ 1.7 GB.
    // Reserved before the expert budget is derived, and on stage 0 only -- that is where the drafter runs,
    // because the token embedding table lives there.
    {
        static const bool df2_want = std::getenv("WZY_DFLASH") != nullptr;
        static const size_t df2_mb = std::getenv("WZY_DFLASH_VRAM_MB")
                                   ? (size_t) std::max(256, std::atoi(std::getenv("WZY_DFLASH_VRAM_MB"))) : 1800;
        if (df2_want && s.l_begin == 0) {
            const size_t want = df2_mb << 20;
            if (free_b > want + (size_t) 512 * 1024 * 1024) {
                free_b -= want;
                std::fprintf(stderr, "[wzy-v2] GPU%d reserves %zu MiB for the DFlash2 drafter%c", s.dev,
                             (size_t) df2_mb, (char) 10);
            }
        }
    }
    const size_t res_b = reserve_mib * 1024ull * 1024ull;
    const size_t budget = free_b > res_b + 64 * PER ? (free_b - res_b) : (free_b / 2);
    // WZY_TP (EP2): each card only ever uses the experts it owns, so the slot budget is sized for that half.
    const bool tp_ep = s.tp_on && (s.tp_owner_mode || s.tp_eid_lo > 0 || s.tp_eid_hi < NEXP);
    const int max_stage_experts = (s.l_end - s.l_begin) * (tp_ep ? NEXP / 2 : NEXP);
    // WZY_EXPERT_CAP pins the slot count so the hot/cold expert split is reproducible across runs
    // and across engines (tests/parity.py compares the batch engine against this one).
    const int cap_env = std::getenv("WZY_EXPERT_CAP") ? std::atoi(std::getenv("WZY_EXPERT_CAP")) : 0;
    s.cap = cap_env > 0 ? std::min(cap_env, max_stage_experts)
                        : std::min((int) (budget / PER), max_stage_experts);
    // The static tier is frozen from --expert-profile; only the adaptive tier can follow the live workload.
    // A profile that mismatches the session therefore pins VRAM to useless experts (measured: 80% vs 94% hit on
    // Chinese compliance text). Keep a smaller frozen core and let most of VRAM adapt (WZY_CORE_KEEP / WZY_ADAPT_SLOTS).
    const int core_keep = std::getenv("WZY_CORE_KEEP") ? std::max(1024, std::atoi(std::getenv("WZY_CORE_KEEP"))) : 3840;
    const int adapt_want = std::getenv("WZY_ADAPT_SLOTS") ? std::max(0, std::atoi(std::getenv("WZY_ADAPT_SLOTS"))) : 2048;
    s.adapt_cap = std::min(std::max(0, s.cap - core_keep), std::min(6144, adapt_want));
    s.static_cap = s.cap - s.adapt_cap;
    s.ring_owner.assign(std::max(1, s.adapt_cap), -1);
    CHECK(cudaMalloc(&s.xblobs, (size_t) (s.cap + (tp_ep ? 1 : 0)) * PER));
    if (tp_ep) {
        // One extra resident slot holds an all-zero blob: routed selections owned by the PEER card are parked
        // on it (their routing weight is zeroed too), so nothing is fetched over PCIe and nothing is added.
        s.tp_zip_slot = s.cap;
        CHECK(cudaMemset(s.xblobs + (size_t) s.cap * PER, 0, PER));
    }
    CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::fprintf(stderr, "[wzy-v2] GPU%d layers [%d..%d): %d VRAM expert slots (%d static + %d adaptive, %.2f GiB), %.0f MiB free\n",
                 s.dev, s.l_begin, s.l_end, s.cap, s.static_cap, s.adapt_cap,
                 (double) s.cap * PER / 1073741824.0, free_b / 1048576.0);
}

static void parse_json_ints(const std::string& line, const char* key, std::vector<int>& out) {
    out.clear();
    const size_t p = line.find(key);
    if (p == std::string::npos) return;
    const size_t b = line.find('[', p);
    const size_t e = line.find(']', b);
    if (b == std::string::npos || e == std::string::npos) return;
    int cur = 0; bool neg = false, any = false;
    for (size_t i = b + 1; i < e; ++i) {
        const char ch = line[i];
        if (ch == '-') neg = true;
        else if (ch >= '0' && ch <= '9') { cur = cur * 10 + (ch - '0'); any = true; }
        else {
            if (any) out.push_back(neg ? -cur : cur);
            cur = 0; neg = false; any = false;
        }
    }
    if (any) out.push_back(neg ? -cur : cur);
}

static double parse_json_num(const std::string& line, const char* key, double def) {
    const size_t p = line.find(key);
    if (p == std::string::npos) return def;
    const size_t c = line.find(':', p);
    if (c == std::string::npos) return def;
    size_t i = c + 1;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
    char* endp = nullptr;
    const double v = std::strtod(line.c_str() + i, &endp);
    return (endp == line.c_str() + i) ? def : v;
}

// Minimal JSON string reader (`"key":"value"`), escape-aware. Used for the optional vision fields.
static bool parse_json_str(const std::string& line, const char* key, std::string& out) {
    const size_t p = line.find(key);
    if (p == std::string::npos) return false;
    size_t i = line.find('"', p + std::strlen(key));
    if (i == std::string::npos) return false;
    std::string s;
    for (++i; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '\\' && i + 1 < line.size()) { s.push_back(line[++i]); continue; }
        if (c == '"') { out = s; return true; }
        s.push_back(c);
    }
    return false;
}

int main() {
    const auto t_boot0 = std::chrono::steady_clock::now();
    int ndev = 0;
    CHECK(cudaGetDeviceCount(&ndev));
    const bool pp2 = (ndev >= 2) && (std::getenv("WZY_SINGLE") == nullptr);
    const int split_layer = pp2 ? (std::getenv("WZY_SPLIT") ? std::atoi(std::getenv("WZY_SPLIT")) : 25) : 48;
    const int ctx_max = std::getenv("WZY_CTX") ? std::atoi(std::getenv("WZY_CTX")) : MAX_CTX_256K;
    const bool explicit_pf_chunk = (std::getenv("WZY_PREFILL_CHUNK") != nullptr);
    const int prefill_chunk = std::min(PF_MAX, explicit_pf_chunk ? std::atoi(std::getenv("WZY_PREFILL_CHUNK")) : 25600);
    const int split_pf_chunks = std::getenv("WZY_SPLIT_PF_CHUNKS") ? std::max(1, std::atoi(std::getenv("WZY_SPLIT_PF_CHUNKS"))) : 2;

    if (pp2) {
        CHECK(cudaSetDevice(0)); cudaDeviceEnablePeerAccess(1, 0); cudaGetLastError();
        CHECK(cudaSetDevice(1)); cudaDeviceEnablePeerAccess(0, 0); cudaGetLastError();
        CHECK(cudaSetDevice(0));
    }

    Gguf g;
    std::string err;
    if (!g.open((std::string(KD) + "/qwen-nvfp4-gptq-dense.gguf").c_str(), err)) {
        std::fprintf(stderr, "gguf error: %s\n", err.c_str());
        return 2;
    }
    std::vector<float> h_cos((size_t) ctx_max * 32), h_sin((size_t) ctx_max * 32);
    build_rope_cos_sin_host(ctx_max, ROPE_THETA, h_cos.data(), h_sin.data());

    const int nstages = pp2 ? 2 : 1;
    std::vector<StageGpu> stages(nstages);
    // WZY_TP (TP2 T0 probe): both cards hold every layer's dense weights (the compute split is T1+); this
    // probe tells us whether the VRAM budget allows it at all: dense x2 + the same total expert slots.
    const bool tp_boot = pp2 && std::getenv("WZY_TP") != nullptr && std::atoi(std::getenv("WZY_TP")) != 0;
    if (pp2) {
        // WZY_TP (T2): attention head-parallel geometry must be known BEFORE the weights are loaded, so the
        // GDN tensors are sliced (q/k duplicated, value heads halved; wout column-sliced) and the GDN state
        // / snapshot buffers are sized for the local head count.  WZY_TP_ATTN=0 keeps the T1 duplicated
        // attention (A/B switch).
        const bool tp_attn = tp_boot && (std::getenv("WZY_TP_ATTN") == nullptr
                                         || std::atoi(std::getenv("WZY_TP_ATTN")) != 0);
        for (int si = 0; si < nstages; ++si) {
            StageGpu& st = stages[si];
            st.tp_attn_split = tp_attn;
            st.tp_ah0 = tp_attn ? si * (VH / 2) : 0;
            st.ah_vh = tp_attn ? (VH / 2) : VH;
            st.ah_qkv = 2 * GQ + st.ah_vh * ST;
            st.ah_gv = st.ah_vh * ST;
        }
        // NOTE: CUDA graph capture inside TP2 hangs on the capture (verified 2026-12-22, e16: [GRAPHTP]
        // begin-capture for the T=3 window then no end-capture, host stuck); the device-side lockstep
        // sequence (d_tp_seq + tp_bump_seq_kernel) is in place so a future fix only needs the capture
        // itself.  PP2 production also runs with the graph off, so TP2 leaves it off too.
        init_stage_weights_and_state(stages[0], 0, 0, tp_boot ? 48 : split_layer, ctx_max, g, h_cos, h_sin);
        init_stage_weights_and_state(stages[1], 1, tp_boot ? 0 : split_layer, 48, ctx_max, g, h_cos, h_sin);
        if (tp_boot)
            std::fprintf(stderr, "[wzy-tp] both stages hold layers 0..48 (dense weights duplicated)%c", (char) 10);
        if (tp_boot) {
            // TP2: the head runs on stage 1 only (has_head is true for both since l_end == 48 there).  Free
            // stage 0's copy BEFORE the expert budget is derived: ~675 MiB of output.weight = ~245 slots.
            CHECK(cudaSetDevice(stages[0].dev));
            cudaFree(stages[0].headq.p); cudaFree(stages[0].headq.s);
            cudaFree(stages[0].head_down.p); cudaFree(stages[0].head_up.p);
            cudaFree(stages[0].headnorm.p); cudaFree(stages[0].hlogits.p);
            stages[0].headq = Q8(); stages[0].head_down = Q8(); stages[0].head_up = Q8();
            stages[0].headnorm = Dev(); stages[0].hlogits = Dev();
            stages[0].has_head = false;
            // TP2 never takes the T > MAX_W dense path (prefill is windowed at W <= MAX_W), so the FP16 GEMM
            // fallback buffers are dead weight: ~60 MiB per card = ~23 more expert slots.  Freed before the
            // expert budget is derived, like the head above.
            for (int si = 0; si < nstages; ++si) {
                CHECK(cudaSetDevice(stages[si].dev));
                cudaFree(stages[si].w_fp16); stages[si].w_fp16 = nullptr;
                cudaFree(stages[si].x_fp16); stages[si].x_fp16 = nullptr;
            }
            std::fprintf(stderr, "[wzy-tp] w_fp16/x_fp16 freed on both cards (TP2 never uses T > MAX_W)%c", (char) 10);
            CHECK(cudaSetDevice(stages[0].dev));
        }
        // WZY_TP (T2): device-side lockstep sequence base (the AR kernels read it at run time so a captured
        // CUDA graph has no baked sequence numbers) + CUDA graph default ON for TP2.
        if (tp_boot && nstages == 2) {
            for (int si = 0; si < nstages; ++si) {
                StageGpu& st = stages[si];
                CHECK(cudaSetDevice(st.dev));
                if (st.d_tp_seq == nullptr) {
                    CHECK(cudaMalloc(&st.d_tp_seq, 4));
                    CHECK(cudaMemset(st.d_tp_seq, 0, 4));
                }
            }
            CHECK(cudaSetDevice(stages[0].dev));
        }
        // WZY_ADAPT_LFU=1: frequency-based adapt-ring eviction (device routing counters per (layer, expert)).
        // Opt-in so the default (PP2, no env) path keeps its exact VRAM budget and token stream.
        if (std::getenv("WZY_ADAPT_LFU") != nullptr && std::atoi(std::getenv("WZY_ADAPT_LFU")) != 0) {
            for (int si = 0; si < nstages; ++si) {
                StageGpu& st = stages[si];
                CHECK(cudaSetDevice(st.dev));
                st.lfu_on = true;
                if (st.d_use == nullptr) CHECK(cudaMalloc(&st.d_use, (size_t) 48 * NEXP * 4));
                CHECK(cudaMemset(st.d_use, 0, (size_t) 48 * NEXP * 4));
                st.h_use.assign((size_t) 48 * NEXP, 0u);
                st.h_use_new.assign((size_t) 48 * NEXP, 0u);
            }
            CHECK(cudaSetDevice(stages[0].dev));
            std::fprintf(stderr, "[wzy-tp] WZY_ADAPT_LFU on (frequency-based adapt-ring eviction)%c", (char) 10);
        }
    } else {
        init_stage_weights_and_state(stages[0], 0, 0, 48, ctx_max, g, h_cos, h_sin);
    }

    // Load MTP Speculative Drafter on the last GPU stage BEFORE allocating expert caches so remaining VRAM goes cleanly to experts!
    MtpEngine mtp;
    if (std::getenv("WZY_NOMTP") == nullptr) {
        std::string mtp_dir = std::string(KD) + "/mtp";
        std::string dv_path = std::getenv("WZY_DRAFT_VOCAB")
            ? std::getenv("WZY_DRAFT_VOCAB")
            : "data/draft_vocab_han.bin";
        if (!std::ifstream(dv_path)) dv_path = "/home/liaoyang/wzy-flash-serve/data/draft_vocab_han.bin";
        if (!std::ifstream(dv_path)) dv_path = "/home/liaoyang/layftllm/strata-fork/data/draft_vocab_han.bin";
        if (!std::ifstream(dv_path)) dv_path = mtp_dir + "/draft_vocab.bin";
        mtp.init(stages.back().dev, g, mtp_dir, dv_path, stages.back().stream);
    }

    // WZY_TP (TP2 T1): both cards run all 48 layers; experts split across the cards (EP2), attention
    // duplicated.  Must be set BEFORE the VRAM budget is derived (the slot budget and the profile prefill
    // are filtered by the owned expert set).
    if (tp_boot && nstages == 2) {
        stages[0].tp_on = true; stages[1].tp_on = true;
        stages[0].tp_eid_lo = 0;        stages[0].tp_eid_hi = NEXP / 2;
        stages[1].tp_eid_lo = NEXP / 2; stages[1].tp_eid_hi = NEXP;
        // Balanced EP split (WZY_TP_BALANCED=1, default on): instead of the id halves [0,256)/[256,512), each
        // expert's owning card comes from a per-layer table assigned by within-layer PROFILE RANK parity, so
        // both cards' VRAM holds equally hot experts and the union is the globally hottest 2*cap of the layer.
        static const bool tp_card0all = std::getenv("WZY_TP_CARD0ALL") != nullptr;
        const bool tp_bal = !tp_card0all && (std::getenv("WZY_TP_BALANCED") == nullptr
                                             || std::atoi(std::getenv("WZY_TP_BALANCED")) != 0);
        if (tp_bal) {
            stages[0].tp_owner_mode = true; stages[0].tp_card = 0;
            stages[1].tp_owner_mode = true; stages[1].tp_card = 1;
        }
        // Isolation test: WZY_TP_CARD0ALL=1 -> card0 owns EVERY expert, card1 owns none (its partial is the
        // shared-expert-free zero vector).  The all-reduced output must then equal the single-card result
        // bit for bit, i.e. the token stream must match the non-TP build exactly.
        if (tp_card0all) {
            stages[1].tp_eid_lo = NEXP; stages[1].tp_eid_hi = NEXP;
            std::fprintf(stderr, "[wzy-tp] CARD0ALL isolation mode: card0 owns all experts, card1 owns none%c", (char) 10);
        } else if (tp_bal) {
            std::fprintf(stderr, "[wzy-tp] TP2 on: balanced EP split by profile rank parity (card = rank & 1); attention duplicated%c", (char) 10);
        } else {
            std::fprintf(stderr, "[wzy-tp] TP2 on: card0 experts [0,%d), card1 experts [%d,%d); attention duplicated%c",
                         NEXP / 2, NEXP / 2, NEXP, (char) 10);
        }
    }
    for (int si = 0; si < nstages; ++si) alloc_stage_expert_vram(stages[si]);
    // WZY_TP (TP2 T1): wire the cross-card peer plane (block buffers for the T0 probe, comb/flags for the
    // lockstep MoE all-reduce) and prove it before anything depends on it.  Off by default.
    if (tp_boot && nstages == 2) {
        for (int si = 0; si < nstages; ++si) stages[si].alloc_cold_big();   // merged two-card pool job buffer
        stages[0].tp_peer_comb = stages[1].comb.p;
        stages[0].tp_peer_flag = stages[1].d_tp_flag;
        stages[0].tp_peer_ar_done = stages[1].d_tp_ar_done;
        stages[1].tp_peer_comb = stages[0].comb.p;
        stages[1].tp_peer_flag = stages[0].d_tp_flag;
        stages[1].tp_peer_ar_done = stages[0].d_tp_ar_done;
        std::string tperr;
        const bool w0 = stages[0].tp_wire_peer(&stages[1], tperr);
        const bool w1 = stages[1].tp_wire_peer(&stages[0], tperr);
        const bool st = w0 && w1 && stages[0].tp_selftest(4 * 2560, tperr);
        std::fprintf(stderr, "[wzy-tp] peer plane %s, self-test %s%s%c", (w0 && w1) ? "wired" : "NOT wired",
                     (w0 && w1) ? (st ? "OK" : "FAILED") : "skipped", tperr.empty() ? "" : " (see error)", (char) 10);
        if (!tperr.empty()) std::fprintf(stderr, "[wzy-tp] %s%c", tperr.c_str(), (char) 10);
    }

    // Map & UVA-register experts.bin (exact 256*PER = 675 MiB page-and-blob aligned chunks)
    const std::string exp_path = std::string(KD) + "/pack/experts.bin";
    const int efd = ::open(exp_path.c_str(), O_RDONLY);
    if (efd < 0) { std::fprintf(stderr, "cannot open %s\n", exp_path.c_str()); return 2; }
    struct stat est{};
    fstat(efd, &est);
    const size_t exp_sz = (size_t) est.st_size;
    uint8_t* host_pack = (uint8_t*) mmap(nullptr, exp_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE, efd, 0);
    ::close(efd);
    if (host_pack == MAP_FAILED) { std::fprintf(stderr, "mmap experts.bin failed\n"); return 2; }

    if (std::getenv("WZY_NOPIN") == nullptr) {
        std::fprintf(stderr, "[wzy-v2] Pre-faulting & pinning %.2f GiB expert pack across 16 threads...\n", exp_sz / 1073741824.0);
        const int nth = 16;
        std::vector<std::thread> workers;
        for (int tid = 0; tid < nth; ++tid) {
            workers.emplace_back([&, tid]() {
                const size_t pages = exp_sz / 4096;
                volatile uint8_t sink = 0;
                for (size_t pg = tid; pg < pages; pg += nth) sink ^= host_pack[pg * 4096];
                (void) sink;
            });
        }
        for (auto& th : workers) th.join();
    }
    {
        const size_t CHUNK = (size_t) 256 * PER;
        if (cudaHostRegister(host_pack, exp_sz, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            cudaGetLastError();
            for (size_t off = 0; off < exp_sz; off += CHUNK) {
                const size_t len = std::min(CHUNK, exp_sz - off);
                cudaHostRegister(host_pack + off, len, cudaHostRegisterPortable | cudaHostRegisterMapped);
                cudaGetLastError();
            }
        }
    }
    for (int si = 0; si < nstages; ++si) {
        CHECK(cudaSetDevice(stages[si].dev));
        void* dp = nullptr;
        CHECK(cudaHostGetDevicePointer(&dp, host_pack, 0));
        stages[si].d_pack = (uint8_t*) dp;
    }

    // Prefill all VRAM expert slots from expert-profile-cjk.bin (or fallback to expert-profile.bin)
    std::string prof_path = std::getenv("WZY_PROFILE")
        ? std::getenv("WZY_PROFILE")
        : "expert-profile-cjk.bin";
    if (!std::ifstream(prof_path)) prof_path = "data/expert-profile-cjk.bin";
    if (!std::ifstream(prof_path)) prof_path = "/home/liaoyang/wzy-flash-serve/expert-profile-cjk.bin";
    const bool using_cjk_prof = (bool) std::ifstream(prof_path);
    if (!using_cjk_prof) {
        prof_path = "data/expert-profile.bin";
        if (!std::ifstream(prof_path)) prof_path = "/home/liaoyang/layftllm/strata-fork/data/expert-profile.bin";
    }
    std::vector<std::pair<int, int>> prior_ranked;
    {
        std::ifstream pf(prof_path, std::ios::binary);
        std::vector<std::pair<int, int>> ranked;
        if (pf) {
            pf.seekg(0, std::ios::end);
            const size_t psz = (size_t) pf.tellg();
            pf.seekg(0);
            std::vector<uint8_t> raw(psz);
            pf.read((char*) raw.data(), psz);
            if (psz >= 24 && std::memcmp(raw.data(), "STRP", 4) == 0) {
                uint32_t hdr[5];
                std::memcpy(hdr, raw.data() + 4, 20);
                const uint32_t nl = hdr[1], ne = hdr[2], nrank = hdr[4];
                for (uint32_t i = 0; i < nrank && 24 + (size_t) (i + 1) * 4 <= psz; ++i) {
                    uint16_t pair[2];
                    std::memcpy(pair, raw.data() + 24 + (size_t) i * 4, 4);
                    if (pair[0] < nl && pair[1] < ne) ranked.emplace_back((int) pair[0], (int) pair[1]);
                }
            }
        }
        for (int l = 0; l < 48; ++l)
            for (int e = 0; e < NEXP; ++e)
                ranked.emplace_back(l, e);
        prior_ranked = ranked;
        // WZY_TP (TP2 T1.5): balanced EP owner table -- owner[l*NEXP+e] = within-layer profile rank & 1.
        // Both cards refuse the experts the other owns (zip slot) and the prefill only ever fills a card's
        // own experts, so the two caches together hold the globally hottest 2*cap experts per layer.
        std::vector<uint8_t> tp_owner_tbl;
        if (tp_boot && nstages == 2 && (stages[0].tp_owner_mode || stages[1].tp_owner_mode)) {
            tp_owner_tbl.assign((size_t) 48 * NEXP, 0);
            std::vector<int> wr((size_t) 48 * NEXP, -1);
            int wcnt[48] = {0};
            for (const auto& pr : ranked) {
                const int gk = pr.first * NEXP + pr.second;
                if (wr[(size_t) gk] < 0) wr[(size_t) gk] = wcnt[pr.first]++;
            }
            for (int l = 0; l < 48; ++l)
                for (int e = 0; e < NEXP; ++e) {
                    const int gk = l * NEXP + e;
                    const int r = (wr[(size_t) gk] < 0) ? 0 : wr[(size_t) gk];
                    tp_owner_tbl[(size_t) gk] = (uint8_t) (r & 1);
                }
            for (int si = 0; si < nstages; ++si) {
                StageGpu& stg = stages[si];
                CHECK(cudaSetDevice(stg.dev));
                if (stg.d_tp_owner == nullptr) CHECK(cudaMalloc(&stg.d_tp_owner, (size_t) 48 * NEXP));
                CHECK(cudaMemcpyAsync(stg.d_tp_owner, tp_owner_tbl.data(), (size_t) 48 * NEXP,
                                      cudaMemcpyHostToDevice, stg.stream));
                CHECK(cudaStreamSynchronize(stg.stream));
            }
        }
        for (int si = 0; si < nstages; ++si) {
            StageGpu& stg = stages[si];
            CHECK(cudaSetDevice(stg.dev));
            int filled = 0;
            for (const auto& pr : ranked) {
                if (filled >= stg.cap) break;
                const int l = pr.first, e = pr.second;
                if (l < stg.l_begin || l >= stg.l_end) continue;
                const int gkey = l * NEXP + e;
                if (stg.tp_on) {   // TP2 EP2: own experts only (owner table, else the [lo,hi) range)
                    const bool mine = stg.tp_owner_mode
                        ? (tp_owner_tbl[(size_t) gkey] == (uint8_t) stg.tp_card)
                        : (e >= stg.tp_eid_lo && e < stg.tp_eid_hi);
                    if (!mine) continue;
                }
                if (stg.h_lut[gkey] >= 0) continue;
                const int vslot = filled++;
                stg.h_lut[gkey] = vslot;
                stg.h_lut_pinned[gkey] = vslot;
                if (vslot >= stg.static_cap) stg.ring_owner[vslot - stg.static_cap] = gkey;
                CHECK(cudaMemcpyAsync(stg.xblobs + (size_t) vslot * PER,
                                      host_pack + (size_t) gkey * PER,
                                      PER, cudaMemcpyHostToDevice, stg.stream));
            }
            if (using_cjk_prof && stg.h_adapt_ref != nullptr && stg.adapt_cap > 0) {
                std::memset(stg.h_adapt_ref, 1, (size_t) stg.adapt_cap);
            }
            CHECK(cudaMemcpyAsync(stg.d_lut, stg.h_lut.data(), 48 * NEXP * 4, cudaMemcpyHostToDevice, stg.stream));
            CHECK(cudaStreamSynchronize(stg.stream));
            std::fprintf(stderr, "[wzy-v2] GPU%d prefilled %d VRAM expert slots (profile=%s)\n", stg.dev, filled, prof_path.c_str());
        }
    }
    // P4b: three-tier residency manager (WZY_COLD_TIER=1; default off = no-op).
    for (int si = 0; si < nstages; ++si) stages[si].tier_init(host_pack, exp_path.c_str());
    std::vector<PrefillStageCtx> pf_ctx(nstages);
    for (int si = 0; si < nstages; ++si) pf_ctx[si].init(stages[si]);

    // BF16 Token Embedding
    const TDesc* te = g.find("token_embd.weight");
    const uint8_t* embbase = g.at(te);
    const int embnb = NE / 32;
    const uint16_t* bf_emb_base = nullptr;
    {
        const int bfd = ::open((std::string(KD) + "/token-embd-bf16.gguf").c_str(), O_RDONLY);
        if (bfd >= 0) {
            struct stat bst{};
            if (fstat(bfd, &bst) == 0 && (size_t) bst.st_size >= 256 + (size_t) NVOCAB * NE * 2) {
                uint8_t* em = (uint8_t*) mmap(nullptr, (size_t) bst.st_size, PROT_READ, MAP_PRIVATE, bfd, 0);
                if (em != MAP_FAILED && std::memcmp(em, "GGUF", 4) == 0) {
                    madvise(em, (size_t) bst.st_size, MADV_WILLNEED);
                    volatile uint8_t sink_em = 0;
                    for (size_t off = 0; off < (size_t) bst.st_size; off += 4096) sink_em ^= em[off];
                    (void) sink_em;
                    bf_emb_base = (const uint16_t*) (em + 256);
                }
            }
            ::close(bfd);
        }
    }

    // Register the BF16 embedding mmap as mapped host (UVA) memory so the MTP draft chain can gather
    // embeddings on device. This costs no VRAM (a device-side table would need 1.27 GiB, only ~0.55 free).
    const uint16_t* d_emb_uva = nullptr;
    const bool emb_uva_on = (std::getenv("WZY_EMB_UVA") != nullptr) || (std::getenv("WZY_DFLASH") != nullptr);
    if (bf_emb_base != nullptr && emb_uva_on) {
        void* reg_base = (void*) ((uint8_t*) bf_emb_base - 256);
        const size_t reg_len = 256 + (size_t) NVOCAB * NE * 2;
        const cudaError_t reg_err = cudaHostRegister(reg_base, reg_len,
                                                     cudaHostRegisterReadOnly | cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (reg_err != cudaSuccess) {
            std::fprintf(stderr, "[wzy-v2] WARN: token-embd-bf16 UVA register failed: %s (len=%zu MiB)%c",
                         cudaGetErrorString(reg_err), reg_len >> 20, 10);
        } else {
            void* dp = nullptr;
            if (cudaHostGetDevicePointer(&dp, (void*) bf_emb_base, 0) == cudaSuccess) {
                d_emb_uva = (const uint16_t*) dp;
                std::fprintf(stderr, "[wzy-v2] token-embd-bf16 registered UVA (%zu MiB, no VRAM); device emb gather ON\n", reg_len >> 20);
            } else {
                cudaGetLastError();
            }
        }
    }
    // WZY_EMB_UVA switches the ENGINE's own first-layer embedding to the device gather. The DFlash2 drafter
    // also needs a device-readable embedding table, but switching the engine's path would change the target's
    // output (measured: hash a73b2677 -> 8c13402b). So the registration now happens for either switch while
    // only WZY_EMB_UVA changes what the engine does; the drafter uses `d_emb_uva` directly.
    const bool emb_uva_engine = (std::getenv("WZY_EMB_UVA") != nullptr);
    if (d_emb_uva != nullptr && emb_uva_engine) {
        if (mtp.enabled) mtp.set_emb_table(d_emb_uva);
        CHECK(cudaSetDevice(stages[0].dev));
        stages[0].set_emb_dev(d_emb_uva);
        CHECK(cudaMalloc(&stages[0].d_toks, (size_t) MAX_BATCH * 4));
        std::fprintf(stderr, "[wzy-v2] stage0 first-layer embedding via device gather ON%c", 10);
    }

    CHECK(cudaSetDevice(0));
    float *h_emb = nullptr, *h_ple = nullptr, *h_logits = nullptr;
    int* h_pos = nullptr;
    CHECK(cudaHostAlloc(&h_emb, (size_t) MAX_BATCH * NE * 4, cudaHostAllocPortable));
    CHECK(cudaHostAlloc(&h_ple, (size_t) MAX_BATCH * NE * 4, cudaHostAllocPortable));
    CHECK(cudaHostAlloc(&h_pos, 8, cudaHostAllocPortable));
    CHECK(cudaHostAlloc(&h_logits, (size_t) MAX_W * NVOCAB * 4, cudaHostAllocPortable));

    auto stage_one_emb = [&](float* dst, int id) {
        if (id < 0 || id >= NVOCAB) id = 0;
        if (bf_emb_base != nullptr) {
            const uint16_t* rbf = bf_emb_base + (size_t) id * NE;
            for (int i = 0; i < NE; ++i) dst[i] = bf2f(rbf[i]);
        } else {
            const uint8_t* row = embbase + (size_t) id * embnb * 34;
            for (int b = 0; b < embnb; ++b) {
                const float d = h2f(*(const uint16_t*) (row + b * 34));
                const int8_t* qp = (const int8_t*) (row + b * 34 + 2);
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * qp[i];
            }
        }
    };

    // Boot self-test (WZY_EMB_TEST=1): device UVA gather must equal the host path bit for bit.
    if (std::getenv("WZY_EMB_TEST") && mtp.enabled && d_emb_uva != nullptr) {
        int* d_tok = nullptr;
        float* d_out = nullptr;
        CHECK(cudaMalloc(&d_tok, 4));
        CHECK(cudaMalloc(&d_out, (size_t) NE * 4));
        std::vector<float> got(NE), want(NE);
        const int probes[] = {0, 760, 1000, 15321, 50000, 100000, 200000, 248319};
        float worst = 0.f;
        int worst_tok = -1;
        for (int id : probes) {
            CHECK(cudaMemcpy(d_tok, &id, 4, cudaMemcpyHostToDevice));
            dim3 g((NE + 255) / 256, 1);
            mtp_gather_bf16_emb<<<g, 256>>>(d_emb_uva, d_tok, d_out, 1);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(got.data(), d_out, (size_t) NE * 4, cudaMemcpyDeviceToHost));
            stage_one_emb(want.data(), id);
            float m = 0.f;
            for (int i = 0; i < NE; ++i) m = std::max(m, std::fabs(got[i] - want[i]));
            if (m > worst) { worst = m; worst_tok = id; }
        }
        CHECK(cudaFree(d_tok));
        CHECK(cudaFree(d_out));
        std::fprintf(stderr, "[wzy-emb-test] device UVA gather vs host path: max|diff| = %.9g (token %d), probes=%zu -> %s\n",
                     worst, worst_tok, sizeof(probes) / sizeof(probes[0]), worst == 0.f ? "EXACT" : "MISMATCH");
    }

    PleSrc plesrc;
    if (!plesrc.open((std::string(KD) + "/ple-fp8.gguf").c_str())) {
        std::fprintf(stderr, "cannot map ple-fp8.gguf\n");
        return 2;
    }
    static const uint64_t ple_mult[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    static const uint64_t ple_vocab[PLE_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    static const uint64_t ple_off[PLE_HEADS] = {
        0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    int ple_prev[2] = {-1, -1};

    auto warm_ple_token = [&](int cur, int& p0, int& p1) {
        const int32_t t3[3] = {p0, p1, cur};
        int64_t ctx[PLE_NG];
        ctx[0] = cur;
        bool cut = false;
        for (int s = 1; s < PLE_NG; ++s) {
            const int32_t v = cut ? -1 : t3[2 - s];
            cut = cut || v < 0 || v == PLE_EOS;
            ctx[s] = cut ? PLE_EOS : v;
        }
        uint32_t r_all[PLE_HEADS];
        for (int n = 2; n <= PLE_NG; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult[j];
            for (int gi = 0; gi < PLE_HPN; ++gi) {
                const int h = (n - 2) * PLE_HPN + gi;
                const uint32_t r = (uint32_t) (mixed % ple_vocab[h] + ple_off[h]);
                r_all[h] = r;
                plesrc.prefetch(r);
            }
        }
        for (int h = 0; h < PLE_HEADS; ++h) plesrc.warm_row(r_all[h]);
        p0 = p1; p1 = cur;
    };

    // `par` (tree verify, README 11): per-row parent node, so the 3-gram PLE context of a row comes from
    // its own ancestor chain (`root -> ... -> row`) instead of the previous row in the window.
    auto stage_ple_window = [&](const int* toks, int T, bool advance_state, float* ple_buf = nullptr,
                                const int* prev_ov = nullptr, const int* par = nullptr) {
        int p0 = prev_ov ? prev_ov[0] : ple_prev[0];
        int p1 = prev_ov ? prev_ov[1] : ple_prev[1];
        float* base_dst = ple_buf ? ple_buf : h_ple;
        uint32_t r_win[MAX_BATCH][PLE_HEADS];
        for (int t = 0; t < T; ++t) {
            const int cur = toks[t];
            if (par != nullptr) {
                const int pa = par[t];
                p1 = (pa >= 0) ? toks[pa] : (prev_ov ? prev_ov[1] : ple_prev[1]);
                const int g = (pa >= 0) ? par[pa] : -1;
                p0 = (g >= 0) ? toks[g] : (prev_ov ? prev_ov[0] : ple_prev[0]);
            }
            const int32_t t3[3] = {p0, p1, cur};
            int64_t ctx[PLE_NG];
            ctx[0] = cur;
            bool cut = false;
            for (int s = 1; s < PLE_NG; ++s) {
                const int32_t v = cut ? -1 : t3[2 - s];
                cut = cut || v < 0 || v == PLE_EOS;
                ctx[s] = cut ? PLE_EOS : v;
            }
            for (int n = 2; n <= PLE_NG; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * ple_mult[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult[j];
                for (int gi = 0; gi < PLE_HPN; ++gi) {
                    const int h = (n - 2) * PLE_HPN + gi;
                    const uint32_t r = (uint32_t) (mixed % ple_vocab[h] + ple_off[h]);
                    r_win[t][h] = r;
                    plesrc.prefetch(r);
                }
            }
            p0 = p1; p1 = cur;
        }
        for (int t = 0; t < T; ++t) {
            float* dst = base_dst + (size_t) t * NE;
            for (int h = 0; h < PLE_HEADS; ++h) {
                plesrc.row(r_win[t][h], dst + (size_t) h * PLE_HEAD);
            }
        }
        if (advance_state) { ple_prev[0] = p0; ple_prev[1] = p1; }
    };
    auto advance_ple_prev = [&](const int* toks, int T) {
        if (T >= 2) { ple_prev[0] = toks[T - 2]; ple_prev[1] = toks[T - 1]; }
        else if (T == 1) { ple_prev[0] = ple_prev[1]; ple_prev[1] = toks[0]; }
    };

    auto reset_all = [&]() {
        for (auto& stg : stages) stg.reset_state();
        if (mtp.enabled) mtp.reset_kv();
        ple_prev[0] = -1;
        ple_prev[1] = -1;
    };

    const int cpu_nth = std::getenv("WZY_CPU_THREADS") ? std::max(1, std::atoi(std::getenv("WZY_CPU_THREADS"))) : 12;
    CpuMoePool cpu_pool;
    cpu_pool.init(cpu_nth);

    *h_pos = 0;
    for (int t = 0; t < MAX_W; ++t) stage_one_emb(h_emb + (size_t) t * NE, 760);
    int dummy_toks[MAX_W];
    for (int t = 0; t < MAX_W; ++t) dummy_toks[t] = 760;
    stage_ple_window(dummy_toks, MAX_W, false);

    // WZY_TP: warmup runs each card's full pass without the lockstep all-reduce (tp_warmup) -- the two warmup
    // passes are sequential here, so a cross-card spin would deadlock.  It only warms kernels/cublas.
    // During warmup the chunked cold service (tp_chunk) keeps the 48-layer enqueue shallow; the lockstep
    // path is off (tp_warmup), so the TP service block in rf_service_step is skipped and the chunk path runs.
    if (tp_boot && nstages == 2) {
        stages[0].tp_warmup = true; stages[1].tp_warmup = true;
        stages[0].tp_chunk = 24;    stages[1].tp_chunk = 24;
    }
    for (int si = 0; si < nstages; ++si) {
        StageGpu& stg = stages[si];
        CHECK(cudaSetDevice(stg.dev));
        const uint32_t bseq = stg.cold_seq;
        stg.record_forward(h_pos, h_emb, h_ple, 1, stg.has_head, false, host_pack, &cpu_pool);
        stg.service_cold_layers(host_pack, &cpu_pool, bseq, 1);
        CHECK(cudaStreamSynchronize(stg.stream));
        stg.reset_state();
    }
    if (tp_boot && nstages == 2) {
        stages[0].tp_warmup = false; stages[1].tp_warmup = false;
        stages[0].tp_chunk = 0;      stages[1].tp_chunk = 0;
    }
    if (mtp.enabled) {
        stage_one_emb(mtp.h_emb_stage, 760);
        mtp.capture_step1(stages.back().cos_tab, stages.back().sin_tab);
    }
    reset_all();
    for (auto& stg : stages) { stg.total_lookups = 0; stg.total_vram_hits = 0; stg.total_promotions = 0; }

    cudaEvent_t ev_s0_done = nullptr;
    if (pp2) {
        CHECK(cudaSetDevice(stages[0].dev));
        CHECK(cudaEventCreateWithFlags(&ev_s0_done, cudaEventDisableTiming));
    }

    struct S1AsyncJob {
        int W = 1;
        bool need_logits = false;
        bool save_snaps = false;
        bool fast_greedy = false;
        bool want_top16 = false;
        const int* pos_rows = nullptr;             // tree verify: per-row logical positions (or nullptr)
        const unsigned int* win_mask = nullptr;    // tree verify: per-row ancestor masks (or nullptr)
        const int* par = nullptr;                  // tree verify: per-row parent nodes (or nullptr)
        uint32_t s1_base = 0;
    } s1_job;
    alignas(64) std::atomic<uint32_t> s1_req_seq{0};
    alignas(64) std::atomic<uint32_t> s1_done_seq{0};
    std::atomic<bool> s1_stop{false};
    std::thread s1_enq_worker;
    if (pp2) {
        s1_enq_worker = std::thread([&]() {
            cpu_pool.s1_launcher_tid.store((int) syscall(SYS_gettid), std::memory_order_release);
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(14, &cs);
            pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cs);
            CHECK(cudaSetDevice(stages[1].dev));
            uint32_t last_seq = 0;
            while (!s1_stop.load(std::memory_order_acquire)) {
                uint32_t seq = s1_req_seq.load(std::memory_order_acquire);
                if (seq == last_seq) {
                    if (cpu_pool.sleep_mode.load(std::memory_order_relaxed)) {
                        std::this_thread::sleep_for(std::chrono::microseconds(250));
                    } else {
                        _mm_pause();
                    }
                    continue;
                }
                if (s1_stop.load(std::memory_order_acquire)) break;
                last_seq = seq;
                const int W = s1_job.W;
                if (!tp_boot) {
                    // PP2: stage 1 waits for stage 0's residual and starts from the window's embedding only via
                    // the R hand-off.  TP2: both cards run all 48 layers from the same embedding; no hand-off.
                    CHECK(cudaStreamWaitEvent(stages[1].stream, ev_s0_done, 0));
                    CHECK(cudaMemcpyPeerAsync(stages[1].R.p, stages[1].dev,
                                              stages[0].R.p, stages[0].dev,
                                              (size_t) W * HCD * 4, stages[1].stream));
                }
                s1_job.s1_base = stages[1].cold_seq;
                stages[1].record_forward(h_pos, h_emb, h_ple, W, s1_job.need_logits, s1_job.save_snaps,
                                         host_pack, &cpu_pool, s1_job.want_top16, 0, false, nullptr, 0, nullptr,
                                         nullptr, nullptr, s1_job.pos_rows, s1_job.win_mask, s1_job.par);
                if (s1_job.need_logits && !s1_job.fast_greedy && !s1_job.want_top16) {
                    CHECK(cudaMemcpyAsync(h_logits, stages[1].hlogits.p, (size_t) W * NVOCAB * 4,
                                          cudaMemcpyDeviceToHost, stages[1].stream));
                }
                s1_done_seq.store(seq, std::memory_order_release);
            }
        });
        while (cpu_pool.s1_launcher_tid.load(std::memory_order_acquire) < 0) _mm_pause();
    }
    cpu_pool.sweep_aux_threads();

    const double boot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot0).count();
    int total_vram_slots = 0;
    for (const auto& stg : stages) total_vram_slots += stg.cap;
    double prof_enq_ms = 0.0, prof_s0_ms = 0.0, prof_s1_ms = 0.0, prof_mtp_ms = 0.0, prof_stage_ms = 0.0;
    int prof_wins = 0;
    // ---- Vision (optional): rows produced by `strata-vision` (file: int32 {SVE1,n_tokens,nx,ny,n_embd}
    // then f32 [n_tokens][n_embd], one block per image in prompt order).  The caller expands each image's single
    // `<|image_pad|>` into `count[k]` pads and reports where that run starts; the rows replace the text
    // embeddings of those tokens. ----
    std::vector<float> img_emb;
    std::vector<int> img_run_start, img_run_count;
    auto load_img_emb = [&](const std::string& path, const std::vector<int>& starts, const std::vector<int>& counts) {
        img_emb.clear();
        img_run_start.clear();
        img_run_count.clear();
        if (path.empty() || starts.empty() || starts.size() != counts.size()) return;
        long total = 0;
        for (int c : counts) {
            if (c <= 0) return;
            total += c;
        }
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "[wzy-vision] cannot open %s%c", path.c_str(), 10);
            return;
        }
        int32_t hdr[5] = {0, 0, 0, 0, 0};
        f.read((char*) hdr, sizeof hdr);
        if (hdr[0] != 0x31455653 || hdr[1] < total || hdr[4] != NE) {
            std::fprintf(stderr, "[wzy-vision] bad header magic=%08x rows=%d dim=%d (want rows>=%ld dim=%d)%c",
                         hdr[0], hdr[1], hdr[4], total, NE, 10);
            return;
        }
        img_emb.resize((size_t) total * NE);
        f.read((char*) img_emb.data(), (std::streamsize) ((size_t) total * NE * sizeof(float)));
        if (!f) {
            img_emb.clear();
            std::fprintf(stderr, "[wzy-vision] short read%c", 10);
            return;
        }
        img_run_start = starts;
        img_run_count = counts;
        std::fprintf(stderr, "[wzy-vision] %ld x %d rows over %zu run(s):", total, NE, starts.size());
        for (size_t k = 0; k < starts.size(); ++k) std::fprintf(stderr, " %d+%d", starts[k], counts[k]);
        std::fprintf(stderr, "%c", 10);
    };
    // Overwrite the rows of `dst_emb` (tokens p_start..p_start+B) that fall inside any image run.
    auto inject_img_emb = [&](float* dst_emb, int p_start, int B) {
        if (img_run_start.empty()) return;
        long off = 0;
        for (size_t k = 0; k < img_run_start.size(); ++k) {
            const int s = img_run_start[k], c = img_run_count[k];
            const int lo = std::max(p_start, s);
            const int hi = std::min(p_start + B, s + c);
            for (int gi = lo; gi < hi; ++gi) {
                std::memcpy(dst_emb + (size_t) (gi - p_start) * NE,
                            img_emb.data() + (size_t) (off + (gi - s)) * NE,
                            (size_t) NE * sizeof(float));
            }
            off += c;
        }
    };
    auto run_verify_window = [&](const int* toks, int W, int base_pos, bool need_logits, bool promote,
                                 bool fast_greedy = false, bool want_top16 = false, bool is_prefill_step = false,
                                 const int* pos_rows = nullptr, const unsigned int* win_mask = nullptr,
                                 const int* par = nullptr) {
        const auto tw0 = std::chrono::steady_clock::now();
        *h_pos = base_pos;
        for (int t = 0; t < W; ++t) stage_one_emb(h_emb + (size_t) t * NE, toks[t]);
        inject_img_emb(h_emb, base_pos, W);
        stage_ple_window(toks, W, is_prefill_step || W == 1, nullptr, nullptr, par);
        const auto tw_stage = std::chrono::steady_clock::now();
        if (!is_prefill_step) prof_stage_ms += std::chrono::duration<double, std::milli>(tw_stage - tw0).count();
        const bool save_snaps = (!is_prefill_step && W > 1);

        CHECK(cudaSetDevice(stages[0].dev));
        int l0_served = stages[0].l_begin;
        const uint32_t s0_base = stages[0].cold_seq;
        // Diagnostic: are the window's host-side inputs (embedding + PLE) identical between W=1 and
        // W>1 for row 0? If not, the drift is a host bug, not a kernel-ordering one.
        static const bool dbg_in = std::getenv("WZY_DBG_TOPS") != nullptr;
        if (dbg_in && !is_prefill_step && W >= 1) {
            double se = 0.0, sp = 0.0;
            for (int k = 0; k < NE; ++k) { se += (double) h_emb[k]; sp += (double) h_ple[k]; }
            std::fprintf(stderr, "[IN] pos=%d W=%d emb0=%.9g emb_sum=%.9g ple0=%.9g ple_sum=%.9g%c",
                         base_pos, W, (double) h_emb[0], se, (double) h_ple[0], sp, (char) 10);
        }
        if (tp_boot) {
            // ---- TP2 (WZY_TP): both cards run all 48 layers in lockstep; card0's driver also services card1's
            // cold experts (the CPU pool is single-job, so one thread must own it).  Stage 1's enqueue runs on
            // the s1 worker thread CONCURRENTLY: card0's layer-l all-reduce spins on card1's layer-l flag.
            s1_job.W = W;
            s1_job.need_logits = need_logits;
            s1_job.save_snaps = save_snaps;
            s1_job.fast_greedy = fast_greedy;
            s1_job.want_top16 = want_top16;
            s1_job.pos_rows = pos_rows;
            s1_job.par = par;
            s1_job.win_mask = win_mask;
            int l1_served = stages[1].l_begin;
            // Read card1's lockstep sequence base BEFORE dispatching the worker: the worker's own
            // record_forward advances stages[1].cold_seq in rf_tail, so reading it after the store races.
            const uint32_t s1_base = stages[1].cold_seq;
            const uint32_t jseq = s1_req_seq.load(std::memory_order_relaxed) + 1u;
            s1_req_seq.store(jseq, std::memory_order_release);
            const auto tw1 = std::chrono::steady_clock::now();
            stages[0].record_forward(h_pos, h_emb, h_ple, W, false, save_snaps, host_pack, &cpu_pool, want_top16, 0, false,
                                     &stages[1], s1_base, &l1_served, &l0_served, toks, pos_rows, win_mask, par);
            // TP2: record_forward enqueued all 48 layers and only served layers both cards had already published,
            // so the GPU queue stays deep; drain the rest here (blocking per layer, pair job per layer).
            stages[0].tp_drain_pairs(stages[0].l_end, &stages[1], host_pack, &cpu_pool, s0_base, s1_base, W, &l0_served);
            l1_served = l0_served;
            const auto tw2 = std::chrono::steady_clock::now();
            while (s1_done_seq.load(std::memory_order_acquire) != jseq) _mm_pause();
            CHECK(cudaSetDevice(stages[0].dev));
            CHECK(cudaStreamSynchronize(stages[0].stream));
            CHECK(cudaSetDevice(stages[1].dev));
            CHECK(cudaStreamSynchronize(stages[1].stream));
            stages[0].promote_cold(host_pack, W, promote);
            stages[1].promote_cold(host_pack, W, promote);
            const auto tw3 = std::chrono::steady_clock::now();
            if (!is_prefill_step) {
                prof_enq_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
                prof_s0_ms  += std::chrono::duration<double, std::milli>(tw2 - tw1).count();
                prof_s1_ms  += std::chrono::duration<double, std::milli>(tw3 - tw2).count();
                ++prof_wins;
            }
        } else {
        stages[0].record_forward(h_pos, h_emb, h_ple, W, !pp2 && need_logits, save_snaps, host_pack, &cpu_pool, want_top16, 0, false,
                                 nullptr, 0, nullptr, &l0_served, toks, pos_rows, win_mask, par);

        if (pp2) {
            CHECK(cudaEventRecord(ev_s0_done, stages[0].stream));
            // Dispatch Stage 1 kernel enqueue to dedicated core-14 thread WHILE core-15 immediately services Stage 0 cold experts!
            s1_job.W = W;
            s1_job.need_logits = need_logits;
            s1_job.save_snaps = save_snaps;
            s1_job.fast_greedy = fast_greedy;
            s1_job.want_top16 = want_top16;
            s1_job.pos_rows = pos_rows;
            s1_job.par = par;
            s1_job.win_mask = win_mask;
            const uint32_t jseq = s1_req_seq.load(std::memory_order_relaxed) + 1u;
            s1_req_seq.store(jseq, std::memory_order_release);
            const auto tw1 = std::chrono::steady_clock::now();

            stages[0].service_cold_layers(host_pack, &cpu_pool, s0_base, W, false, l0_served);
            const auto tw2 = std::chrono::steady_clock::now();

            while (s1_done_seq.load(std::memory_order_acquire) != jseq) _mm_pause();
            const uint32_t s1_base = s1_job.s1_base;
            stages[1].service_cold_layers(host_pack, &cpu_pool, s1_base, W);
            CHECK(cudaSetDevice(stages[1].dev));
            CHECK(cudaStreamSynchronize(stages[1].stream));
            stages[0].promote_cold(host_pack, W, promote);
            stages[1].promote_cold(host_pack, W, promote);
            const auto tw3 = std::chrono::steady_clock::now();
            if (!is_prefill_step) {
                prof_enq_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
                prof_s0_ms  += std::chrono::duration<double, std::milli>(tw2 - tw1).count();
                prof_s1_ms  += std::chrono::duration<double, std::milli>(tw3 - tw2).count();
                ++prof_wins;
            }
        } else {
            if (need_logits && !fast_greedy && !want_top16) {
                CHECK(cudaMemcpyAsync(h_logits, stages[0].hlogits.p, (size_t) W * NVOCAB * 4,
                                      cudaMemcpyDeviceToHost, stages[0].stream));
            }
            stages[0].service_cold_layers(host_pack, &cpu_pool, s0_base, W);
            stages[0].promote_cold(host_pack, W, promote);
            CHECK(cudaStreamSynchronize(stages[0].stream));
        }
        }
        // WZY_TP_DUMP: print the first window's per-layer MoE-output checksums for both stages (diagnostic).
        if (std::getenv("WZY_TP_DUMP") != nullptr) {
            static int dump_wins = 0;
            if (dump_wins < 1) {
                for (int si = 0; si < nstages; ++si) {
                    float hb[48];
                    CHECK(cudaSetDevice(stages[si].dev));
                    CHECK(cudaMemcpy(hb, stages[si].d_tp_dbg, 48 * 4, cudaMemcpyDeviceToHost));
                    for (int q = stages[si].l_begin; q < stages[si].l_end; ++q)
                        std::fprintf(stderr, "[TPDBG w0 s%d l=%d W=%d] %.9g%c", si, q, W, hb[q], (char) 10);
                }
                dump_wins++;
            }
        }
    };

    cudaEvent_t ev_s1_rcopied = nullptr;
    if (pp2) {
        CHECK(cudaSetDevice(stages[1].dev));
        CHECK(cudaEventCreateWithFlags(&ev_s1_rcopied, cudaEventDisableTiming));
    }

    // Stage `[p_start .. p_start + B)` embeddings & 16-head 3-gram PLE rows across 8 threads in ~2 ms!
    auto stage_emb_ple_pf = [&](const int* all_ids, int p_start, int B, float* dst_emb, float* dst_ple) {
        const int prev_m2 = (p_start >= 2) ? all_ids[p_start - 2] : ((p_start == 1) ? ple_prev[1] : ple_prev[0]);
        const int prev_m1 = (p_start >= 1) ? all_ids[p_start - 1] : ple_prev[1];
        auto worker = [&](int tid_w, int t0, int t1) {
            if (tid_w >= 0) {
                cpu_set_t cs;
                CPU_ZERO(&cs);
                CPU_SET(tid_w % 16, &cs);
                pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cs);
            }
            for (int t = t0; t < t1; ++t) {
                stage_one_emb(dst_emb + (size_t) t * NE, all_ids[p_start + t]);
                const int cur = all_ids[p_start + t];
                const int p0 = (t >= 2) ? all_ids[p_start + t - 2] : ((t == 1) ? prev_m1 : prev_m2);
                const int p1 = (t >= 1) ? all_ids[p_start + t - 1] : prev_m1;
                const int32_t t3[3] = {p0, p1, cur};
                int64_t ctx[PLE_NG];
                ctx[0] = cur;
                bool cut = false;
                for (int s = 1; s < PLE_NG; ++s) {
                    const int32_t v = cut ? -1 : t3[2 - s];
                    cut = cut || v < 0 || v == PLE_EOS;
                    ctx[s] = cut ? PLE_EOS : v;
                }
                float* pdst = dst_ple + (size_t) t * NE;
                for (int n = 2; n <= PLE_NG; ++n) {
                    uint64_t mixed = (uint64_t) ctx[0] * ple_mult[0];
                    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult[j];
                    for (int gi = 0; gi < PLE_HPN; ++gi) {
                        const int h = (n - 2) * PLE_HPN + gi;
                        const uint32_t r = (uint32_t) (mixed % ple_vocab[h] + ple_off[h]);
                        plesrc.row_direct(r, pdst + (size_t) h * PLE_HEAD);
                    }
                }
            }
        };
        if (B < 128) {
            worker(-1, 0, B);
        } else {
            const int nth = 16;
            std::vector<std::thread> ths;
            const int per = (B + nth - 1) / nth;
            for (int i = 0; i < nth; ++i) {
                const int a = i * per, b = std::min(B, a + per);
                if (a < b) ths.emplace_back(worker, i, a, b);
            }
            for (auto& th : ths) th.join();
        }
        if (B >= 2) {
            ple_prev[0] = all_ids[p_start + B - 2];
            ple_prev[1] = all_ids[p_start + B - 1];
        } else if (B == 1) {
            ple_prev[0] = ple_prev[1];
            ple_prev[1] = all_ids[p_start];
        }
    };

    auto seed_mtp_tail = [&](const int* all_ids, int nprompt, int p_start, int B, const float* R_final_dev) {
        const int tail_floor = std::max(0, nprompt - 1 - MTP_SEED_TAIL);
        if (mtp.enabled && p_start + B > tail_floor) {
            StageGpu& last = stages.back();
            CHECK(cudaSetDevice(last.dev));
            const int sub0 = std::max(0, tail_floor - p_start);
            if (p_start + sub0 == tail_floor && tail_floor > 0) {
                CHECK(cudaMemcpyAsync(mtp.d_kv_floor, &tail_floor, 4, cudaMemcpyHostToDevice, mtp.stream));
            }
            for (int off = sub0; off < B; off += MtpEngine::MAX_B) {
                const int cnt = std::min((int) MtpEngine::MAX_B, B - off);
                *mtp.h_pos = p_start + off;
                for (int j = 0; j < cnt; ++j)
                    stage_one_emb(mtp.h_emb_stage + (size_t) j * NE, all_ids[p_start + off + 1 + j]);
                CHECK(cudaMemcpyAsync(mtp.d_pos, mtp.h_pos, 4, cudaMemcpyHostToDevice, mtp.stream));
                CHECK(cudaMemcpyAsync(mtp.emb.p, mtp.h_emb_stage, (size_t) cnt * NE * 4, cudaMemcpyHostToDevice, mtp.stream));
                const float* src_R = R_final_dev + (size_t) off * HCD;
                CHECK(cudaMemcpyAsync(mtp.Rin.p, src_R, (size_t) cnt * HCD * 4, cudaMemcpyDeviceToDevice, mtp.stream));
                mtp.run_front_kv(last.cos_tab, last.sin_tab, cnt);
                CHECK(cudaStreamSynchronize(mtp.stream));
            }
        }
    };

    // Run prefill over `[p_begin .. p_end)` (`p_end = nprompt - 1`) with Dual-GPU Pipeline Overlap across chunks!
    auto run_prefill_range = [&](const int* all_ids, int nprompt, int p_begin, int p_end) {
        const int total_pf = p_end - p_begin;
        if (total_pf <= 0) return;
        // WZY_TP (TP2): the TC prefill path (wzy_prefill_tc.cuh) is PP2-shaped, so TP2 prefill goes through the
        // windowed record_forward path (correct, slower) until the TC prefill learns the TP layout.
        if (tp_boot || total_pf <= 192) {
            for (int p = p_begin; p < p_end; ) {
                const int step_w = std::min((int) MAX_W, p_end - p);
                run_verify_window(all_ids + p, step_w, p, false, true, false, false, true);
                seed_mtp_tail(all_ids, nprompt, p, step_w, stages.back().R.p);
                p += step_w;
            }
            return;
        }

        cpu_pool.set_sleep(true);
        const bool pf_prof = (std::getenv("WZY_PF_PROF") != nullptr);
        double ple_prep_ms = 0.0, mtp_seed_ms = 0.0;

        struct ChunkSpan { int p; int B; };
        std::vector<ChunkSpan> chunks;
        int eff_chunk = prefill_chunk;
        if (pp2 && !explicit_pf_chunk && split_pf_chunks > 1 && total_pf >= 16384) {
            const int want_n = std::max(split_pf_chunks, (total_pf + prefill_chunk - 1) / prefill_chunk);
            eff_chunk = std::min(prefill_chunk, ((total_pf + want_n - 1) / want_n + 63) & ~63);
        }
        for (int p = p_begin; p < p_end; p += eff_chunk)
            chunks.push_back({p, std::min(eff_chunk, p_end - p)});

        std::thread s1_thread;
        std::atomic<bool> s1_p2p_queued{true};
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            const int p = chunks[ci].p, B = chunks[ci].B;
            if (ci > 0) {
                CHECK(cudaSetDevice(stages[0].dev));
                CHECK(cudaEventSynchronize(pf_ctx[0].ev_in_copied));
            }
            const auto t_ple0 = std::chrono::steady_clock::now();
            stage_emb_ple_pf(all_ids, p, B, pf_ctx[0].h_emb_pf, pf_ctx[0].h_ple_pf);
            inject_img_emb(pf_ctx[0].h_emb_pf, p, B);
            ple_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ple0).count();

            CHECK(cudaSetDevice(stages[0].dev));
            if (ci > 0 && pp2) {
                CHECK(cudaEventSynchronize(ev_s0_done));
                while (!s1_p2p_queued.load(std::memory_order_acquire)) _mm_pause();
                CHECK(cudaStreamWaitEvent(stages[0].stream, ev_s1_rcopied, 0));
            }
            float* R_s0 = pf_ctx[0].run_stage_prefill(stages[0], p, B, host_pack, nullptr);

            if (!pp2) {
                CHECK(cudaStreamSynchronize(stages[0].stream));
                const auto t_ms0 = std::chrono::steady_clock::now();
                seed_mtp_tail(all_ids, nprompt, p, B, R_s0);
                mtp_seed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ms0).count();
                continue;
            }

            CHECK(cudaEventRecord(ev_s0_done, stages[0].stream));
            if (s1_thread.joinable()) s1_thread.join();
            s1_p2p_queued.store(false, std::memory_order_relaxed);

            s1_thread = std::thread([&, p, B, R_s0]() {
                cpu_set_t cs;
                CPU_ZERO(&cs);
                CPU_SET(14, &cs);
                pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cs);
                CHECK(cudaSetDevice(stages[1].dev));
                CHECK(cudaStreamWaitEvent(stages[1].stream, ev_s0_done, 0));
                float* R_s1 = pf_ctx[1].run_stage_prefill(stages[1], p, B, host_pack, R_s0, ev_s1_rcopied, &s1_p2p_queued);
                CHECK(cudaStreamSynchronize(stages[1].stream));
                const auto t_ms0 = std::chrono::steady_clock::now();
                seed_mtp_tail(all_ids, nprompt, p, B, R_s1);
                mtp_seed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ms0).count();
            });
        }
        if (s1_thread.joinable()) s1_thread.join();
        CHECK(cudaSetDevice(stages[0].dev));
        CHECK(cudaStreamSynchronize(stages[0].stream));
        for (int si = 0; si < nstages; ++si) pf_ctx[si].sync_stats(stages[si]);
        cpu_pool.set_sleep(false);
        if (pf_prof) {
            std::fprintf(stderr, "[PF-HOST total_pf=%d chunks=%zu] ple_prep=%.1fms mtp_seed=%.1fms\n",
                         total_pf, chunks.size(), ple_prep_ms, mtp_seed_ms);
        }
    };

    auto run_prefill_chunk = [&](const int* all_ids, int nprompt, int p_start, int B) {
        run_prefill_range(all_ids, nprompt, p_start, p_start + B);
    };

    // MTP catch-up on `n_cells` newly confirmed cells `[cell0 .. cell0 + n_cells - 1]` (whose pre-head residuals
    // sit in `stages.back().R_pre_head[0 .. n_cells - 1]` and whose confirmed next tokens are `next_toks[0 .. n_cells - 1]`),
    // followed by chaining up to `max_drafts` speculative proposals!
    auto mtp_propose = [&](int cell0, int n_cells, const int* next_toks, int max_drafts,
                           float spec_min_p, const std::vector<int>& stops, std::vector<int>& drafts_out,
                           const int* sfx_cand = nullptr, int sfx_k = 0, int sfx_match = 0,
                           std::vector<int>* b_toks_out = nullptr, SuffixDrafter* sfx_ext = nullptr,
                           int* alt0 = nullptr) {
        drafts_out.clear();
        if (b_toks_out) b_toks_out->clear();
        if (!mtp.enabled || max_drafts <= 0 || n_cells <= 0) return;
        StageGpu& last = stages.back();
        CHECK(cudaSetDevice(last.dev));

        // 1. If n_cells > 1, append KV for cells `0 .. n_cells - 2` first
        if (n_cells > 1) {
            const int kcells = n_cells - 1;
            mtp.h_pos[1] = cell0;
            float* emb_kv = mtp.h_emb_stage + NE;
            for (int j = 0; j < kcells; ++j)
                stage_one_emb(emb_kv + (size_t) j * NE, next_toks[j]);
            CHECK(cudaMemcpyAsync(mtp.d_pos, mtp.h_pos + 1, 4, cudaMemcpyHostToDevice, mtp.stream));
            CHECK(cudaMemcpyAsync(mtp.emb.p, emb_kv, (size_t) kcells * NE * 4, cudaMemcpyHostToDevice, mtp.stream));
            CHECK(cudaMemcpyAsync(mtp.Rin.p, last.R_pre_head.p, (size_t) kcells * HCD * 4, cudaMemcpyDeviceToDevice, mtp.stream));
            mtp.run_front_kv(last.cos_tab, last.sin_tab, kcells);
        }

        // 2. Full MTP step on the last confirmed cell `last_cell = cell0 + n_cells - 1` -> produces `d_1`!
        const int last_cell = cell0 + n_cells - 1;
        *mtp.h_pos = last_cell;
        stage_one_emb(mtp.h_emb_stage, next_toks[n_cells - 1]);
        CHECK(cudaMemcpyAsync(mtp.Rin.p, last.R_pre_head.p + (size_t) (n_cells - 1) * HCD,
                              (size_t) HCD * 4, cudaMemcpyDeviceToDevice, mtp.stream));
        CHECK(cudaGraphLaunch(mtp.step1_exec, mtp.stream));
        int warm_p0 = ple_prev[0], warm_p1 = ple_prev[1];
        warm_ple_token(next_toks[n_cells - 1], warm_p0, warm_p1);
        CHECK(cudaStreamSynchronize(mtp.stream));
        int d_tok = *mtp.h_out_tok;
        // Tree verify: runner-up at this position (only meaningful for the very first draft step).
        if (alt0 != nullptr) *alt0 = *mtp.h_out_tok2;
        float d_prob = *mtp.h_out_prob;
        auto is_stop_id = [&](int id) {
            for (int s : stops) if (id == s) return true;
            return false;
        };
        if (is_stop_id(d_tok)) return;

        // Only take SuffixDrafter when `sfx_match >= 6` AND its first token agrees with the neural MTP drafter `d_tok`!
        if (sfx_cand != nullptr && sfx_k >= 2 && sfx_match >= 6 && sfx_cand[0] == d_tok) {
            const int a_cap = std::min(sfx_match >= 10 ? 7 : 5, max_drafts);
            for (int i = 0; i < std::min(a_cap, sfx_k) && !is_stop_id(sfx_cand[i]); ++i) {
                if (i > 0 && sfx_cand[i] == drafts_out.back()) break;
                drafts_out.push_back(sfx_cand[i]);
                warm_ple_token(sfx_cand[i], warm_p0, warm_p1);
            }
            return;
        }

        // Measured: drafts beyond ~3 are rejected ~70% of the time while every extra row still costs a full
        // forward + MTP chain step, so gate the chain on confidence (WZY_SPEC_DEPTH_{2..7} to retune).
        static const int wzy_spec_depth = std::getenv("WZY_SPEC_DEPTH") ? std::atoi(std::getenv("WZY_SPEC_DEPTH")) : 5;
        // Confidence gate on the very first draft. Measured: below this the chain almost never lands,
        // but every offered row still costs a full forward + a T*TOPK cold-expert sweep.
        static const float wzy_spec_min_p = std::getenv("WZY_SPEC_MIN_P")
                                          ? (float) std::atof(std::getenv("WZY_SPEC_MIN_P")) : 0.30f;
        const float step0_min_p = std::min(wzy_spec_min_p, spec_min_p);
        if (d_prob < step0_min_p) return;
        if (d_tok == next_toks[n_cells - 1] && d_prob < 0.85f) return;
        drafts_out.push_back(d_tok);
        float cum_prob = d_prob;

        // WZY_SPEC_GATE scales the confidence gates: <1 chains deeper (more rows per window), >1 stops earlier.
        static const float wzy_spec_gate = std::getenv("WZY_SPEC_GATE") ? (float) std::atof(std::getenv("WZY_SPEC_GATE")) : 1.0f;
        const int mtp_cap = std::min(wzy_spec_depth, std::max(1, max_drafts));
        for (int j = 1; j < mtp_cap; ++j) {
            const float explore_p = ((j == 1) ? std::min(0.34f, spec_min_p)
                                  : (j == 2) ? std::min(0.46f, spec_min_p)
                                  : (j == 3) ? 0.65f : 0.78f) * wzy_spec_gate;
            const float min_cum = ((j <= 1) ? 0.0f : (j == 2) ? 0.24f : (j == 3) ? 0.36f : 0.48f) * wzy_spec_gate;
            if (d_prob < explore_p || cum_prob < min_cum) break;
            if (last_cell + j >= ctx_max - 4) break;
            const int prev_d = d_tok;
            *mtp.h_pos = last_cell + j;
            stage_one_emb(mtp.h_emb_stage, d_tok);
            CHECK(cudaGraphLaunch(mtp.step1_exec, mtp.stream));
            warm_ple_token(d_tok, warm_p0, warm_p1);
            CHECK(cudaStreamSynchronize(mtp.stream));
            d_tok = *mtp.h_out_tok;
            d_prob = *mtp.h_out_prob;
            if (is_stop_id(d_tok) || d_tok == prev_d) break;
            if (drafts_out.size() >= 2 && d_tok == drafts_out[drafts_out.size() - 2]) break;
            const float keep_p = ((j == 1) ? std::min(0.36f, spec_min_p)
                               : (j == 2) ? std::min(0.48f, spec_min_p)
                               : (j == 3) ? 0.62f : 0.74f) * wzy_spec_gate;
            if (d_prob < keep_p) break;
            drafts_out.push_back(d_tok);
            cum_prob *= d_prob;
        }
        // Zero-GPU-Cost Hybrid Suffix Tail Extension: if MTP chain landed on a known >=6-gram in context, extend up to max_drafts!
        if (sfx_ext != nullptr && (int) drafts_out.size() >= 2 && (int) drafts_out.size() < max_drafts && d_prob >= 0.58f) {
            int tail_buf[MAX_W];
            const int rem = max_drafts - (int) drafts_out.size();
            const int tk = sfx_ext->propose_after(drafts_out.data(), (int) drafts_out.size(), std::min(rem, 3), tail_buf);
            if (tk > 0 && sfx_ext->last_match() >= 6) {
                for (int i = 0; i < tk && !is_stop_id(tail_buf[i]); ++i) {
                    if (tail_buf[i] == drafts_out.back()) break;
                    drafts_out.push_back(tail_buf[i]);
                    warm_ple_token(tail_buf[i], warm_p0, warm_p1);
                }
            }
        }

        // ---- Dual-window pipeline: extend the SAME chain by one more window (B). B's row-0 input is the token at
        // position `cur_pos + W`, i.e. the model's own next token for window A, so B is only valid when A is fully
        // accepted AND that token equals `b_toks[0]`. The extra steps run only when the caller asks for them.
        if (b_toks_out != nullptr && !drafts_out.empty()) {
            static const int pipe_tok = std::getenv("WZY_PIPE_TOK") ? std::max(2, std::atoi(std::getenv("WZY_PIPE_TOK"))) : 4;
            int cur = d_tok;
            const int base_cell = last_cell + (int) drafts_out.size();
            for (int j = 0; j < pipe_tok; ++j) {
                if (base_cell + j >= ctx_max - 4) break;
                *mtp.h_pos = base_cell + j;
                stage_one_emb(mtp.h_emb_stage, cur);
                CHECK(cudaGraphLaunch(mtp.step1_exec, mtp.stream));
                warm_ple_token(cur, warm_p0, warm_p1);
                CHECK(cudaStreamSynchronize(mtp.stream));
                const int bt = *mtp.h_out_tok;
                if (is_stop_id(bt) || bt == cur) break;
                b_toks_out->push_back(bt);
                cur = bt;
            }
        }
    };
    std::mt19937 rng(std::random_device{}());
    // CLI / Benchmark Mode (WM_TOK & WM_GEN)
    if (const char* tv = std::getenv("WM_TOK")) {
        std::vector<int> prompt;
        int cur = 0; bool any = false;
        for (const char* pch = tv; ; ++pch) {
            if (*pch >= '0' && *pch <= '9') { cur = cur * 10 + (*pch - '0'); any = true; }
            else { if (any) prompt.push_back(cur); cur = 0; any = false; if (*pch == 0) break; }
        }
        const int ngen = std::getenv("WM_GEN") ? std::atoi(std::getenv("WM_GEN")) : ((int) prompt.size() + 16);
        const bool score_on = std::getenv("WM_SCORE") != nullptr;
        GenCfg cfg;
        cfg.temp = 0.0f;
        cfg.stops.clear();
        reset_all();
        std::printf("gen:");

        if (score_on) {
            int hits = 0, ntot = 0, pred = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int t = 0; t < ngen && t < ctx_max; ++t) {
                if (t > 0 && t < (int) prompt.size()) {
                    if (pred == prompt[t]) ++hits;
                    ++ntot;
                }
                const int in_tok = (t < (int) prompt.size()) ? prompt[t] : pred;
                run_verify_window(&in_tok, 1, t, true, true);
                verify_or_resample(h_logits, NVOCAB, cfg, prompt, -1, pred, rng);
                if (t + 1 >= (int) prompt.size()) { std::printf(" %d", pred); std::fflush(stdout); }
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("score %d/%d (%.4f)\n", hits, ntot, ntot > 0 ? (double) hits / ntot : 0.0);
            std::printf("\ngen: mean %.2f ms (%.1f tok/s)\n", ms / ngen, 1000.0 * ngen / ms);
            return 0;
        }

        const int np = (int) prompt.size();
        const int max_new = std::max(1, ngen - np);
        const auto t_pf0 = std::chrono::steady_clock::now();
        for (int p = 0; p < np - 1; p += prefill_chunk) {
            const int B = std::min(prefill_chunk, (np - 1) - p);
            run_prefill_chunk(prompt.data(), np, p, B);
        }
        run_verify_window(&prompt[np - 1], 1, np - 1, true, true);
        int cur_tok = 0;
        verify_or_resample(h_logits, NVOCAB, cfg, prompt, -1, cur_tok, rng);
        const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();

        const auto t_dec0 = std::chrono::steady_clock::now();
        std::vector<int> history = prompt;
        int emitted = 0;
        int cur_pos = np;
        int unfed_cell0 = np - 1;
        std::vector<int> unfed_next = {cur_tok};
        long long drafts_offered = 0, drafts_accepted = 0;
        std::vector<int> drafts, win_toks;

        while (emitted < max_new && cur_pos < ctx_max - 8) {
            std::printf(" %d", cur_tok);
            std::fflush(stdout);
            history.push_back(cur_tok);
            ++emitted;
            if (emitted >= max_new) break;

            const int want_k = std::min(cfg.spec_k, max_new - emitted);
            mtp_propose(unfed_cell0, (int) unfed_next.size(), unfed_next.data(),
                        want_k, cfg.spec_min_p, cfg.stops, drafts);
            drafts_offered += (long long) drafts.size();

            win_toks.clear();
            win_toks.push_back(cur_tok);
            for (int d : drafts) win_toks.push_back(d);
            const int W = (int) win_toks.size();

            run_verify_window(win_toks.data(), W, cur_pos, true, true);

            int n_acc = 0;
            int bonus_tok = 0;
            for (int j = 0; j < W; ++j) {
                const int d_cand = (j + 1 < W) ? win_toks[j + 1] : -1;
                int sampled = 0;
                const bool ok = verify_or_resample(h_logits + (size_t) j * NVOCAB, NVOCAB, cfg, history, d_cand, sampled, rng);
                if (j + 1 < W && ok) {
                    ++n_acc;
                    ++drafts_accepted;
                    std::printf(" %d", sampled);
                    std::fflush(stdout);
                    history.push_back(sampled);
                    ++emitted;
                    if (emitted >= max_new) { bonus_tok = sampled; break; }
                } else {
                    bonus_tok = sampled;
                    break;
                }
            }
            const int acc_rows = std::min(W, 1 + n_acc);
            if (W > 1) {
                for (auto& stg : stages) stg.commit_window_state(acc_rows - 1);
                stage_ple_window(win_toks.data(), acc_rows, true);
            }

            unfed_cell0 = cur_pos;
            unfed_next.clear();
            for (int j = 1; j < acc_rows; ++j) unfed_next.push_back(win_toks[j]);
            unfed_next.push_back(bonus_tok);

            cur_pos += acc_rows;
            cur_tok = bonus_tok;
        }
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        long long lk = 0, vh = 0;
        for (const auto& s : stages) { lk += s.total_lookups; vh += s.total_vram_hits; }
        std::printf("\nprefill: %d tok in %.2f ms (%.1f tok/s) | decode: %d tok in %.2f ms (%.2f tok/s) | accept %lld/%lld (%.1f%%) | vram_hit %.2f%%\n",
                    np, pf_ms, pf_ms > 0 ? 1000.0 * np / pf_ms : 0.0,
                    emitted, dec_ms, dec_ms > 0 ? 1000.0 * emitted / dec_ms : 0.0,
                    drafts_accepted, drafts_offered, drafts_offered > 0 ? 100.0 * drafts_accepted / drafts_offered : 0.0,
                    lk > 0 ? 100.0 * vh / lk : 100.0);
        return 0;
    }

    // Persistent Streaming Serve Mode (JSON-line protocol on stdin/stdout)
    std::printf("READY {\"engine\":\"wzy-pp2-v2-tc-mtp\",\"gpus\":%d,\"split\":%d,\"vram_slots\":%d,\"mtp\":%s,\"ctx_max\":%d,\"boot_s\":%.2f}\n",
                nstages, split_layer, total_vram_slots, mtp.enabled ? "true" : "false", ctx_max, boot_s);
    std::fflush(stdout);

    struct StageSnap {
        std::vector<float> conv_all;
        std::vector<float> ssm_all;
        std::vector<float> ple_hist;
        std::vector<float> idx_tail;
        std::vector<float> idx_dead;
        int saved_idx_blocks = 0;
        std::vector<float> idx_pooled;
        int saved_vram_cells = 0;
        std::vector<signed char> vk_q, vv_q;
        std::vector<unsigned short> vk_s, vv_s;
        int saved_host_cells = 0;
        std::vector<signed char> hk_q, hv_q;
        std::vector<unsigned short> hk_s, hv_s;
    };
    struct ParkedSession {
        std::vector<int> tokens;
        int ple_prev[2] = {-1, -1};
        std::vector<StageSnap> stg;
        bool mtp_valid = false;
        int mtp_kv_floor = 0;
        std::vector<signed char> mtp_vk_q, mtp_vv_q;
        std::vector<unsigned short> mtp_vk_s, mtp_vv_s;
        void clear() { tokens.clear(); stg.clear(); mtp_valid = false; }
    };

    auto save_session_state = [&](ParkedSession& dst, const std::vector<int>& cur_tokens) {
        const int n_tok = (int) cur_tokens.size();
        dst.tokens = cur_tokens;
        dst.ple_prev[0] = ple_prev[0];
        dst.ple_prev[1] = ple_prev[1];
        dst.stg.resize(nstages);
        for (int si = 0; si < nstages; ++si) {
            StageGpu& s = stages[si];
            StageSnap& sn = dst.stg[si];
            CHECK(cudaSetDevice(s.dev));
            sn.conv_all.resize((size_t) s.n_gdn * QKV * 3);
            sn.ssm_all.resize((size_t) s.n_gdn * VH * ST * ST);
            for (int l = s.l_begin; l < s.l_end; ++l) {
                if (!s.L[l].qsa) {
                    const int gl = s.L[l].gdn_local;
                    CHECK(cudaMemcpyAsync(sn.conv_all.data() + (size_t) gl * QKV * 3, s.conv[l].p,
                                          (size_t) QKV * 3 * 4, cudaMemcpyDeviceToHost, s.stream));
                    CHECK(cudaMemcpyAsync(sn.ssm_all.data() + (size_t) gl * VH * ST * ST, s.ssm[l].p,
                                          (size_t) VH * ST * ST * 4, cudaMemcpyDeviceToHost, s.stream));
                }
            }
            if (s.has_ple && s.ple_hist.p) {
                sn.ple_hist.resize((size_t) HCD * PLE_HIST);
                CHECK(cudaMemcpyAsync(sn.ple_hist.data(), s.ple_hist.p,
                                      (size_t) HCD * PLE_HIST * 4, cudaMemcpyDeviceToHost, s.stream));
            }
            if (s.n_qsa > 0) {
                sn.idx_tail.resize(s.idx_tail.n);
                sn.idx_dead.resize(s.idx_dead.n);
                CHECK(cudaMemcpyAsync(sn.idx_tail.data(), s.idx_tail.p, s.idx_tail.n * 4, cudaMemcpyDeviceToHost, s.stream));
                CHECK(cudaMemcpyAsync(sn.idx_dead.data(), s.idx_dead.p, s.idx_dead.n * 4, cudaMemcpyDeviceToHost, s.stream));
                sn.saved_idx_blocks = std::min((int) MAX_IDX_BLOCKS, n_tok / IDX_BLK + 4);
                sn.idx_pooled.resize((size_t) s.n_qsa * sn.saved_idx_blocks * IDX_DIM);
                for (int ql = 0; ql < s.n_qsa; ++ql) {
                    CHECK(cudaMemcpyAsync(sn.idx_pooled.data() + (size_t) ql * sn.saved_idx_blocks * IDX_DIM,
                                          s.idx_pooled.p + (size_t) ql * MAX_IDX_BLOCKS * IDX_DIM,
                                          (size_t) sn.saved_idx_blocks * IDX_DIM * 4, cudaMemcpyDeviceToHost, s.stream));
                }
                sn.saved_vram_cells = std::min((int) KV_VRAM_RING, n_tok);
                sn.vk_q.resize((size_t) s.n_qsa * sn.saved_vram_cells * KVD);
                sn.vv_q.resize((size_t) s.n_qsa * sn.saved_vram_cells * KVD);
                sn.vk_s.resize((size_t) s.n_qsa * sn.saved_vram_cells * KV_SC_PER_CELL);
                sn.vv_s.resize((size_t) s.n_qsa * sn.saved_vram_cells * KV_SC_PER_CELL);
                for (int ql = 0; ql < s.n_qsa; ++ql) {
                    CHECK(cudaMemcpyAsync(sn.vk_q.data() + (size_t) ql * sn.saved_vram_cells * KVD,
                                          s.vk_q + (size_t) ql * KV_VRAM_RING * KVD,
                                          (size_t) sn.saved_vram_cells * KVD, cudaMemcpyDeviceToHost, s.stream));
                    CHECK(cudaMemcpyAsync(sn.vv_q.data() + (size_t) ql * sn.saved_vram_cells * KVD,
                                          s.vv_q + (size_t) ql * KV_VRAM_RING * KVD,
                                          (size_t) sn.saved_vram_cells * KVD, cudaMemcpyDeviceToHost, s.stream));
                    CHECK(cudaMemcpyAsync(sn.vk_s.data() + (size_t) ql * sn.saved_vram_cells * KV_SC_PER_CELL,
                                          s.vk_s + (size_t) ql * KV_VRAM_RING * KV_SC_PER_CELL,
                                          (size_t) sn.saved_vram_cells * KV_SC_PER_CELL * 2, cudaMemcpyDeviceToHost, s.stream));
                    CHECK(cudaMemcpyAsync(sn.vv_s.data() + (size_t) ql * sn.saved_vram_cells * KV_SC_PER_CELL,
                                          s.vv_s + (size_t) ql * KV_VRAM_RING * KV_SC_PER_CELL,
                                          (size_t) sn.saved_vram_cells * KV_SC_PER_CELL * 2, cudaMemcpyDeviceToHost, s.stream));
                }
                if (s.hk_q != nullptr && n_tok > KV_VRAM_RING && n_tok <= 98304) {
                    sn.saved_host_cells = n_tok;
                    sn.hk_q.resize((size_t) s.n_qsa * sn.saved_host_cells * KVD);
                    sn.hv_q.resize((size_t) s.n_qsa * sn.saved_host_cells * KVD);
                    sn.hk_s.resize((size_t) s.n_qsa * sn.saved_host_cells * KV_SC_PER_CELL);
                    sn.hv_s.resize((size_t) s.n_qsa * sn.saved_host_cells * KV_SC_PER_CELL);
                    for (int ql = 0; ql < s.n_qsa; ++ql) {
                        std::memcpy(sn.hk_q.data() + (size_t) ql * sn.saved_host_cells * KVD,
                                    s.hk_q + (size_t) ql * s.ctx_max * KVD, (size_t) sn.saved_host_cells * KVD);
                        std::memcpy(sn.hv_q.data() + (size_t) ql * sn.saved_host_cells * KVD,
                                    s.hv_q + (size_t) ql * s.ctx_max * KVD, (size_t) sn.saved_host_cells * KVD);
                        std::memcpy(sn.hk_s.data() + (size_t) ql * sn.saved_host_cells * KV_SC_PER_CELL,
                                    s.hk_s + (size_t) ql * s.ctx_max * KV_SC_PER_CELL, (size_t) sn.saved_host_cells * KV_SC_PER_CELL * 2);
                        std::memcpy(sn.hv_s.data() + (size_t) ql * sn.saved_host_cells * KV_SC_PER_CELL,
                                    s.hv_s + (size_t) ql * s.ctx_max * KV_SC_PER_CELL, (size_t) sn.saved_host_cells * KV_SC_PER_CELL * 2);
                    }
                } else {
                    sn.saved_host_cells = 0;
                }
            }
        }
        if (mtp.enabled) {
            dst.mtp_valid = true;
            dst.mtp_vk_q.resize((size_t) MTP_KV_RING * KVD);
            dst.mtp_vv_q.resize((size_t) MTP_KV_RING * KVD);
            dst.mtp_vk_s.resize((size_t) MTP_KV_RING * KV_SC_PER_CELL);
            dst.mtp_vv_s.resize((size_t) MTP_KV_RING * KV_SC_PER_CELL);
            CHECK(cudaSetDevice(mtp.dev));
            CHECK(cudaMemcpyAsync(dst.mtp_vk_q.data(), mtp.vk_q, (size_t) MTP_KV_RING * KVD, cudaMemcpyDeviceToHost, mtp.stream));
            CHECK(cudaMemcpyAsync(dst.mtp_vv_q.data(), mtp.vv_q, (size_t) MTP_KV_RING * KVD, cudaMemcpyDeviceToHost, mtp.stream));
            CHECK(cudaMemcpyAsync(dst.mtp_vk_s.data(), mtp.vk_s, (size_t) MTP_KV_RING * KV_SC_PER_CELL * 2, cudaMemcpyDeviceToHost, mtp.stream));
            CHECK(cudaMemcpyAsync(dst.mtp_vv_s.data(), mtp.vv_s, (size_t) MTP_KV_RING * KV_SC_PER_CELL * 2, cudaMemcpyDeviceToHost, mtp.stream));
            CHECK(cudaMemcpyAsync(&dst.mtp_kv_floor, mtp.d_kv_floor, 4, cudaMemcpyDeviceToHost, mtp.stream));
            CHECK(cudaStreamSynchronize(mtp.stream));
        }
        for (int si = 0; si < nstages; ++si) {
            CHECK(cudaSetDevice(stages[si].dev));
            CHECK(cudaStreamSynchronize(stages[si].stream));
        }
    };

    auto restore_session_state = [&](const ParkedSession& src, std::vector<int>& cur_tokens) {
        cur_tokens = src.tokens;
        ple_prev[0] = src.ple_prev[0];
        ple_prev[1] = src.ple_prev[1];
        for (int si = 0; si < nstages; ++si) {
            StageGpu& s = stages[si];
            const StageSnap& sn = src.stg[si];
            CHECK(cudaSetDevice(s.dev));
            for (int l = s.l_begin; l < s.l_end; ++l) {
                if (!s.L[l].qsa) {
                    const int gl = s.L[l].gdn_local;
                    CHECK(cudaMemcpyAsync(s.conv[l].p, sn.conv_all.data() + (size_t) gl * QKV * 3,
                                          (size_t) QKV * 3 * 4, cudaMemcpyHostToDevice, s.stream));
                    CHECK(cudaMemcpyAsync(s.ssm[l].p, sn.ssm_all.data() + (size_t) gl * VH * ST * ST,
                                          (size_t) VH * ST * ST * 4, cudaMemcpyHostToDevice, s.stream));
                }
            }
            if (s.has_ple && s.ple_hist.p && !sn.ple_hist.empty()) {
                CHECK(cudaMemcpyAsync(s.ple_hist.p, sn.ple_hist.data(),
                                      (size_t) HCD * PLE_HIST * 4, cudaMemcpyHostToDevice, s.stream));
            }
            if (s.n_qsa > 0) {
                CHECK(cudaMemcpyAsync(s.idx_tail.p, sn.idx_tail.data(), s.idx_tail.n * 4, cudaMemcpyHostToDevice, s.stream));
                CHECK(cudaMemcpyAsync(s.idx_dead.p, sn.idx_dead.data(), s.idx_dead.n * 4, cudaMemcpyHostToDevice, s.stream));
                for (int ql = 0; ql < s.n_qsa; ++ql) {
                    CHECK(cudaMemcpyAsync(s.idx_pooled.p + (size_t) ql * MAX_IDX_BLOCKS * IDX_DIM,
                                          sn.idx_pooled.data() + (size_t) ql * sn.saved_idx_blocks * IDX_DIM,
                                          (size_t) sn.saved_idx_blocks * IDX_DIM * 4, cudaMemcpyHostToDevice, s.stream));
                    CHECK(cudaMemcpyAsync(s.vk_q + (size_t) ql * KV_VRAM_RING * KVD,
                                          sn.vk_q.data() + (size_t) ql * sn.saved_vram_cells * KVD,
                                          (size_t) sn.saved_vram_cells * KVD, cudaMemcpyHostToDevice, s.stream));
                    CHECK(cudaMemcpyAsync(s.vv_q + (size_t) ql * KV_VRAM_RING * KVD,
                                          sn.vv_q.data() + (size_t) ql * sn.saved_vram_cells * KVD,
                                          (size_t) sn.saved_vram_cells * KVD, cudaMemcpyHostToDevice, s.stream));
                    CHECK(cudaMemcpyAsync(s.vk_s + (size_t) ql * KV_VRAM_RING * KV_SC_PER_CELL,
                                          sn.vk_s.data() + (size_t) ql * sn.saved_vram_cells * KV_SC_PER_CELL,
                                          (size_t) sn.saved_vram_cells * KV_SC_PER_CELL * 2, cudaMemcpyHostToDevice, s.stream));
                    CHECK(cudaMemcpyAsync(s.vv_s + (size_t) ql * KV_VRAM_RING * KV_SC_PER_CELL,
                                          sn.vv_s.data() + (size_t) ql * sn.saved_vram_cells * KV_SC_PER_CELL,
                                          (size_t) sn.saved_vram_cells * KV_SC_PER_CELL * 2, cudaMemcpyHostToDevice, s.stream));
                }
                if (s.hk_q != nullptr) {
                    if (sn.saved_host_cells > 0) {
                        for (int ql = 0; ql < s.n_qsa; ++ql) {
                            std::memcpy(s.hk_q + (size_t) ql * s.ctx_max * KVD,
                                        sn.hk_q.data() + (size_t) ql * sn.saved_host_cells * KVD, (size_t) sn.saved_host_cells * KVD);
                            std::memcpy(s.hv_q + (size_t) ql * s.ctx_max * KVD,
                                        sn.hv_q.data() + (size_t) ql * sn.saved_host_cells * KVD, (size_t) sn.saved_host_cells * KVD);
                            std::memcpy(s.hk_s + (size_t) ql * s.ctx_max * KV_SC_PER_CELL,
                                        sn.hk_s.data() + (size_t) ql * sn.saved_host_cells * KV_SC_PER_CELL, (size_t) sn.saved_host_cells * KV_SC_PER_CELL * 2);
                            std::memcpy(s.hv_s + (size_t) ql * s.ctx_max * KV_SC_PER_CELL,
                                        sn.hv_s.data() + (size_t) ql * sn.saved_host_cells * KV_SC_PER_CELL, (size_t) sn.saved_host_cells * KV_SC_PER_CELL * 2);
                        }
                    } else if (sn.saved_vram_cells > 0) {
                        // For n_tok <= KV_VRAM_RING, kv_vram_slot(p) == p, so sn.vk_q IS the exact [0 .. n_tok) host mirror!
                        for (int ql = 0; ql < s.n_qsa; ++ql) {
                            std::memcpy(s.hk_q + (size_t) ql * s.ctx_max * KVD,
                                        sn.vk_q.data() + (size_t) ql * sn.saved_vram_cells * KVD, (size_t) sn.saved_vram_cells * KVD);
                            std::memcpy(s.hv_q + (size_t) ql * s.ctx_max * KVD,
                                        sn.vv_q.data() + (size_t) ql * sn.saved_vram_cells * KVD, (size_t) sn.saved_vram_cells * KVD);
                            std::memcpy(s.hk_s + (size_t) ql * s.ctx_max * KV_SC_PER_CELL,
                                        sn.vk_s.data() + (size_t) ql * sn.saved_vram_cells * KV_SC_PER_CELL, (size_t) sn.saved_vram_cells * KV_SC_PER_CELL * 2);
                            std::memcpy(s.hv_s + (size_t) ql * s.ctx_max * KV_SC_PER_CELL,
                                        sn.vv_s.data() + (size_t) ql * sn.saved_vram_cells * KV_SC_PER_CELL, (size_t) sn.saved_vram_cells * KV_SC_PER_CELL * 2);
                        }
                    }
                }
            }
        }
        if (mtp.enabled && src.mtp_valid) {
            CHECK(cudaSetDevice(mtp.dev));
            CHECK(cudaMemcpyAsync(mtp.vk_q, src.mtp_vk_q.data(), (size_t) MTP_KV_RING * KVD, cudaMemcpyHostToDevice, mtp.stream));
            CHECK(cudaMemcpyAsync(mtp.vv_q, src.mtp_vv_q.data(), (size_t) MTP_KV_RING * KVD, cudaMemcpyHostToDevice, mtp.stream));
            CHECK(cudaMemcpyAsync(mtp.vk_s, src.mtp_vk_s.data(), (size_t) MTP_KV_RING * KV_SC_PER_CELL * 2, cudaMemcpyHostToDevice, mtp.stream));
            CHECK(cudaMemcpyAsync(mtp.vv_s, src.mtp_vv_s.data(), (size_t) MTP_KV_RING * KV_SC_PER_CELL * 2, cudaMemcpyHostToDevice, mtp.stream));
            CHECK(cudaMemcpyAsync(mtp.d_kv_floor, &src.mtp_kv_floor, 4, cudaMemcpyHostToDevice, mtp.stream));
            CHECK(cudaStreamSynchronize(mtp.stream));
        }
        for (int si = 0; si < nstages; ++si) {
            CHECK(cudaSetDevice(stages[si].dev));
            CHECK(cudaStreamSynchronize(stages[si].stream));
        }
    };

    std::vector<int> state_tokens;
    ParkedSession parked_session, tmp_session;
    std::signal(SIGUSR1, on_sigusr1_cancel);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line == "PING") { std::printf("PONG\n"); std::fflush(stdout); continue; }
        if (line == "RESET") { reset_all(); state_tokens.clear(); parked_session.clear(); std::printf("OK\n"); std::fflush(stdout); continue; }
        auto save_learned_profile = [&]() {
            std::vector<int> prior_pos(48 * NEXP, 1000000);
            for (size_t r = 0; r < prior_ranked.size(); ++r) {
                const int gk = prior_ranked[r].first * NEXP + prior_ranked[r].second;
                if (gk >= 0 && gk < 48 * NEXP && prior_pos[gk] == 1000000) prior_pos[gk] = (int) r;
            }
            std::vector<int> tier(48 * NEXP, 3);
            std::vector<uint32_t> freq(48 * NEXP, 0);
            for (int si = 0; si < nstages; ++si) {
                const StageGpu& stg = stages[si];
                const int core_keep = std::min(3200, stg.static_cap * 2 / 3);
                for (int gk = stg.l_begin * NEXP; gk < stg.l_end * NEXP; ++gk) {
                    const int sl = stg.h_lut[gk];
                    if (sl >= 0 && sl < core_keep) tier[gk] = 0;      // Top 3,200 universal/English/Code backbone experts per GPU
                    else if (sl >= stg.static_cap) tier[gk] = 1;      // Pin learned CJK + Agent experts into static_cap [3200..static_cap)!
                    else if (sl >= 0) tier[gk] = 2;                   // Remaining prior experts fill adapt_cap
                    else tier[gk] = 3;
                    freq[gk] = stg.cold_freq[gk];
                }
            }
            std::vector<int> order(48 * NEXP);
            for (int gk = 0; gk < 48 * NEXP; ++gk) order[gk] = gk;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                if (tier[a] != tier[b]) return tier[a] < tier[b];
                if (tier[a] == 3 && freq[a] != freq[b]) return freq[a] > freq[b];
                return prior_pos[a] < prior_pos[b];
            });
            std::ofstream out("/home/liaoyang/wzy-flash-serve/expert-profile-cjk.bin.tmp", std::ios::binary);
            if (out) {
                const char magic[4] = {'S', 'T', 'R', 'P'};
                const uint32_t hdr[5] = {1u, 48u, 512u, 24576u, 24576u};
                out.write(magic, 4);
                out.write((const char*) hdr, 20);
                for (int gk : order) {
                    const uint16_t pr[2] = {(uint16_t) (gk / NEXP), (uint16_t) (gk % NEXP)};
                    out.write((const char*) pr, 4);
                }
                out.close();
                std::rename("/home/liaoyang/wzy-flash-serve/expert-profile-cjk.bin.tmp",
                            "/home/liaoyang/wzy-flash-serve/expert-profile-cjk.bin");
            }
        };
        if (line == "SAVE_PROFILE") {
            save_learned_profile();
            std::printf("OK\n");
            std::fflush(stdout);
            continue;
        }
        if (line == "QUIT" || line == "EXIT") break;

        g_cancel_req = 0;
        std::vector<int> ids;
        GenCfg cfg;
        const bool json_mode = (line[0] == '{');
        if (json_mode) {
            parse_json_ints(line, "\"ids\"", ids);
            std::vector<int> custom_stops;
            parse_json_ints(line, "\"stop\"", custom_stops);
            if (!custom_stops.empty()) cfg.stops = custom_stops;
            cfg.max_new = (int) parse_json_num(line, "\"max_tokens\"", 512);
            cfg.temp = (float) parse_json_num(line, "\"temperature\"", 0.3);
            cfg.top_p = (float) parse_json_num(line, "\"top_p\"", 0.75);
            cfg.top_k = (int) parse_json_num(line, "\"top_k\"", 15);
            cfg.min_p = (float) parse_json_num(line, "\"min_p\"", 0.02);
            cfg.rep_pen = (float) parse_json_num(line, "\"repetition_penalty\"", 1.0);
            cfg.spec_k = (int) parse_json_num(line, "\"spec\"", 7);
            cfg.spec_min_p = (float) parse_json_num(line, "\"spec_min_p\"", 0.72);
            // Optional vision payload: `emb_file` (SVE1 file from `strata-vision`), one run per image:
            // `emb_starts` / `emb_counts` (arrays, prompt order).  `emb_start` / `emb_count` still work for one image.
            // A text-only request clears whatever the previous one loaded.
            std::string emb_file;
            if (parse_json_str(line, "\"emb_file\"", emb_file)) {
                std::vector<int> emb_starts, emb_counts;
                parse_json_ints(line, "\"emb_starts\"", emb_starts);
                parse_json_ints(line, "\"emb_counts\"", emb_counts);
                if (emb_starts.empty()) {
                    emb_starts.push_back((int) parse_json_num(line, "\"emb_start\"", 0));
                    emb_counts.push_back((int) parse_json_num(line, "\"emb_count\"", 0));
                }
                load_img_emb(emb_file, emb_starts, emb_counts);
            } else {
                load_img_emb(std::string(), {}, {});
            }
            cfg.no_reuse = ((int) parse_json_num(line, "\"no_reuse\"", 0) != 0);
        } else {
            const size_t sp = line.rfind(' ');
            if (sp == std::string::npos) continue;
            int total_want = std::atoi(line.c_str() + sp + 1);
            int cv = 0; bool any = false;
            for (size_t i = 0; i < sp; ++i) {
                char ch = line[i];
                if (ch >= '0' && ch <= '9') { cv = cv * 10 + (ch - '0'); any = true; }
                else { if (any) ids.push_back(cv); cv = 0; any = false; }
            }
            if (any) ids.push_back(cv);
            cfg.max_new = std::max(1, total_want - (int) ids.size());
            cfg.temp = 0.0f;
            cfg.stops.clear();
        }

        if (ids.empty()) {
            if (json_mode) std::printf("DONE {\"generated\":0,\"finish\":\"stop\"}\n");
            else std::printf("output :\nEND\n");
            std::fflush(stdout);
            continue;
        }
        if ((int) ids.size() >= ctx_max - 16) {
            ids.erase(ids.begin(), ids.end() - (ctx_max - 128));
        }

        // 2-Slot Longest Common Prefix Reuse (Active GPU Slot + Parked Host Slot for Side-Request / Dual-Conv Protection!)
        int reused = 0;
        bool restored_park = false;
        if (!cfg.no_reuse && !state_tokens.empty()) {
            const size_t lim = std::min(state_tokens.size(), ids.size() - 1);
            size_t m = 0;
            while (m < lim && state_tokens[m] == ids[m]) ++m;
            if (m == state_tokens.size()) reused = (int) m;
        }
        if (reused == 0 && !cfg.no_reuse && !parked_session.tokens.empty()) {
            const size_t lim = std::min(parked_session.tokens.size(), ids.size() - 1);
            size_t m = 0;
            while (m < lim && parked_session.tokens[m] == ids[m]) ++m;
            if (m == parked_session.tokens.size()) {
                // Incoming request matches the parked session! Swap active <-> parked if active is worth keeping
                if (state_tokens.size() >= 64 && state_tokens.size() <= 98304) {
                    save_session_state(tmp_session, state_tokens);
                    restore_session_state(parked_session, state_tokens);
                    parked_session = std::move(tmp_session);
                } else {
                    restore_session_state(parked_session, state_tokens);
                }
                reused = (int) state_tokens.size();
                restored_park = true;
            }
        }
        if (reused == 0) {
            // Before wiping the active session for a new/side request, park it if it's substantial (>= 64 tokens)
            // and don't let a tiny side request (< parked / 2) overwrite a large parked main session!
            if (!cfg.no_reuse && state_tokens.size() >= 64 && state_tokens.size() <= 98304 &&
                (parked_session.tokens.empty() || state_tokens.size() * 2 >= parked_session.tokens.size())) {
                save_session_state(parked_session, state_tokens);
            }
            reset_all();
            state_tokens.clear();
        }

        const int nprompt = (int) ids.size();
        const auto t_pf0 = std::chrono::steady_clock::now();
        const bool had_borrow_possible = (nprompt - 1 - reused > 192);
        run_prefill_range(ids.data(), nprompt, reused, nprompt - 1);
        for (int p = reused; p < nprompt - 1; ++p) state_tokens.push_back(ids[p]);
        if (had_borrow_possible) {
            for (int si = 0; si < nstages; ++si) pf_ctx[si].restore_borrowed(stages[si], host_pack);
            for (int si = 0; si < nstages; ++si) { CHECK(cudaSetDevice(stages[si].dev)); CHECK(cudaStreamSynchronize(stages[si].stream)); }
        }
        const bool no_rep = (std::fabs(cfg.rep_pen - 1.0f) < REP_PEN_EPS);
        // WZY_DBG_TOPS=1: disable the GPU-argmax shortcut so the full fp32 logits land on the host,
        // which lets the verification step print top-1/top-2 and their gap. Diagnostics only.
        static const bool dbg_tops = std::getenv("WZY_DBG_TOPS") != nullptr;
        const bool fast_greedy = no_rep && (cfg.temp <= 1e-5f) && !dbg_tops;
        // Only use GPU top-16 fast path when repetition penalty is inactive; otherwise a token outside
        // raw top-16 can enter top-k after higher-ranked tokens are penalized.
        const bool want_top16 = no_rep && !fast_greedy && !dbg_tops && (cfg.top_k > 0 && cfg.top_k <= 16);
        run_verify_window(&ids[nprompt - 1], 1, nprompt - 1, true, true, fast_greedy, want_top16);
        state_tokens.push_back(ids[nprompt - 1]);
        // ---- DFlash2 drafter (README 14): block-diffusion draft source, up to 7 drafts per pass.
        // Everything is env-gated so the default path stays byte-identical.
        strata::core::Dflash2Drafter df2;
        bool df2_on = false;
        float* d_df2_taps = nullptr;
        int df2_last_pos = nprompt;
        std::vector<int32_t> df2_vocab;
        int32_t df2_drafts[7] = {0};
        float df2_probs[7] = {0.f};
        std::string df2_err;
        std::vector<float> df2_ctx_host;   // host copy of the context taps (for WZY_DFLASH_DUMP)
        float* d_df2_blockemb = nullptr;   // the drafter block rows' embeddings (dump only)
        int df2_win_pos0 = 0, df2_win_nnew = 0, df2_win_anchor = 0, df2_sampled0 = -1;
        bool df2_win_live = false;
        std::vector<int32_t> df2_slog;     // 4 per window: pos0, n_new, anchor, sampled0
        std::vector<float> df2_aemb, df2_aemb_tmp;   // per window: the anchor's embedding row
        // The five taps live on two different cards (5,15 -> stage0; 25,35,45 -> stage1), so the drafter's
        // staging buffer is filled slot by slot with peer copies.
        auto df2_stage_row = [&](int pos, int row) {
            CHECK(cudaSetDevice(stages[0].dev));
            {
                static bool once = false;
                if (!once) {
                    once = true;
                    std::fprintf(stderr, "[DF2DBG] taps=%p feat0=%p feat1=%p stream0=%p dev0=%d dev1=%d lb1=%d%c",
                                 (void*) d_df2_taps, (void*) stages[0].dflash_feat, (void*) stages[1].dflash_feat,
                                 (void*) stages[0].stream, stages[0].dev, stages[1].dev, stages[1].l_begin, (char) 10);
                }
            }
            for (int s = 0; s < 5; ++s) {
                const int layer = 5 + 10 * s;
                StageGpu& src = (layer < stages[1].l_begin) ? stages[0] : stages[1];
                float* dstp = d_df2_taps + (size_t) (row * 5 + s) * NE;
                const float* srcp = src.dflash_feat + (size_t) (((pos % src.dflash_ring) * 5) + s) * NE;
                if (src.dev == stages[0].dev) {
                    CHECK(cudaMemcpyAsync(dstp, srcp, (size_t) NE * 4, cudaMemcpyDeviceToDevice, stages[0].stream));
                } else {
                    CHECK(cudaMemcpyPeerAsync(dstp, stages[0].dev, srcp, src.dev, (size_t) NE * 4, stages[0].stream));
                }
            }
        };
        if (std::getenv("WZY_DFLASH") != nullptr) {
            auto env_or = [](const char* k, const char* d) {
                const char* v = std::getenv(k);
                return std::string(v != nullptr ? v : d);
            };
            const std::string p_pack = env_or("WZY_DFLASH_PACK", "/home/liaoyang/draft_probe/dflash2.pack");
            const std::string p_head = env_or("WZY_DFLASH_HEAD", "/home/liaoyang/draft_probe/dflash2_head.q8_0");
            const std::string p_voc = env_or("WZY_DFLASH_VOCAB",
                "/home/liaoyang/models/Maximilian228--Qwen3.8-Flash-Next-NVFP4-GPTQ-Strata/mtp/draft_vocab.bin");
            CHECK(cudaSetDevice(stages[0].dev));
            bool ok = df2.load(p_pack, stages[0].dev, df2_err);
            if (!ok) {
                std::fprintf(stderr, "[DF2] load %s failed: %s%c", p_pack.c_str(), df2_err.c_str(), (char) 10);
            } else {
                // The head is the draft vocabulary's rows already gathered to ggml Q8_0 (tools/make_dflash2_head.py).
                std::FILE* hf = std::fopen(p_head.c_str(), "rb");
                void* d_head = nullptr;
                if (hf == nullptr) {
                    ok = false;
                    std::fprintf(stderr, "[DF2] cannot open %s%c", p_head.c_str(), (char) 10);
                } else {
                    std::fseek(hf, 0, SEEK_END);
                    const long hbytes = std::ftell(hf);
                    std::fseek(hf, 0, SEEK_SET);
                    std::vector<unsigned char> hbuf((size_t) hbytes);
                    if (std::fread(hbuf.data(), 1, (size_t) hbytes, hf) != (size_t) hbytes) ok = false;
                    std::fclose(hf);
                    if (ok) {
                        CHECK(cudaMalloc(&d_head, (size_t) hbytes));
                        CHECK(cudaMemcpy(d_head, hbuf.data(), (size_t) hbytes, cudaMemcpyHostToDevice));
                        std::printf("[DF2] draft head: %ld bytes (%.1f MiB)\n", hbytes, (double) hbytes / 1048576.0, (char) 10);
                    }
                }
                if (ok) {
                    std::FILE* vf = std::fopen(p_voc.c_str(), "rb");
                    if (vf != nullptr) {
                        std::fseek(vf, 0, SEEK_END);
                        const long vbytes = std::ftell(vf);
                        std::fseek(vf, 0, SEEK_SET);
                        df2_vocab.resize((size_t) vbytes / 4);
                        if (std::fread(df2_vocab.data(), 4, df2_vocab.size(), vf) != df2_vocab.size()) df2_vocab.clear();
                        std::fclose(vf);
                    }
                    std::printf("[DF2] draft vocab: %zu ids\n", df2_vocab.size());
                    auto embed_cb = [&](const int32_t* toks, int n, float* out, cudaStream_t cs) {
                        dim3 g((NE + 255) / 256, n);
                        mtp_gather_bf16_emb<<<g, 256, 0, cs>>>(d_emb_uva, toks, out, n);
                        if (d_df2_blockemb != nullptr) {
                            cudaMemcpyAsync(d_df2_blockemb, out, (size_t) n * NE * 4, cudaMemcpyDeviceToDevice, cs);
                        }
                    };
                    ok = df2.bind_raw(embed_cb, d_head, /*q8_0=*/8, (int64_t) df2_vocab.size(), df2_vocab, df2_err);
                    if (!ok) std::fprintf(stderr, "[DF2] bind failed: %s%c", df2_err.c_str(), (char) 10);
                }
            }
            if (ok) {
                CHECK(cudaMalloc(&d_df2_taps, (size_t) MAX_W * 5 * NE * 4));
                if (std::getenv("WZY_DFLASH_DUMP") != nullptr || std::getenv("WZY_DFLASH_SCORE") != nullptr) {
                    CHECK(cudaMalloc(&d_df2_blockemb, (size_t) 8 * NE * 4));
                }
                // Prompt rows as context (the drafter's ring is 2064 slots, so feed at most the tail).
                const int cpos = std::max(0, nprompt - 2048);
                const int crows = nprompt - cpos;
                df2_ctx_host.assign((size_t) crows * 5 * NE, 0.f);
                bool ctx_ok = cudaGetLastError() == cudaSuccess;
                for (int off = 0; off < crows && ctx_ok; off += MAX_W) {
                    const int n = std::min(MAX_W, crows - off);
                    for (int i = 0; i < n; ++i) df2_stage_row(cpos + off + i, i);
                    ctx_ok = df2.context(d_df2_taps, n, cpos + off, df2_err);
                    CHECK(cudaMemcpy(df2_ctx_host.data() + (size_t) off * 5 * NE, d_df2_taps,
                                     (size_t) n * 5 * NE * 4, cudaMemcpyDeviceToHost));
                }
                if (!ctx_ok) {
                    std::fprintf(stderr, "[DF2] context failed: %s%c", df2_err.c_str(), (char) 10);
                } else {
                    df2_on = true;
                    std::printf("[DF2] drafter ready: %d context rows, %.1f MiB vram, ms_ctx=%.2f\n", crows,
                                (double) df2.vram_bytes() / 1048576.0, df2.ms_ctx);
                }
            }
        }
        // M1 acceptance check: both stage streams are idle here, so the captured drafter features can be
        // compared against a host reduction of the raw residual rows.
        if (std::getenv("WZY_DFLASH_CAP") != nullptr) {
            for (int si = 0; si < nstages; ++si) {
                CHECK(cudaSetDevice(stages[si].dev));
                stages[si].dflash_dump(nprompt - 2);
            }
        }

        std::vector<int> history = ids;
        int cur_tok = 0;
        if (fast_greedy) {
            cur_tok = stages.back().h_greedy_ids[0];
        } else if (want_top16) {
            verify_or_resample_top16(stages.back().h_top16_val, stages.back().h_top16_id, cfg, history, (size_t) nprompt, -1, cur_tok, rng);
        } else {
            verify_or_resample(h_logits, NVOCAB, cfg, history, -1, cur_tok, rng);
        }

        const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
        const int pf_read = nprompt - reused;
        if (json_mode) {
            std::printf("PREFILL {\"prompt_tokens\":%d,\"reused\":%d,\"read\":%d,\"prompt_ms\":%.2f,\"prompt_tps\":%.1f,\"restored_park\":%d,\"parked_tokens\":%d}\n",
                        nprompt, reused, pf_read, pf_ms, pf_ms > 0 ? 1000.0 * pf_read / pf_ms : 0.0,
                        restored_park ? 1 : 0, (int) parked_session.tokens.size());
            std::fflush(stdout);
        } else {
            std::printf("output :");
        }
        long long lk0 = 0, vh0 = 0, pr0 = 0;
        for (const auto& s : stages) { lk0 += s.total_lookups; vh0 += s.total_vram_hits; pr0 += s.total_promotions; }
        prof_enq_ms = prof_s0_ms = prof_s1_ms = prof_mtp_ms = prof_stage_ms = 0.0;
        prof_wins = 0;
        const auto t_dec0 = std::chrono::steady_clock::now();
        const double svc_pool0 = StageGpu::g_svc_pool_ms;
        const double svc_spin0 = StageGpu::g_svc_spin_ms;
        const long long svc_calls0 = StageGpu::g_svc_calls;
        static const int wzy_pipe_tok = std::getenv("WZY_PIPE_TOK") ? std::max(0, std::atoi(std::getenv("WZY_PIPE_TOK"))) : 0;
        // Tree verify (README 11). 0 = off; the linear verify path is untouched and stays the default.
        const int wzy_tree = std::getenv("WZY_TREE") ? std::atoi(std::getenv("WZY_TREE")) : 0;
        int generated = 0;
        const char* finish = "length";
        int cur_pos = nprompt;
        int unfed_cell0 = nprompt - 1;
        std::vector<int> unfed_next = {cur_tok};
        long long drafts_offered = 0, drafts_accepted = 0, tree_wins = 0, tree_nodes = 0;
        long long tree_bfork = 0;   // tree windows whose accepted path left the A chain
        long long tree_dup_chk = 0, tree_dup_bad = 0;   // duplicate-branch exactness oracle (WZY_TREE=2)
        static std::vector<float> dbg_pair((size_t) 2 * NVOCAB);   // WZY_TREE=2 oracle scratch
        long long tree_try = 0, tree_fork = 0;   // diagnostics: gate passed / real fork taken
        std::vector<int> drafts, win_toks, b_toks;
        SuffixDrafter sfx(3, 32, std::max<size_t>(65536, ids.size() + (size_t) cfg.max_new + 1024));
        sfx.append(ids.data(), ids.size());
        int sfx_buf[MAX_W + 4];
        auto is_stop_tok = [&](int t) {
            for (int s : cfg.stops) if (t == s) return true;
            return false;
        };

        // Per-window budget of sub-argmax acceptances (WZY_TYP_MAX_SLACK). Reset when a new window
        // starts (j == 0) so every window gets the same allowance.
        int typ_slack_left = 0;
        static const int typ_max_slack = std::getenv("WZY_TYP_MAX_SLACK")
                                       ? std::atoi(std::getenv("WZY_TYP_MAX_SLACK")) : -1;
        // Adaptive draft depth. A speculative row is not free: `total_k = T*TOPK` means every extra
        // row multiplies the per-layer cold-expert lookups, and cold experts are the AVX2 host path.
        // When the drafter stops landing, fewer rows is strictly cheaper -- verification is untouched,
        // so this only ever changes how many drafts are *offered*, never the output.
        static const bool adapt_depth = std::getenv("WZY_ADAPT_DEPTH")
                                      ? std::atoi(std::getenv("WZY_ADAPT_DEPTH")) != 0 : true;
        float acc_ema = 0.5f;   // neutral start; per-window draft acceptance, EWMA
        auto verify_one_row = [&](int j, int d_cand, int& sampled) -> bool {
            if (j == 0) typ_slack_left = (typ_max_slack < 0) ? 0x7fffffff : typ_max_slack;
            if (fast_greedy) {
                sampled = stages.back().h_greedy_ids[j];
                return (d_cand >= 0 && d_cand == sampled);
            } else if (want_top16) {
                return verify_or_resample_top16(stages.back().h_top16_val + j * 16,
                                                stages.back().h_top16_id + j * 16,
                                                cfg, history, (size_t) nprompt, d_cand, sampled, rng,
                                                &typ_slack_left);
            } else {
                const bool ok = verify_or_resample(h_logits + (size_t) j * NVOCAB, NVOCAB, cfg, history, d_cand, sampled, rng);
                if (dbg_tops) {
                    const float* lg = h_logits + (size_t) j * NVOCAB;
                    int i1 = 0, i2 = 1;
                    for (int v = 1; v < NVOCAB; ++v) {
                        if (lg[v] > lg[i1]) { i2 = i1; i1 = v; }
                        else if (v != i1 && lg[v] > lg[i2]) { i2 = v; }
                    }
                    std::fprintf(stderr, "[DBG] gen=%d row=%d W?draft=%d out=%d top1=%d/%.4f top2=%d/%.4f gap=%.4f\n",
                                 generated, j, d_cand, sampled, i1, lg[i1], i2, lg[i2], lg[i1] - lg[i2]);
                }
                if (dbg_tops) {
                    // Layer-level signature of row 0: first layer where W=1 and W>1 stop agreeing.
                    static const int dbg_gen = std::getenv("WZY_DBG_GEN") ? std::atoi(std::getenv("WZY_DBG_GEN")) : 26;
                    if (j == 0 && generated == dbg_gen) {
                        for (int si = 0; si < nstages; ++si) {
                            CHECK(cudaSetDevice(stages[si].dev));
                            if (stages[si].d_dbg_sel != nullptr) CHECK(cudaStreamSynchronize(stages[si].stream));
                        }
                        for (int si = 0; si < nstages; ++si) {
                            const unsigned int* hs = stages[si].h_dbg_sel;
                            if (hs == nullptr) continue;
                            for (int k = 0; k < stages[si].DBG_SEL_SLOTS; ++k) {
                                const int lg = stages[si].l_begin + k;
                                if (lg >= stages[si].l_end) break;
                                std::fprintf(stderr, "[SEL] gen=%d l=%d route=%08x sum=%04x full=%08x%c",
                                             generated, lg, hs[k * 3], hs[k * 3 + 1], hs[k * 3 + 2], (char) 10);
                            }
                        }
                    }
                }
                return ok;
            }
        };

        while (generated < cfg.max_new && cur_pos < ctx_max - 8) {
            if (g_cancel_req) { finish = "cancelled"; break; }
            if (is_stop_tok(cur_tok)) { finish = "stop"; break; }
            ++generated;
            history.push_back(cur_tok);
            sfx.append_one(cur_tok);
            if (json_mode) { std::printf("TOK %d\n", cur_tok); std::fflush(stdout); }
            else { std::printf(" %d", cur_tok); std::fflush(stdout); }

            if (generated >= cfg.max_new || cur_pos >= ctx_max - 8) { finish = "length"; break; }

            // With the pipeline on, A's snapshots occupy [0, W) and B's [W, W+W_B), so both must fit in MAX_W.
            const int depth_cap = wzy_pipe_tok > 0 ? std::max(1, MAX_W / 2 - 1) : (MAX_W - 1);
            const int want_k_raw = std::min(std::min(cfg.spec_k, depth_cap), cfg.max_new - generated);
            // Lossless controller: cap the *offered* draft count on a low acceptance rate.
            int want_k = want_k_raw;
            if (adapt_depth && want_k > 2) {
                if (acc_ema < 0.35f) want_k = 2;
                else if (acc_ema < 0.55f) want_k = std::min(want_k, 3);
            }
            const int sfx_k = sfx.propose(MAX_W - 1, sfx_buf);
            const int sfx_match = sfx.last_match();
            const auto tm0 = std::chrono::steady_clock::now();
            b_toks.clear();
            int alt_tok = -1;
            if (df2_on) {
                // DFlash2: one block pass -> up to 7 drafts, fed the committed taps since the last call.
                const int n_new = std::min(cur_pos - df2_last_pos, MAX_W);
                bool df2_ok = n_new > 0;
                if (df2_ok) {
                    for (int i = 0; i < n_new; ++i) df2_stage_row(df2_last_pos + i, i);
                    df2_ok = df2.draft(d_df2_taps, n_new, df2_last_pos, cur_tok, df2_drafts, df2_probs, df2_err);
                    if (!df2_ok) {
                        std::fprintf(stderr, "[DF2] draft failed: %s%c", df2_err.c_str(), (char) 10);
                        df2_on = false;   // fall back to the MTP chain for the rest of the request
                    }
                }
                drafts.clear();
                if (df2_ok) {
                    static bool once2 = false;
                    if (!once2) {
                        once2 = true;
                        std::fprintf(stderr, "[DF2] first draft: n_new=%d pos0=%d anchor=%d embtab=%p%c", n_new,
                                     df2_last_pos, cur_tok, (void*) stages[0].d_emb_table, (char) 10);
                    }
                    {
                        static bool dumped = false;
                        const char* dpath = std::getenv("WZY_DFLASH_DUMP");
                        if (!dumped && dpath != nullptr) {
                            dumped = true;
                            std::vector<float> row((size_t) n_new * 5 * NE, 0.f);
                            CHECK(cudaMemcpy(row.data(), d_df2_taps, (size_t) n_new * 5 * NE * 4,
                                             cudaMemcpyDeviceToHost));
                            std::FILE* f = std::fopen(dpath, "wb");
                            if (f != nullptr) {
                                const int32_t hdr[5] = {(int32_t) (df2_ctx_host.size() / (5 * NE)),
                                                        n_new, 0, (int32_t) df2_last_pos, cur_tok};
                                std::fwrite("DF2D", 1, 4, f);
                                std::fwrite(hdr, 4, 5, f);
                                std::fwrite(df2_ctx_host.data(), 4, df2_ctx_host.size(), f);
                                std::fwrite(row.data(), 4, row.size(), f);
                                std::fwrite(df2_drafts, 4, 7, f);
                                if (d_df2_blockemb != nullptr) {
                                    std::vector<float> be((size_t) 8 * NE, 0.f);
                                    CHECK(cudaMemcpy(be.data(), d_df2_blockemb, (size_t) 8 * NE * 4,
                                                     cudaMemcpyDeviceToHost));
                                    std::fwrite(be.data(), 4, be.size(), f);
                                }
                                std::fclose(f);
                                std::fprintf(stderr, "[DF2] dumped %d ctx + %d new rows to %s (theirs=%d %d %d)%c",
                                             hdr[0], n_new, dpath, df2_drafts[0], df2_drafts[1], df2_drafts[2],
                                             (char) 10);
                            }
                        }
                    }
                    // Draft ids come straight from the selector; UNPROVEN whether they are target token ids
                    // or draft-vocabulary row indices -- the mapping experiment changed acceptance by 0, so
                    // it stays unmapped until the replay harness can tell the two apart (README 14.10).
                    for (int k = 0; k < 7; ++k) drafts.push_back(df2_drafts[k]);
                    // Scoring log (WZY_DFLASH_SCORE): one record per drafted window, so the offline replay
                    // can compute the drafter's first-token hit rate against the target's real argmax.
                    df2_win_pos0 = df2_last_pos;
                    df2_win_nnew = n_new;
                    df2_win_anchor = cur_tok;
                    df2_win_live = true;
                    if (d_df2_blockemb != nullptr && std::getenv("WZY_DFLASH_SCORE") != nullptr) {
                        df2_aemb_tmp.resize((size_t) 8 * NE);
                        CHECK(cudaMemcpy(df2_aemb_tmp.data(), d_df2_blockemb, (size_t) 8 * NE * 4,
                                         cudaMemcpyDeviceToHost));
                    }
                    df2_last_pos += n_new;
                }
            } else {
            mtp_propose(unfed_cell0, (int) unfed_next.size(), unfed_next.data(),
                        want_k, cfg.spec_min_p, cfg.stops, drafts,
                        sfx_buf, sfx_k, sfx_match, wzy_pipe_tok > 0 ? &b_toks : nullptr, &sfx, &alt_tok);
            }
            prof_mtp_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();

            drafts_offered += (long long) drafts.size();
            win_toks.clear();
            win_toks.push_back(cur_tok);
            for (int d : drafts) win_toks.push_back(d);
            const int W = (int) win_toks.size();
            // Window B is only usable when its speculative tokens fit the verify budget and the window limit.
            const int b_cap = std::min(MAX_W - W, wzy_pipe_tok);
            const int W_B = (wzy_pipe_tok > 0 && b_cap >= 2 && (int) b_toks.size() >= 2 &&
                             generated + 1 + std::min((int) b_toks.size(), b_cap) <= cfg.max_new)
                                ? std::min((int) b_toks.size(), b_cap)
                                : 0;
            if (W_B <= 0) {
                // ---- TREE VERIFY (README 11, WZY_TREE=1): two candidate chains sharing one root ----
                // Node order = depth order (root, A1, B1, A2, B2, ...), so a node's index is at once its KV
                // slot in the window and its row in the verify batch. `t_vis[k]` is node k's ancestor set as a
                // bitmask over window rows; the attention kernel masks every other window cell to -inf, so a
                // row sees exactly its own path (siblings at the same depth cannot see each other).
                // Gated to `cur_pos + MAX_W <= IDX_TOPK` because the QSA pooled block index (IDX_BLK=4 keys)
                // is not tree-aware -- above that threshold a rejected branch would pollute the pool.
                if (wzy_tree > 0 && fast_greedy && !want_top16 && cur_pos + MAX_W + 8 <= IDX_TOPK) {
                    ++tree_try;
                    // Branch B: the MTP head's runner-up at this position, continued by the suffix drafter
                    // when it has a match. (Below `sfx_match >= 6` the suffix chain is usually empty, which
                    // is why the runner-up, not the suffix drafter, is the fork's real source.)
                    int b_chain[MAX_W];
                    int nb = 0;
                    if (alt_tok >= 0 && (drafts.empty() || alt_tok != drafts[0])) b_chain[nb++] = alt_tok;
                    for (int i = 0; i < sfx_k && nb < 3; ++i) {
                        if (sfx_buf[i] >= 0 && (nb == 0 || sfx_buf[i] != b_chain[nb - 1])) b_chain[nb++] = sfx_buf[i];
                    }
                    const int LA = std::min<int>(3, (int) drafts.size());
                    const int LB = std::min<int>(3, nb);
                    // WZY_TREE=2: diagnostic -- branch B duplicates branch A's first draft. The tree then has a
                    // sibling row with an identical token, which isolates "sibling row present" from "runner-up
                    // accepted" when comparing against the linear stream.
                    if (wzy_tree >= 2 && !drafts.empty()) { nb = 1; b_chain[0] = drafts[0]; }
                    const bool fork_ok = (LA > 0 && LB > 0);
                    {
                        static int dbg_left = 6;
                        if (dbg_left-- > 0) {
                            std::fprintf(stderr, "[TREE-DBG] pos=%d dsz=%d L=%d/%d d0=%d alt=%d sfx_k=%d fork=%d%c", cur_pos,
                                         (int) drafts.size(), LA, LB, drafts.empty() ? -1 : drafts[0],
                                         alt_tok, sfx_k, fork_ok ? 1 : 0, (char) 10);
                        }
                    }
                    // Only a genuine fork (two different first drafts) buys anything over the linear chain.
                    if (fork_ok) {
                        ++tree_fork;
                        int t_tok[MAX_W], t_par[MAX_W], t_depth[MAX_W], t_path[MAX_W];
                        unsigned int t_vis[MAX_W];
                        int n = 1, pa = 0, pb = 0;
                        t_tok[0] = cur_tok; t_par[0] = -1; t_depth[0] = 0; t_vis[0] = 1u; t_path[0] = 0;
                        for (int d = 1; d <= std::max(LA, LB) && n < MAX_W; ++d) {
                            if (d <= LA && n < MAX_W) {
                                t_tok[n] = drafts[d - 1]; t_par[n] = pa; t_depth[n] = d;
                                t_vis[n] = t_vis[pa] | (1u << n); pa = n; ++n;
                            }
                            if (d <= LB && n < MAX_W) {
                                t_tok[n] = b_chain[d - 1]; t_par[n] = pb; t_depth[n] = d;
                                t_vis[n] = t_vis[pb] | (1u << n); pb = n; ++n;
                            }
                        }
                        // WZY_TREE=3: diagnostic -- give row 2 row 1's exact visible set (its own cell is masked
                        // out). With a duplicated token the two rows then have byte-identical inputs at
                        // identical cell indices, so any remaining logit gap is a cross-row state defect
                        // rather than attention summation order.
                        if (wzy_tree >= 3 && n >= 3) { t_vis[2] = t_vis[1]; t_depth[2] = t_depth[1]; }
                        run_verify_window(t_tok, n, cur_pos, true, true, true, false, false, t_depth, t_vis, t_par);
                        // Greedy tree acceptance: from the root take the child whose token equals the argmax of
                        // its parent's logits; the first miss becomes the bonus token (same rule as linear).
                        int np = 1, cu = 0, bonus = -1;
                        // Oracle-free exactness check (WZY_TREE=2): in duplicate mode rows 1 and 2 carry the
                        // SAME token, the same RoPE position and the same ancestor set, so their logits must be
                        // bit-identical. Any mismatch means the tree plumbing (parent state load / per-row RoPE
                        // / mask / PLE chain) is wrong -- and it is checked at the SAME window width, which is
                        // the only comparison this engine's expert-residency rounding can survive.
                        if (wzy_tree >= 2 && n >= 3) {
                            ++tree_dup_chk;
                            StageGpu& lastd = stages.back();
                            CHECK(cudaSetDevice(lastd.dev));
                            CHECK(cudaMemcpyAsync(dbg_pair.data(), lastd.hlogits.p + (size_t) NVOCAB,
                                                  (size_t) 2 * NVOCAB * 4, cudaMemcpyDeviceToHost, lastd.stream));
                            CHECK(cudaStreamSynchronize(lastd.stream));
                            int a1 = 0, a2 = 0;
                            float v1 = -1e30f, v2 = -1e30f, md = 0.f;
                            for (int v = 0; v < NVOCAB; ++v) {
                                if (dbg_pair[v] > v1) { v1 = dbg_pair[v]; a1 = v; }
                                if (dbg_pair[NVOCAB + v] > v2) { v2 = dbg_pair[NVOCAB + v]; a2 = v; }
                                const float d0 = std::fabs(dbg_pair[v] - dbg_pair[NVOCAB + v]);
                                if (d0 > md) md = d0;
                            }
                            if (a1 != a2) {
                                ++tree_dup_bad;
                                std::fprintf(stderr, "[TREE-DUP] MISMATCH pos=%d a1=%d v1=%.7g a2=%d v2=%.7g maxdiff=%.4g%c",
                                             cur_pos, a1, (double) v1, a2, (double) v2, (double) md, (char) 10);
                            } else if (tree_dup_chk <= 4) {
                                std::fprintf(stderr, "[TREE-DUP] ok pos=%d argmax=%d maxdiff=%.4g%c",
                                             cur_pos, a1, (double) md, (char) 10);
                            }
                        }
                        bool hit_stop = false;
                        for (;;) {
                            const int pred = stages.back().h_greedy_ids[cu];
                            int nx = -1;
                            for (int k = 1; k < n; ++k) if (t_par[k] == cu && t_tok[k] == pred) { nx = k; break; }
                            if (nx < 0) { bonus = pred; break; }
                            t_path[np++] = nx; cu = nx;
                            if (is_stop_tok(t_tok[nx])) { hit_stop = true; finish = "stop"; break; }
                        }
                        const int n_acc = np - 1;
                        for (int k = 1; k < np; ++k) {
                            ++generated; ++drafts_accepted;
                            history.push_back(t_tok[t_path[k]]); sfx.append_one(t_tok[t_path[k]]);
                            if (json_mode) { std::printf("TOK %d\n", t_tok[t_path[k]]); std::fflush(stdout); }
                            else { std::printf(" %d", t_tok[t_path[k]]); std::fflush(stdout); }
                        }
                        if (!drafts.empty()) acc_ema = 0.7f * acc_ema + 0.3f * ((float) n_acc / (float) drafts.size());
                        // The kernels leave the in-place recurrent state at the LAST window row, so even a
                        // full-path acceptance must restore from the accepted node's snapshot.
                        if (n > 1) { for (auto& stg : stages) stg.commit_window_state(cu, cur_pos + cu); }
                        int acc_toks[MAX_W];
                        for (int k = 0; k < np; ++k) acc_toks[k] = t_tok[t_path[k]];
                        advance_ple_prev(acc_toks, np);
                        for (int k = 0; k < np; ++k) state_tokens.push_back(acc_toks[k]);
                        if (hit_stop || generated >= cfg.max_new || g_cancel_req) {
                            if (g_cancel_req && !hit_stop) finish = "cancelled";
                            break;
                        }
                        // The MTP catch-up wants the accepted rows' pre-head residuals in PATH order, not row
                        // order. Stage through scratch rows [MAX_W, 2*MAX_W) so the gather cannot alias.
                        {
                            StageGpu& last = stages.back();
                            CHECK(cudaSetDevice(last.dev));
                            for (int k = np - 1; k >= 0; --k) {
                                CHECK(cudaMemcpyAsync(last.R_pre_head.p + (size_t) (MAX_W + k) * HCD,
                                                      last.R_pre_head.p + (size_t) t_path[k] * HCD,
                                                      (size_t) HCD * 4, cudaMemcpyDeviceToDevice, last.stream));
                            }
                            for (int k = 0; k < np; ++k) {
                                CHECK(cudaMemcpyAsync(last.R_pre_head.p + (size_t) k * HCD,
                                                      last.R_pre_head.p + (size_t) (MAX_W + k) * HCD,
                                                      (size_t) HCD * 4, cudaMemcpyDeviceToDevice, last.stream));
                            }
                        }
                        unfed_cell0 = cur_pos;
                        unfed_next.clear();
                        // Accepted cells now sit at slots `cur_pos + t_path[k]`; compact them to
                        // `cur_pos + k` so the KV ring stays position-contiguous for later queries.
                        for (auto& stg : stages) stg.tree_kv_remap(t_path, np, cur_pos);
                        if (cu != np - 1) ++tree_bfork;
                        for (int k = 1; k < np; ++k) unfed_next.push_back(acc_toks[k]);
                        unfed_next.push_back(bonus);
                        cur_pos += np;
                        cur_tok = bonus;
                        tree_wins += 1; tree_nodes += n;
                        continue;
                    }
                }
                run_verify_window(win_toks.data(), W, cur_pos, true, true, fast_greedy, want_top16);

                int n_acc = 0, bonus_tok = 0;
                bool hit_stop = false;
                for (int j = 0; j < W; ++j) {
                    const int d_cand = (j + 1 < W) ? win_toks[j + 1] : -1;
                    int sampled = 0;
                    const bool ok = verify_one_row(j, d_cand, sampled);
                    if (j + 1 < W && ok) {
                        if (is_stop_tok(sampled)) { hit_stop = true; finish = "stop"; break; }
                        ++n_acc; ++drafts_accepted; ++generated;
                        history.push_back(sampled); sfx.append_one(sampled);
                        if (json_mode) { std::printf("TOK %d\n", sampled); std::fflush(stdout); }
                        else { std::printf(" %d", sampled); std::fflush(stdout); }
                        if (generated >= cfg.max_new) { bonus_tok = sampled; break; }
                    } else {
                        bonus_tok = sampled;
                        if (is_stop_tok(bonus_tok)) { hit_stop = true; finish = "stop"; }
                        break;
                    }
                }
                const int acc_rows = std::min(W, 1 + n_acc);
                if (df2_win_live) {
                    // The target's real next token: row 0's argmax equals the accepted first draft when one was
                    // accepted, otherwise it is the row-0 sample (bonus_tok). No extra hook inside the loop.
                    df2_sampled0 = (n_acc >= 1 && W >= 2) ? win_toks[1] : bonus_tok;
                    df2_slog.push_back(df2_win_pos0);
                    df2_slog.push_back(df2_win_nnew);
                    df2_slog.push_back(df2_win_anchor);
                    df2_slog.push_back(df2_sampled0);
                    if (std::getenv("WZY_DFLASH_SCORE") != nullptr && !df2_aemb_tmp.empty()) {
                        df2_aemb.insert(df2_aemb.end(), df2_aemb_tmp.begin(), df2_aemb_tmp.end());
                    }
                    df2_win_live = false;
                }
                if (!drafts.empty()) {
                    const float win_acc = (float) n_acc / (float) drafts.size();
                    acc_ema = 0.7f * acc_ema + 0.3f * win_acc;
                }
                if (W > 1) {
                    // When `acc_rows == W` (all drafts accepted!), GDN/PLE/QSA states are already committed in-place by the kernels!
                    if (acc_rows < W) {
                        for (auto& stg : stages) stg.commit_window_state(acc_rows - 1, cur_pos + acc_rows - 1);
                    }
                    advance_ple_prev(win_toks.data(), acc_rows);
                }
                for (int j = 0; j < acc_rows; ++j) state_tokens.push_back(win_toks[j]);
                if (hit_stop || generated >= cfg.max_new || g_cancel_req) {
                    if (g_cancel_req && !hit_stop) finish = "cancelled";
                    break;
                }
                unfed_cell0 = cur_pos;
                unfed_next.clear();
                for (int j = 1; j < acc_rows; ++j) unfed_next.push_back(win_toks[j]);
                unfed_next.push_back(bonus_tok);
                cur_pos += acc_rows;
                cur_tok = bonus_tok;
                continue;
            }

            // ---- DUAL-GPU OVERLAPPED PIPELINE (`--pipeline-windows 2`): GPU1 verifies Window A || GPU0 runs Window B! ----
            h_pos[0] = cur_pos;
            for (int t = 0; t < W; ++t) stage_one_emb(h_emb + (size_t) t * NE, win_toks[t]);
            stage_ple_window(win_toks.data(), W, false, h_ple);

            h_pos[1] = cur_pos + W;
            float* h_emb_b = h_emb + (size_t) MAX_W * NE;
            float* h_ple_b = h_ple + (size_t) MAX_W * NE;
            for (int t = 0; t < W_B; ++t) stage_one_emb(h_emb_b + (size_t) t * NE, b_toks[t]);
            const int b_prev[2] = {
                W >= 2 ? win_toks[W - 2] : ple_prev[1],
                win_toks[W - 1]
            };
            stage_ple_window(b_toks.data(), W_B, false, h_ple_b, b_prev);

            CHECK(cudaSetDevice(stages[0].dev));
            const uint32_t s0_a_base = stages[0].cold_seq;
            stages[0].record_forward(h_pos, h_emb, h_ple, W, false, true, host_pack, &cpu_pool, want_top16, 0, false);
            CHECK(cudaMemcpyAsync(stages[0].R_handoff.p, stages[0].R.p, (size_t) W * HCD * 4, cudaMemcpyDeviceToDevice, stages[0].stream));
            CHECK(cudaEventRecord(ev_s0_done, stages[0].stream));

            // 2. Enqueue Window A on Stage 1 (waiting on ev_s0_done)
            CHECK(cudaSetDevice(stages[1].dev));
            CHECK(cudaStreamWaitEvent(stages[1].stream, ev_s0_done, 0));
            CHECK(cudaMemcpyPeerAsync(stages[1].R.p, stages[1].dev, stages[0].R_handoff.p, stages[0].dev, (size_t) W * HCD * 4, stages[1].stream));
            const uint32_t s1_a_base = stages[1].cold_seq;
            stages[1].record_forward(h_pos, h_emb, h_ple, W, true, W > 1, host_pack, &cpu_pool, want_top16, 0, false);
            if (!fast_greedy && !want_top16) {
                CHECK(cudaMemcpyAsync(h_logits, stages[1].hlogits.p, (size_t) W * NVOCAB * 4, cudaMemcpyDeviceToHost, stages[1].stream));
            }

            // 3. Service Stage 0 for A, then IMMEDIATELY launch speculative Window B on Stage 0 while Stage 1 computes A!
            stages[0].service_cold_layers(host_pack, &cpu_pool, s0_a_base, W);
            stages[0].promote_cold(host_pack, W, true);
            stages[0].commit_window_state(W - 1, cur_pos + W - 1);
            const uint32_t s0_b_base = stages[0].cold_seq;
            const int b_snap = W;   // B's per-step snapshots start right after A's [0, W)
            stages[0].record_forward(h_pos + 1, h_emb_b, h_ple_b, W_B, false, true, host_pack, &cpu_pool, want_top16, b_snap, false);
            int l0_b = stages[0].l_begin, l1_a = stages[1].l_begin;
            while (l1_a < stages[1].l_end) {
                const uint32_t want1 = s1_a_base + (uint32_t) (l1_a - stages[1].l_begin) + 1u;
                if (stages[1].h_cold_req[l1_a].ready_seq == want1) {
                    stages[1].service_one_cold_layer(l1_a, host_pack, &cpu_pool, s1_a_base, W, false);
                    ++l1_a;
                    continue;
                }
                if (l0_b < stages[0].l_end) {
                    const uint32_t want0 = s0_b_base + (uint32_t) (l0_b - stages[0].l_begin) + 1u;
                    if (stages[0].h_cold_req[l0_b].ready_seq == want0) {
                        stages[0].service_one_cold_layer(l0_b, host_pack, &cpu_pool, s0_b_base, W_B, false);
                        ++l0_b;
                        continue;
                    }
                }
                _mm_pause();
            }
            CHECK(cudaSetDevice(stages[1].dev));
            CHECK(cudaStreamSynchronize(stages[1].stream));
            stages[1].promote_cold(host_pack, W, true);
            int n_acc = 0, bonus_tok = 0;
            bool hit_stop = false;
            for (int j = 0; j < W; ++j) {
                const int d_cand = (j + 1 < W) ? win_toks[j + 1] : -1;
                int sampled = 0;
                const bool ok = verify_one_row(j, d_cand, sampled);
                if (j + 1 < W && ok) {
                    if (is_stop_tok(sampled)) { hit_stop = true; finish = "stop"; break; }
                    ++n_acc; ++drafts_accepted; ++generated;
                    history.push_back(sampled); sfx.append_one(sampled);
                    if (json_mode) { std::printf("TOK %d\n", sampled); std::fflush(stdout); }
                    else { std::printf(" %d", sampled); std::fflush(stdout); }
                    if (generated >= cfg.max_new) { bonus_tok = sampled; break; }
                } else {
                    bonus_tok = sampled;
                    if (is_stop_tok(bonus_tok)) { hit_stop = true; finish = "stop"; }
                    break;
                }
            }
            const int acc_rows = std::min(W, 1 + n_acc);
            advance_ple_prev(win_toks.data(), acc_rows);
            for (int j = 0; j < acc_rows; ++j) state_tokens.push_back(win_toks[j]);

            const bool b_hit = (!hit_stop && generated < cfg.max_new && !g_cancel_req && acc_rows == W && bonus_tok == b_toks[0]);
            if (!b_hit) {
                // Speculative B missed: set hardware skip flag (`*d_skip_flag = 1`) & release all remaining layers in 1 us!
                set_wzy_abort(stages[0].abort_stream, 1);
                CHECK(cudaStreamSynchronize(stages[0].abort_stream));
                _mm_sfence();
                std::atomic_thread_fence(std::memory_order_seq_cst);
                for (int l = l0_b; l < stages[0].l_end; ++l) {
                    stages[0].h_cold_req[l].cpu_done_seq = s0_b_base + (uint32_t) (l - stages[0].l_begin) + 1u;
                }
                _mm_sfence();
                std::atomic_thread_fence(std::memory_order_seq_cst);
                stages[0].pending_promo.clear();
                CHECK(cudaSetDevice(stages[0].dev));
                CHECK(cudaStreamSynchronize(stages[0].stream));
                set_wzy_abort(stages[0].stream, 0);
                set_wzy_abort(stages[0].abort_stream, 0);
                CHECK(cudaStreamSynchronize(stages[0].abort_stream));
                if (acc_rows < W) stages[0].commit_window_state(acc_rows - 1, cur_pos + acc_rows - 1);
                else stages[0].commit_window_state(W - 1, cur_pos + W - 1);
                if (W > 1) stages[1].commit_window_state(acc_rows - 1, cur_pos + acc_rows - 1);
                if (hit_stop || generated >= cfg.max_new || g_cancel_req) {
                    if (g_cancel_req && !hit_stop) finish = "cancelled";
                    break;
                }
                unfed_cell0 = cur_pos;
                unfed_next.clear();
                for (int j = 1; j < acc_rows; ++j) unfed_next.push_back(win_toks[j]);
                unfed_next.push_back(bonus_tok);
                cur_pos += acc_rows;
                cur_tok = bonus_tok;
                continue;
            }

            // ---- PIPELINE HIT (`acc_rows == W && bonus_tok == b_toks[0]`): finish any remaining layers `[l0_b .. l_end)` of B! ----
            stages[0].service_cold_layers(host_pack, &cpu_pool, s0_b_base, W_B, false, l0_b);
            if (W > 1) stages[1].commit_window_state(W - 1, cur_pos + W - 1);
            CHECK(cudaSetDevice(stages[1].dev));
            CHECK(cudaMemcpyAsync(stages[1].R_handoff.p, stages[1].R_pre_head.p, (size_t) W * HCD * 4, cudaMemcpyDeviceToDevice, stages[1].stream));

            // Emit `b_toks[0]` (`== bonus_tok` of A!)
            ++generated;
            history.push_back(b_toks[0]);
            sfx.append_one(b_toks[0]);
            if (json_mode) { std::printf("TOK %d\n", b_toks[0]); std::fflush(stdout); }
            else { std::printf(" %d", b_toks[0]); std::fflush(stdout); }

            if (generated >= cfg.max_new || cur_pos + W >= ctx_max - 8) {
                CHECK(cudaSetDevice(stages[0].dev));
                CHECK(cudaStreamSynchronize(stages[0].stream));
                stages[0].commit_window_state(W - 1, cur_pos + W - 1);
                state_tokens.push_back(b_toks[0]);
                finish = "length";
                break;
            }

            const int W_B_eff = std::min(W_B, 1 + (cfg.max_new - generated));
            drafts_offered += (long long) (W_B_eff - 1);

            CHECK(cudaSetDevice(stages[0].dev));
            CHECK(cudaEventRecord(ev_s0_done, stages[0].stream));
            CHECK(cudaSetDevice(stages[1].dev));
            CHECK(cudaStreamWaitEvent(stages[1].stream, ev_s0_done, 0));
            CHECK(cudaMemcpyPeerAsync(stages[1].R.p, stages[1].dev, stages[0].R.p, stages[0].dev, (size_t) W_B_eff * HCD * 4, stages[1].stream));
            const uint32_t s1_b_base = stages[1].cold_seq;
            stages[1].record_forward(h_pos + 1, h_emb_b, h_ple_b, W_B_eff, true, W_B_eff > 1, host_pack, &cpu_pool, want_top16, b_snap);
            if (!fast_greedy && !want_top16) {
                CHECK(cudaMemcpyAsync(h_logits, stages[1].hlogits.p, (size_t) W_B_eff * NVOCAB * 4, cudaMemcpyDeviceToHost, stages[1].stream));
            }
            stages[0].promote_cold(host_pack, W_B_eff, true);
            stages[1].service_cold_layers(host_pack, &cpu_pool, s1_b_base, W_B_eff);
            CHECK(cudaSetDevice(stages[1].dev));
            CHECK(cudaStreamSynchronize(stages[1].stream));
            stages[1].promote_cold(host_pack, W_B_eff, true);

            int n_acc_b = 0, bonus_tok_b = 0;
            bool hit_stop_b = false;
            for (int j = 0; j < W_B_eff; ++j) {
                const int d_cand = (j + 1 < W_B_eff) ? b_toks[j + 1] : -1;
                int sampled = 0;
                const bool ok = verify_one_row(j, d_cand, sampled);
                if (j + 1 < W_B_eff && ok) {
                    if (is_stop_tok(sampled)) { hit_stop_b = true; finish = "stop"; break; }
                    ++n_acc_b; ++drafts_accepted; ++generated;
                    history.push_back(sampled); sfx.append_one(sampled);
                    if (json_mode) { std::printf("TOK %d\n", sampled); std::fflush(stdout); }
                    else { std::printf(" %d", sampled); std::fflush(stdout); }
                    if (generated >= cfg.max_new) { bonus_tok_b = sampled; break; }
                } else {
                    bonus_tok_b = sampled;
                    if (is_stop_tok(bonus_tok_b)) { hit_stop_b = true; finish = "stop"; }
                    break;
                }
            }
            const int acc_rows_b = std::min(W_B_eff, 1 + n_acc_b);
            stages[0].commit_window_state(b_snap + acc_rows_b - 1, cur_pos + W + acc_rows_b - 1);
            if (W_B_eff > 1) stages[1].commit_window_state(b_snap + acc_rows_b - 1, cur_pos + W + acc_rows_b - 1);
            stage_ple_window(b_toks.data(), acc_rows_b, true);
            for (int j = 0; j < acc_rows_b; ++j) state_tokens.push_back(b_toks[j]);

            if (hit_stop_b || generated >= cfg.max_new || g_cancel_req) {
                if (g_cancel_req && !hit_stop_b) finish = "cancelled";
                break;
            }

            // Concatenate A's `W` pre-head residuals (`R_handoff`) + B's `acc_rows_b` pre-head residuals into `R_pre_head`!
            CHECK(cudaSetDevice(stages[1].dev));
            CHECK(cudaMemcpyAsync(stages[1].R.p, stages[1].R_pre_head.p, (size_t) acc_rows_b * HCD * 4, cudaMemcpyDeviceToDevice, stages[1].stream));
            CHECK(cudaMemcpyAsync(stages[1].R_pre_head.p, stages[1].R_handoff.p, (size_t) W * HCD * 4, cudaMemcpyDeviceToDevice, stages[1].stream));
            CHECK(cudaMemcpyAsync(stages[1].R_pre_head.p + (size_t) W * HCD, stages[1].R.p, (size_t) acc_rows_b * HCD * 4, cudaMemcpyDeviceToDevice, stages[1].stream));

            unfed_cell0 = cur_pos;
            unfed_next.clear();
            for (int j = 1; j < W; ++j) unfed_next.push_back(win_toks[j]);
            for (int j = 0; j < acc_rows_b; ++j) unfed_next.push_back(b_toks[j]);
            unfed_next.push_back(bonus_tok_b);

            cur_pos += W + acc_rows_b;
            cur_tok = bonus_tok_b;
        }

        // ---- DFlash2 scoring dump (WZY_DFLASH_SCORE=<file>): the whole run's taps + per-window ground truth,
        // so tools/df2_score replays every window offline and reports the drafter's hit rate.
        {
            const char* sp = std::getenv("WZY_DFLASH_SCORE");
            if (sp != nullptr && !df2_slog.empty()) {
                std::FILE* f = std::fopen(sp, "wb");
                if (f != nullptr) {
                    const int32_t nwin = (int32_t) (df2_slog.size() / 4);
                    const int32_t npos = cur_pos;
                    const int32_t nmask = 8;
                    std::fwrite("DF2S", 1, 4, f);
                    const int32_t hdr[4] = {nwin, npos, NE, 0};
                    std::fwrite(hdr, 4, 4, f);
                    std::fwrite(df2_slog.data(), 4, df2_slog.size(), f);
                    // per-window anchor embedding rows (8 rows each: anchor + 7 masks come from the drafter,
                    // so only row 0 is window-specific; the rest is whatever the gather produced)
                    std::fwrite(df2_aemb.data(), 4, df2_aemb.size(), f);
                    // the whole tap ring, position by position, slot by slot
                    std::vector<float> row((size_t) NE, 0.f);
                    for (int pos = 0; pos < npos; ++pos) {
                        for (int sl = 0; sl < 5; ++sl) {
                            const int layer = 5 + 10 * sl;
                            StageGpu& src = (layer < stages[1].l_begin) ? stages[0] : stages[1];
                            CHECK(cudaSetDevice(src.dev));
                            CHECK(cudaMemcpy(row.data(),
                                             src.dflash_feat + (size_t) (((pos % src.dflash_ring) * 5) + sl) * NE,
                                             (size_t) NE * 4, cudaMemcpyDeviceToHost));
                            std::fwrite(row.data(), 4, (size_t) NE, f);
                        }
                    }
                    // raw four-stream capture (only the first dflash_raw4_ring positions)
                    {
                        const int rring = stages[0].dflash_raw4_ring;
                        const int rn = std::min(npos, rring);
                        std::vector<float> rr((size_t) 5 * HCD, 0.f);
                        for (int pos = 0; pos < rn; ++pos) {
                            for (int sl = 0; sl < 5; ++sl) {
                                const int layer = 5 + 10 * sl;
                                StageGpu& src = (layer < stages[1].l_begin) ? stages[0] : stages[1];
                                if (src.dflash_raw4 == nullptr) continue;
                                float* dst = rr.data() + (size_t) sl * HCD;
                                CHECK(cudaSetDevice(src.dev));
                                CHECK(cudaMemcpy(dst,
                                                 src.dflash_raw4 + (size_t) (((pos % rring) * 5) + sl) * HCD,
                                                 (size_t) HCD * 4, cudaMemcpyDeviceToHost));
                            }
                            std::fwrite(rr.data(), 4, rr.size(), f);
                        }
                        // PLE deltas, then a 16-byte tail {rn_raw, hcd_raw, rn_ple, hcd_ple}
                        {
                            std::vector<float> pr((size_t) HCD, 0.f);
                            StageGpu& psrc = (1 < stages[1].l_begin) ? stages[0] : stages[1];
                            for (int pos = 0; pos < rn; ++pos) {
                                if (psrc.dflash_ple4 != nullptr) {
                                    CHECK(cudaSetDevice(psrc.dev));
                                    CHECK(cudaMemcpy(pr.data(), psrc.dflash_ple4 + (size_t) (pos % rring) * HCD,
                                                     (size_t) HCD * 4, cudaMemcpyDeviceToHost));
                                }
                                std::fwrite(pr.data(), 4, pr.size(), f);
                            }
                            const int32_t tail[4] = {rn, HCD, rn, HCD};
                            std::fwrite(tail, 4, 4, f);
                        }
                    }
                    std::fclose(f);
                    std::fprintf(stderr, "[DF2] scoring dump: %d windows, %d positions -> %s%c", nwin, npos, sp,
                                 (char) 10);
                }
            }
        }
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        long long lk1 = 0, vh1 = 0, pr1 = 0;
        for (const auto& s : stages) { lk1 += s.total_lookups; vh1 += s.total_vram_hits; pr1 += s.total_promotions; }
        const long long dlk = lk1 - lk0, dvh = vh1 - vh0, dpr = pr1 - pr0;
        const double hit_rate = dlk > 0 ? (double) dvh / (double) dlk : 1.0;
        if (prof_wins > 0 && std::getenv("WZY_DEC_PROF") != nullptr) {
            std::fprintf(stderr, "[DEC-PROF gen=%d wins=%d (%.2f tok/win)] total=%.1fms (%.2f ms/win) | enq=%.2fms s0=%.2fms s1=%.2fms mtp=%.2fms (per win: enq=%.2f s0=%.2f s1=%.2f mtp=%.2f stage=%.2f) | svc_pool=%.2fms svc_spin=%.2fms svc_calls=%lld (per win: pool=%.2f spin=%.2f calls=%.1f) | hit=%.2f%% promo=%lld%c",
                         generated, prof_wins, (double) generated / prof_wins, dec_ms, dec_ms / prof_wins,
                         prof_enq_ms, prof_s0_ms, prof_s1_ms, prof_mtp_ms,
                         prof_enq_ms / prof_wins, prof_s0_ms / prof_wins, prof_s1_ms / prof_wins, prof_mtp_ms / prof_wins,
                         prof_stage_ms / prof_wins,
                         StageGpu::g_svc_pool_ms - svc_pool0, StageGpu::g_svc_spin_ms - svc_spin0,
                         StageGpu::g_svc_calls - svc_calls0,
                         (StageGpu::g_svc_pool_ms - svc_pool0) / prof_wins, (StageGpu::g_svc_spin_ms - svc_spin0) / prof_wins,
                         (double) (StageGpu::g_svc_calls - svc_calls0) / prof_wins,
                         hit_rate * 100.0, dpr, (char) 10);
        }
        if (wzy_tree > 0) {
            std::fprintf(stderr, "[TREE] wins=%lld nodes=%lld (%.2f nodes/win) bfork=%lld of %d total wins%c",
                         tree_wins, tree_nodes,
                         tree_wins > 0 ? (double) tree_nodes / (double) tree_wins : 0.0, tree_bfork, prof_wins, (char) 10);
            std::fprintf(stderr, "[TREE-DUP] checked=%lld mismatch=%lld%c", tree_dup_chk, tree_dup_bad, (char) 10);
        }
        if (json_mode) {
            std::printf("DONE {\"generated\":%d,\"prompt_tokens\":%d,\"reused\":%d,\"prompt_ms\":%.2f,\"decode_ms\":%.2f,\"decode_tps\":%.2f,\"draft_n\":%lld,\"draft_accepted\":%lld,\"vram_hit\":%.4f,\"promoted\":%lld,\"restored_park\":%d,\"parked_tokens\":%d,\"active_tokens\":%d,\"finish\":\"%s\"}\n",
                        generated, nprompt, reused, pf_ms, dec_ms,
                        dec_ms > 0 ? 1000.0 * generated / dec_ms : 0.0,
                        drafts_offered, drafts_accepted, hit_rate, dpr,
                        restored_park ? 1 : 0, (int) parked_session.tokens.size(), (int) state_tokens.size(), finish);
            std::fflush(stdout);
        } else {
            std::printf("\nEND\n");
            std::fflush(stdout);
        }
        // Restore any borrowed prefill tail slots while idle between requests!
        for (int si = 0; si < nstages; ++si) pf_ctx[si].restore_borrowed(stages[si], host_pack);
        for (int si = 0; si < nstages; ++si) { CHECK(cudaSetDevice(stages[si].dev)); CHECK(cudaStreamSynchronize(stages[si].stream)); }
        // Profile is only saved on explicit SAVE_PROFILE command so single-language requests never overwrite the bilingual CJK+Agent profile.
    }
    s1_stop.store(true, std::memory_order_release);
    if (s1_enq_worker.joinable()) s1_enq_worker.join();
    for (const auto& stg : stages) {
        if (stg.tier_on)
            std::fprintf(stderr, "[tier] dev=%d loads=%lld evicts=%lld fastpaths=%lld vram=%d pool=%d disk=%d%c",
                         stg.dev, stg.tier_loads, stg.tier_evicts, stg.tier_fastpaths,
                         stg.tier_res.count(wzy_tier::T_VRAM), stg.tier_res.count(wzy_tier::T_POOL),
                         stg.tier_res.count(wzy_tier::T_DISK), (char) 10);
    }
    return 0;
}
