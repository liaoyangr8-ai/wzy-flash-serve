// wzy_batch_engine.cu -- Concurrent multi-session engine for 2x sm_75.
//
// What this engine is:
//   * The v2 layer executor (StageGpu::record_forward) is used UNCHANGED. A "session" is a set of
//     pointers (KV ring, GDN state, indexer pool, cold-expert mailbox, scratch, logits) swapped in by
//     session_bind(). Each session therefore runs exactly the single-stream arithmetic, bit for bit.
//   * Up to WZY_MAX_SESS sessions are resident at once and decode CONCURRENTLY on private streams.
//     The GPU is latency/barrier bound (~6x off its bandwidth ceiling in decode), so overlapping
//     several sessions fills the SMs that one session leaves idle, and one session's CPU cold-expert
//     barrier overlaps another session's GPU compute.
//   * Cold experts are computed by the shared AVX2 pool; promotion into VRAM is deferred to the end of
//     the round so a session never evicts an expert another session is reading.
//   * Multi-turn prefix reuse is by full-prefix match on an idle slot: no park/restore, no 20 ms copy.
//
// What this engine deliberately is NOT:
//   * No MTP and no speculative window. A verify window needs per-row GDN state snapshots
//     (18 layers x 8 rows x 3 MiB = 453 MB per stage per session); at B=2..4 that does not fit next to
//     the expert cache. Batched decode therefore runs one row per step. Single-stream users keep the
//     v2 binary (wzy_pp2_engine) with MTP at 80-90 tok/s.
//   * ctx_max <= KV_VRAM_RING (32768). Beyond that the ring would overwrite live cells without the
//     256K host mirror; long-context requests belong on the v2 binary.
//
// Protocol (stdin, one JSON per line):
//   {"req":7,"ids":[...],"max_tokens":256,"temperature":0.3,...,"stop":[...]}
//   CANCEL 7
//   PING / QUIT
// stdout:
//   PREFILL {"req":7,...}
//   TOK 7 1234
//   DONE {"req":7,...}
#include "wzy_mtp.cuh"
#include "wzy_prefill_tc.cuh"
#include "wzy_batch.cuh"

#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdarg>
#include <deque>
#include <mutex>
#include <random>
#include <thread>

static volatile sig_atomic_t g_cancel_req = 0;
static void on_sigusr1_cancel(int) { g_cancel_req = 1; }

// The stdin reader answers PING while the scheduler emits TOK lines. Without a lock the two can
// interleave inside a line and break the parent's parser, so every protocol line goes through `say`.
static std::mutex g_out_mu;
static void say(const char* fmt, ...) {
    std::lock_guard<std::mutex> lk(g_out_mu);
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::fflush(stdout);
}

// ---------------------------------------------------------------- engine-wide state
static std::vector<StageGpu> stages;
static std::vector<PrefillStageCtx> pf_ctx;
static bool pp2 = false;
static int nstages = 1;
static int ctx_max = KV_VRAM_RING;
static int prefill_chunk = 25600;
static int split_pf_chunks = 2;
static bool explicit_pf_chunk = false;
static uint8_t* host_pack = nullptr;
static CpuMoePool cpu_pool;
static PleSrc plesrc;
static cudaEvent_t ev_s0_done = nullptr;
static cudaEvent_t ev_s1_rcopied = nullptr;
static Session sess[WZY_MAX_SESS];
static int nsess = 1;
static std::mt19937 rng(std::random_device{}());
static MtpEngine mtp0;          // shared-weight loader (Q8 dense + 512 Q2_0 experts + draft head)
static bool g_mtp_enabled = false;
static int  g_spec_depth = 0;   // max drafts per verify window (0 = plain decode)
static void seed_mtp_min(Session& S, int first_tok);   // fwd decl (defined with the MTP round)
static int  sample_row(Session& S, int j);   // fwd decl (defined with the MTP round)

// Token embedding table (mmap'd; never freed).
static const uint16_t* g_bf_emb = nullptr;
static const uint8_t* g_q_emb = nullptr;
static int g_emb_nb = 0;

static void stage_one_emb(float* dst, int id) {
    if (id < 0 || id >= NVOCAB) id = 0;
    if (g_bf_emb != nullptr) {
        const uint16_t* r = g_bf_emb + (size_t) id * NE;
        for (int i = 0; i < NE; ++i) dst[i] = bf2f(r[i]);
        return;
    }
    const uint8_t* row = g_q_emb + (size_t) id * g_emb_nb * 34;
    for (int b = 0; b < g_emb_nb; ++b) {
        const float d = h2f(*(const uint16_t*) (row + b * 34));
        const int8_t* qp = (const int8_t*) (row + b * 34 + 2);
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * qp[i];
    }
}

// ---------------------------------------------------------------- 16-head 3-gram PLE
// Same hashing as the v2 host path; `advance` updates the session's 2-token history.
static void ple_window(Session& S, const int* toks, int T, bool advance, float* buf) {
    static const uint64_t ple_mult[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    static const uint64_t ple_vocab[PLE_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    static const uint64_t ple_off[PLE_HEADS] = {
        0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};

    int p0 = S.ple_prev[0], p1 = S.ple_prev[1];
    uint32_t r_win[MAX_W][PLE_HEADS];
    for (int t = 0; t < T; ++t) {
        const int cur = toks[t];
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
        p0 = p1;
        p1 = cur;
    }
    for (int t = 0; t < T; ++t) {
        float* dst = buf + (size_t) t * NE;
        for (int h = 0; h < PLE_HEADS; ++h) plesrc.row(r_win[t][h], dst + (size_t) h * PLE_HEAD);
    }
    if (advance) {
        if (T >= 2) {
            S.ple_prev[0] = toks[T - 2];
            S.ple_prev[1] = toks[T - 1];
        } else if (T == 1) {
            S.ple_prev[0] = S.ple_prev[1];
            S.ple_prev[1] = toks[0];
        }
    }
}

// Vision rows: overwrite the embeddings of prompt tokens that belong to an image run.
static void inject_img_emb(Session& S, float* dst, int p_start, int B) {
    if (S.img_start.empty()) return;
    long off = 0;
    for (size_t k = 0; k < S.img_start.size(); ++k) {
        const int s = S.img_start[k], c = S.img_count[k];
        const int lo = std::max(p_start, s);
        const int hi = std::min(p_start + B, s + c);
        for (int gi = lo; gi < hi; ++gi) {
            std::memcpy(dst + (size_t) (gi - p_start) * NE,
                        S.img_emb.data() + (size_t) (off + (gi - s)) * NE,
                        (size_t) NE * sizeof(float));
        }
        off += c;
    }
}

static bool load_img_emb(Session& S, const std::string& path, const std::vector<int>& starts,
                         const std::vector<int>& counts) {
    S.img_emb.clear();
    S.img_start.clear();
    S.img_count.clear();
    if (path.empty() || starts.empty() || starts.size() != counts.size()) return true;
    long total = 0;
    for (int c : counts) {
        if (c <= 0) return false;
        total += c;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[wzy-batch] cannot open %s\n", path.c_str());
        return false;
    }
    int32_t hdr[5] = {0, 0, 0, 0, 0};
    f.read((char*) hdr, sizeof hdr);
    if (hdr[0] != 0x31455653 || hdr[1] < total || hdr[4] != NE) {
        std::fprintf(stderr, "[wzy-batch] bad SVE header magic=%08x rows=%d dim=%d\n", hdr[0], hdr[1], hdr[4]);
        return false;
    }
    S.img_emb.resize((size_t) total * NE);
    f.read((char*) S.img_emb.data(), (std::streamsize) ((size_t) total * NE * sizeof(float)));
    if (!f) {
        S.img_emb.clear();
        return false;
    }
    S.img_start = starts;
    S.img_count = counts;
    return true;
}

// Embedding + PLE for a prefill chunk, spread across 16 cores (same as v2).
static void stage_emb_ple_pf(Session& S, const int* all_ids, int p_start, int B, float* dst_emb, float* dst_ple) {
    static const uint64_t ple_mult[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    static const uint64_t ple_vocab[PLE_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    static const uint64_t ple_off[PLE_HEADS] = {
        0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};

    const int prev_m2 = (p_start >= 2) ? all_ids[p_start - 2]
                       : ((p_start == 1) ? S.ple_prev[1] : S.ple_prev[0]);
    const int prev_m1 = (p_start >= 1) ? all_ids[p_start - 1] : S.ple_prev[1];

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
        S.ple_prev[0] = all_ids[p_start + B - 2];
        S.ple_prev[1] = all_ids[p_start + B - 1];
    } else if (B == 1) {
        S.ple_prev[0] = S.ple_prev[1];
        S.ple_prev[1] = all_ids[p_start];
    }
}

// ---------------------------------------------------------------- session lifecycle
static void session_reset(Session& S) {
    for (int si = 0; si < nstages; ++si) {
        StageGpu& stg = stages[si];
        session_bind(stg, S, si);
        CHECK(cudaSetDevice(stg.dev));
        for (int l = stg.l_begin; l < stg.l_end; ++l) {
            if (!stg.L[l].qsa) {
                CHECK(cudaMemsetAsync(stg.conv[l].p, 0, (size_t) QKV * 3 * sizeof(float), stg.stream));
                CHECK(cudaMemsetAsync(stg.ssm[l].p, 0, (size_t) VH * ST * ST * sizeof(float), stg.stream));
            }
        }
        if (stg.has_ple) {
            CHECK(cudaMemsetAsync(stg.ple_hist.p, 0, (size_t) HCD * PLE_HIST * sizeof(float), stg.stream));
        }
        CHECK(cudaMemsetAsync(stg.vk_q, 0, (size_t) stg.n_qsa * KV_VRAM_RING * KVD, stg.stream));
        CHECK(cudaMemsetAsync(stg.vv_q, 0, (size_t) stg.n_qsa * KV_VRAM_RING * KVD, stg.stream));
        CHECK(cudaMemsetAsync(stg.vk_s, 0, (size_t) stg.n_qsa * KV_VRAM_RING * KV_SC_PER_CELL * sizeof(unsigned short), stg.stream));
        CHECK(cudaMemsetAsync(stg.vv_s, 0, (size_t) stg.n_qsa * KV_VRAM_RING * KV_SC_PER_CELL * sizeof(unsigned short), stg.stream));
        CHECK(cudaMemsetAsync(stg.idx_tail.p, 0, stg.idx_tail.n * sizeof(float), stg.stream));
        CHECK(cudaMemsetAsync(stg.idx_dead.p, 0, stg.idx_dead.n * sizeof(float), stg.stream));
        CHECK(cudaMemsetAsync(stg.idx_pooled.p, 0, stg.idx_pooled.n * sizeof(float), stg.stream));
        CHECK(cudaMemsetAsync(stg.dpos, 0, sizeof(int), stg.stream));
        CHECK(cudaStreamSynchronize(stg.stream));
        // NOTE: the Stage-A handshake ids (d_epoch / seq_base) are deliberately NOT reset here.
        // They must stay monotonic across slot reuse: if they restarted at 0, the previous window's
        // ready_seq values would alias the new window's ids, the host would consume a stale mailbox
        // (wrong T / n_cold) and the GPU would wait on a cpu_done_seq that was never produced.
    }
    S.ple_prev[0] = -1;
    S.ple_prev[1] = -1;
    S.win_toks.clear(); S.win_w = 1;
    if (S.mtp.enabled) { S.mtp.reset_kv(); S.mtp_cell0 = -1; S.mtp_next.clear(); }
}

// One synchronous row: feed `tok` at `pos`, run both stages, service cold experts, sample nothing.
// Used for the last prompt token and for the prefill short path.
static void run_one_row(Session& S, int tok, int pos, bool need_logits) {
    *S.h_pos = pos;
    stage_one_emb(S.h_emb, tok);
    // The final prompt token can itself be an image pad; v2 injects it in run_verify_window too.
    inject_img_emb(S, S.h_emb, pos, 1);
    ple_window(S, &tok, 1, true, S.h_ple);

    session_bind(stages[0], S, 0);
    S.base_seq[0] = stages[0].cold_seq;
    stages[0].record_forward(S.h_pos, S.h_emb, S.h_ple, 1, !pp2 && need_logits, false,
                             host_pack, &cpu_pool, S.want_top16);
    S.seq_base[0] = stages[0].seq_base;
    // Stage 1 must not start before stage 0's R row is final: every pp2 path waits on this event.
    CHECK(cudaEventRecord(S.ev[0], S.st[0]));

    if (pp2) {
        session_bind(stages[1], S, 1);
        CHECK(cudaSetDevice(stages[1].dev));
        CHECK(cudaStreamWaitEvent(S.st[1], S.ev[0], 0));
        CHECK(cudaMemcpyPeerAsync(stages[1].R.p, stages[1].dev, S.R[0].p, stages[0].dev,
                                  (size_t) HCD * sizeof(float), S.st[1]));
        S.base_seq[1] = stages[1].cold_seq;
        stages[1].record_forward(S.h_pos, S.h_emb, S.h_ple, 1, true, false,
                                 host_pack, &cpu_pool, S.want_top16);
        S.seq_base[1] = stages[1].seq_base;
        if (need_logits && !S.fast_greedy && !S.want_top16) {
            CHECK(cudaMemcpyAsync(S.h_logits, stages[1].hlogits.p, (size_t) NVOCAB * sizeof(float),
                                  cudaMemcpyDeviceToHost, S.st[1]));
        }
        CHECK(cudaEventRecord(S.ev[1], S.st[1]));
    } else {
        if (need_logits && !S.fast_greedy && !S.want_top16) {
            CHECK(cudaMemcpyAsync(S.h_logits, stages[0].hlogits.p, (size_t) NVOCAB * sizeof(float),
                                  cudaMemcpyDeviceToHost, S.st[0]));
        }
        CHECK(cudaEventRecord(S.ev[0], S.st[0]));
    }

    for (int si = 0; si < nstages; ++si) {
        session_bind(stages[si], S, si);
        stages[si].service_cold_layers(host_pack, &cpu_pool, S.base_seq[si], 1, false);
    }
    CHECK(cudaSetDevice(stages.back().dev));
    CHECK(cudaEventSynchronize(S.ev[pp2 ? 1 : 0]));
    for (int si = 0; si < nstages; ++si) {
        session_bind(stages[si], S, si);
        stages[si].promote_cold(host_pack, 1, true);
    }
}

// Tail prefill: process the last K prompt tokens as ONE window with run_head=true, so the drafter gets
// per-cell pre-head residuals (S.R_pre_head) to seed its KV ring. Advances persistent state exactly once
// over those K tokens. Samples nothing; the caller samples row K-1.
static void run_tail_prefill(Session& S, const int* ids, int nprompt, int K) {
    const int base = nprompt - K;
    *S.h_pos = base;
    for (int t = 0; t < K; ++t) stage_one_emb(S.h_emb + (size_t) t * NE, ids[base + t]);
    inject_img_emb(S, S.h_emb, base, K);
    ple_window(S, ids + base, K, true, S.h_ple);

    session_bind(stages[0], S, 0);
    S.base_seq[0] = stages[0].cold_seq;
    stages[0].record_forward(S.h_pos, S.h_emb, S.h_ple, K, !pp2, false, host_pack, &cpu_pool, S.want_top16);
    S.seq_base[0] = stages[0].seq_base;
    CHECK(cudaEventRecord(S.ev[0], S.st[0]));

    if (pp2) {
        session_bind(stages[1], S, 1);
        CHECK(cudaSetDevice(stages[1].dev));
        CHECK(cudaStreamWaitEvent(S.st[1], S.ev[0], 0));
        CHECK(cudaMemcpyPeerAsync(stages[1].R.p, stages[1].dev, S.R[0].p, stages[0].dev,
                                  (size_t) K * HCD * sizeof(float), S.st[1]));
        S.base_seq[1] = stages[1].cold_seq;
        stages[1].record_forward(S.h_pos, S.h_emb, S.h_ple, K, true, false, host_pack, &cpu_pool, S.want_top16);
        S.seq_base[1] = stages[1].seq_base;
        if (!S.fast_greedy && !S.want_top16) {
            CHECK(cudaMemcpyAsync(S.h_logits, stages[1].hlogits.p, (size_t) K * NVOCAB * sizeof(float),
                                  cudaMemcpyDeviceToHost, S.st[1]));
        }
        CHECK(cudaEventRecord(S.ev[1], S.st[1]));
    } else {
        if (!S.fast_greedy && !S.want_top16) {
            CHECK(cudaMemcpyAsync(S.h_logits, S.hlogits[0].p, (size_t) K * NVOCAB * sizeof(float),
                                  cudaMemcpyDeviceToHost, S.st[0]));
        }
        CHECK(cudaEventRecord(S.ev[0], S.st[0]));
    }

    for (int si = 0; si < nstages; ++si) {
        session_bind(stages[si], S, si);
        stages[si].service_cold_layers(host_pack, &cpu_pool, S.base_seq[si], K, false);
    }
    CHECK(cudaSetDevice(stages.back().dev));
    CHECK(cudaEventSynchronize(S.ev[pp2 ? 1 : 0]));
    for (int si = 0; si < nstages; ++si) {
        session_bind(stages[si], S, si);
        stages[si].promote_cold(host_pack, K, true);
    }
}

// Short-prompt prefill step: up to MAX_W rows through the ordinary layer path (no snapshots).
static void run_prefill_step(Session& S, const int* toks, int T, int pos) {
    wzy_trace("[pfstep] enter pos=%d T=%d base0=%u base1=%u\n", pos, T, S.base_seq[0], S.base_seq[1]);
    *S.h_pos = pos;
    for (int t = 0; t < T; ++t) stage_one_emb(S.h_emb + (size_t) t * NE, toks[t]);
    inject_img_emb(S, S.h_emb, pos, T);
    ple_window(S, toks, T, true, S.h_ple);

    session_bind(stages[0], S, 0);
    S.base_seq[0] = stages[0].cold_seq;
    stages[0].record_forward(S.h_pos, S.h_emb, S.h_ple, T, false, false, host_pack, &cpu_pool, S.want_top16);
    S.seq_base[0] = stages[0].seq_base;
    CHECK(cudaEventRecord(S.ev[0], S.st[0]));

    if (pp2) {
        session_bind(stages[1], S, 1);
        CHECK(cudaSetDevice(stages[1].dev));
        CHECK(cudaStreamWaitEvent(S.st[1], S.ev[0], 0));
        CHECK(cudaMemcpyPeerAsync(stages[1].R.p, stages[1].dev, S.R[0].p, stages[0].dev,
                                  (size_t) T * HCD * sizeof(float), S.st[1]));
        S.base_seq[1] = stages[1].cold_seq;
        stages[1].record_forward(S.h_pos, S.h_emb, S.h_ple, T, false, false,
                                 host_pack, &cpu_pool, S.want_top16);
        S.seq_base[1] = stages[1].seq_base;
        CHECK(cudaEventRecord(S.ev[1], S.st[1]));
    }

    for (int si = 0; si < nstages; ++si) {
        session_bind(stages[si], S, si);
        stages[si].service_cold_layers(host_pack, &cpu_pool, S.base_seq[si], T, false);
    }
    CHECK(cudaSetDevice(stages.back().dev));
    CHECK(cudaEventSynchronize(S.ev[pp2 ? 1 : 0]));
    for (int si = 0; si < nstages; ++si) {
        session_bind(stages[si], S, si);
        stages[si].promote_cold(host_pack, T, true);
    }
    wzy_trace("[pfstep] done pos=%d lookups=%lld hits=%lld\n", pos,
              (long long) stages[0].total_lookups + (long long) stages[1].total_lookups,
              (long long) stages[0].total_vram_hits + (long long) stages[1].total_vram_hits);
}

// Prefill [p_begin, p_end) with the Tensor-Core chunked path, dual-GPU pipeline overlapped.
static void run_prefill_range(Session& S, const int* all_ids, int nprompt, int p_begin, int p_end) {
    (void) nprompt;
    const int total_pf = p_end - p_begin;
    if (total_pf <= 0) return;
    wzy_trace("[pf] sess=%d range %d..%d total=%d\n", S.id, p_begin, p_end, total_pf);

    if (total_pf <= 192) {
        for (int p = p_begin; p < p_end;) {
            const int step_w = std::min((int) MAX_W, p_end - p);
            wzy_trace("[pf] step p=%d w=%d\n", p, step_w);
            run_prefill_step(S, all_ids + p, step_w, p);
            p += step_w;
        }
        wzy_trace("[pf] short-path done\n");
        return;
    }

    cpu_pool.set_sleep(true);
    struct ChunkSpan { int p; int B; };
    std::vector<ChunkSpan> chunks;
    int eff_chunk = prefill_chunk;
    if (pp2 && !explicit_pf_chunk && split_pf_chunks > 1 && total_pf >= 16384) {
        const int want_n = std::max(split_pf_chunks, (total_pf + prefill_chunk - 1) / prefill_chunk);
        eff_chunk = std::min(prefill_chunk, ((total_pf + want_n - 1) / want_n + 63) & ~63);
    }
    for (int p = p_begin; p < p_end; p += eff_chunk) chunks.push_back({p, std::min(eff_chunk, p_end - p)});

    std::thread s1_thread;
    std::atomic<bool> s1_p2p_queued{true};
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const int p = chunks[ci].p, B = chunks[ci].B;
        if (ci > 0) {
            CHECK(cudaSetDevice(stages[0].dev));
            CHECK(cudaEventSynchronize(pf_ctx[0].ev_in_copied));
        }
        stage_emb_ple_pf(S, all_ids, p, B, pf_ctx[0].h_emb_pf, pf_ctx[0].h_ple_pf);
        inject_img_emb(S, pf_ctx[0].h_emb_pf, p, B);

        CHECK(cudaSetDevice(stages[0].dev));
        if (ci > 0 && pp2) {
            CHECK(cudaEventSynchronize(ev_s0_done));
            while (!s1_p2p_queued.load(std::memory_order_acquire)) _mm_pause();
            CHECK(cudaStreamWaitEvent(stages[0].stream, ev_s1_rcopied, 0));
        }
        session_bind(stages[0], S, 0);
        float* R_s0 = pf_ctx[0].run_stage_prefill(stages[0], p, B, host_pack, nullptr);

        if (!pp2) {
            CHECK(cudaStreamSynchronize(stages[0].stream));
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
            session_bind(stages[1], S, 1);
            pf_ctx[1].run_stage_prefill(stages[1], p, B, host_pack, R_s0, ev_s1_rcopied, &s1_p2p_queued);
            CHECK(cudaStreamSynchronize(stages[1].stream));
        });
    }
    if (s1_thread.joinable()) s1_thread.join();
    CHECK(cudaSetDevice(stages[0].dev));
    CHECK(cudaStreamSynchronize(stages[0].stream));
    for (int si = 0; si < nstages; ++si) pf_ctx[si].sync_stats(stages[si]);
    cpu_pool.set_sleep(false);
}

// ---------------------------------------------------------------- sampling / emission
static bool is_stop_tok(const Session& S, int tok) {
    for (int s : S.cfg.stops) if (tok == s) return true;
    return false;
}

static int sample_next(Session& S) {
    int tok = 0;
    if (S.fast_greedy) {
        tok = S.h_greedy[0];
    } else if (S.want_top16) {
        verify_or_resample_top16(S.h_top16v, S.h_top16i, S.cfg, S.tokens, (size_t) S.prompt_len,
                                 -1, tok, rng);
    } else {
        verify_or_resample(S.h_logits, NVOCAB, S.cfg, S.tokens, -1, tok, rng);
    }
    return tok;
}

static void emit_tok(Session& S, int tok) {
    say("TOK %d %d\n", S.id, tok);
    ++S.generated;
}

static void emit_done(Session& S, const char* finish, double prompt_ms) {
    long long lk = 0, vh = 0, pr = 0;
    for (const auto& stg : stages) {
        lk += stg.total_lookups;
        vh += stg.total_vram_hits;
        pr += stg.total_promotions;
    }
    const double now_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const double decode_ms = (S.t_first > 0.0) ? (now_s - S.t_first) * 1000.0 : 0.0;
    say("DONE {\"req\":%d,\"generated\":%d,\"prompt_tokens\":%d,\"reused\":%d,"
        "\"prompt_ms\":%.2f,\"decode_ms\":%.2f,\"draft_n\":0,\"draft_accepted\":0,"
        "\"vram_hit\":%.4f,\"promoted\":%lld,\"restored_park\":0,\"parked_tokens\":0,"
        "\"active_tokens\":%d,\"finish\":\"%s\"}\n",
        S.id, S.generated, S.prompt_len, S.reused_tokens, prompt_ms, decode_ms,
        lk > 0 ? (double) vh / (double) lk : 0.0, pr, (int) S.tokens.size(), finish);
}

// ---------------------------------------------------------------- prefill / admission
struct PendingReq {
    int req = 0;
    std::vector<int> ids;
    GenCfg cfg;
    std::string emb_file;
    std::vector<int> emb_starts, emb_counts;
};

static void prefill_session(Session& S, const PendingReq& r) {
    const int nprompt = (int) r.ids.size();
    const auto t0 = std::chrono::steady_clock::now();

    // Full-prefix reuse on an idle slot: keep the resident state, prefill only the suffix.
    int reused = 0;
    if (!S.tokens.empty() && (int) S.tokens.size() <= nprompt - 1) {
        bool prefix = true;
        for (size_t k = 0; k < S.tokens.size(); ++k) {
            if (S.tokens[k] != r.ids[k]) { prefix = false; break; }
        }
        if (prefix) reused = (int) S.tokens.size();
    }
    if (reused == 0) {
        session_reset(S);
        S.tokens.clear();
        S.ple_prev[0] = -1;
        S.ple_prev[1] = -1;
    } else {
        S.ple_prev[0] = (reused >= 2) ? r.ids[reused - 2] : -1;
        S.ple_prev[1] = r.ids[reused - 1];
    }

    S.id = r.req;
    S.cfg = r.cfg;
    S.max_new = r.cfg.max_new;
    S.generated = 0;
    S.finished = false;
    S.cancelled = false;
    S.active = false;
    S.t_first = 0.0;
    S.tokens.assign(r.ids.begin(), r.ids.end());
    S.prompt_len = nprompt;
    S.reused_tokens = reused;
    S.pos = nprompt;

    const bool no_rep = (std::fabs(S.cfg.rep_pen - 1.0f) < REP_PEN_EPS);
    S.fast_greedy = no_rep && (S.cfg.temp <= 1e-5f);
    S.want_top16 = no_rep && !S.fast_greedy && (S.cfg.top_k > 0 && S.cfg.top_k <= 16);

    load_img_emb(S, r.emb_file, r.emb_starts, r.emb_counts);

    // MTP: reserve the last K prompt tokens for a tail window that yields drafter seed residuals.
    const int tailK = g_mtp_enabled ? std::min((int) MAX_W, std::max(1, nprompt - reused)) : 1;
    run_prefill_range(S, r.ids.data(), nprompt, reused, nprompt - tailK);
    if (nprompt - tailK - reused > 192) {
        for (int si = 0; si < nstages; ++si) pf_ctx[si].restore_borrowed(stages[si], host_pack);
        for (int si = 0; si < nstages; ++si) {
            CHECK(cudaSetDevice(stages[si].dev));
            CHECK(cudaStreamSynchronize(stages[si].stream));
        }
    }

    // Feed the last prompt token(s) and sample the first generated token.
    if (tailK > 1) run_tail_prefill(S, r.ids.data(), nprompt, tailK);
    else run_one_row(S, r.ids[nprompt - 1], nprompt - 1, true);

    const double pf_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0).count();
    const int pf_read = nprompt - reused;
    say("PREFILL {\"req\":%d,\"prompt_tokens\":%d,\"reused\":%d,\"read\":%d,"
        "\"prompt_ms\":%.2f,\"prompt_tps\":%.1f,\"restored_park\":0,\"parked_tokens\":0}\n",
        S.id, nprompt, reused, pf_read, pf_ms,
        pf_ms > 0 ? 1000.0 * pf_read / pf_ms : 0.0);

    S.img_emb.clear();
    S.img_start.clear();
    S.img_count.clear();

    int tok = (tailK > 1) ? sample_row(S, tailK - 1) : sample_next(S);
    if (g_mtp_enabled && !is_stop_tok(S, tok)) {
        const int base = nprompt - tailK;
        CHECK(cudaSetDevice(stages.back().dev));
        S.mtp.reset_kv();
        int floor = std::max(0, base);
        CHECK(cudaMemcpyAsync(S.mtp.d_kv_floor, &floor, 4, cudaMemcpyHostToDevice, S.mtp.stream));
        S.mtp_cell0 = base;
        S.mtp_next.clear();
        for (int j = 1; j < tailK; ++j) S.mtp_next.push_back(r.ids[base + j]);
        S.mtp_next.push_back(tok);
        CHECK(cudaStreamSynchronize(S.mtp.stream));
    }
    if (is_stop_tok(S, tok)) {
        emit_done(S, "stop", pf_ms);
        S.active = false;
        S.finished = true;
        return;
    }
    S.t_first = std::chrono::duration<double>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
    S.cur_tok = tok;
    S.active = true;
    emit_tok(S, tok);
    if (S.generated >= S.max_new) {
        emit_done(S, "length", pf_ms);
        S.active = false;
        S.finished = true;
    }
}

// ---------------------------------------------------------------- MTP helpers (batch)
// Sample the token at verify-window row `j` (greedy / top16 / full logits), mirroring sample_next.
static int sample_row(Session& S, int j) {
    int tok = 0;
    if (S.fast_greedy) {
        tok = S.h_greedy[j];
    } else if (S.want_top16) {
        verify_or_resample_top16(S.h_top16v + (size_t) j * 16, S.h_top16i + (size_t) j * 16,
                                 S.cfg, S.tokens, (size_t) S.prompt_len, -1, tok, rng);
    } else {
        verify_or_resample(S.h_logits + (size_t) j * NVOCAB, NVOCAB, S.cfg, S.tokens, -1, tok, rng);
    }
    return tok;
}

// Propose up to `max_drafts` tokens for session S. Catch-up feeds the confirmed cells whose pre-head
// residuals sit in S.R_pre_head[last] from the PREVIOUS round, then the captured step graph chains.
static void mtp_propose_session(Session& S, int max_drafts, std::vector<int>& drafts_out) {
    drafts_out.clear();
    if (!S.mtp.enabled || max_drafts <= 0 || S.mtp_next.empty()) return;
    const int last = nstages - 1;
    StageGpu& stg = stages[last];
    session_bind(stg, S, last);
    CHECK(cudaSetDevice(stg.dev));
    const int cell0 = S.mtp_cell0;
    const int n_cells = (int) S.mtp_next.size();
    if (n_cells <= 0) return;

    if (n_cells > 1) {   // append KV for cells cell0 .. cell0+n_cells-2
        const int kcells = n_cells - 1;
        *S.mtp.h_pos = cell0;
        float* emb_kv = S.mtp.h_emb_stage + NE;
        for (int j = 0; j < kcells; ++j) stage_one_emb(emb_kv + (size_t) j * NE, S.mtp_next[j]);
        CHECK(cudaMemcpyAsync(S.mtp.d_pos, S.mtp.h_pos, 4, cudaMemcpyHostToDevice, S.mtp.stream));
        CHECK(cudaMemcpyAsync(S.mtp.emb.p, emb_kv, (size_t) kcells * NE * 4, cudaMemcpyHostToDevice, S.mtp.stream));
        CHECK(cudaMemcpyAsync(S.mtp.Rin.p, S.R_pre_head[last].p, (size_t) kcells * HCD * 4,
                              cudaMemcpyDeviceToDevice, S.mtp.stream));
        S.mtp.run_front_kv(stg.cos_tab, stg.sin_tab, kcells);
    }

    const int last_cell = cell0 + n_cells - 1;
    *S.mtp.h_pos = last_cell;
    stage_one_emb(S.mtp.h_emb_stage, S.mtp_next[n_cells - 1]);
    CHECK(cudaMemcpyAsync(S.mtp.Rin.p, S.R_pre_head[last].p + (size_t) (n_cells - 1) * HCD,
                          (size_t) HCD * 4, cudaMemcpyDeviceToDevice, S.mtp.stream));
    CHECK(cudaGraphLaunch(S.mtp.step1_exec, S.mtp.stream));
    CHECK(cudaStreamSynchronize(S.mtp.stream));
    int d_tok = *S.mtp.h_out_tok;
    float d_prob = *S.mtp.h_out_prob;

    static const float spec_min_p = std::getenv("WZY_SPEC_MIN_P") ? (float) std::atof(std::getenv("WZY_SPEC_MIN_P")) : 0.30f;
    static const float spec_gate = std::getenv("WZY_SPEC_GATE") ? (float) std::atof(std::getenv("WZY_SPEC_GATE")) : 1.0f;
    if (d_prob < spec_min_p) return;
    if (d_tok == S.mtp_next[n_cells - 1] && d_prob < 0.85f) return;
    if (is_stop_tok(S, d_tok)) return;
    drafts_out.push_back(d_tok);
    float cum = d_prob;
    const int cap = std::min(g_spec_depth, max_drafts);
    for (int j = 1; j < cap; ++j) {
        const float explore_p = ((j == 1) ? std::min(0.34f, spec_min_p) : (j == 2) ? std::min(0.46f, spec_min_p)
                               : (j == 3) ? 0.65f : 0.78f) * spec_gate;
        const float min_cum = ((j <= 1) ? 0.0f : (j == 2) ? 0.24f : (j == 3) ? 0.36f : 0.48f) * spec_gate;
        if (d_prob < explore_p || cum < min_cum) break;
        if (last_cell + j >= ctx_max - 4) break;
        const int prev_d = d_tok;
        *S.mtp.h_pos = last_cell + j;
        stage_one_emb(S.mtp.h_emb_stage, d_tok);
        CHECK(cudaGraphLaunch(S.mtp.step1_exec, S.mtp.stream));
        CHECK(cudaStreamSynchronize(S.mtp.stream));
        d_tok = *S.mtp.h_out_tok;
        d_prob = *S.mtp.h_out_prob;
        if (is_stop_tok(S, d_tok) || d_tok == prev_d) break;
        if (drafts_out.size() >= 2 && d_tok == drafts_out[drafts_out.size() - 2]) break;
        const float keep_p = ((j == 1) ? std::min(0.36f, spec_min_p) : (j == 2) ? std::min(0.48f, spec_min_p)
                           : (j == 3) ? 0.62f : 0.74f) * spec_gate;
        if (d_prob < keep_p) break;
        drafts_out.push_back(d_tok);
        cum *= d_prob;
    }
}

// Seed the drafter after prefill: the first confirmed cell is the last prompt token, whose next token is
// the freshly sampled first generated token. We start with only that cell visible (floor = pos-1); the
// drafter appends it during the first propose and attends over the single cell.
static void seed_mtp_min(Session& S, int first_tok) {
    if (!S.mtp.enabled) return;
    const int last = nstages - 1;
    CHECK(cudaSetDevice(stages[last].dev));
    S.mtp.reset_kv();
    int floor = std::max(0, S.pos - 1);
    CHECK(cudaMemcpyAsync(S.mtp.d_kv_floor, &floor, 4, cudaMemcpyHostToDevice, S.mtp.stream));
    S.mtp_cell0 = S.pos - 1;
    S.mtp_next.clear();
    S.mtp_next.push_back(first_tok);
    CHECK(cudaStreamSynchronize(S.mtp.stream));
}

// ---------------------------------------------------------------- one concurrent decode round (MTP)
static void run_round_mtp(std::vector<int>& act) {
    const auto t_r0 = std::chrono::steady_clock::now();
    auto ms_since = [&](const std::chrono::steady_clock::time_point& t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    const int nact = (int) act.size();

    // Phase A: propose drafts. Reads the PREVIOUS round's R_pre_head on the last stage, so it must run
    // before any new forward is enqueued.
    std::vector<int> drafts;
    for (int i : act) {
        Session& S = sess[i];
        S.ple_pre[0] = S.ple_prev[0]; S.ple_pre[1] = S.ple_prev[1];
        const int rem = std::max(0, S.max_new - S.generated);
        const int max_drafts = std::min(g_spec_depth, std::max(0, rem - 1));
        mtp_propose_session(S, max_drafts, drafts);
        S.drafts_offered += (long long) drafts.size();
        S.win_toks.clear();
        S.win_toks.push_back(S.cur_tok);
        for (int d : drafts) S.win_toks.push_back(d);
        S.win_w = (int) S.win_toks.size();
    }
    const auto t_s0 = std::chrono::steady_clock::now();

    // Phase B: enqueue stage 0 (T = window width, snapshots on when W > 1)
    for (int i : act) {
        Session& S = sess[i];
        session_bind(stages[0], S, 0);
        *S.h_pos = S.pos;
        for (int t = 0; t < S.win_w; ++t) stage_one_emb(S.h_emb + (size_t) t * NE, S.win_toks[t]);
        ple_window(S, S.win_toks.data(), S.win_w, false, S.h_ple);
        S.base_seq[0] = stages[0].cold_seq;
        stages[0].record_forward(S.h_pos, S.h_emb, S.h_ple, S.win_w, !pp2, S.win_w > 1,
                                 host_pack, &cpu_pool, S.want_top16);
        S.seq_base[0] = stages[0].seq_base;
        CHECK(cudaEventRecord(S.ev[0], S.st[0]));
    }

    const auto t_s1 = std::chrono::steady_clock::now();
    // Phase C: enqueue stage 1 behind each session's stage-0 event.
    if (pp2) {
        for (int i : act) {
            Session& S = sess[i];
            session_bind(stages[1], S, 1);
            CHECK(cudaSetDevice(stages[1].dev));
            CHECK(cudaStreamWaitEvent(S.st[1], S.ev[0], 0));
            CHECK(cudaMemcpyPeerAsync(stages[1].R.p, stages[1].dev, S.R[0].p, stages[0].dev,
                                      (size_t) S.win_w * HCD * sizeof(float), S.st[1]));
            S.base_seq[1] = stages[1].cold_seq;
            stages[1].record_forward(S.h_pos, S.h_emb, S.h_ple, S.win_w, true, S.win_w > 1,
                                     host_pack, &cpu_pool, S.want_top16);
            S.seq_base[1] = stages[1].seq_base;
            if (!S.fast_greedy && !S.want_top16) {
                CHECK(cudaMemcpyAsync(S.h_logits, stages[1].hlogits.p, (size_t) S.win_w * NVOCAB * sizeof(float),
                                      cudaMemcpyDeviceToHost, S.st[1]));
            }
            CHECK(cudaEventRecord(S.ev[1], S.st[1]));
        }
    } else {
        for (int i : act) {
            Session& S = sess[i];
            if (!S.fast_greedy && !S.want_top16) {
                CHECK(cudaMemcpyAsync(S.h_logits, S.hlogits[0].p, (size_t) S.win_w * NVOCAB * sizeof(float),
                                      cudaMemcpyDeviceToHost, S.st[0]));
            }
            CHECK(cudaEventRecord(S.ev[0], S.st[0]));
        }
    }

    // Phase D: layer-major cold-expert service (per-session T is read from the mailbox).
    for (int si = 0; si < nstages; ++si) {
        StageGpu& stg = stages[si];
        ColdLayerReq* reqs[WZY_MAX_SESS];
        float* outs[WZY_MAX_SESS];
        uint32_t bases[WZY_MAX_SESS];
        int layers[WZY_MAX_SESS];
        for (int k = stg.l_begin; k < stg.l_end; ++k) {
            int m = 0;
            for (int j = 0; j < nact; ++j) {
                Session& S = sess[act[j]];
                reqs[m] = S.d_cold_req + k;
                outs[m] = S.h_cold_out[si][k];
                bases[m] = S.base_seq[si];
                layers[m] = k;
                ++m;
            }
            if (m > 0) stg.service_cold_layer_batched(layers, host_pack, &cpu_pool, m, reqs, outs, bases);
        }
    }

    const auto t_sv = std::chrono::steady_clock::now();
    // Phase E: wait, verify row-by-row, accept the matching prefix, commit state, advance positions.
    for (int i : act) {
        Session& S = sess[i];
        CHECK(cudaSetDevice(stages.back().dev));
        CHECK(cudaEventSynchronize(S.ev[pp2 ? 1 : 0]));

        const int base_pos = S.pos;
        const int W = S.win_w;
        S.tokens.push_back(S.cur_tok);
        int acc_rows = 1;
        int bonus = 0;
        bool done = false;
        for (int j = 0; j < W; ++j) {
            const int sampled = sample_row(S, j);
            if (j + 1 < W && sampled == S.win_toks[j + 1]) {
                const int tk = S.win_toks[j + 1];
                S.tokens.push_back(tk);
                ++acc_rows;
                emit_tok(S, tk);
                if (is_stop_tok(S, tk)) { bonus = tk; done = true; break; }
                if (S.generated >= S.max_new) { bonus = tk; done = true; break; }
            } else {
                bonus = sampled;
                break;
            }
        }
        if (!done) {
            if (is_stop_tok(S, bonus)) {
                done = true;
            } else {
                emit_tok(S, bonus);
                if (S.generated >= S.max_new) done = true;
            }
        }

        if (W > 1) {
            for (int si = 0; si < nstages; ++si) {
                session_bind(stages[si], S, si);
                stages[si].commit_window_state(acc_rows - 1, base_pos + acc_rows - 1);
            }
        }
        // PLE history advances by the accepted prefix only.
        if (acc_rows >= 2) { S.ple_prev[0] = S.win_toks[acc_rows - 2]; S.ple_prev[1] = S.win_toks[acc_rows - 1]; }
        else { S.ple_prev[0] = S.ple_pre[1]; S.ple_prev[1] = S.win_toks[0]; }

        S.drafts_accepted += (long long) (acc_rows - 1);
        S.mtp_cell0 = base_pos;
        S.mtp_next.clear();
        for (int j = 1; j < acc_rows; ++j) S.mtp_next.push_back(S.win_toks[j]);
        S.mtp_next.push_back(bonus);
        S.pos += acc_rows;
        S.cur_tok = bonus;

        if (done) {
            emit_done(S, is_stop_tok(S, bonus) ? "stop" : "length", 0.0);
            S.active = false;
            S.finished = true;
            S.last_used = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now().time_since_epoch()).count();
        } else if (S.pos >= ctx_max - 8) {
            emit_done(S, "length", 0.0);
            S.active = false;
            S.finished = true;
            S.last_used = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now().time_since_epoch()).count();
        }
    }

    const auto t_wait = std::chrono::steady_clock::now();
    for (int si = 0; si < nstages; ++si) {
        session_bind(stages[si], sess[act[0]], si);
        stages[si].promote_cold(host_pack, 1, true);
        CHECK(cudaSetDevice(stages[si].dev));
        CHECK(cudaDeviceSynchronize());
    }
    wzy_trace("[round-mtp] done act=%zu | enq0=%.1f enq1=%.1f serve=%.1f (pool=%.1f calls=%d) wait=%.1f total=%.1f ms\n",
              act.size(), ms_since(t_r0), ms_since(t_s0), ms_since(t_s1),
              stages[0].g_svc_pool_ms + stages[1].g_svc_pool_ms,
              stages[0].g_svc_pool_ms + stages[1].g_svc_pool_ms,
              stages[0].g_svc_calls + stages[1].g_svc_calls,
              ms_since(t_wait), ms_since(t_r0));
    stages[0].g_dbg_miss = stages[1].g_dbg_miss = 0;
    stages[0].g_dbg_grp = stages[1].g_dbg_grp = 0;
}

// ---------------------------------------------------------------- one concurrent decode round
static void run_round(std::vector<int>& act) {
    const auto t_r0 = std::chrono::steady_clock::now();
    auto ms_since = [&](const std::chrono::steady_clock::time_point& t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    wzy_trace("[round] enter act=%zu seq0=[%u,%u,%u,%u] seq1=[%u,%u,%u,%u]\n", act.size(),
              sess[0].seq_base[0], sess[1].seq_base[0], sess[2].seq_base[0], sess[3].seq_base[0],
              sess[0].seq_base[1], sess[1].seq_base[1], sess[2].seq_base[1], sess[3].seq_base[1]);
    // 1. Enqueue stage 0 for every session on its own stream.
    for (int i : act) {
        Session& S = sess[i];
        session_bind(stages[0], S, 0);
        *S.h_pos = S.pos;
        stage_one_emb(S.h_emb, S.cur_tok);
        ple_window(S, &S.cur_tok, 1, true, S.h_ple);
        S.base_seq[0] = stages[0].cold_seq;
        stages[0].record_forward(S.h_pos, S.h_emb, S.h_ple, 1, !pp2, false,
                                 host_pack, &cpu_pool, S.want_top16);
        S.seq_base[0] = stages[0].seq_base;
        CHECK(cudaEventRecord(S.ev[0], S.st[0]));
    }

    const auto t_s0 = std::chrono::steady_clock::now();
    // 2. Enqueue stage 1 behind each session's stage-0 event.
    if (pp2) {
        for (int i : act) {
            Session& S = sess[i];
            session_bind(stages[1], S, 1);
            CHECK(cudaSetDevice(stages[1].dev));
            CHECK(cudaStreamWaitEvent(S.st[1], S.ev[0], 0));
            CHECK(cudaMemcpyPeerAsync(stages[1].R.p, stages[1].dev, S.R[0].p, stages[0].dev,
                                      (size_t) HCD * sizeof(float), S.st[1]));
            S.base_seq[1] = stages[1].cold_seq;
            stages[1].record_forward(S.h_pos, S.h_emb, S.h_ple, 1, true, false,
                                     host_pack, &cpu_pool, S.want_top16);
            S.seq_base[1] = stages[1].seq_base;
            if (!S.fast_greedy && !S.want_top16) {
                CHECK(cudaMemcpyAsync(S.h_logits, stages[1].hlogits.p, (size_t) NVOCAB * sizeof(float),
                                      cudaMemcpyDeviceToHost, S.st[1]));
            }
            CHECK(cudaEventRecord(S.ev[1], S.st[1]));
        }
    } else {
        for (int i : act) {
            Session& S = sess[i];
            if (!S.fast_greedy && !S.want_top16) {
                CHECK(cudaMemcpyAsync(S.h_logits, S.hlogits[0].p, (size_t) NVOCAB * sizeof(float),
                                      cudaMemcpyDeviceToHost, S.st[0]));
            }
            CHECK(cudaEventRecord(S.ev[0], S.st[0]));
        }
    }

    const auto t_s1 = std::chrono::steady_clock::now();
    // 3. Feed the shared AVX2 pool. Serving sessions in order is deliberate: the pool is the
    //    bottleneck, so total CPU work is the same either way; what matters is that GPU work for all
    //    sessions was already enqueued, so a slow session does not stall the others' kernels.
    // LAYER-MAJOR servicing: every session's layer L is served before anyone's layer L+1.
    // Session-major (the old order) drains session 0 end-to-end while sessions 1..3 sit blocked on
    // their layer-0 handshake, so the GPU never sees more than one stream of real work: 4 "concurrent"
    // sessions then cost ~4x a single stream instead of overlapping. Layer-major keeps all four
    // streams advancing together, which is what makes the concurrency real.
    // LAYER-MAJOR, ONE POOL JOB PER LAYER: all sessions' layer L mailboxes are merged into a single
    // AVX2 job, so one barrier serves every session and all misses run in parallel. Serving sessions
    // one at a time (the previous shape) serialised the pool and left 15 of 17 workers idle.
    // SESSION-STAGGERED pipeline: session j is served j layers behind session 0. All four streams
    // still advance together (that is what makes the concurrency real), but they no longer sit on the
    // SAME layer: while session 0 blocks on its layer-L cold experts, sessions 1..3 still have already
    // served layers to run on the GPU, so pool work and GPU work overlap instead of alternating.
    static const int stagger = std::getenv("WZY_STAGGER") ? std::max(0, std::atoi(std::getenv("WZY_STAGGER"))) : 1;
    // WZY_BATCH_SERVICE=1 (default): per-session layer-major order (11-25 baseline; one pool job per
    // session-layer via service_one_cold_layer) -- each session's ack is written as soon as its own
    // job finishes, so its GPU stream resumes while the host serves the next session (34.2 tok/s at
    // 4x64, graph off). 0: merged single job per layer-step (ColdLayerReqBig); waiting for all
    // sessions before one job + acking them together leaves the GPU idle during pool compute
    // (measured 27.0 tok/s at 4x64, graph off). Default was flipped to the faster order.
    static const int svc_legacy = std::getenv("WZY_BATCH_SERVICE")
                                      ? (std::atoi(std::getenv("WZY_BATCH_SERVICE")) != 0) : 1;
    const int nact = (int) act.size();
    if (svc_legacy) {
        for (int si = 0; si < nstages; ++si) {
            StageGpu& stg = stages[si];
            for (int l = stg.l_begin; l < stg.l_end; ++l) {
                for (int j = 0; j < nact; ++j) {
                    Session& S = sess[act[j]];
                    session_bind(stg, S, si);
                    stg.service_one_cold_layer(l, host_pack, &cpu_pool, S.base_seq[si], 1, false);
                }
            }
        }
    } else {
    for (int si = 0; si < nstages; ++si) {
        StageGpu& stg = stages[si];
        ColdLayerReq* reqs[WZY_MAX_SESS];
        float* outs[WZY_MAX_SESS];
        uint32_t bases[WZY_MAX_SESS];
        int layers[WZY_MAX_SESS];
        for (int k = stg.l_begin; k < stg.l_end + (nact - 1) * stagger; ++k) {
            int m = 0;
            for (int j = 0; j < nact; ++j) {
                const int l = k - j * stagger;
                if (l < stg.l_begin || l >= stg.l_end) continue;
                Session& S = sess[act[j]];
                reqs[m] = S.d_cold_req + l;
                outs[m] = S.h_cold_out[si][l];
                bases[m] = S.base_seq[si];
                layers[m] = l;
                ++m;
            }
            if (m > 0) stg.service_cold_layer_batched(layers, host_pack, &cpu_pool, m, reqs, outs, bases);
        }
    }
    }

    const auto t_sv = std::chrono::steady_clock::now();
    wzy_trace("[round] enqueued+served act=%zu lookups=%lld hits=%lld\n", act.size(),
              (long long) stages[0].total_lookups + (long long) stages[1].total_lookups,
              (long long) stages[0].total_vram_hits + (long long) stages[1].total_vram_hits);
    // 4. Wait, sample, emit.
    for (int i : act) {
        Session& S = sess[i];
        CHECK(cudaSetDevice(stages.back().dev));
        CHECK(cudaEventSynchronize(S.ev[pp2 ? 1 : 0]));

        S.tokens.push_back(S.cur_tok);
        ++S.pos;

        int tok = sample_next(S);
        if (is_stop_tok(S, tok)) {
            emit_done(S, "stop", 0.0);
            S.active = false;
            S.finished = true;
            S.last_used = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now().time_since_epoch()).count();
            continue;
        }
        S.cur_tok = tok;
        emit_tok(S, tok);
        if (S.generated >= S.max_new) {
            emit_done(S, "length", 0.0);
            S.active = false;
            S.finished = true;
            S.last_used = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now().time_since_epoch()).count();
        } else if (S.pos >= ctx_max - 8) {
            emit_done(S, "length", 0.0);
            S.active = false;
            S.finished = true;
            S.last_used = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now().time_since_epoch()).count();
        }
    }

    const auto t_wait = std::chrono::steady_clock::now();
    // 5. Promote once, after every session's kernels are done: a promotion rewrites a VRAM expert
    //    slot, which must never happen while another session is reading it.
    for (int si = 0; si < nstages; ++si) {
        session_bind(stages[si], sess[act[0]], si);
        stages[si].promote_cold(host_pack, 1, true);
        // Promotion rewrites shared state (d_lut, expert blobs) on one session's stream. Every other
        // session's stream must observe the new LUT before its next record_forward, so drain the device
        // once here. All streams are already idle, so this is a bookkeeping sync, not a stall.
        CHECK(cudaSetDevice(stages[si].dev));
        CHECK(cudaDeviceSynchronize());
    }
    wzy_trace("[round] miss=%lld grp=%lld\n", stages[0].g_dbg_miss + stages[1].g_dbg_miss,
              stages[0].g_dbg_grp + stages[1].g_dbg_grp);
    stages[0].g_dbg_miss = stages[1].g_dbg_miss = 0;
    stages[0].g_dbg_grp = stages[1].g_dbg_grp = 0;
    wzy_trace("[round] done act=%zu | enq0=%.1f enq1=%.1f serve=%.1f (spin=%.1f pool=%.1f calls=%d) wait=%.1f promote=%.1f total=%.1f ms\n",
              act.size(), ms_since(t_r0), ms_since(t_s0), ms_since(t_s1),
              stages[0].g_svc_spin_ms + stages[1].g_svc_spin_ms,
              stages[0].g_svc_pool_ms + stages[1].g_svc_pool_ms,
              stages[0].g_svc_calls + stages[1].g_svc_calls,
              ms_since(t_wait), ms_since(t_r0));
    for (auto& stg : stages) { stg.g_svc_spin_ms = 0.0; stg.g_svc_pool_ms = 0.0; stg.g_svc_calls = 0; }
}

// ---------------------------------------------------------------- admission
static int pick_slot(const PendingReq& r) {
    int best = -1;
    size_t best_len = 0;
    for (int i = 0; i < nsess; ++i) {
        Session& S = sess[i];
        if (S.active || S.tokens.empty()) continue;
        if (S.tokens.size() > r.ids.size() - 1) continue;
        bool prefix = true;
        for (size_t k = 0; k < S.tokens.size(); ++k) {
            if (S.tokens[k] != r.ids[k]) { prefix = false; break; }
        }
        if (prefix && S.tokens.size() > best_len) {
            best_len = S.tokens.size();
            best = i;
        }
    }
    if (best >= 0) return best;
    int lru = -1;
    long long stamp = LLONG_MAX;
    for (int i = 0; i < nsess; ++i) {
        if (!sess[i].active && sess[i].last_used < stamp) {
            stamp = sess[i].last_used;
            lru = i;
        }
    }
    return lru;
}

// ---------------------------------------------------------------- boot
int main() {
    const auto t_boot0 = std::chrono::steady_clock::now();
    int ndev = 0;
    CHECK(cudaGetDeviceCount(&ndev));
    pp2 = (ndev >= 2) && (std::getenv("WZY_SINGLE") == nullptr);
    nstages = pp2 ? 2 : 1;
    const int split_layer = pp2 ? (std::getenv("WZY_SPLIT") ? std::atoi(std::getenv("WZY_SPLIT")) : 25) : 48;

    // This engine is launch-bound (measured: ~90 ms of host enqueue per 4-session round, ~3000 kernel
    // launches). Graph replay here is per session, which makes it always correct, so it is on by default;
    // WZY_GRAPH_STAGE0: "1" enables CUDA graph replay. Measured A/B on 4x64 (2026-12-21):
    // graph ON costs ~3.3 tok/s in the multi-session engine (merged 23.7 vs 27.0, legacy 27.5 vs 34.2,
    // same build) -> default OFF here. The single-stream engine keeps its own default (unset = off).
    if (std::getenv("WZY_GRAPH_STAGE0") == nullptr) setenv("WZY_GRAPH_STAGE0", "0", 1);
    if (std::getenv("WZY_GRAPH_MAXW") == nullptr) setenv("WZY_GRAPH_MAXW", "4", 1);
    ctx_max = std::getenv("WZY_CTX") ? std::atoi(std::getenv("WZY_CTX")) : KV_VRAM_RING;
    if (ctx_max > KV_VRAM_RING) {
        std::fprintf(stderr,
                     "[wzy-batch] WZY_CTX=%d exceeds the VRAM KV ring (%d). The batch engine has no host "
                     "KV mirror; run long-context traffic on wzy_pp2_engine instead.\n",
                     ctx_max, KV_VRAM_RING);
        return 2;
    }
    const bool explicit_chunk = (std::getenv("WZY_PREFILL_CHUNK") != nullptr);
    explicit_pf_chunk = explicit_chunk;
    prefill_chunk = std::min(PF_MAX, explicit_chunk ? std::atoi(std::getenv("WZY_PREFILL_CHUNK")) : 25600);
    split_pf_chunks = std::getenv("WZY_SPLIT_PF_CHUNKS") ? std::max(1, std::atoi(std::getenv("WZY_SPLIT_PF_CHUNKS"))) : 2;

    int b_env = std::getenv("WZY_BATCH") ? std::atoi(std::getenv("WZY_BATCH")) : 2;
    b_env = std::max(1, std::min(WZY_MAX_SESS, b_env));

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

    stages.resize(nstages);
    if (pp2) {
        init_stage_weights_and_state(stages[0], 0, 0, split_layer, ctx_max, g, h_cos, h_sin);
        init_stage_weights_and_state(stages[1], 1, split_layer, 48, ctx_max, g, h_cos, h_sin);
    } else {
        init_stage_weights_and_state(stages[0], 0, 0, 48, ctx_max, g, h_cos, h_sin);
    }

    // Free buffers that only the speculative / single-stream paths use BEFORE sizing the expert
    // cache: the GDN snapshots alone are ~450 MiB per stage, and `idx_pooled` is ~200 MiB; both are
    // replaced by per-session state here, so handing that VRAM to the expert cache is free hit rate.
    for (int si = 0; si < nstages; ++si) {
        StageGpu& stg = stages[si];
        CHECK(cudaSetDevice(stg.dev));
        if (stg.ssm_snaps.p) { cudaFree(stg.ssm_snaps.p); stg.ssm_snaps.p = nullptr; }
        if (stg.conv_snaps.p) { cudaFree(stg.conv_snaps.p); stg.conv_snaps.p = nullptr; }
        if (stg.ple_snaps.p) { cudaFree(stg.ple_snaps.p); stg.ple_snaps.p = nullptr; }
        if (stg.idx_tail_snaps.p) { cudaFree(stg.idx_tail_snaps.p); stg.idx_tail_snaps.p = nullptr; }
        if (stg.idx_dead_snaps.p) { cudaFree(stg.idx_dead_snaps.p); stg.idx_dead_snaps.p = nullptr; }
        if (stg.idx_pool_snaps.p) { cudaFree(stg.idx_pool_snaps.p); stg.idx_pool_snaps.p = nullptr; }
        if (stg.idx_pooled.p) { cudaFree(stg.idx_pooled.p); stg.idx_pooled.p = nullptr; }
        cudaGetLastError();
    }

    // Sessions are allocated FIRST and the expert cache takes what remains. The old order sized the
    // experts from an estimate of session VRAM and left only a fragmented ~700 MiB tail, so the
    // second/third session failed to allocate even when the estimate said it fit.
    {
        size_t free0 = 0, total0 = 0, free1 = 0, total1 = 0;
        CHECK(cudaSetDevice(stages[0].dev));
        CHECK(cudaMemGetInfo(&free0, &total0));
        if (nstages > 1) {
            CHECK(cudaSetDevice(stages[1].dev));
            CHECK(cudaMemGetInfo(&free1, &total1));
        } else {
            free1 = free0;
        }
        const int snap_env = std::getenv("WZY_SPEC_DEPTH") ? std::atoi(std::getenv("WZY_SPEC_DEPTH")) : 0;
        g_spec_depth = std::max(0, std::min(MAX_W - 1, snap_env));
        g_mtp_enabled = (g_spec_depth > 0) && (std::getenv("WZY_MTP") == nullptr || std::atoi(std::getenv("WZY_MTP")) != 0);
        if (!g_mtp_enabled) g_spec_depth = 0;
        const int snap_rows = (g_spec_depth > 0) ? (g_spec_depth + 1) : 0;   // W = 1 + drafts; kernel writes snapshot[0..W-1]
        const size_t per0 = session_vram_bytes(stages[0], ctx_max, snap_rows);
        const size_t per1 = session_vram_bytes(stages[nstages - 1], ctx_max, snap_rows);
        const size_t min_expert_mib = std::getenv("WZY_MIN_EXPERT_MIB")
                                          ? (size_t) std::atol(std::getenv("WZY_MIN_EXPERT_MIB")) : 8192;
        const size_t min_expert = min_expert_mib << 20;
        const size_t room0 = free0 > min_expert ? free0 - min_expert : 0;
        const size_t room1 = free1 > min_expert ? free1 - min_expert : 0;
        int fit = (int) std::min((size_t) WZY_MAX_SESS, std::min(room0 / per0, room1 / per1));
        if (fit < b_env) {
            std::fprintf(stderr, "[wzy-batch] WZY_BATCH=%d clamped to %d by free VRAM (%.0f / %.0f MiB, per %.0f MiB)\n",
                         b_env, fit, free0 / 1048576.0, free1 / 1048576.0, (double) per0 / 1048576.0);
            b_env = fit;
        }
        if (b_env < 1) {
            std::fprintf(stderr, "[wzy-batch] not enough VRAM for a single session; lower WZY_CTX\n");
            return 2;
        }
        nsess = b_env;
        std::fprintf(stderr, "[wzy-batch] %d session(s), ~%.0f MiB/stage each; experts take the rest\n",
                     nsess, (double) per0 / 1048576.0);
        for (int i = 0; i < nsess; ++i) {
            sess[i].snap_rows = snap_rows;
            for (int si = 0; si < nstages; ++si) session_alloc(stages[si], sess[i], si, ctx_max);
            sess[i].last_used = 0;
            size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
            CHECK(cudaSetDevice(stages[0].dev));
            CHECK(cudaMemGetInfo(&f0, &t0));
            if (nstages > 1) {
                CHECK(cudaSetDevice(stages[1].dev));
                CHECK(cudaMemGetInfo(&f1, &t1));
            }
            std::fprintf(stderr, "[wzy-batch] session slot %d allocated (free %.0f / %.0f MiB)\n",
                         i, f0 / 1048576.0, nstages > 1 ? f1 / 1048576.0 : f0 / 1048576.0);
        }
        if (std::getenv("WZY_LEAVE_MIB") == nullptr) setenv("WZY_LEAVE_MIB", "0", 1);   // experts take what remains after the sessions
    }

    // MTP drafter: load the SHARED weights once on the last stage's GPU, then give each session its own
    // KV ring + scratch + captured step graph. Done BEFORE the expert cache is sized so this VRAM is
    // reserved instead of stolen from the resident expert slots.
    if (g_mtp_enabled) {
        std::string mtp_dir = std::string(KD) + "/mtp";
        std::string dv_path = mtp_dir + "/draft_vocab_han.bin";
        { std::ifstream dvf(dv_path); if (!dvf.good()) dv_path = mtp_dir + "/draft_vocab.bin"; }
        if (!mtp0.init(stages.back().dev, g, mtp_dir, dv_path, stages.back().stream)) {
            std::fprintf(stderr, "[wzy-batch] MTP init failed; disabling MTP\n");
            g_mtp_enabled = false; g_spec_depth = 0;
            for (int i = 0; i < nsess; ++i) sess[i].snap_rows = 0;
        } else {
            const int last = nstages - 1;
            for (int i = 0; i < nsess; ++i) {
                Session& S = sess[i];
                S.mtp.share_weights_from(mtp0);
                S.mtp.alloc_state(S.st[last], MAX_W + 1);
                CHECK(cudaSetDevice(stages[last].dev));
                S.mtp.capture_step1(stages[last].cos_tab, stages[last].sin_tab);
                S.mtp_cell0 = -1;
            }
            std::fprintf(stderr, "[wzy-batch] MTP on: depth=%d (W<=%d), %d session drafters on GPU%d\n",
                         g_spec_depth, g_spec_depth + 1, nsess, stages.back().dev);
        }
    }

    for (int si = 0; si < nstages; ++si) alloc_stage_expert_vram(stages[si]);
    wzy_trace("[boot] expert VRAM slots allocated\n");

    // Expert pack: mmap, pre-fault, pin as mapped host memory (read-only source of cold experts).
    const std::string exp_path = std::string(KD) + "/pack/experts.bin";
    const int efd = ::open(exp_path.c_str(), O_RDONLY);
    if (efd < 0) {
        std::fprintf(stderr, "cannot open %s\n", exp_path.c_str());
        return 2;
    }
    struct stat est{};
    fstat(efd, &est);
    const size_t exp_sz = (size_t) est.st_size;
    // Expert pack staging. MEASURED on this box (2x2080Ti, 94 GiB DDR4): streaming one 2.76 MB expert
    // blob out of the *file* mapping runs at 1.2 GB/s single-threaded -- 4 KB pages, TLB thrash -- while
    // the identical bytes in a MADV_HUGEPAGE anonymous buffer run at 13 GB/s (8 threads: 21 GB/s either
    // way). The CPU pool touches only 1-2 blobs per layer, so that single-thread latency IS the decode
    // bottleneck (measured 0.9 ms/layer before, 0.2 ms after). We therefore copy the pack into THP-backed
    // anonymous memory once at boot and pin that. WZY_PACK_MMAP=1 restores the old file mapping for A/B.
    uint8_t* hp = nullptr;
    if (std::getenv("WZY_PACK_MMAP") != nullptr) {
        hp = (uint8_t*) mmap(nullptr, exp_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE, efd, 0);
    } else {
        hp = (uint8_t*) mmap(nullptr, exp_sz, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (hp != MAP_FAILED) {
            madvise(hp, exp_sz, MADV_HUGEPAGE);
            std::fprintf(stderr, "[wzy-batch] Staging %.2f GiB expert pack into huge-page memory across 16 threads...\n",
                         exp_sz / 1073741824.0);
            const int nth = 16;
            std::vector<std::thread> workers;
            const size_t stride = ((exp_sz / nth) + 4095) & ~(size_t) 4095;
            for (int tid = 0; tid < nth; ++tid) {
                workers.emplace_back([&, tid]() {
                    const size_t b0 = (size_t) tid * stride;
                    const size_t b1 = std::min(exp_sz, b0 + stride);
                    size_t off = b0;
                    while (off < b1) {
                        const size_t n = std::min((size_t) (32u << 20), b1 - off);
                        const ssize_t r = pread(efd, hp + off, n, (off_t) off);
                        if (r <= 0) break;
                        off += (size_t) r;
                    }
                });
            }
            for (auto& th : workers) th.join();
            posix_fadvise(efd, 0, 0, POSIX_FADV_DONTNEED);   // drop the page cache copy we just consumed
        }
    }
    ::close(efd);
    if (hp == MAP_FAILED) {
        std::fprintf(stderr, "expert pack staging failed\n");
        return 2;
    }
    host_pack = hp;
    {
        const size_t CHUNK = (size_t) 256 * PER;
        if (cudaHostRegister(hp, exp_sz, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            cudaGetLastError();
            for (size_t off = 0; off < exp_sz; off += CHUNK) {
                const size_t len = std::min(CHUNK, exp_sz - off);
                cudaHostRegister(hp + off, len, cudaHostRegisterPortable | cudaHostRegisterMapped);
                cudaGetLastError();
            }
        }
    }
    wzy_trace("[boot] host pack pre-faulted & pinned\n");
    for (int si = 0; si < nstages; ++si) {
        CHECK(cudaSetDevice(stages[si].dev));
        void* dp = nullptr;
        CHECK(cudaHostGetDevicePointer(&dp, hp, 0));
        stages[si].d_pack = (uint8_t*) dp;
    }

    // Prefill VRAM expert slots from the CJK profile (fallback: base profile).
    std::string prof_path = std::getenv("WZY_PROFILE") ? std::getenv("WZY_PROFILE") : "data/expert-profile-cjk.bin";
    if (!std::ifstream(prof_path)) prof_path = "expert-profile-cjk.bin";
    if (!std::ifstream(prof_path)) prof_path = "/home/liaoyang/wzy-flash-serve/expert-profile-cjk.bin";
    const bool using_cjk = (bool) std::ifstream(prof_path);
    if (!using_cjk) {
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
            for (int e = 0; e < NEXP; ++e) ranked.emplace_back(l, e);
        prior_ranked = ranked;
        for (int si = 0; si < nstages; ++si) {
            StageGpu& stg = stages[si];
            CHECK(cudaSetDevice(stg.dev));
            int filled = 0;
            for (const auto& pr : ranked) {
                if (filled >= stg.cap) break;
                const int l = pr.first, e = pr.second;
                if (l < stg.l_begin || l >= stg.l_end) continue;
                const int gkey = l * NEXP + e;
                if (stg.h_lut[gkey] >= 0) continue;
                const int vslot = filled++;
                stg.h_lut[gkey] = vslot;
                stg.h_lut_pinned[gkey] = vslot;
                if (vslot >= stg.static_cap) stg.ring_owner[vslot - stg.static_cap] = gkey;
                CHECK(cudaMemcpyAsync(stg.xblobs + (size_t) vslot * PER, hp + (size_t) gkey * PER,
                                      PER, cudaMemcpyHostToDevice, stg.stream));
            }
            if (using_cjk && stg.h_adapt_ref != nullptr && stg.adapt_cap > 0) {
                std::memset(stg.h_adapt_ref, 1, (size_t) stg.adapt_cap);
            }
            CHECK(cudaMemcpyAsync(stg.d_lut, stg.h_lut.data(), 48 * NEXP * 4, cudaMemcpyHostToDevice, stg.stream));
            CHECK(cudaStreamSynchronize(stg.stream));
            std::fprintf(stderr, "[wzy-batch] GPU%d prefilled %d VRAM expert slots (profile=%s)\n",
                         stg.dev, filled, prof_path.c_str());
        }
    }

    wzy_trace("[boot] expert VRAM prefilled\n");
    // P4b: three-tier residency manager (WZY_COLD_TIER=1; default off = no-op).
    for (int si = 0; si < nstages; ++si) stages[si].tier_init(hp, exp_path.c_str());
    pf_ctx.resize(nstages);
    for (int si = 0; si < nstages; ++si) pf_ctx[si].init(stages[si]);

    // Token embedding (BF16 mmap preferred, GGUF Q8 fallback).
    {
        const TDesc* te = g.find("token_embd.weight");
        g_q_emb = g.at(te);
        g_emb_nb = NE / 32;
        const int bfd = ::open((std::string(KD) + "/token-embd-bf16.gguf").c_str(), O_RDONLY);
        if (bfd >= 0) {
            struct stat bst{};
            if (fstat(bfd, &bst) == 0 && (size_t) bst.st_size >= 256 + (size_t) NVOCAB * NE * 2) {
                uint8_t* em = (uint8_t*) mmap(nullptr, (size_t) bst.st_size, PROT_READ, MAP_PRIVATE, bfd, 0);
                if (em != MAP_FAILED && std::memcmp(em, "GGUF", 4) == 0) {
                    madvise(em, (size_t) bst.st_size, MADV_WILLNEED);
                    volatile uint8_t sink = 0;
                    for (size_t off = 0; off < (size_t) bst.st_size; off += 4096) sink ^= em[off];
                    (void) sink;
                    g_bf_emb = (const uint16_t*) (em + 256);
                }
            }
            ::close(bfd);
        }
    }

    if (!plesrc.open((std::string(KD) + "/ple-fp8.gguf").c_str())) {
        std::fprintf(stderr, "cannot map ple-fp8.gguf\n");
        return 2;
    }

    const int cpu_nth = std::getenv("WZY_CPU_THREADS") ? std::max(1, std::atoi(std::getenv("WZY_CPU_THREADS"))) : 12;
    cpu_pool.init(cpu_nth);

    // Free buffers that only the speculative / single-session paths use, to make room for sessions.
    // (Already released right after weight init; this is the idempotent guard.)


    if (pp2) {
        CHECK(cudaSetDevice(stages[0].dev));
        CHECK(cudaEventCreateWithFlags(&ev_s0_done, cudaEventDisableTiming));
        CHECK(cudaSetDevice(stages[1].dev));
        CHECK(cudaEventCreateWithFlags(&ev_s1_rcopied, cudaEventDisableTiming));
    }

    std::signal(SIGUSR1, on_sigusr1_cancel);

    for (int si = 0; si < nstages; ++si) stages[si].alloc_cold_big();
    wzy_trace("[boot] weights loaded, cpu_pool init done, warmup begin\n");
    // Warm-up: one dummy row through both stages primes the expert cache and the CUDA context.
    {
        Session& S = sess[0];
        session_bind(stages[0], S, 0);
        int d = 760;
        *S.h_pos = 0;
        stage_one_emb(S.h_emb, d);
        ple_window(S, &d, 1, false, S.h_ple);
        S.base_seq[0] = stages[0].cold_seq;
        stages[0].record_forward(S.h_pos, S.h_emb, S.h_ple, 1, false, false, host_pack, &cpu_pool);
        sess[0].seq_base[0] = stages[0].seq_base;
        CHECK(cudaEventRecord(S.ev[0], S.st[0]));
        if (pp2) {
            session_bind(stages[1], S, 1);
            CHECK(cudaSetDevice(stages[1].dev));
            CHECK(cudaStreamWaitEvent(S.st[1], S.ev[0], 0));
            CHECK(cudaMemcpyPeerAsync(stages[1].R.p, stages[1].dev, S.R[0].p, stages[0].dev,
                                      (size_t) HCD * sizeof(float), S.st[1]));
            S.base_seq[1] = stages[1].cold_seq;
            stages[1].record_forward(S.h_pos, S.h_emb, S.h_ple, 1, false, false, host_pack, &cpu_pool);
            sess[0].seq_base[1] = stages[1].seq_base;
            CHECK(cudaEventRecord(S.ev[1], S.st[1]));
        }
        for (int si = 0; si < nstages; ++si) {
            session_bind(stages[si], S, si);
            stages[si].service_cold_layers(host_pack, &cpu_pool, S.base_seq[si], 1, false);
        }
        CHECK(cudaSetDevice(stages.back().dev));
        CHECK(cudaEventSynchronize(S.ev[pp2 ? 1 : 0]));
        wzy_trace("[boot] warmup forward done, resetting sessions\n");
        session_reset(S);
        for (auto& stg : stages) {
            stg.total_lookups = 0;
            stg.total_vram_hits = 0;
            stg.total_promotions = 0;
        }
    }

    wzy_trace("[boot] warmup complete, emitting READY\n");
    int total_vram_slots = 0;
    for (const auto& stg : stages) total_vram_slots += stg.cap;
    const double boot_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_boot0).count();
    say("READY {\"engine\":\"wzy-batch-v1\",\"gpus\":%d,\"split\":%d,\"vram_slots\":%d,"
        "\"mtp\":false,\"ctx_max\":%d,\"boot_s\":%.2f,\"sessions\":%d}\n",
        nstages, split_layer, total_vram_slots, ctx_max, boot_s, nsess);
    // ---------------------------------------------------------------- scheduler
    std::deque<PendingReq> pending;
    std::deque<int> cancels;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> quit{false};

    std::thread reader([&]() {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            if (line == "PING") {
                say("PONG\n");
                continue;
            }
            if (line == "QUIT" || line == "EXIT") {
                quit.store(true);
                cv.notify_all();
                break;
            }
            if (line.rfind("CANCEL ", 0) == 0) {
                const int rid = std::atoi(line.c_str() + 7);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    cancels.push_back(rid);
                }
                cv.notify_all();
                continue;
            }
            if (line[0] != '{') continue;

            PendingReq r;
            r.req = (int) parse_json_num(line, "\"req\"", 0);
            parse_json_ints(line, "\"ids\"", r.ids);
            if (r.ids.empty()) continue;
            std::vector<int> stops;
            parse_json_ints(line, "\"stop\"", stops);
            if (!stops.empty()) r.cfg.stops = stops;
            r.cfg.max_new = (int) parse_json_num(line, "\"max_tokens\"", 512);
            r.cfg.temp = (float) parse_json_num(line, "\"temperature\"", 0.3);
            r.cfg.top_p = (float) parse_json_num(line, "\"top_p\"", 0.75);
            r.cfg.top_k = (int) parse_json_num(line, "\"top_k\"", 15);
            r.cfg.min_p = (float) parse_json_num(line, "\"min_p\"", 0.02);
            r.cfg.rep_pen = (float) parse_json_num(line, "\"repetition_penalty\"", 1.0);
            parse_json_str(line, "\"emb_file\"", r.emb_file);
            if (!r.emb_file.empty()) {
                parse_json_ints(line, "\"emb_starts\"", r.emb_starts);
                parse_json_ints(line, "\"emb_counts\"", r.emb_counts);
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                pending.push_back(std::move(r));
            }
            cv.notify_all();
        }
        quit.store(true);
        cv.notify_all();
    });

    while (!quit.load()) {
        // Cancellation requests: mark the matching session or drop a queued request.
        {
            std::lock_guard<std::mutex> lk(mu);
            for (int rid : cancels) {
                for (int i = 0; i < nsess; ++i) {
                    if (sess[i].active && sess[i].id == rid) sess[i].cancelled = true;
                }
                for (auto it = pending.begin(); it != pending.end();) {
                    if (it->req == rid) it = pending.erase(it);
                    else ++it;
                }
            }
            cancels.clear();
        }
        if (g_cancel_req) {
            g_cancel_req = 0;
            for (int i = 0; i < nsess; ++i) if (sess[i].active) sess[i].cancelled = true;
        }

        // Admit as many queued requests as slots allow. Prefill is blocking: it uses the shared
        // prefill scratch and borrows VRAM expert slots, so it must run with all streams idle.
        while (true) {
            PendingReq r;
            int slot = -1;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (pending.empty()) break;
                slot = pick_slot(pending.front());
                if (slot < 0) break;
                r = pending.front();
                pending.pop_front();
            }
            prefill_session(sess[slot], r);
            sess[slot].last_used = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch()).count();
        }

        std::vector<int> act;
        for (int i = 0; i < nsess; ++i) {
            Session& S = sess[i];
            if (!S.active) continue;
            if (S.cancelled) {
                emit_done(S, "cancelled", 0.0);
                S.active = false;
                S.finished = true;
                S.last_used = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch()).count();
                continue;
            }
            act.push_back(i);
        }
        if (act.empty()) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, std::chrono::milliseconds(50));
            continue;
        }
        if (g_mtp_enabled) run_round_mtp(act);
        else run_round(act);
    }

    reader.join();
    for (const auto& stg : stages) {
        if (stg.tier_on)
            std::fprintf(stderr, "[tier] dev=%d loads=%lld evicts=%lld fastpaths=%lld vram=%d pool=%d disk=%d%c",
                         stg.dev, stg.tier_loads, stg.tier_evicts, stg.tier_fastpaths,
                         stg.tier_res.count(wzy_tier::T_VRAM), stg.tier_res.count(wzy_tier::T_POOL),
                         stg.tier_res.count(wzy_tier::T_DISK), (char) 10);
    }
    return 0;
}
