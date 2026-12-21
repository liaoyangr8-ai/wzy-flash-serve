#pragma once
// kernel_registry.cuh -- P3: the decode forward's phase map, in one place.
//
// record_forward (wzy_stage_v2.cuh) is a thin orchestrator: preamble (graph replay/capture,
// H2D, embedding/PLE upload) -> per layer {rf_ple_layer, rf_attention_half, rf_ffn_half,
// rf_service_step} -> rf_tail -> graph close. Each phase is one fixed kernel pipeline; the
// bodies are the pre-split inline code verbatim, so this refactor is behavior-identical.
//
// Stream order inside a layer is the contract -- do not reorder across phases:
//   1. rf_ple_layer      PLE n-gram injection into R (layer 1 only; skipped when !has_ple)
//   2. rf_attention_half hyper-connection read-in (folds previous FFN output), DFlash2 feature
//                        tap, then GDN (conv+ssm) or QSA (rope+int8 KV+sparse attn) attention
//   3. rf_ffn_half       hyper-connection write+read, dual-width quantize, fused router (F1),
//                        shared expert + routed experts (CPU-pool grouped or plain vec/group),
//                        combine, width-invariance probe
//   4. rf_service_step   cold-expert servicing: inline (previous layer), peer-GPU drain, self drain
// After the last layer, rf_tail: epoch bump for the next window, trailing gr_write, head
// (argmax/top16), final cold drain. record_forward then closes the CUDA graph capture.
//
// RfCtx is the per-call context the phases share; pending_bo/pending_inj carry the previous
// layer's FFN output across iterations (folded by the next gr_read_fused).

#include <cstdint>

struct StageGpu;     // forward owner of the phases (wzy_stage_v2.cuh)
struct CpuMoePool;   // CPU expert pool (wzy_cpu_moe.cuh)

struct RfCtx {
    int  T = 0;                       // verify window width (1..MAX_W)
    bool save_snaps = false;          // speculative verify: write per-step snapshots
    int  snap_offset = 0;
    const int* h_pos = nullptr;       // window start position (host)
    const int* rope_pos = nullptr;    // per-row logical RoPE positions (tree verify); nullptr = linear
    const unsigned int* d_wmask = nullptr;
    const int* par_use = nullptr;
    bool use_cpu_pool = false;
    const uint8_t* host_pack = nullptr;
    CpuMoePool* cpu_pool = nullptr;
    uint32_t base_seq = 0;            // handshake epoch base of this window
    uint32_t tp_base = 0;             // TP2 lockstep sequence base (record_forward entry)
    bool tp_ar = false;               // TP2 lockstep all-reduce active for this pass (off during warmup)
    bool cold_inline = true;
    bool inline_service = false;
    StageGpu* peer_s0 = nullptr;      // peer GPU stage (TP2 cold drain)
    uint32_t peer_base = 0;
    int* peer_l0 = nullptr;
    int* self_l = nullptr;
    bool run_head = false;
    bool want_top16 = false;
    const float* pending_bo = nullptr;   // previous layer's FFN output awaiting fold-in
    const float* pending_inj = nullptr;
};