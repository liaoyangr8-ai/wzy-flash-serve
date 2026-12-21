#pragma once
// wzy_shapes.cuh -- Compile-time model shapes (P1b: profile-driven kernels).
//
// Every MoE shape constant used by wzy_kernels_v2.cuh is a -D-overridable macro here; the default
// column is Qwen3.8-Flash-Next (the primary refactoring target). One source tree can therefore
// build for more than one model:
//
//   Qwen3.8-Flash-Next (default, no flags needed):
//     nvcc ... src/wzy_engine_v2.cu
//   Qwen4-35B-A3B:
//     nvcc -DWZY_NE=2048 -DWZY_NEXP=256 -DWZY_TOPK=8 -DWZY_NFF=512 -DWZY_QH=16 -DWZY_VH=32 \
//          -DWZY_PER=... -DWZY_NVOCAAB... src/wzy_engine_v2.cu
//
// Shapes stay COMPILE-TIME on purpose: device code needs constexpr (static __shared__ arrays,
// unrolled loop bounds, template instantiations). Making them runtime would need templates or
// indirection everywhere -- that is P4 scope. What P1b buys instead:
//   - one place to look at / change every shape (was scattered in kernels_v2.cuh:8-19);
//   - model_profile.cuh::validate_profile_shapes() cross-checks the ACTIVE profile (WZY_PROFILE
//     env var) against these compiled constants at startup, so a profile that disagrees with the
//     binary aborts with a clear message instead of silently misreading weights;
//   - build.sh can grow a MODEL= switch that maps profiles to -D flag sets.
//
// Derived constants (QD, GQ, GU_ROW, ...) are computed here so every consumer sees the same math.

// ---- embedding / hidden --------------------------------------------------------------
#ifndef WZY_NE
#define WZY_NE 2560                 // hidden dim (embedding row width)
#endif
#ifndef WZY_HC
#define WZY_HC 4                    // head count of the hidden compress path
#endif
#ifndef WZY_HCLR
#define WZY_HCLR 320                // hidden-compress low-rank
#endif

// ---- attention -----------------------------------------------------------------------
#ifndef WZY_QH
#define WZY_QH 24                   // query heads
#endif
#ifndef WZY_KVH
#define WZY_KVH 2                   // kv heads (GQA)
#endif
#ifndef WZY_HD
#define WZY_HD 256                  // head dim
#endif
#ifndef WZY_NROT
#define WZY_NROT 64                 // partial RoPE width (rot 64 of 256)
#endif

// ---- GDN (gated delta net) -----------------------------------------------------------
#ifndef WZY_GH
#define WZY_GH 16
#endif
#ifndef WZY_VH
#define WZY_VH 48                   // value heads (Qwen4: 32)
#endif
#ifndef WZY_ST
#define WZY_ST 128                  // state tile
#endif

// ---- MoE -----------------------------------------------------------------------------
#ifndef WZY_NFF
#define WZY_NFF 640                 // expert FF intermediate dim (Qwen4: 512)
#endif
#ifndef WZY_NEXP
#define WZY_NEXP 512                // expert count (Qwen4: 256)
#endif
#ifndef WZY_TOPK
#define WZY_TOPK 10                 // routed experts per token (Qwen4: 8)
#endif
#ifndef WZY_PER
#define WZY_PER 2764816             // one NVFP4 expert blob, bytes (~2.76 MB)
#endif

// ---- vocab / routing indices ----------------------------------------------------------
#ifndef WZY_NVOCAB
#define WZY_NVOCAB 248320
#endif
#ifndef WZY_IDX_DIM
#define WZY_IDX_DIM 128
#endif
#ifndef WZY_IDX_HEADS
#define WZY_IDX_HEADS 4
#endif
#ifndef WZY_IDX_BLK
#define WZY_IDX_BLK 4
#endif
#ifndef WZY_IDX_TOPK
#define WZY_IDX_TOPK 2048
#endif

// ---- decode window / MTP ---------------------------------------------------------------
#ifndef WZY_MAX_W
#define WZY_MAX_W 8                 // max verify window tokens (1 + 7 drafts)
#endif

// ---- PLE (Flash-Next only; Qwen4 has none -- its profile flags has_ple=false) ---------
#ifndef WZY_PLE_HEAD
#define WZY_PLE_HEAD 160
#endif
#ifndef WZY_PLE_HEADS
#define WZY_PLE_HEADS 16
#endif
#ifndef WZY_PLE_NG
#define WZY_PLE_NG 3
#endif
#ifndef WZY_PLE_HPN
#define WZY_PLE_HPN 8
#endif
#ifndef WZY_PLE_KERN
#define WZY_PLE_KERN 4
#endif
#ifndef WZY_PLE_EOS
#define WZY_PLE_EOS 248044
#endif

// ---- derived (do not override) ---------------------------------------------------------
#define WZY_QD   (WZY_QH * WZY_HD)
#define WZY_KVD  (WZY_KVH * WZY_HD)
#define WZY_GQ   (WZY_GH * WZY_ST)
#define WZY_GV   (WZY_VH * WZY_ST)
#define WZY_QKV  (2 * WZY_GQ + WZY_GV)
#define WZY_HCD  (WZY_HC * WZY_NE)
#define WZY_GU_ROW (WZY_NE / 64 * 36)
#define WZY_D_ROW  (WZY_NFF / 64 * 36)
#define WZY_PLE_HIST ((WZY_PLE_KERN - 1) * WZY_PLE_NG)