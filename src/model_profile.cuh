#pragma once
// model_profile.cuh -- Elastic model profile: config-driven multi-model skeleton (P1).
//
// Flash-Next shapes mirror wzy_kernels_v2.cuh:8-19 (compile-time constants stay there for now;
// P1b migrates them). This file is the runtime-configurable source of truth for layer patterns
// and model topology. The kernel constants (NE/NFF/TOPK/...) are NOT read from here yet --
// they remain compile-time for sm_75 perf. P1b will make them profile-driven.
//
// Design refs:
//   - vLLM platforms/interface.py: capability query + feature flags per platform
//   - SGLang attention_registry.py: phase-split backend selection
//   - Blueprint §2.1 (wzy-elastic-refactor-blueprint-20261221.md)

#include <cstdlib>
#include <functional>
#include <string>

struct LayerPlan {
    int n_layers;
    std::function<bool(int)> is_qsa;     // Qwen3.8-Flash-Next: (l%4)==3 -> 12 QSA layers
    std::function<bool(int)> is_gdn;     // complement: 36 GDN layers
    std::function<bool(int)> is_dflash;  // draft feature-capture layers for MTP/DFlash2
};

struct ModelProfile {
    std::string name;
    // Topology (mirrors kernels_v2.cuh compile-time constants; P1b migrates those)
    int ne, nexp, topk, max_w, nvocab, nff;
    int qh, kvh, hd, nrot;               // partial RoPE 64/256
    int gdn_gh, gdn_vh, gdn_st, gdn_conv;
    bool has_ple, has_mtp, has_vision;
    LayerPlan layers;
};

// Qwen3.8-Flash-Next: the primary refactoring target.
// 48 layers, 512 experts top-10, 36 GDN + 12 QSA (l%4==3), experts 63.3 GiB
// (VRAM resident 13,181 slots ~33.5 GiB = 53.6% -> needs CPU/disk cold tier).
// Shapes from wzy_kernels_v2.cuh:8-19.
inline const ModelProfile& flash_next_profile() {
    static const ModelProfile p{
        "qwen3.8-flash-next",
        2560, 512, 10, 8, 248320, 640,       // ne, nexp, topk, max_w, nvocab, nff
        24, 2, 256, 64,                       // qh, kvh, hd, nrot
        16, 48, 128, 4,                       // gdn_gh, gdn_vh, gdn_st, gdn_conv
        true, true, true,                     // has_ple, has_mtp, has_vision
        { 48,
          [](int l) { return (l % 4) == 3; },                         // is_qsa
          [](int l) { return (l % 4) != 3; },                         // is_gdn
          [](int l) { return l==5||l==15||l==25||l==35||l==45; }     // is_dflash
        }
    };
    return p;
}

// Qwen4-35B-A3B (Qwen3.6-35B-A3B): the config-driven multi-model validation case.
// 40 layers, 256 experts top-8, 30 GDN + 10 QSA (l%4==3), experts 18.4 GiB (all fit VRAM,
// no disk tier needed -- exercises the profile-switch path, not the cold-expert path).
// Shapes verified from HuggingFace Qwen/Qwen3.6-35B-A3B-FP8 config.json (2026-12-21).
// GDN nearly identical to Flash-Next except gdn_vh=32 (Flash-Next: 48).
// Attention: QH=16 (Flash-Next: 24), KVH=2, HD=256, partial RoPE 64/256 (same).
// No PLE (Flash-Next has 16-head 3-gram). MTP 1-layer (Flash-Next: Q2_0 512-expert head).
inline const ModelProfile& qwen4_profile() {
    static const ModelProfile p{
        "qwen4-35b-a3b",
        2048, 256, 8, 8, 248320, 512,         // ne, nexp, topk, max_w, nvocab, nff
        16, 2, 256, 64,                        // qh, kvh, hd, nrot
        16, 32, 128, 4,                        // gdn_gh, gdn_vh, gdn_st, gdn_conv
        false, true, true,                     // has_ple, has_mtp, has_vision
        { 40,
          [](int l) { return (l % 4) == 3; },                         // is_qsa: 10 layers
          [](int l) { return (l % 4) != 3; },                         // is_gdn: 30 layers
          [](int l) { return l==5||l==15||l==25||l==35; }            // is_dflash: TODO verify
        }
    };
    return p;
}

// Active profile selector (P2: config-driven multi-model).
// WZY_PROFILE env var selects the model profile; default is Flash-Next (primary target).
// Set WZY_PROFILE=qwen4-35b-a3b to run the Qwen4 validation case.
inline const ModelProfile& active_profile() {
    static const ModelProfile& p = []{
        const char* env = std::getenv("WZY_PROFILE");
        if (env && std::string(env) == "qwen4-35b-a3b")
            return qwen4_profile();
        return flash_next_profile();
    }();
    return p;
}