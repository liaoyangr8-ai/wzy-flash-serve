#pragma once
// wzy_cold_tier.cuh -- P4: three-tier expert residency + cold-mailbox protocol (host-side core).
//
// Maps the master's §7 design (deepseek-v41-gb10-full-optimization-summary.md, lines 249-320)
// onto this engine's existing two-tier reality:
//
//   master §7 concept          ->  this engine today                ->  this header (P4a)
//   ------------------------       -------------------------------      ----------------------
//   cold_res[40][384] tri-state    h_lut[gkey] >= 0 ? VRAM : cold      ColdResTable (T_VRAM /
//   (2=hot RAM, 1=pool, 0=disk)    (binary, no disk tier, no LRU)       T_POOL / T_DISK + clock)
//   ptr_table[l][m][e] per-matrix  NVFP4 single blob per expert;        PtrView (stable per-gkey
//   GPU addresses                  CPU pool reads host_pack+gkey*PER    host blob address; tier 0
//                                  (d_pack is already a ptr table)      stays in d_lut/d_xblobs)
//   ColdMailbox (GPU check <->     d_cold_req ready_seq/cpu_done_seq    ColdMailbox (same seq
//   CPU disk-read thread)          handshake, CpuMoePool::run           formula, page-in flavor)
//   LRU + same-layer pin rule      none (static_cap + adapt ring,       LruPicker (pins never
//   (never evict what you use)     ring_owner only at profile load)     evicted; oldest first)
//
// Machine reality (192.168.2.100, 2026-12-21): 94 GiB RAM (53 avail) fits the whole 63.3 GiB
// experts.bin pack, so T_DISK never fires by default here; the disk tier exists for smaller-RAM
// machines, multi-model hosts, and *bounded-latency* control (explicit page-in instead of random
// mmap faults). NVMe is 97% full (7.2 GiB free), so any disk swap pool must stay small. The whole
// component is additive: nothing includes it yet (P4b wires it behind WZY_COLD_TIER, default off,
// so behavior is bit-identical when off).
//
// Host-only by construction: no CUDA, no threads, no I/O -- unit-testable with plain g++
// (tools/cold_tier_smoke.cpp). Seq formula mirrors ColdLayerReq: seq = epoch + lay_off + 1.

#include "wzy_shapes.cuh"
#include <cstdint>
#include <cstring>

#ifndef WZY_TIER_MAX_LAYERS
#define WZY_TIER_MAX_LAYERS 48   // sized to profile.layers.n_layers (Flash-Next: 48)
#endif

namespace wzy_tier {

// Tri-state residency (master §7.2 cold_res), one entry per gkey = layer * WZY_NEXP + expert.
enum TierState : uint8_t {
    T_DISK = 0,   // evicted: bytes live only in experts.bin (mmap page-in on demand)
    T_POOL = 1,   // swap pool: resident in the pinned host pack (UVA, host_pack + gkey*WZY_PER)
    T_VRAM = 2,   // hot: resident in a VRAM slot (h_lut[gkey] >= 0)
};

constexpr int kMaxLayers = WZY_TIER_MAX_LAYERS;
constexpr int kMaxGKeys = kMaxLayers * WZY_NEXP;
constexpr int kMaxColdGroups = WZY_MAX_W * WZY_TOPK;   // mirrors MAX_COLD_GROUPS (80)

// ColdResTable: the single source of truth for residency + LRU clock.
struct ColdResTable {
    uint8_t  res[kMaxGKeys];      // TierState per gkey
    uint32_t clock[kMaxGKeys];    // monotonic access stamp; 0 = never touched / evicted
    uint32_t now = 0;             // bumped by touch(); wraps to 1 (never reuses 0)

    // lut[gkey] >= 0 -> T_VRAM (VRAM slot), else T_POOL (pack-resident). Clocks start at 0.
    void init_from_lut(const int* lut, int n_gkeys = kMaxGKeys) {
        const int n = n_gkeys < kMaxGKeys ? n_gkeys : kMaxGKeys;
        for (int g = 0; g < n; ++g) {
            res[g] = (lut[g] >= 0) ? T_VRAM : T_POOL;
            clock[g] = 0;
        }
        now = 0;
    }

    uint8_t get(int gkey) const { return res[gkey]; }

    // Refresh the LRU stamp. Never changes residency (page-in is the caller's job, then page_in()).
    void touch(int gkey) {
        if (++now == 0) now = 1;
        clock[gkey] = now;
    }

    // Evict: T_POOL/T_VRAM -> T_DISK. The caller must have flushed/published device pointers first.
    void evict(int gkey) {
        res[gkey] = T_DISK;
        clock[gkey] = 0;
    }

    // Page-in completed (caller read the bytes into a swap-pool slot): T_DISK -> T_POOL.
    void page_in(int gkey) {
        res[gkey] = T_POOL;
        touch(gkey);
    }

    // Tier 0 transitions driven by StageGpu::promote_cold (adapt-ring promotion / eviction).
    void promote_to_vram(int gkey) {
        res[gkey] = T_VRAM;
        touch(gkey);
    }
    // A ring occupant was evicted: the expert drops back to the cold set. The caller picks the target
    // tier (T_DISK for disk-designated experts, T_POOL for pack-resident ones).
    void demote_to(int gkey, uint8_t st) {
        res[gkey] = st;
        clock[gkey] = 0;
    }

    int count(uint8_t state) const {
        int n = 0;
        for (int g = 0; g < kMaxGKeys; ++g) n += (res[g] == state);
        return n;
    }
};

// PtrView: the generalized ptr_table -- one stable host address per (layer, expert) blob.
// Tier 0 (VRAM) addresses stay on device (d_lut -> xblobs slot * WZY_PER); this view covers the
// host tiers, which is what CpuMoePool actually dereferences (cur_pack + gkey * PER).
struct PtrView {
    const uint8_t* pack_base = nullptr;   // host_pack (cudaHostRegister'ed, UVA)

    const uint8_t* blob(int gkey) const { return pack_base + (size_t) gkey * WZY_PER; }
    uint8_t tier_of(int gkey, const ColdResTable& t) const { return t.get(gkey); }
};

// LruPicker: victim selection with the same-layer pin iron rule (master §7.3): the CPU must never
// evict an expert that is about to be used this layer, so every gkey in `pins` is untouchable.
// `candidates` is the caller's evictable set (typically the adapt-ring occupants); T_VRAM gkeys are
// refused defensively (VRAM slots belong to static_cap/adapt-ring logic, not this picker).
struct LruPicker {
    // Picks up to `want` victims, oldest clock first (ties: smaller gkey first, deterministic).
    // Returns the number picked (may be < want when candidates run out; caller then falls back).
    static int pick(const ColdResTable& t,
                    const int* candidates, int n_cand,
                    const int* pins, int n_pins,
                    const int* avoid, int n_avoid,
                    int want, int* out_victims) {
        if (want <= 0 || out_victims == nullptr) return 0;
        if (want > kMaxColdGroups) want = kMaxColdGroups;
        // Bounded selection: keep the `want` oldest eligible clocks in a SMALL SORTED array
        // (kept_g[0..kept) ascending by (clock, gkey)); a better candidate inserts in place and
        // the current maximum (kept_c[want-1]) is shifted out. Sorted invariant => O(want) insert.
        int kept_g[kMaxColdGroups];
        uint32_t kept_c[kMaxColdGroups];
        int kept = 0;
        for (int i = 0; i < n_cand; ++i) {
            const int g = candidates[i];
            if (t.get(g) != T_POOL) continue;
            bool skip = false;
            for (int p = 0; p < n_pins; ++p) skip |= (pins[p] == g);
            if (!skip) for (int a = 0; a < n_avoid; ++a) skip |= (avoid[a] == g);
            if (skip) continue;
            const uint32_t c = t.clock[g];
            const bool better = (kept < want)
                || (c < kept_c[want - 1] || (c == kept_c[want - 1] && g < kept_g[want - 1]));
            if (!better) continue;
            int j = (kept < want) ? kept++ : want - 1;
            while (j > 0 && (kept_c[j - 1] > c || (kept_c[j - 1] == c && kept_g[j - 1] > g))) {
                kept_c[j] = kept_c[j - 1]; kept_g[j] = kept_g[j - 1]; --j;
            }
            kept_c[j] = c; kept_g[j] = g;   // when kept == want, the shift overwrote the max: dropped
        }
        for (int i = 0; i < kept; ++i) out_victims[i] = kept_g[i];
        return kept;
    }
};

// ColdMailbox: per-layer GPU<->CPU page-in handshake, mirroring ColdLayerReq's seq protocol.
// GPU side (P4b kernel, UVA-mapped): fill n_miss/miss_gkey, __threadfence_system, publish
// ready_seq = epoch + lay_off + 1. CPU side (page-in thread): wait ready_seq, page the missed
// blobs in, update d_lut/ptrs, publish_ack. GPU wait kernel spins on ack_seq -- or exits in one
// L2 cycle when n_miss == 0 (zero-wakeup fast path: the GPU never writes the mailbox at all).
struct alignas(64) ColdMailbox {
    volatile uint32_t ready_seq = 0;   // GPU -> CPU: miss list is visible
    volatile uint32_t ack_seq = 0;     // CPU -> GPU: page-in + ptr publish done
    volatile int n_miss = 0;
    int miss_gkey[kMaxColdGroups];

    // Host-side classification: of the selected gkeys, which are T_DISK (need page-in)?
    // Deduplicated. Returns n_miss; out_miss receives them. n_miss == 0 -> fast path: the caller
    // must NOT write ready_seq and the GPU wait kernel exits without touching the mailbox.
    static int classify(const ColdResTable& t, const int* gkeys, int n, int* out_miss, int cap = kMaxColdGroups) {
        int n_miss = 0;
        for (int i = 0; i < n; ++i) {
            const int g = gkeys[i];
            if (t.get(g) != T_DISK) continue;
            bool dup = false;
            for (int k = 0; k < n_miss; ++k) dup |= (out_miss[k] == g);
            if (dup) continue;
            if (n_miss >= cap) break;
            out_miss[n_miss++] = g;
        }
        return n_miss;
    }

    // Bounded spin for the ack (host test: small max_spins; production P4b: spin until ack).
    bool wait_ack(uint32_t seq, uint64_t max_spins = ~0ULL) const {
        uint64_t spins = 0;
        while (ack_seq != seq) {
            if (spins++ >= max_spins) return false;
        }
        return true;
    }

    void publish_ack(uint32_t seq) { ack_seq = seq; }
};

} // namespace wzy_tier