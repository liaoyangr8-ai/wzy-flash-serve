// cold_tier_smoke.cpp -- P4a host-only smoke test for src/wzy_cold_tier.cuh.
//
// No GPU, no threads, no I/O: deterministic checks of ColdResTable transitions, LruPicker's
// same-layer pin iron rule, ColdMailbox's seq protocol + zero-wakeup fast path, PtrView offsets.
// Build (host g++, repo root):
//   g++ -std=c++17 -O2 -Isrc tools/cold_tier_smoke.cpp -o /tmp/cold_tier_smoke && /tmp/cold_tier_smoke
// Exit code 0 = all scenarios pass.
#include "wzy_cold_tier.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace wzy_tier;

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static void scenario_init_from_lut() {
    // lut: slot>=0 -> T_VRAM, else T_POOL. Use a small synthetic prefix.
    std::vector<int> lut(kMaxGKeys, -1);
    lut[0] = 3; lut[1] = 7; lut[2] = -1; lut[3] = 0;   // layer 0: experts 0,1,3 hot; 2 cold
    lut[WZY_NEXP + 5] = 12;                            // layer 1: expert 5 hot
    ColdResTable t;
    t.init_from_lut(lut.data());
    CHECK(t.count(T_VRAM) == 4, "T_VRAM count = %d, want 4", t.count(T_VRAM));
    CHECK(t.count(T_POOL) == kMaxGKeys - 4, "T_POOL count = %d, want %d",
          t.count(T_POOL), kMaxGKeys - 4);
    CHECK(t.count(T_DISK) == 0, "T_DISK must start empty");
    CHECK(t.get(0) == T_VRAM && t.get(2) == T_POOL && t.get(WZY_NEXP + 5) == T_VRAM,
          "per-gkey init wrong");
    CHECK(t.now == 0, "clock base must be 0 after init");
    std::printf("[ok] init_from_lut\n");
}

static void scenario_transitions() {
    ColdResTable t;
    std::vector<int> lut(kMaxGKeys, -1);
    t.init_from_lut(lut.data());
    const int g = 42;
    CHECK(t.get(g) == T_POOL, "precondition");

    t.touch(g);
    CHECK(t.clock[g] == 1 && t.now == 1, "first touch stamps 1");
    t.touch(g);
    CHECK(t.clock[g] == 2, "second touch stamps 2 (monotonic)");

    t.evict(g);
    CHECK(t.get(g) == T_DISK && t.clock[g] == 0, "evict -> T_DISK, clock cleared");

    t.page_in(g);
    CHECK(t.get(g) == T_POOL, "page_in -> T_POOL");
    CHECK(t.clock[g] > 0, "page_in refreshes stamp");

    // stamp wrap: now is uint32; force near-wrap and confirm 0 is never reused
    t.now = 0xFFFFFFFFu;
    t.touch(g);
    CHECK(t.now == 1 && t.clock[g] == 1, "wrap must skip 0");
    std::printf("[ok] transitions + clock wrap\n");
}

static void scenario_lru_pins() {
    ColdResTable t;
    std::vector<int> lut(kMaxGKeys, -1);
    t.init_from_lut(lut.data());
    // Candidates: 10 pool gkeys with increasing clocks; g3 and g7 are pinned (same-layer iron
    // rule); g9 is in `avoid`; g0..g2 also VRAM-resident (must be refused defensively).
    lut[0] = 1; lut[1] = 2; lut[2] = 3;                       // VRAM
    t.init_from_lut(lut.data());
    const int cand[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};      // gkey 0..9 (layer 0)
    // Explicit increasing clocks: eligible order is deterministic.
    for (int i = 0; i < 10; ++i) t.clock[i] = (uint32_t)(100 + i);

    const int pins[2] = {3, 7};
    const int avoid[1] = {9};
    int out[8];
    int n = LruPicker::pick(t, cand, 10, pins, 2, avoid, 1, 4, out);
    // Eligible: 4,5,6,8 (VRAM 0-2 refused, pins 3/7 refused, avoid 9 refused). Oldest first: 4,5,6,8.
    CHECK(n == 4, "picked %d, want 4", n);
    CHECK(out[0] == 4 && out[1] == 5 && out[2] == 6 && out[3] == 8,
          "order wrong: %d %d %d %d", out[0], out[1], out[2], out[3]);
    for (int i = 0; i < n; ++i) {
        CHECK(out[i] != 3 && out[i] != 7, "PIN VIOLATION: pinned gkey %d evicted", out[i]);
        CHECK(out[i] != 9, "avoid violation: %d", out[i]);
        CHECK(t.get(out[i]) == T_POOL, "VRAM gkey %d must never be picked", out[i]);
    }

    // want larger than eligible set -> returns what exists (eligible: 4,5,6,8,9 = 5)
    int out2[8];
    n = LruPicker::pick(t, cand, 10, pins, 2, nullptr, 0, 8, out2);
    CHECK(n == 5, "with no avoid: picked %d, want 5 (4,5,6,8,9)", n);
    CHECK(out2[0] == 4 && out2[1] == 5 && out2[2] == 6 && out2[3] == 8 && out2[4] == 9,
          "no-avoid order wrong: %d %d %d %d %d", out2[0], out2[1], out2[2], out2[3], out2[4]);

    // want <= 0 -> no-op
    CHECK(LruPicker::pick(t, cand, 10, nullptr, 0, nullptr, 0, 0, out2) == 0, "want=0 must no-op");
    std::printf("[ok] LRU + same-layer pin iron rule\n");
}

static void scenario_mailbox() {
    ColdResTable t;
    std::vector<int> lut(kMaxGKeys, -1);
    t.init_from_lut(lut.data());
    const int gA = 100, gB = 101, gC = 102;
    t.evict(gA); t.evict(gB);          // gA, gB on disk; gC stays pool
    t.touch(gC);

    // classify: only T_DISK, deduplicated
    const int selected[6] = {gA, gC, gA, gB, 500, gB};   // 500 is T_POOL
    int miss[16];
    int n_miss = ColdMailbox::classify(t, selected, 6, miss);
    CHECK(n_miss == 2, "n_miss = %d, want 2", n_miss);
    CHECK(miss[0] == gA && miss[1] == gB, "miss list wrong: %d %d", miss[0], miss[1]);

    // zero-wakeup fast path: everything resident -> n_miss == 0, mailbox untouched
    ColdMailbox mb;
    const int all_hot[3] = {gC, 500, 501};
    CHECK(ColdMailbox::classify(t, all_hot, 3, miss) == 0, "all-resident must yield n_miss=0");
    CHECK(mb.ready_seq == 0 && mb.ack_seq == 0 && mb.n_miss == 0, "fast path must not write mailbox");

    // seq protocol: GPU publishes ready_seq; CPU pages in, publishes ack; GPU waits ack.
    const uint32_t seq = 0xDEAD + 1u;   // epoch + lay_off + 1 (formula mirror)
    mb.n_miss = 2; mb.miss_gkey[0] = gA; mb.miss_gkey[1] = gB;
    mb.ready_seq = seq;
    CHECK(mb.wait_ack(seq, 0) == false, "ack must not be satisfied before publish");
    // CPU side: page in + res table update, then ack
    t.page_in(gA); t.page_in(gB);
    CHECK(t.get(gA) == T_POOL && t.get(gB) == T_POOL, "page-in must restore T_POOL");
    mb.publish_ack(seq);
    CHECK(mb.wait_ack(seq, 16) == true, "ack must satisfy after publish");
    CHECK(mb.wait_ack(seq + 1u, 4) == false, "stale/foreign seq must not satisfy");
    std::printf("[ok] ColdMailbox classify + fast path + seq protocol\n");
}

static void scenario_ptr_view() {
    ColdResTable t;
    std::vector<int> lut(kMaxGKeys, -1);
    t.init_from_lut(lut.data());
    std::vector<uint8_t> fake_pack((size_t) 4 * WZY_PER, 0xAB);
    PtrView pv;
    pv.pack_base = fake_pack.data();
    const int g = 3;   // gkey 3 = layer 0, expert 3 (fake_pack holds 4 blobs: gkey 0..3)
    // Real dereference: blob(g) must land exactly on the g-th blob's first byte.
    CHECK(pv.blob(g)[0] == 0xAB, "blob(g) does not dereference to pack content");
    CHECK(pv.blob(g) == pv.blob(g - 1) + WZY_PER, "consecutive blobs must be PER apart");
    CHECK(pv.tier_of(g, t) == T_POOL, "tier_of must mirror the table");
    t.evict(g);
    CHECK(pv.tier_of(g, t) == T_DISK, "tier_of after evict");
    std::printf("[ok] PtrView offsets + tier mirror\n");
}

int main() {
    std::printf("cold_tier_smoke: kMaxLayers=%d kMaxGKeys=%d kMaxColdGroups=%d PER=%d NEXP=%d\n",
                kMaxLayers, kMaxGKeys, kMaxColdGroups, (int) WZY_PER, WZY_NEXP);
    scenario_init_from_lut();
    scenario_transitions();
    scenario_lru_pins();
    scenario_mailbox();
    scenario_ptr_view();
    if (g_fail == 0) { std::printf("ALL PASS\n"); return 0; }
    std::printf("%d CHECK(s) FAILED\n", g_fail);
    return 1;
}