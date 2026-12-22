// wzy_stage_v2.cuh -- Stage Execution for T=1..MAX_W Window Verify + 262,144 (256K) Sparse QSA + INT8 Tiered KV
#pragma once
#include "wzy_qsa_256k.cuh"
#include "wzy_qsa_wmma.cuh"
#include "wzy_cpu_moe.cuh"
#include "kernel_registry.cuh"   // P3: RfCtx + phase map for record_forward
#include "wzy_cold_tier.cuh"     // P4b: three-tier expert residency (ColdResTable / PtrView / LruPicker)
#include <cublas_v2.h>
#include <cerrno>
static constexpr int MAX_BATCH = 256; // chunked Tensor-Core prefill batch size!
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s at %s:%d\n", cudaGetErrorString(e_), #x, __FILE__, __LINE__); std::exit(1); } } while (0)

static const char* KD = std::getenv("WZY_MODEL_DIR")
    ? std::getenv("WZY_MODEL_DIR")
    : "/home/liaoyang/models/Maximilian228--Qwen3.8-Flash-Next-NVFP4-GPTQ-Strata";

struct TDesc { std::string n; std::vector<uint64_t> d; uint32_t t; uint64_t o; };
struct Gguf {
    uint8_t* base = nullptr; size_t sz = 0; uint64_t data = 0;
    std::vector<TDesc> ts; std::map<std::string, size_t> idx;
    bool open(const char* p, std::string& err);
    const TDesc* find(const char* n) const { auto i = idx.find(n); return i == idx.end() ? nullptr : &ts[i->second]; }
    const uint8_t* at(const TDesc* t) const { return base + data + t->o; }
};

static inline uint32_t r32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static inline uint64_t r64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
static inline float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e == 0) return (s ? -1.f : 1.f) * std::ldexp((float) m, -24);
    if (e == 31) return m ? NAN : (s ? -INFINITY : INFINITY);
    return (s ? -1.f : 1.f) * std::ldexp(1.f + m / 1024.f, (int) e - 15);
}
static inline float bf2f(uint16_t v) { const uint32_t u = (uint32_t) v << 16; float f; std::memcpy(&f, &u, 4); return f; }

inline bool Gguf::open(const char* p, std::string& err) {
    const int fd = ::open(p, O_RDONLY);
    if (fd < 0) { err = std::string("open ") + p; return false; }
    struct stat stt;
    if (fstat(fd, &stt) != 0) { ::close(fd); err = "stat"; return false; }
    sz = (size_t) stt.st_size;
    base = (uint8_t*) mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (base == MAP_FAILED) { base = nullptr; err = "mmap"; return false; }
    if (std::memcmp(base, "GGUF", 4)) { err = "not gguf"; return false; }
    size_t p2 = 8;
    auto u32 = [&] { const uint32_t v = r32(base + p2); p2 += 4; return v; };
    auto u64 = [&] { const uint64_t v = r64(base + p2); p2 += 8; return v; };
    auto str = [&] { const uint64_t n = u64(); std::string s((char*) base + p2, (size_t) n); p2 += (size_t) n; return s; };
    std::function<void(uint32_t)> skip = [&](uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: p2 += 1; break;
            case 2: case 3: p2 += 2; break;
            case 4: case 5: case 6: p2 += 4; break;
            case 10: case 11: case 12: p2 += 8; break;
            case 8: { const uint64_t n = u64(); p2 += (size_t) n; break; }
            case 9: { const uint32_t et = u32(); const uint64_t n = u64(); for (uint64_t i = 0; i < n; ++i) skip(et); break; }
            default: err = "kv type"; break;
        }
    };
    const uint64_t nt = u64(), nkv = u64();
    for (uint64_t i = 0; i < nkv; ++i) { str(); skip(u32()); }
    ts.resize(nt);
    for (auto& t : ts) {
        t.n = str();
        const uint32_t nd = u32();
        t.d.resize(nd);
        for (auto& x : t.d) x = u64();
        t.t = u32(); t.o = u64();
    }
    data = (p2 + 31) / 32 * 32;
    for (size_t i = 0; i < ts.size(); ++i) idx[ts[i].n] = i;
    return true;
}

struct Dev { float* p = nullptr; size_t n = 0; };
static inline Dev alloc(size_t n) { Dev d; d.n = n; CHECK(cudaMalloc(&d.p, n * 4)); return d; }
static inline Dev alloc0(size_t n) { Dev d = alloc(n); CHECK(cudaMemset(d.p, 0, n * 4)); return d; }

struct Q8 { uint8_t* p = nullptr; unsigned short* s = nullptr; int rows = 0, cols = 0; };
static inline Q8 up_q8_raw(const uint8_t* src, int rows, int cols) {
    Q8 q; q.rows = rows; q.cols = cols;
    const int nb = cols / 32;
    std::vector<uint8_t> codes((size_t) rows * cols);
    std::vector<uint16_t> scales((size_t) rows * nb);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* w = src + (size_t) r * nb * 34;
        for (int b = 0; b < nb; ++b) {
            std::memcpy(&scales[(size_t) r * nb + b], w + b * 34, 2);
            std::memcpy(&codes[(size_t) r * cols + (size_t) b * 32], w + b * 34 + 2, 32);
        }
    }
    CHECK(cudaMalloc(&q.p, (size_t) rows * cols));
    CHECK(cudaMalloc(&q.s, (size_t) rows * nb * 2));
    CHECK(cudaMemcpy(q.p, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(q.s, scales.data(), scales.size() * 2, cudaMemcpyHostToDevice));
    return q;
}
static inline Q8 up_q8(const Gguf& g, const char* name) {
    const TDesc* t = g.find(name);
    if (!t) { std::fprintf(stderr, "missing %s\n", name); std::exit(3); }
    const int cols = (int) t->d[0];
    const int rows = (int) (t->d.size() > 1 ? t->d[1] : 1);
    return up_q8_raw(g.at(t), rows, cols);
}

// ---- TP support (WZY_TP): a slice of the same q8_0 tensor.  The block layout makes both directions
// free (no repacking, no extra memory): a row range is a pointer offset (row stride nb*34 bytes) and a
// column range is a 32-value block range.  cols must stay a multiple of 32, which the model's
// 2560-wide activations are.
static inline Q8 up_q8_slice(const uint8_t* src, int rows, int cols, int row_from, int nrows, int blk_from, int nblk) {
    const int nb = cols / 32;
    if (row_from < 0) row_from = 0;
    if (nrows <= 0) nrows = rows - row_from;
    if (blk_from < 0) blk_from = 0;
    if (nblk <= 0) nblk = nb - blk_from;
    Q8 q; q.rows = nrows; q.cols = nblk * 32;
    std::vector<uint8_t> codes((size_t) nrows * (size_t) q.cols);
    std::vector<uint16_t> scales((size_t) nrows * (size_t) nblk);
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* w = src + (size_t) (row_from + r) * (size_t) nb * 34;
        for (int b = 0; b < nblk; ++b) {
            const uint8_t* blk = w + (size_t) (blk_from + b) * 34;
            std::memcpy(&scales[(size_t) r * nblk + b], blk, 2);
            std::memcpy(&codes[(size_t) r * q.cols + (size_t) b * 32], blk + 2, 32);
        }
    }
    CHECK(cudaMalloc(&q.p, codes.size()));
    CHECK(cudaMalloc(&q.s, scales.size() * 2));
    CHECK(cudaMemcpy(q.p, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(q.s, scales.data(), scales.size() * 2, cudaMemcpyHostToDevice));
    return q;
}

// Row slice of a named tensor (row-parallel weights: the *input* dim is split).
static inline Q8 up_q8_rows(const Gguf& g, const char* name, int row_from, int nrows) {
    const TDesc* t = g.find(name);
    if (!t) { std::fprintf(stderr, "missing %s\n", name); std::exit(3); }
    const int cols = (int) t->d[0];
    const int rows = (int) (t->d.size() > 1 ? t->d[1] : 1);
    return up_q8_slice(g.at(t), rows, cols, row_from, nrows, 0, 0);
}

// Column slice of a named tensor (column-parallel weights: the *output* dim is split).
static inline Q8 up_q8_cols(const Gguf& g, const char* name, int blk_from, int nblk) {
    const TDesc* t = g.find(name);
    if (!t) { std::fprintf(stderr, "missing %s\n", name); std::exit(3); }
    const int cols = (int) t->d[0];
    const int rows = (int) (t->d.size() > 1 ? t->d[1] : 1);
    return up_q8_slice(g.at(t), rows, cols, 0, 0, blk_from, nblk);
}

// ---- WZY_TP (T2): multi-range row pick of a q8_0 tensor (e.g. qkv = [q|k] full + [v half]) --------
static inline Q8 up_q8_rows_pick(const Gguf& g, const char* name, const int* from, const int* cnt, int nparts) {
    const TDesc* t = g.find(name);
    if (!t) { std::fprintf(stderr, "missing %s\n", name); std::exit(3); }
    const int cols = (int) t->d[0];
    const int nb = cols / 32;
    const uint8_t* src = g.at(t);
    int tot = 0;
    for (int i = 0; i < nparts; ++i) tot += cnt[i];
    std::vector<uint8_t> codes((size_t) tot * cols);
    std::vector<uint16_t> scales((size_t) tot * nb);
    int w = 0;
    for (int i = 0; i < nparts; ++i) {
        for (int r = 0; r < cnt[i]; ++r, ++w) {
            const uint8_t* row = src + (size_t) (from[i] + r) * nb * 34;
            for (int b = 0; b < nb; ++b) {
                std::memcpy(&scales[(size_t) w * nb + b], row + b * 34, 2);
                std::memcpy(&codes[(size_t) w * cols + (size_t) b * 32], row + b * 34 + 2, 32);
            }
        }
    }
    Q8 q; q.rows = tot; q.cols = cols;
    CHECK(cudaMalloc(&q.p, codes.size()));
    CHECK(cudaMalloc(&q.s, scales.size() * 2));
    CHECK(cudaMemcpy(q.p, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(q.s, scales.data(), scales.size() * 2, cudaMemcpyHostToDevice));
    return q;
}

// ---- WZY_TP: the cross-card all-reduce.  With peer access enabled the kernel reads the other card's
// buffer straight over NVLink (46.8 GB/s measured on this box), so a layer needs one launch and no copy:
// out = local + peer.  n is HC*n_embd (10240 floats = 40 KiB) for every point we split.
__global__ void tp_add_kernel(float* __restrict__ out, const float* __restrict__ a, const float* __restrict__ b,
                              int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
static inline void tp_allreduce(float* out, const float* local, const float* peer, int n, cudaStream_t cs) {
    tp_add_kernel<<<(n + 255) / 256, 256, 0, cs>>>(out, local, peer, n);
}

// Self-check: a slice must reproduce, byte for byte, the same q8_0 codes and scales as the full load.
static inline int up_q8_slice_check(const Gguf& g, const char* name, int row_from, int nrows, int blk_from, int nblk) {
    const TDesc* t = g.find(name);
    if (!t) {
        std::fprintf(stderr, "tp-check: missing %s (first tensors: ", name);
        for (size_t i = 0; i < g.ts.size() && i < 8; ++i) std::fprintf(stderr, "%s%s", i ? ", " : "", g.ts[i].n.c_str());
        std::fprintf(stderr, ")\n");
        return 2;
    }
    const int cols = (int) t->d[0];
    const int rows = (int) (t->d.size() > 1 ? t->d[1] : 1);
    const int nb = cols / 32;
    if (nrows <= 0) nrows = rows - row_from;
    if (nblk <= 0) nblk = nb - blk_from;
    const int scols = nblk * 32;
    Q8 full = up_q8(g, name);
    Q8 sl = up_q8_slice(g.at(t), rows, cols, row_from, nrows, blk_from, nblk);
    std::vector<uint8_t> hf((size_t) nrows * (size_t) scols), hs((size_t) nrows * (size_t) scols);
    for (int r = 0; r < nrows; ++r)
        CHECK(cudaMemcpy(&hf[(size_t) r * scols], full.p + (size_t) (row_from + r) * (size_t) cols + (size_t) blk_from * 32,
                         (size_t) scols, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hs.data(), sl.p, hs.size(), cudaMemcpyDeviceToHost));
    const bool same = std::memcmp(hf.data(), hs.data(), hf.size()) == 0;
    std::printf("tp-check %-34s rows[%d,%d)/%d cols[%d,%d)/%d  -> %s\n", name, row_from, row_from + nrows, rows,
                blk_from * 32, blk_from * 32 + scols, cols, same ? "OK" : "DIFF");
    cudaFree(full.p); cudaFree(full.s); cudaFree(sl.p); cudaFree(sl.s);
    return same ? 0 : 1;
}

struct Bf { uint16_t* p = nullptr; int rows = 0, cols = 0; };
static inline Bf up_bf(const Gguf& g, const char* name) {
    const TDesc* t = g.find(name);
    if (!t) { std::fprintf(stderr, "missing %s\n", name); std::exit(3); }
    Bf b;
    b.cols = (int) t->d[0];
    b.rows = (int) (t->d.size() > 1 ? t->d[1] : 1);
    const size_t bytes = (size_t) b.rows * b.cols * 2;
    CHECK(cudaMalloc(&b.p, bytes));
    if (t->t == 30) CHECK(cudaMemcpy(b.p, g.at(t), bytes, cudaMemcpyHostToDevice));
    else {
        std::vector<float> h((size_t) b.rows * b.cols);
        if (t->t == 0) std::memcpy(h.data(), g.at(t), h.size() * 4);
        else { std::fprintf(stderr, "%s type %u\n", name, t->t); std::exit(4); }
        std::vector<uint16_t> o(h.size());
        for (size_t i = 0; i < h.size(); ++i) {
            uint32_t u; std::memcpy(&u, &h[i], 4);
            o[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        CHECK(cudaMemcpy(b.p, o.data(), bytes, cudaMemcpyHostToDevice));
    }
    return b;
}

static inline Q8 up_bf_as_q8(const Gguf& g, const char* name) {
    Bf b = up_bf(g, name);
    Q8 q; q.rows = b.rows; q.cols = b.cols;
    const size_t n_blocks32 = (size_t) q.rows * (q.cols / 32);
    CHECK(cudaMalloc(&q.p, (size_t) q.rows * q.cols));
    CHECK(cudaMalloc(&q.s, n_blocks32 * sizeof(unsigned short)));
    quant_bf16_to_q8_kernel<<<(n_blocks32 + 7) / 8, 256>>>(b.p, q.p, q.s, n_blocks32);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaFree(b.p));
    return q;
}

static inline Dev up_f32(const Gguf& g, const char* name) {
    const TDesc* t = g.find(name);
    if (!t) { std::fprintf(stderr, "missing %s\n", name); std::exit(3); }
    size_t n = 1;
    for (auto d : t->d) n *= (size_t) d;
    std::vector<float> h(n);
    if (t->t == 30) { const uint16_t* s = (const uint16_t*) g.at(t); for (size_t i = 0; i < n; ++i) h[i] = bf2f(s[i]); }
    else if (t->t == 0) std::memcpy(h.data(), g.at(t), n * 4);
    else if (t->t == 1) { const uint16_t* s = (const uint16_t*) g.at(t); for (size_t i = 0; i < n; ++i) h[i] = h2f(s[i]); }
    else if (t->t == 8) {
        const uint8_t* s = g.at(t);
        const size_t nb = n / 32;
        for (size_t b = 0; b < nb; ++b) {
            const float d = h2f(*(const uint16_t*) (s + b * 34));
            const int8_t* q = (const int8_t*) (s + b * 34 + 2);
            for (int i = 0; i < 32; ++i) h[b * 32 + i] = d * q[i];
        }
    } else { std::fprintf(stderr, "type %u for %s\n", t->t, name); std::exit(4); }
    Dev d = alloc(n);
    CHECK(cudaMemcpy(d.p, h.data(), n * 4, cudaMemcpyHostToDevice));
    return d;
}

// Row slice of a bf16 tensor (loaded on device already).
static inline Bf up_bf_rows(const Gguf& g, const char* name, int row_from, int nrows) {
    Bf full = up_bf(g, name);
    Bf b; b.cols = full.cols; b.rows = nrows;
    const size_t bytes = (size_t) nrows * full.cols * 2;
    CHECK(cudaMalloc(&b.p, bytes));
    CHECK(cudaMemcpy(b.p, full.p + (size_t) row_from * full.cols, bytes, cudaMemcpyDeviceToDevice));
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaFree(full.p));
    return b;
}

// Row slice of an f32 tensor with `cols` floats per row (cols=1 for 1-D vectors).
static inline Dev up_f32_rows(const Gguf& g, const char* name, int row_from, int nrows, int cols) {
    Dev full = up_f32(g, name);
    Dev d = alloc((size_t) nrows * cols);
    CHECK(cudaMemcpy(d.p, full.p + (size_t) row_from * cols, (size_t) nrows * cols * 4, cudaMemcpyDeviceToDevice));
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaFree(full.p));
    return d;
}

// Multi-range row pick of an f32 tensor with `cols` floats per row (conv1d: QKV rows x 4).
static inline Dev up_f32_rows_pick(const Gguf& g, const char* name, int cols, const int* from, const int* cnt, int nparts) {
    Dev full = up_f32(g, name);
    int tot = 0;
    for (int i = 0; i < nparts; ++i) tot += cnt[i];
    Dev d = alloc((size_t) tot * cols);
    int w = 0;
    for (int i = 0; i < nparts; ++i) {
        CHECK(cudaMemcpy(d.p + (size_t) w * cols, full.p + (size_t) from[i] * cols,
                         (size_t) cnt[i] * cols * 4, cudaMemcpyDeviceToDevice));
        w += cnt[i];
    }
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaFree(full.p));
    return d;
}

static inline void fill_tables_current_device() {
    float ue[128];
    for (int x = 0; x < 128; ++x) {
        if (x == 0) { ue[x] = 0.f; continue; }
        const int e = (x >> 3) & 0xF, m = x & 7;
        const float raw = (e == 0) ? std::ldexp((float) m, -9) : std::ldexp(1.f + m / 8.f, e - 7);
        ue[x] = raw * 0.5f;
    }
    unsigned short pr[256];
    const signed char tab[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (int b = 0; b < 256; ++b)
        pr[b] = (unsigned short) ((unsigned char) tab[b & 0xF] | ((unsigned char) tab[b >> 4] << 8));
    CHECK(cudaMemcpyToSymbol(kUe4m3, ue, sizeof ue));
    CHECK(cudaMemcpyToSymbol(kPair, pr, sizeof pr));
}

struct LayerW {
    bool qsa = false;
    int qsa_local = -1;
    int gdn_local = -1;
    Q8 qkv, wgate, wout;
    Q8 wq, wk, wv, wo;
    Bf alpha, beta;                 // kept as BF16 (half memory traffic!)
    Dev ssm_a, dtb, conv1d, ssm_norm;
    Dev q_norm, k_norm;
    Bf idx_q, idx_k;                // QSA 4-head Sparse Indexer projections (BF16)
    Dev idx_qn, idx_kn;             // QSA Sparse Indexer norms (F32)
    Dev hc_norm[2];
    Q8 hc_down[2], hc_up[2];
    Bf hc_inj[2];
    Bf g_inp, s_gate_inp;           // kept as BF16 (half memory traffic!)
    Q8 sh_gate, sh_up, sh_down;
};

struct PleSrc {
    uint8_t* base = nullptr;
    size_t sz = 0;
    uint64_t data_off = 0, row_off = 0, rows = 0;
    int row_bytes = 0;
    float scale = 1.f;
    float fp8_lut[256] = {0.f};
    static constexpr uint32_t CACHE_MASK = 524287u; // 512K rows = 84 MB Direct-Mapped PLE Cache!
    struct CacheSlot {
        uint32_t tag = 0xffffffffu;
        uint8_t bytes[160];
    };
    mutable std::vector<CacheSlot> row_cache;
    bool open(const char* path) {
        const int fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat stt;
        if (fstat(fd, &stt) != 0) { ::close(fd); return false; }
        sz = (size_t) stt.st_size;
        base = (uint8_t*) mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (base == MAP_FAILED) { base = nullptr; return false; }
        madvise((void*) base, sz, MADV_RANDOM);
        if (std::memcmp(base, "GGUF", 4) != 0) return false;
        size_t p2 = 8;
        auto u32 = [&] { const uint32_t v = r32(base + p2); p2 += 4; return v; };
        auto u64 = [&] { const uint64_t v = r64(base + p2); p2 += 8; return v; };
        auto str = [&] { const uint64_t n = u64(); std::string s((char*) base + p2, (size_t) n); p2 += (size_t) n; return s; };
        std::function<void(uint32_t)> skip = [&](uint32_t t) {
            switch (t) {
                case 0: case 1: case 7: p2 += 1; break;
                case 2: case 3: p2 += 2; break;
                case 4: case 5: case 6: p2 += 4; break;
                case 10: case 11: case 12: p2 += 8; break;
                case 8: { const uint64_t n = u64(); p2 += (size_t) n; break; }
                case 9: { const uint32_t et = u32(); const uint64_t n = u64(); for (uint64_t i = 0; i < n; ++i) skip(et); break; }
                default: break;
            }
        };
        const uint64_t nt = u64(), nkv = u64();
        for (uint64_t i = 0; i < nkv; ++i) {
            const std::string key = str();
            const uint32_t t = u32();
            if (key == "strata.ple.scale") {
                if (t == 6) { float v; std::memcpy(&v, base + p2, 4); scale = v; }
                else if (t == 12) { double v; std::memcpy(&v, base + p2, 8); scale = (float) v; }
            }
            skip(t);
        }
        for (uint64_t i = 0; i < nt; ++i) {
            const std::string n = str();
            const uint32_t nd = u32();
            std::vector<uint64_t> dd(nd);
            for (auto& x : dd) x = u64();
            u32();
            const uint64_t o = u64();
            if (n == "per_layer_token_embd.weight" && dd.size() >= 2) {
                row_bytes = (int) dd[0];
                rows = dd[1];
                row_off = o;
            }
        }
        data_off = (p2 + 31) / 32 * 32;
        for (int v = 0; v < 256; ++v) {
            const int sg = (v >> 7) & 1, e = (v >> 3) & 0xF, mm = v & 7;
            float f;
            if (e == 0) f = std::ldexp((float) mm, -9);
            else if (e == 15 && mm == 7) f = 0.f;
            else f = std::ldexp(1.f + (float) mm / 8.f, e - 7);
            fp8_lut[v] = (sg ? -f : f) * scale;
        }
        row_cache.resize(CACHE_MASK + 1);
        return rows > 0 && row_bytes == PLE_HEAD;
    }
    inline void prefetch(uint64_t idx) const {
        const uint32_t slot = (uint32_t) ((idx ^ (idx >> 19)) & CACHE_MASK);
        if (row_cache[slot].tag != (uint32_t) idx) {
            const uint8_t* p = base + data_off + row_off + idx * (uint64_t) row_bytes;
            __builtin_prefetch(p, 0, 3);
            __builtin_prefetch(p + 64, 0, 3);
            __builtin_prefetch(p + 128, 0, 3);
        }
    }
    inline void row_direct(uint64_t idx, float* out) const {
        const uint8_t* p = base + data_off + row_off + idx * (uint64_t) row_bytes;
        #pragma unroll
        for (int i = 0; i < PLE_HEAD; ++i) out[i] = fp8_lut[p[i]];
    }
    inline void row(uint64_t idx, float* out) const {
        const uint32_t slot = (uint32_t) ((idx ^ (idx >> 19)) & CACHE_MASK);
        CacheSlot& cs = row_cache[slot];
        if (cs.tag != (uint32_t) idx) {
            const uint8_t* src = base + data_off + row_off + idx * (uint64_t) row_bytes;
            std::memcpy(cs.bytes, src, PLE_HEAD);
            cs.tag = (uint32_t) idx;
        }
        const uint8_t* p = cs.bytes;
        #pragma unroll
        for (int i = 0; i < PLE_HEAD; ++i) out[i] = fp8_lut[p[i]];
    }
    inline void warm_row(uint64_t idx) const {
        const uint32_t slot = (uint32_t) ((idx ^ (idx >> 19)) & CACHE_MASK);
        CacheSlot& cs = row_cache[slot];
        if (cs.tag != (uint32_t) idx) {
            const uint8_t* src = base + data_off + row_off + idx * (uint64_t) row_bytes;
            std::memcpy(cs.bytes, src, PLE_HEAD);
            cs.tag = (uint32_t) idx;
        }
    }
};

__global__ void bcast_emb_to_r_kernel(const float* __restrict__ emb, float* __restrict__ R) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const float* src = emb + (size_t) t * NE;
    float* dst = R + ((size_t) t * HC + c) * NE;
    for (int d = threadIdx.x; d < NE; d += blockDim.x) dst[d] = src[d];
}
// ==================================================================
// DFlash2 drafter feature tap. Contract (incoai/Qwen3.8-Flash-Next-DFlash2 config.json):
// the drafter consumes the COMPLETED output of target layers [5,15,25,35,45], averaged over the four
// hyper-connection streams (hidden_states.unflatten(-1,(hc,hidden)).mean(dim=-2)), concatenated to
// 5 x NE = 12,800 features per position. `R` holds exactly that: [T, hc, NE].
// Raw four-stream capture (small ring, 256 positions): lets the offline scorer try alternative feature
// definitions (mean over HC vs a single stream) without another engine run.
// PLE delta (WZY_DFLASH_SCORE): the PLE contribution is added into the residual stream R once, at layer 1,
// and stays in R for every later layer. Capturing (R_after - R_before) lets the offline scorer try
// "taps without PLE", which is what the reference implementation captures (it commits PLE after the tap).
__global__ void dflash_ple_delta_kernel(const float* __restrict__ after, const float* __restrict__ before,
                                        float* __restrict__ out, int n, int T, int base_pos, int ring) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int t = 0; t < T; ++t) {
        const int pos = base_pos + t;
        out[(size_t) (pos % ring) * n + i] = after[(size_t) t * n + i] - before[(size_t) t * n + i];
    }
}

__global__ void dflash_raw4_capture_kernel(const float* __restrict__ R, float* __restrict__ raw,
                                           int n_embd, int hc, int T, int base_pos, int ring, int layer_slot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * n_embd) return;
    for (int t = 0; t < T; ++t) {
        const int pos = base_pos + t;
        if (pos % ring != pos % ring) continue;
        raw[(size_t) (((pos % ring) * 5) + layer_slot) * hc * n_embd + i] =
            R[(size_t) t * hc * n_embd + i];
    }
}

__global__ void dflash_feat_capture_kernel(const float* __restrict__ R, float* __restrict__ feat,
                                           int n_embd, int hc, int T, int base_pos, int ring,
                                           int layer_slot) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    for (int t = 0; t < T; ++t) {
        const float* Rt = R + (size_t) t * hc * n_embd;
        float s = 0.f;
        for (int c = 0; c < hc; ++c) s += Rt[(size_t) c * n_embd + d];
        const int pos = base_pos + t;
        feat[(size_t) (((pos % ring) * 5) + layer_slot) * n_embd + d] = s / (float) hc;
    }
}

struct StageGpu {
    int dev = 0;
    int l_begin = 0, l_end = 25;
    // ---- WZY_TP (P4-T0, off by default): TP2 state; `tp_on` gates the compute split (T1+) ----
    bool tp_on = false;                        // compute split active (false = exactly the pre-TP path)
    const float* tp_peer_block = nullptr;      // peer card's `block` buffer as seen from this device
    int tp_eid_lo = 0, tp_eid_hi = NEXP;       // experts [lo,hi) owned by this card (EP split, T2)
    int tp_chunk = 0;                          // 0 = off; >0 = chunked cold-service depth (layers)
    int tp_served = 0;                         // next layer the chunked service owes
    // ---- WZY_TP (TP2 T1): cross-card lockstep MoE all-reduce ----
    Dev tp_comb_out;                            // all-reduced MoE output: pending_bo of the next layer in tp mode
    unsigned int* d_tp_flag = nullptr;          // per-layer "comb ready" seq (48 entries, device memory)
    const float* tp_peer_comb = nullptr;        // peer card's comb.p as seen from this device (NVLink)
    const unsigned int* tp_peer_flag = nullptr; // peer card's d_tp_flag as seen from this device
    // ---- WZY_TP (TP2 T1.5): balanced EP split -- owner[l*NEXP+e] = card id, assigned by within-layer profile
    // rank parity so BOTH cards' VRAM holds equally hot experts (the union is the globally hottest 2*cap
    // experts of the layer, instead of "hottest of each id half").  Falls back to the [lo,hi) range test
    // when d_tp_owner is null. ----
    bool tp_owner_mode = false;
    int tp_card = 0;
    uint8_t* d_tp_owner = nullptr;
    // ---- WZY_TP (T2): attention head-parallel split (GDN value-head halves; QSA later) ----
    bool tp_attn_split = false;                 // this card computes half of the attention heads
    int tp_ah0 = 0;                             // first original GDN v-head owned by this card
    int ah_vh = VH;                             // local GDN value heads
    int ah_qkv = QKV;                           // local GDN qkv rows (= 2*GQ + ah_vh*ST)
    int ah_gv = GV;                             // local GDN v width (= ah_vh*ST)
    unsigned int* d_tp_seq = nullptr;           // T2+graph: device-side lockstep sequence base (window epoch)
    // ---- WZY_ADAPT_LFU: frequency-based adapt-ring eviction (device routing counters) ----
    bool lfu_on = false;
    uint32_t* d_use = nullptr;                  // [48*NEXP] device routing counts for this window
    std::vector<uint32_t> h_use, h_use_new;     // host mirrors (decayed usage / this window)
    Dev tp_attn_part;                           // local attention partial output (MAX_BATCH x NE)
    const float* tp_peer_attn = nullptr;        // peer card's tp_attn_part as seen from this device
    unsigned int* d_tp_ar_done = nullptr;       // per-layer "peer finished reading my comb" seq (48 entries)
    const unsigned int* tp_peer_ar_done = nullptr;  // peer card's d_tp_ar_done as seen from this device
    int tp_zip_slot = -1;                       // resident zero-blob slot for experts the peer card owns
    uint32_t tp_seq = 0;                        // lockstep sequence base; both cards advance identically
    bool tp_warmup = false;                     // boot warmup: run the TP kernels without the lockstep AR
    float* d_tp_dbg = nullptr;                  // WZY_TP_DUMP: per-layer checksum of the MoE output (48)
    int ctx_max = MAX_CTX_256K;
    int n_qsa = 0, n_gdn = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t abort_stream = nullptr;   // out-of-band stream that flips g_wzy_abort
    // Optional UVA (mapped host) BF16 token embedding: builds the first stage's activation rows on device
    // instead of on the host, which removes the per-window host gather + H2D copy from `enq`.
    const uint16_t* d_emb_table = nullptr;
    int* d_toks = nullptr;
    void set_emb_dev(const uint16_t* t) { d_emb_table = t; }
    cublasHandle_t cublas = nullptr;
    __half *w_fp16 = nullptr, *x_fp16 = nullptr;
    int *grp_slot = nullptr, *grp_cnt = nullptr, *grp_e = nullptr, *d_ngroups = nullptr;

    // Captured graphs for T = 1 (decode), T = 1 body (no head), and speculative verify windows W = 2..MAX_W!
    cudaGraphExec_t exec_body1 = nullptr;
    cudaGraphExec_t exec_full[MAX_W + 1] = {nullptr};

    std::vector<LayerW> L;
    std::vector<Dev> conv, ssm;
    // Per-step snapshots for W > 1 MTP speculative verify so partial acceptance commits in 0.1 ms with ZERO re-run!
    Dev conv_snaps, ssm_snaps, ple_snaps;
    Dev idx_tail_snaps, idx_dead_snaps, idx_pool_snaps;
    // Snapshot rows per window. The single-stream engine needs MAX_W (1 + 7 drafts); a batch session
    // that only speculates 1 draft needs 1 (row 0's state), which is 8x less VRAM per session.
    int snap_rows = MAX_W;
    Dev R_handoff;
    // 256K QSA Sparse Indexer + INT8 Tiered KV Cache
    Dev cos_tab, sin_tab;
    Dev idx_tail, idx_dead, idx_pooled, idx_scores;
    // Per-layer stride of `idx_pooled` in blocks. Sized for MAX_CTX_256K by default (single-stream
    // engine); the multi-session engine shrinks it to ctx_max/IDX_BLK + 2 so each resident session
    // only pays for the context it can actually reach.
    int idx_pool_stride = MAX_IDX_BLOCKS;
    int *sel_ids = nullptr, *sel_cnt = nullptr;
    signed char *vk_q = nullptr, *vv_q = nullptr;
    unsigned short *vk_s = nullptr, *vv_s = nullptr;
    uint8_t* host_kv_arena = nullptr;
    size_t host_kv_bytes = 0;
    signed char *hk_q = nullptr, *hv_q = nullptr;
    unsigned short *hk_s = nullptr, *hv_s = nullptr;

    // Multi-row [MAX_W, ...] activations & scratch
    Dev R, R_pre_head; // R_pre_head saves final hidden state [MAX_W, HCD] before Output Head for MTP Drafter!
    Dev xn, lo, mixed, mixed2, inject, block;
    Dev qkv, convout, z, decay, bt, on;
    Dev qg, kk, vv, attn, idx_raw, q_idx;
    Dev slog, sids, swts, res_swts, sff, sup, sshared, sgate, tmp_ff;
    Dev parts, comb, ffact, exsc;
    signed char *xq8 = nullptr, *xq4 = nullptr, *eq16 = nullptr, *eq32 = nullptr, *dq16 = nullptr, *dq32 = nullptr;
    float *xs8 = nullptr, *xs4 = nullptr, *es16 = nullptr, *es32 = nullptr, *ds16 = nullptr, *ds32 = nullptr;

    // PLE (Stage 0)
    bool has_ple = false;
    Bf ple_wk, ple_wv;
    Dev ple_nk, ple_nq, ple_nc, ple_cv, ple_hist, d_ple_emb;
    Dev ple_q, ple_k, ple_v, ple_gat, ple_n;

    // Output Head (Stage 1)
    bool has_head = false;
    Dev headnorm, hlogits;
    Q8 head_down, head_up;
    Q8 headq;
    int *h_greedy_ids = nullptr, *d_greedy_ids = nullptr;
    float *h_top16_val = nullptr, *d_top16_val = nullptr;
    int *h_top16_id = nullptr, *d_top16_id = nullptr;
    // WZY_DBG_TOPS layer probe: 3 unsigned ints per layer (routing hash, folded sum, full sum bits).
    unsigned int *h_dbg_sel = nullptr, *d_dbg_sel = nullptr;
    static constexpr int DBG_SEL_SLOTS = 96;
    static constexpr int DBG_SEL_STRIDE = 3;

    // Expert Cache
    int cap = 0, adapt_cap = 2500, static_cap = 0, ring_head = 0;
    uint8_t *xblobs = nullptr, *d_pack = nullptr;
    int* d_lut = nullptr;
    int* h_lut_pinned = nullptr;
    uint8_t *h_adapt_ref = nullptr, *d_adapt_ref = nullptr;
    uint32_t *h_route_freq = nullptr, *d_route_freq = nullptr;
    volatile int *h_skip_flag = nullptr;
    int *d_skip_flag = nullptr;
    std::vector<int> h_lut, ring_owner;
    std::vector<uint32_t> cold_freq;
    std::vector<int> pending_promo;
    // ---- P4b: three-tier expert residency (WZY_COLD_TIER=1; default off = zero behavior change) ----
    // T_VRAM = in an adapt/static VRAM slot (h_lut >= 0), T_POOL = resident in the pinned host pack,
    // T_DISK = designated disk-tier experts (WZY_TIER_DISK), paged into a swap-pool slot by pread().
    // tier_prepare() implements the same-layer pin iron rule via LruPicker (pins = current request).
    bool tier_on = false;
    wzy_tier::ColdResTable tier_res;             // tri-state per gkey + LRU clock
    wzy_tier::PtrView tier_ptr;                  // per-gkey host blob address (host_pack + gkey*PER)
    int tier_fd = -1;                            // experts.bin fd for tier-2 page-in
    int tier_pool_slots = 0;                     // swap-pool slot count (RAM tier for disk experts)
    uint8_t* tier_stage = nullptr;               // [tier_pool_slots * PER], 4096-aligned
    std::vector<int> tier_slot_owner;            // swap-pool slot -> gkey, or -1
    std::vector<int> tier_slot_of;               // gkey -> swap-pool slot, or -1
    std::vector<uint8_t> tier_disk_designated;   // 1 = home tier is disk (demote target)
    std::string tier_path;
    long long tier_loads = 0, tier_evicts = 0, tier_fastpaths = 0;
    int *dpos = nullptr, *dpos_rows = nullptr, *dmisses = nullptr, *d_hits = nullptr, *dslots = nullptr, *mkey = nullptr;
    unsigned int* d_win_mask = nullptr;   // tree verify: per-query-row ancestor bitmask (MAX_W words)
    int* d_par = nullptr;                 // tree verify: per-row parent node (MAX_W ints, -1 = window root)
    std::vector<int> h_mkey;
    ColdLayerReq *h_cold_req = nullptr, *d_cold_req = nullptr;
    float *h_cold_out[48] = {nullptr}, *d_cold_out[48] = {nullptr};
    uint32_t cold_seq = 0;
    // Stage A (README 7.12): cold-handshake epoch = this window's id base. `d_epoch` is device memory,
    // bumped in-stream at each window end by bump_epoch_kernel, so a kernel can never observe the next
    // window's base. `seq_base` is the host mirror (no GPU read needed) and tracks the old cumulative
    // `cold_seq` value exactly. No `seq` scalar is baked into the kernel arguments any more, which is
    // what lets the window be captured as a CUDA graph (the bump kernel is captured with it).
    unsigned int* d_epoch = nullptr;
    uint32_t seq_base = 0;
    // CUDA graph replay (WZY_GRAPH_STAGE0, README 7.15): one exec per window shape
    // (T, run_head, want_top16, save_snaps); decode only ever produces a handful of shapes.
    std::vector<std::pair<unsigned long long, cudaGraphExec_t>> graph_execs;
    // Per-session graph caches. The batch engine runs N resident sessions whose pointers (KV ring,
    // GDN state, scratch, mailboxes) all differ, so a captured exec is valid only for the session it
    // was captured for. session_bind() points this at the session's own vector; the single-stream
    // engine leaves it null and keeps using `graph_execs`.
    std::vector<std::pair<unsigned long long, cudaGraphExec_t>>* graph_execs_cur = nullptr;
    uint32_t* h_toks_g = nullptr;   // pinned, stage-owned: the captured d_toks copy reads this
    long long total_lookups = 0, total_vram_hits = 0, total_promotions = 0;
    // ---- DFlash2 drafter feature tap (WZY_DFLASH_CAP=1). `dflash_feat` = [ring][5][NE] mean-over-HC
    // vectors indexed by absolute position; `dflash_raw` keeps the raw R rows of the same positions so the
    // capture kernel can be checked against a host reduction (an indexing bug there is otherwise silent).
    float* dflash_feat = nullptr;
    int dflash_ring = 2064;      // == Dflash2Drafter::kRing: the drafter's own K/V window
    float* dflash_raw4 = nullptr;   // [256][5][HC*NE] raw streams, scoring/dump only
    int dflash_raw4_ring = 256;
    float* dflash_ple4 = nullptr;   // [256][HC*NE] PLE delta per position, scoring only
    float* dflash_ple_pre = nullptr; // scratch: R just before the PLE injection (T rows)
    int dflash_dbg = 16;         // small ring for the raw-row self-check
    bool dflash_on_effective = false;   // set by alloc_stage_expert_vram once the ring is reserved
    int dflash_pend_layer = -1;   // layer whose FFN output is armed for R but not yet folded in
    static bool is_dflash_layer(int l) { return l == 5 || l == 15 || l == 25 || l == 35 || l == 45; }


    void cublas_fp16_gemm(int rows, int cols, int T, const float* x, float* y) {
        f32_to_fp16_vec<<<(((size_t) T * cols + 1) / 2 + 255) / 256, 256, 0, stream>>>(x, x_fp16, (size_t) T * cols);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, rows, T, cols, &alpha,
                     w_fp16, CUDA_R_16F, cols, x_fp16, CUDA_R_16F, cols,
                     &beta, y, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    void dense_q8(const Q8& W, const float* x, float* y, int rows, int cols, int T) {
        if (T > MAX_W) {
            const size_t total = (size_t) rows * cols;
            dequant_q8p_to_fp16<<<((total + 3) / 4 + 255) / 256, 256, 0, stream>>>(W.p, W.s, w_fp16, rows, cols);
            cublas_fp16_gemm(rows, cols, T, x, y);
            return;
        }
        quant_act_multi<<<((cols * T / 16) + 127) / 128, 128, 0, stream>>>(x, xq8, xs8, nullptr, nullptr, cols, T);
        launch_gemm_q8p(W.p, W.s, xq8, xs8, y, rows, cols, T, stream);
    }

    void dense_bf16(const Bf& W, const float* x, float* y, int rows, int cols, int T) {
        if (T > MAX_W && rows >= 64) {
            const size_t total = (size_t) rows * cols;
            bf16_to_fp16_vec<<<((total + 1) / 2 + 255) / 256, 256, 0, stream>>>(W.p, w_fp16, total);
            cublas_fp16_gemm(rows, cols, T, x, y);
            return;
        }
        launch_gemm_bf16(W.p, x, y, rows, cols, T, stream);
    }

    void gr_read_fused(const Dev& gn, const Q8& gd, const Q8& gu, const Bf& gi,
                       const float* bo_prev, const float* inj_prev,
                       Dev& mx, Dev& inj_out, int T) {
        fused_gr_norm_multi<<<dim3(HC, T), 256, 0, stream>>>(R.p, gn.p, bo_prev, inj_prev, xn.p, NE, HC, EPS, xq8, xs8);
        launch_gr_down_inj_q8(xn.p, xq8, xs8, gd.p, gd.s, gi.p, lo.p, inj_out.p, HCD, HCLR, HC, T, stream);
        quant_act_multi<<<((HCLR * T / 16) + 127) / 128, 128, 0, stream>>>(lo.p, xq8, xs8, nullptr, nullptr, HCLR, T);
        launch_gr_up_mean_q8(xn.p, xq8, xs8, gu.p, gu.s, mx.p, NE, HCLR, HC, T, stream);
    }

    // Record forward pass for `T` tokens (`1 <= T <= MAX_W`).
    // ---- WZY_TP (P4-T0, off by default): cross-card peer plane + chunked cold service ----
    // Point this stage at the other stage's `block` buffer.  The engine enables peer access before
    // this runs, so the peer pointer is usable from this device (measured 3.99 us per 40 KiB read).
    bool tp_wire_peer(const StageGpu* peer, std::string& err) {
        if (peer == nullptr) { err = "tp: no peer stage"; return false; }
        if (block.p == nullptr || peer->block.p == nullptr) { err = "tp: block buffers not allocated yet"; return false; }
        tp_peer_block = peer->block.p;
        // T2: attention partial buffer (the attention head-split all-reduce reads it over NVLink).
        if (tp_attn_part.p == nullptr || peer->tp_attn_part.p == nullptr) {
            err = "tp: attn partial buffers not allocated yet";
            return false;
        }
        tp_peer_attn = peer->tp_attn_part.p;
        return true;
    }
    // Prove the peer plane before anything depends on it: pattern on both cards, sum on this one, check.
    bool tp_selftest(int n, std::string& err) {
        if (tp_peer_block == nullptr || block.p == nullptr) { err = "tp: selftest needs the wired peer"; return false; }
        std::vector<float> a((size_t) n, 1.f), b((size_t) n, 2.f), out((size_t) n, 0.f);
        CHECK(cudaSetDevice(dev));
        CHECK(cudaMemcpy(block.p, a.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy((void*) tp_peer_block, b.data(), (size_t) n * 4, cudaMemcpyHostToDevice));   // NVLink write
        tp_allreduce(block.p, block.p, tp_peer_block, n, stream);
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(out.data(), block.p, (size_t) n * 4, cudaMemcpyDeviceToHost));
        bool ok = out[0] == 3.f && out[n - 1] == 3.f && out[n / 2] == 3.f;
        // leave both buffers clean: the compute path expects zeros there at boot
        CHECK(cudaMemset(block.p, 0, (size_t) n * 4));
        CHECK(cudaMemset((void*) tp_peer_block, 0, (size_t) n * 4));
        if (!ok) err = "tp: peer all-reduce gave the wrong sum";
        return ok;
    }
    // When `save_snaps == true` (`T > 1` speculative verify), GDN & PLE states in global memory are NOT overwritten;
    // instead per-step snapshots [0..T-1] are written to `conv_snaps`, `ssm_snaps`, `ple_snaps` so `commit_window(acc)`
    // commits the exact accepted prefix in 0.1 ms!
    void record_forward(const int* h_pos, const float* h_emb, const float* h_ple,
                        int T, bool run_head, bool save_snaps,
                        const uint8_t* host_pack = nullptr, CpuMoePool* cpu_pool = nullptr, bool want_top16 = false,
                        int snap_offset = 0, bool inline_service = false,
                        StageGpu* peer_s0 = nullptr, uint32_t peer_base = 0, int* peer_l0 = nullptr,
                        int* self_l = nullptr, const int* toks = nullptr, const int* h_pos_rows = nullptr,
                        const unsigned int* h_win_mask = nullptr, const int* h_par = nullptr) {
        CHECK(cudaSetDevice(dev));
        tp_served = l_begin;   // WZY_TP: the chunked service owes every layer of this pass
        const uint32_t tp_base = tp_seq;   // TP2: lockstep sequence base for this pass
        // WZY_LAYER_PROF=1: time one layer's phases with CUDA events (one-shot, then stays off).
        static const bool lp_on = std::getenv("WZY_LAYER_PROF") != nullptr;
        // DFlash2 feature tap: the ring is allocated in `alloc_stage_expert_vram` BEFORE the expert budget
        // is computed, so the pool shrinks by the right number of slots instead of hitting OOM later.
        static const bool dflash_on = std::getenv("WZY_DFLASH_CAP") != nullptr || std::getenv("WZY_DFLASH") != nullptr;
        if (dflash_on && dflash_feat == nullptr) {
            dflash_on_effective = false;   // not reserved for this stage yet: skip the tap
        }
        (void) dflash_on_effective;
        static cudaEvent_t lp_e[5] = {nullptr};
        static bool lp_ready = false, lp_done = false, lp_pending = false;
        static int lp_T = 0;
        if (lp_on && lp_pending) {
            float ms[4] = {0, 0, 0, 0};
            for (int i = 0; i < 4; ++i) CHECK(cudaEventElapsedTime(&ms[i], lp_e[i], lp_e[i + 1]));
            std::fprintf(stderr,
                         "[layer-prof dev=%d T=%d] gr_read=%.3f attention=%.3f router=%.3f moe=%.3f total=%.3f ms | x48 ~ %.1f ms/window%c",
                         dev, lp_T, ms[0], ms[1], ms[2], ms[3], ms[0] + ms[1] + ms[2] + ms[3],
                         (ms[0] + ms[1] + ms[2] + ms[3]) * 48.0, 10);
            lp_pending = false;
            lp_done = true;
        }
        static long lp_calls = 0;
        static const long lp_at = std::getenv("WZY_LAYER_PROF_AT") ? std::atol(std::getenv("WZY_LAYER_PROF_AT")) : 100;
        const bool lp_here = lp_on && !lp_done && (++lp_calls > lp_at);
        if (lp_on && !lp_ready) {
            for (int i = 0; i < 5; ++i) CHECK(cudaEventCreate(&lp_e[i]));
            lp_ready = true;
        }
        auto LP = [&](int i, int lay) { if (lp_here && lay == l_begin) CHECK(cudaEventRecord(lp_e[i], stream)); };
        const bool use_cpu_pool = (T <= MAX_W && cpu_pool != nullptr && host_pack != nullptr);
        // WZY_COLD_INLINE=0: do not block the host on cold experts between layers. The host enqueues the
        // whole window first, then cold servicing happens in layer order (the GPU spins on
        // wait_and_add_cold_out until each layer's CPU result lands). Measured GPU utilisation during
        // decode is only ~35%, i.e. the launch pipeline is starved by the per-layer host block, so the
        // enqueue-later ordering is the lever. Default 1 keeps the historical behaviour.
        static const bool cold_inline = std::getenv("WZY_COLD_INLINE")
                                      ? std::atoi(std::getenv("WZY_COLD_INLINE")) != 0 : true;
        // ---- CUDA graph replay (WZY_GRAPH_STAGE0, README 7.15) -------------------------------
        const uint32_t seq_base0 = seq_base;   // restored if instantiate fails (see capture close)
        static const bool graph_on = []() {
            const char* g = std::getenv("WZY_GRAPH_STAGE0");
            return g != nullptr && std::atoi(g) != 0;   // "0" explicitly disables (README 7.15 A/B switch)
        }();
        auto& gex = (graph_execs_cur != nullptr) ? *graph_execs_cur : graph_execs;
        // Each 806-node exec costs tens of MiB of VRAM (see [GRAPH] diagnostics), and the warmup runs
        // wide shapes that decode never produces -- gate capture to the widths decode actually hits.
        static const int graph_maxw = std::getenv("WZY_GRAPH_MAXW") ? std::atoi(std::getenv("WZY_GRAPH_MAXW")) : 4;
        // Batch engine: no `toks` (the host gathers the embedding), so the captured graph carries the
        // pinned H2D copy of `h_emb` instead of an on-device embedding gather. Both are replay-safe.
        // The graph is only valid for windows that GATHER the embedding from d_toks (toks != nullptr): a
        // warmup/prefill pass that copies h_emb instead would otherwise capture under the same key and be
        // replayed for decode.
        const bool graph_shape = graph_on && use_cpu_pool && T <= graph_maxw && h_pos_rows == nullptr
                                 && toks != nullptr && h_toks_g != nullptr;
        unsigned long long gk = 0;
        bool capturing = false, shape_dead = false;
        if (graph_shape) {
            if (toks != nullptr) std::memcpy(h_toks_g, toks, (size_t) T * 4);   // captured H2D copy reads this pinned buffer
            gk = ((unsigned long long) T << 8) | (run_head ? 4ull : 0ull) | (want_top16 ? 2ull : 0ull)
               | (save_snaps ? 1ull : 0ull);
            for (const auto& ge : gex) {
                if (ge.first != gk) continue;
                if (ge.second == nullptr) { shape_dead = true; break; }   // no retry after an OOM
                // Replay: host bookkeeping only, then one launch. The epoch bump is INSIDE the capture,
                // so the next window's handshake ids are armed without any host write or stream sync.
                pending_promo.clear();
                seq_base += (uint32_t) (l_end - l_begin);
                cold_seq = seq_base;
                CHECK(cudaGraphLaunch(ge.second, stream));
                return;
            }
            // First window of this shape: capture this call's enqueue sequence, then launch it.
            if (shape_dead) {
                // plain enqueue (and fix up the window-start bookkeeping the replay path skipped)
                if (!use_cpu_pool) CHECK(cudaMemsetAsync(dmisses, 0, 4, stream));
            } else {
                CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                capturing = true;
            }
        }
        if (seq_base > 0xF0000000u) {   // Stage A: recycle handshake ids (never reached in practice)
            CHECK(cudaStreamSynchronize(stream));
            for (int l = l_begin; l < l_end; ++l) {
                h_cold_req[l].ready_seq = 0u;
                h_cold_req[l].cpu_done_seq = 0u;
            }
            _mm_sfence();
            seq_base = 0u;
            cold_seq = 0u;
            if (d_epoch != nullptr) CHECK(cudaMemsetAsync(d_epoch, 0, 4, stream));
        }
        const uint32_t base_seq = seq_base;   // Stage A: the value the kernels read from *d_epoch
        pending_promo.clear();
        if (!use_cpu_pool) CHECK(cudaMemsetAsync(dmisses, 0, 4, stream));
        CHECK(cudaMemcpyAsync(dpos, h_pos, 4, cudaMemcpyHostToDevice, stream));
        // Tree verify: per-row LOGICAL positions for RoPE (siblings share a depth). `nullptr` = linear.
        if (h_pos_rows != nullptr) {
            CHECK(cudaMemcpyAsync(dpos_rows, h_pos_rows, (size_t) T * 4, cudaMemcpyHostToDevice, stream));
        }
        const int* rope_pos = (h_pos_rows != nullptr) ? dpos_rows : nullptr;
        const unsigned int* d_wmask = nullptr;
        if (h_win_mask != nullptr) {
            CHECK(cudaMemcpyAsync(d_win_mask, h_win_mask, (size_t) T * 4, cudaMemcpyHostToDevice, stream));
            d_wmask = d_win_mask;
        }
        const int* par_use = nullptr;
        if (h_par != nullptr) {
            CHECK(cudaMemcpyAsync(d_par, h_par, (size_t) T * 4, cudaMemcpyHostToDevice, stream));
            par_use = d_par;
        }
        if (l_begin == 0) {
            if (d_emb_table != nullptr && d_toks != nullptr && toks != nullptr) {
                CHECK(cudaMemcpyAsync(d_toks, graph_shape ? (const int*) h_toks_g : toks,
                                      (size_t) T * 4, cudaMemcpyHostToDevice, stream));
                dim3 g_emb((NE + 255) / 256, T);
                mtp_gather_bf16_emb<<<g_emb, 256, 0, stream>>>(d_emb_table, d_toks, mixed.p, T);
            } else {
                CHECK(cudaMemcpyAsync(mixed.p, h_emb, (size_t) T * NE * 4, cudaMemcpyHostToDevice, stream));
            }
            bcast_emb_to_r_kernel<<<dim3(HC, T), 256, 0, stream>>>(mixed.p, R.p);
        }
        if (has_ple) {
            CHECK(cudaMemcpyAsync(d_ple_emb.p, h_ple, (size_t) T * NE * 4, cudaMemcpyHostToDevice, stream));
        }

        RfCtx c;
        c.T = T;
        c.save_snaps = save_snaps;
        c.snap_offset = snap_offset;
        c.h_pos = h_pos;
        c.rope_pos = rope_pos;
        c.d_wmask = d_wmask;
        c.par_use = par_use;
        c.use_cpu_pool = use_cpu_pool;
        c.host_pack = host_pack;
        c.cpu_pool = cpu_pool;
        c.base_seq = base_seq;
        c.tp_base = tp_base;
        c.tp_ar = tp_on && !tp_warmup;
        c.cold_inline = cold_inline;
        c.inline_service = inline_service;
        c.peer_s0 = peer_s0;
        c.peer_base = peer_base;
        c.peer_l0 = peer_l0;
        c.self_l = self_l;
        c.run_head = run_head;
        c.want_top16 = want_top16;

        // P3: the layer loop is five named phases (kernel_registry.cuh). Every phase body is the
        // pre-split inline code, verbatim; stream order is the contract -- do not reorder.
        for (int l = l_begin; l < l_end; ++l) {
            rf_ple_layer(l, c);
            rf_attention_half(l, c, LP);
            rf_ffn_half(l, c, LP);
            if (lp_here && l == l_begin) {
                LP(4, l);
                lp_T = T;
                lp_pending = true;      // computed on the next call: syncing here would deadlock (GPU waits for CPU cold experts)
            }
            c.pending_bo = c.tp_ar ? tp_comb_out.p : comb.p;
            c.pending_inj = inject.p;
            dflash_pend_layer = l;
            rf_service_step(l, c);
        }
        rf_tail(c);
        if (tp_on) tp_seq += (uint32_t) (l_end - l_begin);

        if (capturing) {
            cudaGraph_t g = nullptr;
            CHECK(cudaStreamEndCapture(stream, &g));
            size_t nn = 0;
            cudaGraphGetNodes(g, nullptr, &nn);
            cudaGraphExec_t ex = nullptr;
            cudaError_t ie = cudaGraphInstantiate(&ex, g, 0);
            if (ie == cudaSuccess) {
                gex.push_back({gk, ex});
                std::fprintf(stderr, "[GRAPH] shape=%llx nodes=%zu instantiated%c",
                             (unsigned long long) gk, nn, (char) 10);
                cudaGraphDestroy(g);
                CHECK(cudaGraphLaunch(ex, stream));   // the capture window must still execute
            } else {
                gex.push_back({gk, nullptr});   // never retry this shape
                cudaGraphDestroy(g);
                size_t fr = 0, tt = 0;
                cudaMemGetInfo(&fr, &tt);
                std::fprintf(stderr, "[GRAPH] shape=%llx nodes=%zu instantiate FAILED (%s) free=%.1f MiB -- enqueue fallback%c",
                             (unsigned long long) gk, nn, cudaGetErrorString(ie), (double) fr / 1048576.0, (char) 10);
                // The captured call never executed (d_epoch NOT bumped) but already advanced the host
                // bookkeeping: undo it and re-run the body once, landing on the plain-enqueue path.
                seq_base = seq_base0;
                cold_seq = seq_base0;
                record_forward(h_pos, h_emb, h_ple, T, run_head, save_snaps, host_pack, cpu_pool,
                               want_top16, snap_offset, inline_service, peer_s0, peer_base, peer_l0,
                               self_l, toks, h_pos_rows, h_win_mask, h_par);
                return;
            }
        }
    }
    // ---- P3 phases of record_forward (map: kernel_registry.cuh) --------------------------------
    // Each body is the pre-split inline code verbatim; the aliases below re-create the original
    // local names from RfCtx so every launch keeps identical arguments and stream order.

    void rf_ple_layer(int l, RfCtx& c) {
        const int T = c.T;
        const bool save_snaps = c.save_snaps;
        const int snap_offset = c.snap_offset;
        const int* h_pos = c.h_pos;
        const int* par_use = c.par_use;
        const float*& pending_bo = c.pending_bo;
        const float*& pending_inj = c.pending_inj;
            if (l == 1 && has_ple) {
                if (pending_bo) {
                    gr_write_multi<<<dim3(80, T), 256, 0, stream>>>(R.p, pending_bo, pending_inj, NE, HC);
                    pending_bo = nullptr; pending_inj = nullptr;
                }
                if (dflash_ple4 != nullptr && dflash_ple_pre != nullptr && T * HCD * 4 <= 8u * HCD * 4u) {
                    CHECK(cudaMemcpyAsync(dflash_ple_pre, R.p, (size_t) T * HCD * 4,
                                          cudaMemcpyDeviceToDevice, stream));
                }
                ple_group_multi<<<dim3(HC, T), 256, 0, stream>>>(R.p, ple_nq.p, ple_q.p, NE, HC, EPS);
                dense_bf16(ple_wk, d_ple_emb.p, ple_k.p, HCD, NE, T);
                ple_group_multi<<<dim3(HC, T), 256, 0, stream>>>(ple_k.p, ple_nk.p, ple_k.p, NE, HC, EPS);
                dense_bf16(ple_wv, d_ple_emb.p, ple_v.p, NE, NE, T);
                ple_gate_gv_multi<<<dim3(HC, T), 256, 0, stream>>>(ple_k.p, ple_q.p, ple_v.p, ple_gat.p, HC, NE);
                ple_group_multi<<<dim3(HC, T), 256, 0, stream>>>(ple_gat.p, ple_nc.p, ple_n.p, NE, HC, EPS);
                ple_conv_multi<<<(HCD + 255) / 256, 256, 0, stream>>>(
                    ple_n.p, ple_cv.p, ple_hist.p, ple_gat.p, R.p, HCD, PLE_NG, PLE_KERN, T,
                    save_snaps ? (ple_snaps.p + (size_t) snap_offset * HCD * PLE_HIST) : nullptr, par_use);
                if (dflash_ple4 != nullptr && dflash_ple_pre != nullptr && T * HCD * 4 <= 8u * HCD * 4u) {
                    dflash_ple_delta_kernel<<<(HCD + 255) / 256, 256, 0, stream>>>(
                        R.p, dflash_ple_pre, dflash_ple4, HCD, T, *h_pos, dflash_raw4_ring);
                }
            }

    }

    template <class LPF>
    void rf_attention_half(int l, RfCtx& c, LPF&& LP) {
        LayerW& w = L[l];
        const int T = c.T;
        const bool save_snaps = c.save_snaps;
        const int snap_offset = c.snap_offset;
        const int* h_pos = c.h_pos;
        const int* rope_pos = c.rope_pos;
        const unsigned int* d_wmask = c.d_wmask;
        const int* par_use = c.par_use;
        const float* pending_bo = c.pending_bo;
        const float* pending_inj = c.pending_inj;
        static const bool dflash_on = std::getenv("WZY_DFLASH_CAP") != nullptr || std::getenv("WZY_DFLASH") != nullptr;
            // Attention half: fold previous layer's FFN gr_write straight into this gr_read!
            LP(0, l);
            gr_read_fused(w.hc_norm[0], w.hc_down[0], w.hc_up[0], w.hc_inj[0], pending_bo, pending_inj, mixed, inject, T);
            // R now holds the COMPLETED output of `dflash_pend_layer` (before this layer's PLE injection),
            // which is exactly what the DFlash2 drafter was trained on.
            if (dflash_on && dflash_feat != nullptr && is_dflash_layer(dflash_pend_layer)) {
                const int lslot = dflash_pend_layer / 10;
                dflash_feat_capture_kernel<<<(NE + 255) / 256, 256, 0, stream>>>(
                    R.p, dflash_feat, NE, HC, T, *h_pos, dflash_ring, lslot);
                if (dflash_raw4 != nullptr) {
                    dflash_raw4_capture_kernel<<<(HCD + 255) / 256, 256, 0, stream>>>(
                        R.p, dflash_raw4, NE, HC, T, *h_pos, dflash_raw4_ring, lslot);
                }
            }
            LP(1, l);

            if (!w.qsa) {
                // WZY_TP (T2): head-parallel GDN -- this card runs ah_vh value heads (q/k duplicated), so
                // every stride below is the LOCAL geometry; the wout output is a partial sum that the
                // cross-card all-reduce at the end of this branch turns into the full attention output.
                const int lvh = ah_vh, lqkv = ah_qkv, lgv = ah_gv;
                if (T > MAX_W) {
                    dense_q8(w.qkv, mixed.p, qkv.p, lqkv, NE, T);
                    dense_q8(w.wgate, mixed.p, z.p, lgv, NE, T);
                } else {
                    quant_act_multi<<<((NE * T / 16) + 127) / 128, 128, 0, stream>>>(mixed.p, xq8, xs8, nullptr, nullptr, NE, T);
                    launch_gemm_q8p(w.qkv.p, w.qkv.s, xq8, xs8, qkv.p, lqkv, NE, T, stream);
                    launch_gemm_q8p(w.wgate.p, w.wgate.s, xq8, xs8, z.p, lgv, NE, T, stream);
                }
                float* c_snap = save_snaps ? (conv_snaps.p + ((size_t) w.gdn_local * snap_rows + snap_offset) * lqkv * 3) : nullptr;
                float* s_snap = save_snaps ? (ssm_snaps.p + ((size_t) w.gdn_local * snap_rows + snap_offset) * lvh * ST * ST) : nullptr;

                fused_gdn_conv_l2_multi<<<lqkv / 128, 128, 0, stream>>>(
                    conv[l].p, qkv.p, w.conv1d.p, convout.p, lqkv, 2 * GH, EPS, T, c_snap, par_use);
                fused_gdn_ab_multi<<<(2 * lvh + 7) / 8, 256, 0, stream>>>(
                    mixed.p, w.alpha.p, w.beta.p, w.dtb.p, w.ssm_a.p, decay.p, bt.p, NE, lvh, T);
                fused_gdn_step_norm_multi<<<lvh, dim3(128, 4), 0, stream>>>(
                    ssm[l].p, convout.p, decay.p, bt.p, z.p, w.ssm_norm.p, EPS, on.p, GH, lvh, T, s_snap, par_use,
                    tp_attn_split ? tp_ah0 : 0);
                if (tp_attn_split && c.tp_ar) {
                    // T2: partial attention output -> NVLink all-reduce into block.p (both cards hold half
                    // the value heads; block.p must be the FULL attention output for the FFN half).
                    dense_q8(w.wout, on.p, tp_attn_part.p, NE, lgv, T);
                    tp_signal_kernel<<<1, 1, 0, stream>>>(d_tp_flag + 48 + l, d_tp_seq, l - l_begin);
                    tp_ar_wait_kernel<<<(T * NE + 255) / 256, 256, 0, stream>>>(
                        block.p, tp_attn_part.p, tp_peer_attn, tp_peer_flag + 48 + l, d_tp_seq, l - l_begin, T * NE);
                } else {
                    dense_q8(w.wout, on.p, block.p, NE, lgv, T);
                }
            } else {
                const int ql = w.qsa_local;
                if (T > MAX_W) {
                    dense_q8(w.wq, mixed.p, qg.p, 2 * QD, NE, T);
                    dense_q8(w.wk, mixed.p, kk.p, KVD, NE, T);
                    dense_q8(w.wv, mixed.p, vv.p, KVD, NE, T);
                } else {
                    quant_act_multi<<<((NE * T / 16) + 127) / 128, 128, 0, stream>>>(mixed.p, xq8, xs8, nullptr, nullptr, NE, T);
                    launch_gemm_q8p(w.wq.p, w.wq.s, xq8, xs8, qg.p, 2 * QD, NE, T, stream);
                    launch_gemm_q8p(w.wk.p, w.wk.s, xq8, xs8, kk.p, KVD, NE, T, stream);
                    launch_gemm_q8p(w.wv.p, w.wv.s, xq8, xs8, vv.p, KVD, NE, T, stream);
                }

                dense_bf16(w.idx_k, mixed.p, idx_raw.p, IDX_DIM, NE, T);
                dense_bf16(w.idx_q, mixed.p, q_idx.p, IDX_HEADS * IDX_DIM, NE, T);
                fused_head_norm_rope_multi<<<dim3(QH, T), 128, 0, stream>>>(
                    qg.p, w.q_norm.p, cos_tab.p, sin_tab.p, dpos, QH, HD, 2 * HD, 2 * QD, EPS, rope_pos);
                fused_head_norm_rope_multi<<<dim3(KVH, T), 128, 0, stream>>>(
                    kk.p, w.k_norm.p, cos_tab.p, sin_tab.p, dpos, KVH, HD, HD, KVD, EPS, rope_pos);
                fused_head_norm_rope_multi<<<dim3(IDX_HEADS, T), 128, 0, stream>>>(
                    q_idx.p, w.idx_qn.p, cos_tab.p, sin_tab.p, dpos, IDX_HEADS, IDX_DIM, IDX_DIM, IDX_HEADS * IDX_DIM, EPS, rope_pos);

                signed char* l_vkq = vk_q + (size_t) ql * KV_VRAM_RING * KVD;
                unsigned short* l_vks = vk_s + (size_t) ql * KV_VRAM_RING * KV_SC_PER_CELL;
                signed char* l_vvq = vv_q + (size_t) ql * KV_VRAM_RING * KVD;
                unsigned short* l_vvs = vv_s + (size_t) ql * KV_VRAM_RING * KV_SC_PER_CELL;

                signed char* l_hkq = hk_q ? (hk_q + (size_t) ql * ctx_max * KVD) : nullptr;
                unsigned short* l_hks = hk_s ? (hk_s + (size_t) ql * ctx_max * KV_SC_PER_CELL) : nullptr;
                signed char* l_hvq = hv_q ? (hv_q + (size_t) ql * ctx_max * KVD) : nullptr;
                unsigned short* l_hvs = hv_s ? (hv_s + (size_t) ql * ctx_max * KV_SC_PER_CELL) : nullptr;

                kv_append_int8_multi<<<dim3(8, T), 64, 0, stream>>>(
                    kk.p, vv.p, l_vkq, l_vks, l_vvq, l_vvs, l_hkq, l_hks, l_hvq, l_hvs, dpos, KV_VRAM_RING, ctx_max);

                float* l_tail = idx_tail.p + (size_t) ql * (IDX_BLK - 1) * IDX_DIM;
                float* l_dead = idx_dead.p + (size_t) ql * IDX_DIM;
                float* l_pool = idx_pooled.p + (size_t) ql * idx_pool_stride * IDX_DIM;

                float* t_snap = (save_snaps && idx_tail_snaps.p) ? (idx_tail_snaps.p + ((size_t) ql * snap_rows + snap_offset) * (IDX_BLK - 1) * IDX_DIM) : nullptr;
                float* d_snap = (save_snaps && idx_dead_snaps.p) ? (idx_dead_snaps.p + ((size_t) ql * snap_rows + snap_offset) * IDX_DIM) : nullptr;
                float* p_snap = (save_snaps && idx_pool_snaps.p) ? (idx_pool_snaps.p + ((size_t) ql * snap_rows + snap_offset) * 2 * IDX_DIM) : nullptr;
                qsa_indexer_append_multi<<<1, 128, 0, stream>>>(
                    idx_raw.p, w.idx_kn.p, cos_tab.p, sin_tab.p, dpos, l_tail, l_dead, l_pool, ctx_max, EPS, T,
                    t_snap, d_snap, p_snap);

                const int max_b = std::min(ctx_max / IDX_BLK + 2, (*h_pos + T) / IDX_BLK + 4);
                if (*h_pos + T > IDX_TOPK) {
                    pf_qsa_block_scores_wmma<<<dim3((max_b + 63) / 64, 1), 256, 0, stream>>>(
                        l_pool, q_idx.p, dpos, max_b, idx_scores.p, 0, T);
                    pf_qsa_tail_score_kernel<<<T, 128, 0, stream>>>(
                        l_dead, q_idx.p, dpos, max_b, idx_scores.p, 0);
                }
                qsa_block_topk_multi<<<T, 256, 0, stream>>>(
                    idx_scores.p, dpos, max_b, sel_ids, sel_cnt);

                if (*h_pos + T > KV_VRAM_RING && l_hkq != nullptr) {
                    // Above 32K context: GQA-12 Tensor-Core kernel reads each PCIe host KV cell ONCE for all 12 query heads (12x less PCIe traffic!)
                    pf_qsa_wmma_sparse_attn<<<dim3(KVH, T), 256, 0, stream>>>(
                        qg.p, l_vkq, l_vks, l_vvq, l_vvs, l_hkq, l_hks, l_hvq, l_hvs, sel_ids, dpos, nullptr, KV_VRAM_RING, attn.p);
                } else {
                    qsa_attend_int8_sparse_multi<<<dim3(QH, T), 256, 0, stream>>>(
                        qg.p, l_vkq, l_vks, l_vvq, l_vvs, l_hkq, l_hks, l_hvq, l_hvs, sel_ids, dpos, attn.p, KV_VRAM_RING, d_wmask);
                }
                dense_q8(w.wo, attn.p, block.p, NE, QD, T);
                // NOTE (TP2 T1): QSA output is duplicated across the cards (no cross-card sum) -- see the GDN branch.
            }

    }

    template <class LPF>
    void rf_ffn_half(int l, RfCtx& c, LPF&& LP) {
        LayerW& w = L[l];
        const int T = c.T;
        const uint8_t* host_pack = c.host_pack;
        CpuMoePool* cpu_pool = c.cpu_pool;
            // TP2: before this layer's combine overwrites `comb.p`, make sure the peer card has finished
            // reading it (its all-reduce for layer l-1 reads our comb.p over NVLink).
            if (c.tp_ar && l > l_begin && tp_peer_ar_done != nullptr) {
                tp_ar_done_wait_kernel<<<1, 1, 0, stream>>>(tp_peer_ar_done + l - 1, d_tp_seq, l - 1 - l_begin);
            }
            // FFN half: fold Attention's gr_write straight into FFN's gr_read!
            // Note: `inject` holds Attention's inject; save to `ple_q` (unused scratch) or write before overwriting `inject`
            LP(2, l);
            gr_write_multi<<<dim3(80, T), 256, 0, stream>>>(R.p, block.p, inject.p, NE, HC);
            gr_read_fused(w.hc_norm[1], w.hc_down[1], w.hc_up[1], w.hc_inj[1], nullptr, nullptr, mixed2, inject, T);

            // Quantize `mixed2` ONCE into BOTH 32-wide (for shared expert) AND 16-wide (for NVFP4 routed experts)!
            quant_act_multi<<<((NE * T / 16) + 127) / 128, 128, 0, stream>>>(mixed2.p, eq32, es32, eq16, es16, NE, T);

            // F1 (README 7.16): router gemm + sgate gemm + top-10 in one launch (bit-identical order)
            router_gate_top10_fused<<<T, 512, 0, stream>>>(
                w.g_inp.p, w.s_gate_inp.p, mixed2.p, slog.p, sgate.p, (int*) sids.p, swts.p, NE);
            LP(3, l);
            const int total_k = T * TOPK;
            if (T <= MAX_W && cpu_pool != nullptr && host_pack != nullptr) {
                split_route_hit_cold_kernel<<<1, 512, 0, stream>>>(
                    (const int*) sids.p, swts.p, T, d_lut, l, dslots, res_swts.p,
                    grp_slot, grp_cnt, grp_e, d_ngroups, eq16, es16, d_cold_req + l,
                    d_epoch, l - l_begin, static_cap, d_adapt_ref, mkey + l,
                    tp_eid_lo, tp_eid_hi, tp_zip_slot,
                    tp_owner_mode ? d_tp_owner : nullptr, tp_card, d_use);

                launch_gemm_q8p(w.sh_gate.p, w.sh_gate.s, eq32, es32, sff.p, NFF, NE, T, stream);
                launch_gemm_q8p(w.sh_up.p, w.sh_up.s, eq32, es32, sup.p, NFF, NE, T, stream);
                silu_mul_quant32_multi<<<((NFF * T / 32) + 127) / 128, 128, 0, stream>>>(sff.p, sup.p, xq8, xs8, (NFF / 32) * T);
                launch_gemm_q8p(w.sh_down.p, w.sh_down.s, xq8, xs8, sshared.p, NE, NFF, T, stream);

                exp_gu_quant_grouped<<<dim3(NFF / 16, total_k), 256, 0, stream>>>(
                    xblobs, grp_slot, grp_cnt, grp_e, d_ngroups, eq16, es16, dq16, ds16);
                exp_down_2r_grouped<<<dim3(NE / 64, total_k), 256, 0, stream>>>(
                    xblobs, grp_slot, grp_cnt, grp_e, d_ngroups, dq16, ds16, parts.p);
                moe_combine_shared_multi<<<dim3((NE + 255) / 256, T), 256, 0, stream>>>(
                    parts.p, res_swts.p, sshared.p, sgate.p, comb.p, NE, TOPK,
                    (tp_on && (tp_owner_mode ? (tp_card != 0) : (tp_eid_lo > 0))) ? 0 : 1);
                wait_and_add_cold_out_kernel<<<(T * NE + 255) / 256, 256, 0, stream>>>(
                    comb.p, d_cold_out[l], d_cold_req + l, d_epoch, l - l_begin, T * NE, mkey + l);
            } else {
                if (T > MAX_W) {
                    dense_q8(w.sh_gate, mixed2.p, sff.p, NFF, NE, T);
                    dense_q8(w.sh_up, mixed2.p, sup.p, NFF, NE, T);
                } else {
                    launch_gemm_q8p(w.sh_gate.p, w.sh_gate.s, eq32, es32, sff.p, NFF, NE, T, stream);
                    launch_gemm_q8p(w.sh_up.p, w.sh_up.s, eq32, es32, sup.p, NFF, NE, T, stream);
                }
                silu_mul_multi<<<(NFF * T + 255) / 256, 256, 0, stream>>>(sff.p, sup.p, tmp_ff.p, NFF * T);
                dense_q8(w.sh_down, tmp_ff.p, sshared.p, NE, NFF, T);
                launch_gemm_bf16(w.s_gate_inp.p, mixed2.p, sgate.p, 1, NE, T, stream);

                map_slots_lut_multi<<<(total_k + 31) / 32, 32, 0, stream>>>((const int*) sids.p, total_k, d_lut, l, dslots, dmisses, mkey,
                                                                             tp_eid_lo, tp_eid_hi, tp_zip_slot, (float*) swts.p,
                                                                             tp_owner_mode ? d_tp_owner : nullptr, tp_card);
                if (T == 1) {
                    exp_scales_multi<<<(total_k + 31) / 32, 32, 0, stream>>>(xblobs, d_pack, dslots, total_k, exsc.p);
                    exp_gu_vec<<<(total_k * NFF + 7) / 8, 256, 0, stream>>>(xblobs, d_pack, dslots, total_k, eq16, es16, ffact.p, exsc.p);
                    quant_act_multi<<<((total_k * NFF / 16) + 127) / 128, 128, 0, stream>>>(ffact.p, nullptr, nullptr, dq16, ds16, NFF, total_k);
                    exp_down_vec<<<(total_k * NE + 7) / 8, 256, 0, stream>>>(xblobs, d_pack, dslots, total_k, dq16, ds16, parts.p, exsc.p);
                } else {
                    group_experts_kernel<<<1, 512, 0, stream>>>((const int*) sids.p, dslots, total_k, grp_slot, grp_cnt, grp_e, d_ngroups);
                    exp_gu_grouped<<<(total_k * NFF + 7) / 8, 256, 0, stream>>>(
                        xblobs, d_pack, grp_slot, grp_cnt, grp_e, d_ngroups, total_k, eq16, es16, ffact.p, nullptr);
                    quant_act_multi<<<((total_k * NFF / 16) + 127) / 128, 128, 0, stream>>>(ffact.p, nullptr, nullptr, dq16, ds16, NFF, total_k);
                    exp_down_grouped<<<(total_k * NE + 31) / 32, 256, 0, stream>>>(
                        xblobs, d_pack, grp_slot, grp_cnt, grp_e, d_ngroups, total_k, dq16, ds16, parts.p, nullptr);
                }
                moe_combine_shared_multi<<<dim3((NE + 255) / 256, T), 256, 0, stream>>>(
                    parts.p, swts.p, sshared.p, sgate.p, comb.p, NE, TOPK,
                    (tp_on && (tp_owner_mode ? (tp_card != 0) : (tp_eid_lo > 0))) ? 0 : 1);
            }
            if (c.tp_ar) {
                // TP2 lockstep: publish this card's partial (after a system fence), then read the peer's and
                // write the all-reduced output. peer_flag/peer_comb are the peer card's buffers over NVLink.
                tp_signal_kernel<<<1, 1, 0, stream>>>(d_tp_flag + l, d_tp_seq, l - l_begin);
                tp_ar_wait_kernel<<<(T * NE + 255) / 256, 256, 0, stream>>>(
                    tp_comb_out.p, comb.p, tp_peer_comb, tp_peer_flag + l, d_tp_seq, l - l_begin, T * NE);
                tp_signal_kernel<<<1, 1, 0, stream>>>(d_tp_ar_done + l, d_tp_seq, l - l_begin);   // peer may reuse its comb now
            }
            static const bool tp_dump = std::getenv("WZY_TP_DUMP") != nullptr;
            if (tp_dump && d_tp_dbg != nullptr) {
                tp_dbg_sum_kernel<<<1, 1, 0, stream>>>(c.tp_ar ? tp_comb_out.p : comb.p, T * NE, d_tp_dbg + l);
            }
            // Width-invariance probe (WZY_DBG_TOPS): signature of row 0 only, so the comparison
            // between W=1 and W>1 is about row 0's arithmetic, never about the extra rows.
            static const bool dbg_sel = std::getenv("WZY_DBG_TOPS") != nullptr;
            if (dbg_sel && d_dbg_sel != nullptr && T >= 1 && (l - l_begin) < DBG_SEL_SLOTS) {
                dbg_probe_layer<<<1, 1, 0, stream>>>((const int*) sids.p, comb.p, TOPK, NE,
                                                    d_dbg_sel + (size_t) (l - l_begin) * DBG_SEL_STRIDE);
            }
    }

    void rf_service_step(int l, RfCtx& c) {
        const int T = c.T;
        const bool inline_service = c.inline_service;
        const bool use_cpu_pool = c.use_cpu_pool;
        const bool cold_inline = c.cold_inline;
        const uint32_t base_seq = c.base_seq;
        const uint8_t* host_pack = c.host_pack;
        CpuMoePool* cpu_pool = c.cpu_pool;
        StageGpu* peer_s0 = c.peer_s0;
        const uint32_t peer_base = c.peer_base;
        int* peer_l0 = c.peer_l0;
        int* self_l = c.self_l;
            if (inline_service && use_cpu_pool && cold_inline && l > l_begin) {
                service_one_cold_layer(l - 1, host_pack, cpu_pool, base_seq, T, false);
            }
            if (c.tp_ar) {   // TP2 lockstep: NON-blocking opportunistic service (enqueue-first)
                // The enqueue loop must run ahead of the GPUs: blocking here (wait for layer l, serve, then
                // launch layer l+1) leaves the stream one layer deep, so every layer pays a full
                // GPU-finish -> host-pool -> launch round trip (~1.1 ms/layer).  Instead enqueue the whole
                // window first, serving only layers that BOTH cards have already published, in order; the
                // engine drains the rest right after record_forward returns (tp_drain_pairs, blocking).
                if (self_l == nullptr || peer_s0 == nullptr || peer_l0 == nullptr) return;
                while (*self_l < l_end) {
                    const int sl = *self_l;
                    const uint32_t ws = base_seq + (uint32_t) (sl - l_begin) + 1u;
                    const uint32_t wp = peer_base + (uint32_t) (sl - peer_s0->l_begin) + 1u;
                    if (h_cold_req[sl].ready_seq != ws) break;
                    if (peer_s0->h_cold_req[sl].ready_seq != wp) break;
                    tp_service_layer_pair(sl, peer_s0, host_pack, cpu_pool, base_seq, peer_base, T);
                    *self_l = sl + 1;
                    *peer_l0 = sl + 1;
                }
                // Bound the launch queue: ~24 layers deep is the empirically safe depth (see tp_chunk warmup);
                // beyond it, block-drain this card's pair up to the layer just enqueued.
                static const int tp_lead = std::getenv("WZY_TP_LEAD") ? std::max(2, std::atoi(std::getenv("WZY_TP_LEAD"))) : 8;
                if (l - *self_l + 1 >= tp_lead) {
                    tp_drain_pairs(l + 1, peer_s0, host_pack, cpu_pool, base_seq, peer_base, T, self_l);
                    *peer_l0 = *self_l;
                }
                return;
            }
            // WZY_TP chunked service: keep the enqueue at most `tp_chunk` layers deep, then let the host catch up
            if (!inline_service && use_cpu_pool && tp_chunk > 0 && (l + 1 - tp_served) >= tp_chunk) {
                for (; tp_served <= l; ++tp_served) service_one_cold_layer(tp_served, host_pack, cpu_pool, base_seq, T, false);
            }
            if (tp_chunk == 0 && peer_s0 != nullptr && peer_l0 != nullptr && use_cpu_pool) {
                while (*peer_l0 < peer_s0->l_end) {
                    const uint32_t want0 = peer_base + (uint32_t) (*peer_l0 - peer_s0->l_begin) + 1u;
                    if (peer_s0->h_cold_req[*peer_l0].ready_seq != want0) break;
                    peer_s0->service_one_cold_layer(*peer_l0, host_pack, cpu_pool, peer_base, T, false);
                    ++(*peer_l0);
                }
            }
            if (tp_chunk == 0 && self_l != nullptr && use_cpu_pool && (peer_s0 == nullptr || peer_l0 == nullptr || *peer_l0 >= peer_s0->l_end)) {
                while (*self_l <= l) {
                    const uint32_t want_s = base_seq + (uint32_t) (*self_l - l_begin) + 1u;
                    if (h_cold_req[*self_l].ready_seq != want_s) break;
                    service_one_cold_layer(*self_l, host_pack, cpu_pool, base_seq, T, false);
                    ++(*self_l);
                }
            }
    }

    void rf_tail(RfCtx& c) {
        const int T = c.T;
        const bool use_cpu_pool = c.use_cpu_pool;
        const bool run_head = c.run_head;
        const bool want_top16 = c.want_top16;
        const bool inline_service = c.inline_service;
        const bool cold_inline = c.cold_inline;
        const uint8_t* host_pack = c.host_pack;
        CpuMoePool* cpu_pool = c.cpu_pool;
        const uint32_t base_seq = c.base_seq;
        const float*& pending_bo = c.pending_bo;
        const float*& pending_inj = c.pending_inj;
        // Stage A: arm the NEXT window's handshake epoch. Stream-ordered after every handshake kernel of
        // this window, so their ids are already fixed; the value advances exactly like the old
        // per-layer `++cold_seq` (one window's worth of layer ids, cold-branch windows only).
        if (use_cpu_pool) {
            const unsigned int step = (unsigned int) (l_end - l_begin);
            if (d_epoch != nullptr) bump_epoch_kernel<<<1, 1, 0, stream>>>(d_epoch, step);
            seq_base += step;
            cold_seq = seq_base;   // the base the engine reads for the NEXT window
        }
        // WZY_TP (T2 + CUDA graph): advance the device-side lockstep sequence base for the NEXT window.  Captured
        // inside the graph, so a replay re-arms itself without any host write.
        if (c.tp_ar && d_tp_seq != nullptr)
            tp_bump_seq_kernel<<<1, 1, 0, stream>>>(d_tp_seq, (unsigned int) (l_end - l_begin));

        if (pending_bo) {
            gr_write_multi<<<dim3(80, T), 256, 0, stream>>>(R.p, pending_bo, pending_inj, NE, HC);
            pending_bo = nullptr; pending_inj = nullptr;
        }

        if (has_head && run_head) {
            // Save pre-head residual R [T, HCD] for MTP Drafter!
            CHECK(cudaMemcpyAsync(R_pre_head.p, R.p, (size_t) T * HCD * 4, cudaMemcpyDeviceToDevice, stream));
            Dev dummy_inj; dummy_inj.p = nullptr;
            Bf no_inj; no_inj.p = nullptr;
            gr_read_fused(headnorm, head_down, head_up, no_inj, nullptr, nullptr, mixed, dummy_inj, T);
            dense_q8(headq, mixed.p, hlogits.p, NVOCAB, NE, T);
            if (d_greedy_ids) {
                if (want_top16) row_top16_multi_kernel<<<T, 512, 0, stream>>>(hlogits.p, NVOCAB, d_greedy_ids, d_top16_val, d_top16_id);
                else row_argmax_multi_kernel<<<T, 1024, 0, stream>>>(hlogits.p, NVOCAB, d_greedy_ids);
            }
        }
        if (tp_chunk > 0 && use_cpu_pool) {   // WZY_TP: drain whatever the last chunk left owed
            for (; tp_served < l_end; ++tp_served) service_one_cold_layer(tp_served, host_pack, cpu_pool, base_seq, T, false);
        }
        if (inline_service && use_cpu_pool && l_end > l_begin) {
            if (cold_inline) {
                service_one_cold_layer(l_end - 1, host_pack, cpu_pool, base_seq, T, false);
            } else {
                // Enqueue-first mode: everything after the first layer is still pending, so drain the
                // whole stage in layer order (the GPU is spinning on the earliest unserved layer).
                for (int l = l_begin; l < l_end; ++l)
                    service_one_cold_layer(l, host_pack, cpu_pool, base_seq, T, false);
            }
        }

    }

    static inline long long g_dbg_miss = 0, g_dbg_grp = 0;
    static inline double g_svc_spin_ms = 0.0;
    static inline double g_svc_pool_ms = 0.0;
    static inline int g_svc_calls = 0;

    // ---- P4b: three-tier expert residency (WZY_COLD_TIER, default off = zero behavior change) ----
    //   T_VRAM : h_lut[gkey] >= 0 (static_cap + adapt ring)             -- GPU compute
    //   T_POOL : pinned host pack (host_pack + gkey*PER)                -- CPU pool compute
    //   T_DISK : designated cold-tail experts (WZY_TIER_DISK=N); paged in by pread() into a
    //            swap-pool slot (tier_stage), LRU-evicted under the same-layer pin iron rule.
    bool tier_init(const uint8_t* host_pack_raw, const char* exp_bin_path) {
        const char* e = std::getenv("WZY_COLD_TIER");
        tier_on = (e != nullptr && std::atoi(e) != 0);
        if (!tier_on) return false;
        const int maxg = wzy_tier::kMaxGKeys;
        std::vector<int> lut((size_t) maxg, -1);
        const int ng = (int) h_lut.size();
        for (int g = 0; g < maxg && g < ng; ++g) lut[(size_t) g] = h_lut[(size_t) g];
        tier_res.init_from_lut(lut.data(), maxg);
        tier_ptr.pack_base = host_pack_raw;
        tier_path = exp_bin_path ? exp_bin_path : "";
        tier_pool_slots = std::getenv("WZY_TIER_POOL_SLOTS")
                            ? std::max(1, std::min(256, std::atoi(std::getenv("WZY_TIER_POOL_SLOTS")))) : 64;
        tier_slot_owner.assign((size_t) tier_pool_slots, -1);
        tier_slot_of.assign((size_t) maxg, -1);
        tier_disk_designated.assign((size_t) maxg, 0);
        const int n_disk = std::getenv("WZY_TIER_DISK") ? std::max(0, std::atoi(std::getenv("WZY_TIER_DISK"))) : 0;
        if (n_disk > 0) {
            // Only open the experts.bin fd when the disk tier is actually requested.
            if (tier_fd < 0 && !tier_path.empty()) tier_fd = ::open(tier_path.c_str(), O_RDONLY);
            int marked = 0;
            for (int g = maxg - 1; g >= 0 && marked < n_disk; --g) {
                if (g < l_begin * NEXP || g >= l_end * NEXP) continue;
                if (tier_res.get(g) != wzy_tier::T_POOL) continue;   // skip VRAM experts
                tier_res.evict(g);                                   // T_POOL -> T_DISK
                tier_disk_designated[(size_t) g] = 1;
                ++marked;
            }
            if (tier_stage == nullptr) {
                const size_t need = (size_t) tier_pool_slots * PER;
                if (posix_memalign((void**) &tier_stage, 4096, need) != 0) tier_stage = nullptr;
            }
            if (tier_stage == nullptr || tier_fd < 0) {
                std::fprintf(stderr, "[tier] stage %d: disk tier unavailable (stage=%p fd=%d) -- disabled%c",
                             dev, (void*) tier_stage, tier_fd, (char) 10);
                tier_on = false;
                return false;
            }
        }
        std::fprintf(stderr, "[tier] dev=%d WZY_COLD_TIER on: gkeys=%d vram=%d pool=%d disk=%d pool_slots=%d%c",
                     dev, maxg, tier_res.count(wzy_tier::T_VRAM), tier_res.count(wzy_tier::T_POOL),
                     tier_res.count(wzy_tier::T_DISK), tier_pool_slots, (char) 10);
        return true;
    }
    // Free the swap-pool slot owned by gk (if any).
    void tier_release_slot(int gk) {
        if (gk < 0 || gk >= (int) tier_slot_of.size()) return;
        const int s = tier_slot_of[(size_t) gk];
        if (s >= 0) { tier_slot_owner[(size_t) s] = -1; tier_slot_of[(size_t) gk] = -1; }
    }
    // Adapt-ring promotion (promote_cold): cold expert becomes VRAM-hot; its pool slot is freed.
    void tier_promote(int gk) {
        if (!tier_on || gk < 0 || gk >= wzy_tier::kMaxGKeys) return;
        tier_release_slot(gk);
        tier_res.promote_to_vram(gk);
    }
    // Adapt-ring eviction: VRAM-hot expert drops back to its home cold tier.
    void tier_demote(int gk) {
        if (!tier_on || gk < 0 || gk >= wzy_tier::kMaxGKeys) return;
        const bool was_disk = gk < (int) tier_disk_designated.size() && tier_disk_designated[(size_t) gk];
        tier_res.demote_to(gk, was_disk ? wzy_tier::T_DISK : wzy_tier::T_POOL);
        tier_release_slot(gk);
    }
    // Resolve one cold request's blob pointers before cpu_pool->run():
    //   swap-pool resident -> tier_stage + slot*PER; pack resident -> tier_ptr.blob(gkey) (= host_pack
    //   + gkey*PER); disk miss -> pread() into a free/LRU swap-pool slot, then the slot address.
    // Same-layer pin iron rule: every gkey of this request (plus fresh page-ins) is pinned, so the
    // LRU victim is never an expert this layer is about to compute. Any read failure falls back to
    // the pack address (bytes are identical), so correctness never depends on the disk path.
    void tier_prepare(int n, const int* gkeys, const uint8_t** blobs) {
        if (n > MAX_COLD_GROUPS) n = MAX_COLD_GROUPS;
        for (int i = 0; i < n; ++i) blobs[i] = nullptr;
        if (!tier_on) return;
        int pins[MAX_COLD_GROUPS];
        int n_pins = 0;
        int miss_i[MAX_COLD_GROUPS];
        int n_miss = 0;
        for (int i = 0; i < n; ++i) {
            const int gk = gkeys[i];
            if (gk < 0 || gk >= wzy_tier::kMaxGKeys) continue;
            if (n_pins < MAX_COLD_GROUPS) pins[n_pins++] = gk;
            const int s = tier_slot_of[(size_t) gk];
            if (s >= 0) {
                blobs[i] = tier_stage + (size_t) s * PER;
                tier_res.touch(gk);
            } else if (tier_res.get(gk) == wzy_tier::T_DISK) {
                miss_i[n_miss++] = i;
            } else {
                blobs[i] = tier_ptr.blob(gk);   // pack-resident (also safe for unexpected VRAM gkeys)
                tier_res.touch(gk);
            }
        }
        if (n_miss == 0) { ++tier_fastpaths; return; }   // zero-wakeup fast path: no disk, no eviction
        int cand[256];   // tier_pool_slots <= 256 (clamped in tier_init), so every slot owner is a candidate
        int n_cand = 0;
        for (int s = 0; s < tier_pool_slots && n_cand < 256; ++s)
            if (tier_slot_owner[(size_t) s] >= 0) cand[n_cand++] = tier_slot_owner[(size_t) s];
        for (int m = 0; m < n_miss; ++m) {
            const int i = miss_i[m];
            const int gk = gkeys[i];
            const int already = tier_slot_of[(size_t) gk];
            if (already >= 0) {   // duplicate gkey earlier in this same request: reuse its slot
                blobs[i] = tier_stage + (size_t) already * PER;
                tier_res.touch(gk);
                continue;
            }
            int s = -1;
            for (int k = 0; k < tier_pool_slots; ++k)
                if (tier_slot_owner[(size_t) k] < 0) { s = k; break; }
            if (s < 0) {
                int v = -1;
                if (wzy_tier::LruPicker::pick(tier_res, cand, n_cand, pins, n_pins, nullptr, 0, 1, &v) > 0) {
                    s = tier_slot_of[(size_t) v];
                    tier_res.evict(v);
                    tier_slot_of[(size_t) v] = -1;
                    tier_slot_owner[(size_t) s] = -1;   // release the slot right away: a failed pread below must not leave the evicted gkey as its owner
                    for (int k = 0; k < n_cand; ++k) if (cand[k] == v) { cand[k] = cand[n_cand - 1]; --n_cand; break; }
                    ++tier_evicts;
                }
            }
            if (s < 0) { blobs[i] = tier_ptr.blob(gk); continue; }   // all slots pinned: pack fallback
            uint8_t* dst = tier_stage + (size_t) s * PER;
            const off_t off = (off_t) gk * (off_t) PER;
            size_t got = 0;
            while (got < PER) {
                const ssize_t r = ::pread(tier_fd, dst + got, PER - got, off + (off_t) got);
                if (r < 0) { if (errno == EINTR) continue; break; }
                if (r == 0) break;
                got += (size_t) r;
            }
            if (got != PER) { blobs[i] = tier_ptr.blob(gk); continue; }  // read failed: pack fallback
            tier_slot_owner[(size_t) s] = gk;
            tier_slot_of[(size_t) gk] = s;
            tier_res.page_in(gk);
            blobs[i] = dst;
            if (n_pins < MAX_COLD_GROUPS) pins[n_pins++] = gk;   // freshly paged-in: pinned this layer
            if (n_cand < 256) cand[n_cand++] = gk;
            ++tier_loads;
        }
    }

    void service_one_cold_layer(int l, const uint8_t* host_pack, CpuMoePool* cpu_pool, uint32_t base_seq, int T, bool skip_compute = false) {
        const int total_k = T * TOPK;
        const uint32_t seq = base_seq + (uint32_t) (l - l_begin) + 1u;
        ColdLayerReq* req = h_cold_req + l;
        const auto t_spin0 = std::chrono::steady_clock::now();
        {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t spins = 0;
            while (req->ready_seq != seq) {
                _mm_pause();
                if ((++spins & 0x0FFFFFFFull) == 0) {
                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    cudaError_t pe = cudaPeekAtLastError();
                    cudaError_t sq = cudaStreamQuery(stream);
                    size_t fr = 0, tt = 0; cudaMemGetInfo(&fr, &tt);
                    wzy_trace("[cold] STALL layer=%d dev=%d ready_seq=%u want=%u base_seq=%u n_cold=%d el=%.1fs peekErr=%s(%d) streamQ=%s free=%.0fMiB\n",
                              l, dev, (unsigned) req->ready_seq, seq, base_seq, (int) req->n_cold, el,
                              cudaGetErrorString(pe), (int) pe, cudaGetErrorString(sq), (double) fr / 1048576.0);
                    if (el > 45.0) { wzy_trace("[cold] FATAL stall >45s abort\n"); std::abort(); }
                }
            }
        }
        g_svc_spin_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_spin0).count();
        _mm_lfence();
        std::atomic_thread_fence(std::memory_order_acquire);
        if (skip_compute) {
            if (req->n_cold > 0) {
                _mm_sfence();
                std::atomic_thread_fence(std::memory_order_seq_cst);
                req->cpu_done_seq = seq;
            }
            return;
        }
        total_lookups += total_k;
        int l_miss = 0;
        if (req->n_cold > 0) {
            for (int cg = 0; cg < req->n_cold; ++cg) {
                const int cnt_cg = req->cold_cnt[cg];
                l_miss += cnt_cg;
                if (adapt_cap > 0 && !cold_freq.empty()) {
                    const int gk = req->cold_gkey[cg];
                    if (gk >= l_begin * NEXP && gk < l_end * NEXP) {
                        // Only promote experts routed by confirmed token 0 or >=2 tokens in the window (prevents rejected drafts from polluting VRAM!)
                        const bool confirmed_use = (cnt_cg >= 2 || req->cold_tok[cg][0] == 0);
                        const uint32_t f = confirmed_use ? (cold_freq[gk] += (uint32_t) cnt_cg) : cold_freq[gk];
                        static const uint32_t env_min_f = std::getenv("WZY_PROMO_MIN_F") ? (uint32_t) std::max(1, std::atoi(std::getenv("WZY_PROMO_MIN_F"))) : 4u;
                        const uint32_t min_f = env_min_f;
                        // README 7.13: push EVERY eligible candidate. The old `pending_promo.size() < max_q`
                        // cutoff here made the queued subset depend on the kernel's nondeterministic
                        // atomicAdd service order -- the root cause of irreproducible greedy decode.
                        // The queue cap is applied deterministically in promote_cold after sorting.
                        if (confirmed_use && f >= min_f && h_lut[gk] < 0) {
                            pending_promo.push_back(gk);
                        }
                    }
                }
            }
            // Deterministic expert order. split_route_hit_cold_kernel assigns cg with atomicAdd, so
            // the group order varies run to run; float addition is not associative, which made greedy
            // decode non-reproducible (same prompt, same config, diverging token streams). Sorting by
            // gkey gives a canonical accumulation order with no effect on precision.
            if (req->n_cold > 1) {
                for (int i = 1; i < req->n_cold; ++i) {
                    const int kg = req->cold_gkey[i];
                    const int kc = req->cold_cnt[i];
                    int kt[GRP_MAX]; float kw[GRP_MAX];
                    for (int m = 0; m < GRP_MAX; ++m) { kt[m] = req->cold_tok[i][m]; kw[m] = req->cold_wt[i][m]; }
                    int j = i - 1;
                    while (j >= 0 && req->cold_gkey[j] > kg) {
                        req->cold_gkey[j + 1] = req->cold_gkey[j];
                        req->cold_cnt[j + 1] = req->cold_cnt[j];
                        for (int m = 0; m < GRP_MAX; ++m) {
                            req->cold_tok[j + 1][m] = req->cold_tok[j][m];
                            req->cold_wt[j + 1][m] = req->cold_wt[j][m];
                        }
                        --j;
                    }
                    req->cold_gkey[j + 1] = kg;
                    req->cold_cnt[j + 1] = kc;
                    for (int m = 0; m < GRP_MAX; ++m) { req->cold_tok[j + 1][m] = kt[m]; req->cold_wt[j + 1][m] = kw[m]; }
                }
            }
            if (tier_on) tier_prepare(req->n_cold, req->cold_gkey, req->cold_blob);
            const auto t_pool0 = std::chrono::steady_clock::now();
            cpu_pool->run(req, host_pack, h_cold_out[l]);
            g_svc_pool_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pool0).count();
            ++g_svc_calls;
            _mm_sfence();
            std::atomic_thread_fence(std::memory_order_seq_cst);
            req->cpu_done_seq = seq;
        }
        total_vram_hits += (total_k - l_miss);
    }

    // ---- Batched cold service across resident sessions -------------------------------------
    // Each session has its own stream and mailbox, but the AVX2 pool is ONE resource with a two-phase
    // barrier per job. Serving sessions one after another pays one barrier (and one 2.7 MB expert
    // read) per session per layer while only 1-2 of the 17 workers are busy. Merging the N sessions'
    // layer-`l` mailboxes into one job gives one barrier and N x the parallelism: measured pool wall
    // time per 4-session round 120 ms -> ~20 ms, i.e. the concurrency finally reaches the CPU pool.
    ColdLayerReqBig cold_big;
    float* cold_big_out = nullptr;   // [WZY_COLD_MAX_SESS * MAX_W * NE]
    void alloc_cold_big() {
        CHECK(cudaHostAlloc((void**) &cold_big_out, (size_t) WZY_COLD_MAX_SESS * MAX_W * NE * sizeof(float),
                            cudaHostAllocPortable));
        std::memset(cold_big_out, 0, (size_t) WZY_COLD_MAX_SESS * MAX_W * NE * sizeof(float));
        std::memset((void*) &cold_big, 0, sizeof(cold_big));
    }
    // `layers[i]` is session i's own layer, so the sessions may be at DIFFERENT layers (see the
    // stagger in run_round): the merge only needs each group's output buffer and row offset.
    void service_cold_layer_batched(const int* layers, const uint8_t* host_pack, CpuMoePool* cpu_pool,
                                    int n, ColdLayerReq* const* reqs, float* const* outs,
                                    const uint32_t* bases) {
        if (n <= 0 || cpu_pool == nullptr || cold_big_out == nullptr) return;
        const auto t_spin0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) {
            const uint32_t want = bases[i] + (uint32_t) (layers[i] - l_begin) + 1u;
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t spins = 0;
            while (reqs[i]->ready_seq != want) {
                _mm_pause();
                if ((++spins & 0x0FFFFFFFull) == 0) {
                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    wzy_trace("[coldb] STALL sess=%d layer=%d ready=%u want=%u el=%.1fs\n",
                              i, layers[i], (unsigned) reqs[i]->ready_seq, want, el);
                    if (el > 45.0) { wzy_trace("[coldb] FATAL stall >45s abort\n"); std::abort(); }
                }
            }
        }
        g_svc_spin_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_spin0).count();
        _mm_lfence();
        std::atomic_thread_fence(std::memory_order_acquire);

        ColdLayerReqBig& B = cold_big;
        int off[WZY_COLD_MAX_SESS] = {0, 0, 0, 0};
        int ntot = 0;
        B.n_cold = 0;
        B.layer = layers[0];
        static const uint32_t env_min_f = std::getenv("WZY_PROMO_MIN_F") ? (uint32_t) std::max(1, std::atoi(std::getenv("WZY_PROMO_MIN_F"))) : 4u;
        for (int i = 0; i < n; ++i) {
            const int Ti = reqs[i]->T;
            off[i] = ntot;
            ntot += Ti;
            for (int t = 0; t < Ti; ++t) {
                std::memcpy(B.xq_perm + (size_t) (off[i] + t) * NE, reqs[i]->xq_perm + (size_t) t * NE, (size_t) NE);
                std::memcpy(B.xs16 + (size_t) (off[i] + t) * (NE / 16), reqs[i]->xs16 + (size_t) t * (NE / 16),
                            (size_t) (NE / 16) * sizeof(float));
            }
            const int nc = reqs[i]->n_cold;
            int lm = 0;
            for (int cg = 0; cg < nc; ++cg) {
                const int cnt_cg = reqs[i]->cold_cnt[cg];
                lm += cnt_cg;
                if (B.n_cold < MAX_COLD_GROUPS) {
                    const int g = B.n_cold++;
                    B.cold_gkey[g] = reqs[i]->cold_gkey[cg];
                    B.cold_cnt[g] = cnt_cg;
                    for (int j = 0; j < GRP_MAX; ++j) {
                        B.cold_tok[g][j] = off[i] + reqs[i]->cold_tok[cg][j];
                        B.cold_wt[g][j] = reqs[i]->cold_wt[cg][j];
                    }
                }
                if (adapt_cap > 0 && !cold_freq.empty()) {
                    const int gk = reqs[i]->cold_gkey[cg];
                    if (gk >= l_begin * NEXP && gk < l_end * NEXP) {
                        const bool confirmed_use = (cnt_cg >= 2 || reqs[i]->cold_tok[cg][0] == 0);
                        const uint32_t f = confirmed_use ? (cold_freq[gk] += (uint32_t) cnt_cg) : cold_freq[gk];
                        if (confirmed_use && f >= env_min_f && h_lut[gk] < 0) pending_promo.push_back(gk);
                    }
                }
            }
            total_lookups += (long long) Ti * TOPK;
            total_vram_hits += (long long) Ti * TOPK - lm;
            g_dbg_miss += lm;
        }
        g_dbg_grp += B.n_cold;
        B.T = ntot;
        // Canonical expert order (see the single-session path): float addition is not associative and
        // split_route assigns group slots with atomicAdd, so sort by gkey before accumulating.
        for (int i = 1; i < B.n_cold; ++i) {
            const int kg = B.cold_gkey[i], kc = B.cold_cnt[i];
            int kt[GRP_MAX]; float kw[GRP_MAX];
            for (int m = 0; m < GRP_MAX; ++m) { kt[m] = B.cold_tok[i][m]; kw[m] = B.cold_wt[i][m]; }
            int j = i - 1;
            while (j >= 0 && B.cold_gkey[j] > kg) {
                B.cold_gkey[j + 1] = B.cold_gkey[j];
                B.cold_cnt[j + 1] = B.cold_cnt[j];
                for (int m = 0; m < GRP_MAX; ++m) { B.cold_tok[j + 1][m] = B.cold_tok[j][m]; B.cold_wt[j + 1][m] = B.cold_wt[j][m]; }
                --j;
            }
            B.cold_gkey[j + 1] = kg;
            B.cold_cnt[j + 1] = kc;
            for (int m = 0; m < GRP_MAX; ++m) { B.cold_tok[j + 1][m] = kt[m]; B.cold_wt[j + 1][m] = kw[m]; }
        }
        if (B.n_cold > 0) {
            if (tier_on) tier_prepare(B.n_cold, B.cold_gkey, B.cold_blob);
            const auto t_pool0 = std::chrono::steady_clock::now();
            // xq/xs are passed explicitly: ColdLayerReqBig's staging arrays are a different size, so the
            // ColdLayerReq* cast cannot see its xs16 at the right offset (P4b fix for the batch path).
            cpu_pool->run(reinterpret_cast<const ColdLayerReq*>(&B), host_pack, cold_big_out, B.xq_perm, B.xs16);
            g_svc_pool_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pool0).count();
            ++g_svc_calls;
        }
        for (int i = 0; i < n; ++i) {
            if (reqs[i]->n_cold <= 0) continue;
            const int Ti = reqs[i]->T;
            for (int t = 0; t < Ti; ++t)
                std::memcpy(outs[i] + (size_t) t * NE, cold_big_out + (size_t) (off[i] + t) * NE, (size_t) NE * sizeof(float));
            _mm_sfence();
            std::atomic_thread_fence(std::memory_order_seq_cst);
            reqs[i]->cpu_done_seq = bases[i] + (uint32_t) (layers[i] - l_begin) + 1u;
        }
    }

    // ---- WZY_TP (TP2): serve layer l for BOTH cards in ONE CPU-pool job -------------------------
    // Same idea as service_cold_layer_batched: the AVX2 pool is one resource with a two-phase barrier per
    // job, so two small jobs (own card, peer card) waste the barrier twice and leave most workers idle.
    // Merging both cards' layer-l mailboxes into one ColdLayerReqBig gives one barrier and both cards' cold
    // experts in parallel.  Bookkeeping (cold_freq / pending_promo / lookups) stays per owning stage.
    void tp_account_served(const ColdLayerReq* req, int T) {
        const int total_k = T * TOPK;
        total_lookups += total_k;
        int l_miss = 0;
        if (req->n_cold > 0) {
            for (int cg = 0; cg < req->n_cold; ++cg) {
                const int cnt_cg = req->cold_cnt[cg];
                l_miss += cnt_cg;
                if (adapt_cap > 0 && !cold_freq.empty()) {
                    const int gk = req->cold_gkey[cg];
                    if (gk >= l_begin * NEXP && gk < l_end * NEXP) {
                        // Only promote experts routed by confirmed token 0 or >=2 tokens in the window
                        // (prevents rejected drafts from polluting VRAM!).
                        const bool confirmed_use = (cnt_cg >= 2 || req->cold_tok[cg][0] == 0);
                        const uint32_t f = confirmed_use ? (cold_freq[gk] += (uint32_t) cnt_cg) : cold_freq[gk];
                        static const uint32_t env_min_f = std::getenv("WZY_PROMO_MIN_F")
                            ? (uint32_t) std::max(1, std::atoi(std::getenv("WZY_PROMO_MIN_F"))) : 4u;
                        if (confirmed_use && f >= env_min_f && h_lut[gk] < 0) pending_promo.push_back(gk);
                    }
                }
            }
        }
        total_vram_hits += (total_k - l_miss);
    }
    void tp_service_layer_pair(int l, StageGpu* peer, const uint8_t* host_pack, CpuMoePool* cpu_pool,
                               uint32_t base0, uint32_t base1, int T) {
        if (cpu_pool == nullptr || cold_big_out == nullptr || peer == nullptr) return;
        ColdLayerReq* reqs[2] = { h_cold_req + l, peer->h_cold_req + l };
        float* outs[2] = { h_cold_out[l], peer->h_cold_out[l] };
        const uint32_t want[2] = { base0 + (uint32_t) (l - l_begin) + 1u, base1 + (uint32_t) (l - peer->l_begin) + 1u };
        const auto t_spin0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 2; ++i) {
            uint64_t spins = 0;
            const auto t0 = std::chrono::steady_clock::now();
            while (reqs[i]->ready_seq != want[i]) {
                _mm_pause();
                if ((++spins & 0x0FFFFFFFull) == 0) {
                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    wzy_trace("[tppair] STALL card=%d layer=%d ready=%u want=%u el=%.1fs\n",
                              i, l, (unsigned) reqs[i]->ready_seq, (unsigned) want[i], el);
                    if (el > 45.0) { wzy_trace("[tppair] FATAL stall >45s abort\n"); std::abort(); }
                }
            }
        }
        g_svc_spin_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_spin0).count();
        _mm_lfence();
        std::atomic_thread_fence(std::memory_order_acquire);

        ColdLayerReqBig& B = cold_big;
        const int off[2] = { 0, T };
        B.n_cold = 0;
        B.layer = l;
        for (int i = 0; i < 2; ++i) {
            const int Ti = reqs[i]->T;
            if (Ti <= 0 || Ti > MAX_W) continue;
            for (int t = 0; t < Ti; ++t) {
                std::memcpy(B.xq_perm + (size_t) (off[i] + t) * NE, reqs[i]->xq_perm + (size_t) t * NE, (size_t) NE);
                std::memcpy(B.xs16 + (size_t) (off[i] + t) * (NE / 16), reqs[i]->xs16 + (size_t) t * (NE / 16),
                            (size_t) (NE / 16) * sizeof(float));
            }
            const int nc = reqs[i]->n_cold;
            for (int cg = 0; cg < nc; ++cg) {
                if (B.n_cold >= MAX_COLD_GROUPS) break;
                const int g = B.n_cold++;
                B.cold_gkey[g] = reqs[i]->cold_gkey[cg];
                B.cold_cnt[g] = reqs[i]->cold_cnt[cg];
                for (int j = 0; j < GRP_MAX; ++j) {
                    B.cold_tok[g][j] = off[i] + reqs[i]->cold_tok[cg][j];
                    B.cold_wt[g][j] = reqs[i]->cold_wt[cg][j];
                }
            }
            if (i == 0) tp_account_served(reqs[0], T);
            else peer->tp_account_served(reqs[1], T);
        }
        B.T = T + T;
        // Canonical expert order (float addition is not associative; the pool accumulates in this order).
        for (int i = 1; i < B.n_cold; ++i) {
            const int kg = B.cold_gkey[i], kc = B.cold_cnt[i];
            int kt[GRP_MAX]; float kw[GRP_MAX];
            for (int m = 0; m < GRP_MAX; ++m) { kt[m] = B.cold_tok[i][m]; kw[m] = B.cold_wt[i][m]; }
            int j = i - 1;
            while (j >= 0 && B.cold_gkey[j] > kg) {
                B.cold_gkey[j + 1] = B.cold_gkey[j];
                B.cold_cnt[j + 1] = B.cold_cnt[j];
                for (int m = 0; m < GRP_MAX; ++m) { B.cold_tok[j + 1][m] = B.cold_tok[j][m]; B.cold_wt[j + 1][m] = B.cold_wt[j][m]; }
                --j;
            }
            B.cold_gkey[j + 1] = kg;
            B.cold_cnt[j + 1] = kc;
            for (int m = 0; m < GRP_MAX; ++m) { B.cold_tok[j + 1][m] = kt[m]; B.cold_wt[j + 1][m] = kw[m]; }
        }
        if (B.n_cold > 0) {
            if (tier_on) tier_prepare(B.n_cold, B.cold_gkey, B.cold_blob);
            const auto t_pool0 = std::chrono::steady_clock::now();
            cpu_pool->run(reinterpret_cast<const ColdLayerReq*>(&B), host_pack, cold_big_out, B.xq_perm, B.xs16);
            g_svc_pool_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pool0).count();
            ++g_svc_calls;
        }
        for (int i = 0; i < 2; ++i) {
            if (reqs[i]->n_cold <= 0) continue;
            const int Ti = reqs[i]->T;
            for (int t = 0; t < Ti; ++t)
                std::memcpy(outs[i] + (size_t) t * NE, cold_big_out + (size_t) (off[i] + t) * NE, (size_t) NE * sizeof(float));
            _mm_sfence();
            std::atomic_thread_fence(std::memory_order_seq_cst);
            reqs[i]->cpu_done_seq = want[i];
        }
    }
    // TP2: blocking drain of every layer still owed after record_forward's enqueue pass.  tp_service_layer_pair
    // waits for both cards' layer-l handshake, so this is the exact serialization point that keeps the two GPUs
    // lockstep while the queued layers keep running ahead of the host.
    void tp_drain_pairs(int l_stop, StageGpu* peer, const uint8_t* host_pack, CpuMoePool* cpu_pool,
                        uint32_t base0, uint32_t base1, int T, int* next_l) {
        if (peer == nullptr || cpu_pool == nullptr) return;
        int l = next_l ? *next_l : l_begin;
        for (; l < l_stop; ++l) tp_service_layer_pair(l, peer, host_pack, cpu_pool, base0, base1, T);
        if (next_l) *next_l = l;
    }

    void service_cold_layers(const uint8_t* host_pack, CpuMoePool* cpu_pool, uint32_t base_seq, int T, bool skip_compute = false, int start_l = -1) {
        if (tp_chunk > 0) return;   // WZY_TP: record_forward already served every layer, chunk by chunk
        if (T > MAX_W || cpu_pool == nullptr || host_pack == nullptr) return;
        for (int l = (start_l >= l_begin ? start_l : l_begin); l < l_end; ++l) {
            service_one_cold_layer(l, host_pack, cpu_pool, base_seq, T, skip_compute);
        }
    }
    // Commit speculative window state at index `acc_idx` (`0 <= acc_idx < W`, where `accepted_count = acc_idx + 1`)
    void commit_window_state(int acc_idx, int acc_pos = -1) {
        CHECK(cudaSetDevice(dev));
        for (int l = l_begin; l < l_end; ++l) {
            LayerW& w = L[l];
            if (w.qsa) continue;
            const float* cs = conv_snaps.p + ((size_t) w.gdn_local * snap_rows + acc_idx) * (ah_qkv * 3);
            const float* ss = ssm_snaps.p + ((size_t) w.gdn_local * snap_rows + acc_idx) * (ah_vh * ST * ST);
            CHECK(cudaMemcpyAsync(conv[l].p, cs, (size_t) ah_qkv * 3 * 4, cudaMemcpyDeviceToDevice, stream));
            CHECK(cudaMemcpyAsync(ssm[l].p, ss, (size_t) ah_vh * ST * ST * 4, cudaMemcpyDeviceToDevice, stream));
        }
        if (has_ple) {
            const float* ps = ple_snaps.p + (size_t) acc_idx * (HCD * PLE_HIST);
            CHECK(cudaMemcpyAsync(ple_hist.p, ps, (size_t) HCD * PLE_HIST * 4, cudaMemcpyDeviceToDevice, stream));
        }
        if (acc_pos >= 0 && n_qsa > 0 && idx_tail_snaps.p) {
            qsa_restore_snap_kernel<<<n_qsa, 128, 0, stream>>>(
                idx_tail.p, idx_dead.p, idx_pooled.p,
                idx_tail_snaps.p, idx_dead_snaps.p, idx_pool_snaps.p, acc_idx, acc_pos);
        }
    }

    // Tree verify (README 11): a tree window writes node `k` at slot `base + k`, but the context the accepted
    // path forms is `base + path_position`. Compact the accepted cells so the KV ring stays contiguous for
    // every later query; a cell whose slot already equals its path position is skipped, so a pure chain
    // window copies nothing. (Below the QSA pooled-index threshold the pooled index is unused, so only the
    // VRAM cells need remapping: `hk_*` is consulted solely past KV_VRAM_RING.)
    void tree_kv_remap(const int* path, int np, int base) {
        if (np <= 1) return;
        CHECK(cudaSetDevice(dev));
        for (int l = l_begin; l < l_end; ++l) {
            LayerW& w = L[l];
            if (!w.qsa) continue;
            const int ql = w.qsa_local;
            signed char* bq = vk_q + (size_t) ql * KV_VRAM_RING * KVD;
            signed char* bv = vv_q + (size_t) ql * KV_VRAM_RING * KVD;
            unsigned short* bk = vk_s + (size_t) ql * KV_VRAM_RING * KV_SC_PER_CELL;
            unsigned short* bvs = vv_s + (size_t) ql * KV_VRAM_RING * KV_SC_PER_CELL;
            for (int k = 0; k < np; ++k) {
                if (path[k] == k) continue;
                const size_t s = (size_t) ((base + path[k]) % KV_VRAM_RING);
                const size_t d = (size_t) ((base + k) % KV_VRAM_RING);
                if (s == d) continue;
                CHECK(cudaMemcpyAsync(bq + d * KVD, bq + s * KVD,
                                      (size_t) KVD, cudaMemcpyDeviceToDevice, stream));
                CHECK(cudaMemcpyAsync(bv + d * KVD, bv + s * KVD,
                                      (size_t) KVD, cudaMemcpyDeviceToDevice, stream));
                CHECK(cudaMemcpyAsync(bk + d * KV_SC_PER_CELL, bk + s * KV_SC_PER_CELL,
                                      (size_t) KV_SC_PER_CELL * 2, cudaMemcpyDeviceToDevice, stream));
                CHECK(cudaMemcpyAsync(bvs + d * KV_SC_PER_CELL, bvs + s * KV_SC_PER_CELL,
                                      (size_t) KV_SC_PER_CELL * 2, cudaMemcpyDeviceToDevice, stream));
            }
        }
    }

    void promote_cold(const uint8_t* host_pack_raw, int T, bool do_promote) {
        // WZY_FREEZE_CACHE: no eviction/promotion at all, so the cold/hot expert split stays identical between runs.
        // Cold experts take the CPU AVX2 path and hot ones the GPU NVFP4 path, which round differently; freezing the
        // cache is therefore the only way two runs can be compared token-for-token (A/B of engine changes).
        static const bool cache_frozen = std::getenv("WZY_FREEZE_CACHE") != nullptr;
        if (cache_frozen) {
            pending_promo.clear();
            return;
        }
        if (T <= MAX_W) {
            if (!do_promote || adapt_cap <= 0 || pending_promo.empty()) {
                pending_promo.clear();
                return;
            }
            CHECK(cudaSetDevice(dev));
            int promoted = 0;
            static const int env_max_promo = std::getenv("WZY_PROMO_PER_WIN") ? std::max(1, std::atoi(std::getenv("WZY_PROMO_PER_WIN"))) : 8;
            static const int env_max_scan = std::getenv("WZY_PROMO_SCAN") ? std::max(16, std::atoi(std::getenv("WZY_PROMO_SCAN"))) : 256;
            const int max_promo = env_max_promo;
            const int max_scans = std::min(adapt_cap, env_max_scan);
            // README 7.13: deterministic priority. `pending_promo` is in nondeterministic atomicAdd
            // service order; sorting by (freq desc, gkey asc) makes the capped subset a pure function
            // of this window's routed groups. Same max_q budget as before (WZY_PROMO_QUEUE).
            {
                static const int env_max_q = std::getenv("WZY_PROMO_QUEUE") ? std::max(1, std::atoi(std::getenv("WZY_PROMO_QUEUE"))) : 16;
                const int max_q = env_max_q;
                std::sort(pending_promo.begin(), pending_promo.end(),
                          [&](int a, int b) {
                              const uint32_t fa = cold_freq[a], fb = cold_freq[b];
                              if (fa != fb) return fa > fb;   // hottest first
                              return a < b;                   // stable, value-independent tie-break
                          });
                if ((int) pending_promo.size() > max_q) pending_promo.resize(max_q);
            }
            // WZY_ADAPT_LFU: refresh the decayed usage map from this window's device counters.  The routing
            // kernel counted every in-range selection per (layer, expert); a leaky integrator (tau ~ 32
            // windows) keeps the ranking recent instead of letting ancient hits dominate forever.
            if (lfu_on && d_use != nullptr && (int) h_use.size() == 48 * NEXP) {
                const size_t nb = (size_t) 48 * NEXP * 4;
                CHECK(cudaMemcpyAsync(h_use_new.data(), d_use, nb, cudaMemcpyDeviceToHost, stream));
                CHECK(cudaMemsetAsync(d_use, 0, nb, stream));
                CHECK(cudaStreamSynchronize(stream));
                for (int g = 0; g < 48 * NEXP; ++g) {
                    const uint32_t old = h_use[g];
                    h_use[g] = old - (old >> 5) + h_use_new[g];
                }
            }
            for (int gkey : pending_promo) {
                if (promoted >= max_promo) break;
                if (gkey < l_begin * NEXP || gkey >= l_end * NEXP || h_lut[gkey] >= 0) continue;
                int r = -1;
                if (lfu_on && (int) h_use.size() == 48 * NEXP) {
                    // LFU admission + eviction: victim = coldest resident adapt slot; the newcomer must be
                    // measurably hotter than that victim (hysteresis avoids thrashing the ring).
                    int victim = -1;
                    uint32_t vmin = 0xFFFFFFFFu;
                    for (int k = 0; k < adapt_cap; ++k) {
                        const int own = ring_owner[k];
                        if (own < 0) { victim = k; vmin = 0; break; }
                        const uint32_t u = h_use[own];
                        if (u < vmin) { vmin = u; victim = k; }
                    }
                    if (victim < 0) continue;
                    if (ring_owner[victim] >= 0 && h_use[gkey] <= vmin) continue;
                    r = victim;
                } else {
                    int scans = 0;
                    while (h_adapt_ref != nullptr && scans < max_scans) {
                        const int cand = ring_head % adapt_cap;
                        if (h_adapt_ref[cand] == 0) break;
                        h_adapt_ref[cand] = 0;
                        ++ring_head;
                        ++scans;
                    }
                    if (scans == max_scans && cold_freq[gkey] < 24u) continue;
                    r = (ring_head++) % adapt_cap;
                }
                const int vslot = static_cap + r;
                const int old_k = ring_owner[r];
                if (old_k >= 0) {
                    h_lut[old_k] = -1;
                    if (h_lut_pinned) h_lut_pinned[old_k] = -1;
                    CHECK(cudaMemcpyAsync(d_lut + old_k, &h_lut[old_k], 4, cudaMemcpyHostToDevice, stream));
                    if (tier_on) tier_demote(old_k);
                }
                CHECK(cudaMemcpyAsync(xblobs + (size_t) vslot * PER,
                                      host_pack_raw + (size_t) gkey * PER,
                                      PER, cudaMemcpyHostToDevice, stream));
                ring_owner[r] = gkey;
                h_lut[gkey] = vslot;
                if (h_lut_pinned) h_lut_pinned[gkey] = vslot;
                CHECK(cudaMemcpyAsync(d_lut + gkey, &h_lut[gkey], 4, cudaMemcpyHostToDevice, stream));
                if (h_adapt_ref) h_adapt_ref[r] = 1;
                cold_freq[gkey] = 0;
                if (tier_on) tier_promote(gkey);
                ++promoted;
                ++total_promotions;
            }
            pending_promo.clear();
            return;
        }
        if (adapt_cap <= 0) return;
    }
    // DFlash2 capture self-check. MUST be called from a point where this stage's stream is already idle:
    // a sync inside the forward deadlocks, because the layer kernels are waiting on the host cold handshake.
    void dflash_dump(int pos) {
        if (dflash_feat == nullptr) {
            std::fprintf(stderr, "[DFLASH-CAP] dev=%d no capture buffer%c", dev, (char) 10);
            return;
        }
        CHECK(cudaSetDevice(dev));
        static std::vector<float> fbuf;
        fbuf.assign((size_t) NE, 0.f);
        for (int s = 0; s < 5; ++s) {
            const int layer = 5 + 10 * s;
            if (layer < l_begin || layer >= l_end) continue;
            const size_t fo = (size_t) (((pos % dflash_ring) * 5) + s) * NE;
            CHECK(cudaMemcpy(fbuf.data(), dflash_feat + fo, (size_t) NE * 4, cudaMemcpyDeviceToHost));
            double fsum = 0.0;
            for (int d = 0; d < NE; ++d) fsum += fbuf[d];
            std::fprintf(stderr, "[DFLASH-CAP] dev=%d layer=%d pos=%d feat_sum=%.6f f[0]=%.6f%c",
                         dev, layer, pos, fsum, (double) fbuf[0], (char) 10);
        }
    }

    void reset_state() {
        CHECK(cudaSetDevice(dev));
        for (int l = l_begin; l < l_end; ++l) {
            if (conv[l].p) CHECK(cudaMemsetAsync(conv[l].p, 0, (size_t) ah_qkv * 3 * 4, stream));
            if (ssm[l].p) CHECK(cudaMemsetAsync(ssm[l].p, 0, (size_t) ah_vh * ST * ST * 4, stream));
        }
        if (n_qsa > 0) {
            CHECK(cudaMemsetAsync(idx_tail.p, 0, idx_tail.n * 4, stream));
            CHECK(cudaMemsetAsync(idx_dead.p, 0, idx_dead.n * 4, stream));
        }
        if (has_ple && ple_hist.p)
            CHECK(cudaMemsetAsync(ple_hist.p, 0, (size_t) HCD * PLE_HIST * 4, stream));
        CHECK(cudaStreamSynchronize(stream));
    }
};
