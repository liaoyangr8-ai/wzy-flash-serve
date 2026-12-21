#!/usr/bin/env python3
"""P3: split record_forward (wzy_stage_v2.cuh) into five StageGpu phase members.

Mechanical, behavior-identical surgery: the layer-loop body and the tail move VERBATIM into
member functions; RfCtx aliases at each function top re-create the original local names, so
every kernel launch, event record and handshake keeps identical arguments and stream order.
record_forward keeps the preamble (graph replay/capture, H2D, emb/PLE upload) and the graph
close; the layer loop becomes five named phases (kernel_registry.cuh names the map).

Usage: python3 -I patch_p3_split.py <in wzy_stage_v2.cuh> <out path>
"""
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
raw = src.read_bytes()
crlf = b"\r\n" in raw
s = raw.decode("utf-8", errors="surrogateescape").replace("\r\n", "\n")
n0 = s.count("\n")

# ---- anchors (each must be unique in the file) --------------------------------
A_INC = '#include "wzy_cpu_moe.cuh"\n'
A_BODY = "        const float* pending_bo = nullptr;\n        const float* pending_inj = nullptr;\n"
A_GRAPH = "        if (capturing) {"
A_PLE = "            if (l == 1 && has_ple) {"
A_ATT = "            // Attention half: fold previous layer's FFN gr_write straight into this gr_read!"
A_FFN = "            // FFN half: fold Attention's gr_write straight into FFN's gr_read!"
A_LP4 = "            if (lp_here && l == l_begin) {"
A_SVC = "            if (inline_service && use_cpu_pool && cold_inline && l > l_begin) {"
A_TAIL = "        // Stage A: arm the NEXT window's handshake epoch."
A_INSERT = "    }\n\n\n    static inline long long g_dbg_miss = 0, g_dbg_grp = 0;"

for a in (A_INC, A_BODY, A_GRAPH, A_PLE, A_ATT, A_FFN, A_LP4, A_SVC, A_TAIL, A_INSERT):
    assert s.count(a) == 1, "anchor not unique (%d): %r" % (s.count(a), a[:60])

i0 = s.index(A_BODY)
i1 = s.index(A_GRAPH, i0)
body = s[i0:i1]

j = {}
for k, a in (("ple", A_PLE), ("att", A_ATT), ("ffn", A_FFN), ("lp4", A_LP4), ("svc", A_SVC), ("tail", A_TAIL)):
    j[k] = body.index(a)
assert j["ple"] < j["att"] < j["ffn"] < j["lp4"] < j["svc"] < j["tail"], "block order broken"

ple_block = body[j["ple"]:j["att"]]     # 'if (l == 1 && has_ple) {...}' + blank line
att_block = body[j["att"]:j["ffn"]]     # LP(0)..QSA else close + blank line
ffn_block = body[j["ffn"]:j["lp4"]]     # LP(2)..dbg probe close
svc_block = body[j["svc"]:j["tail"]]    # 3 service ifs + loop close '        }' + blank line
tail_block = body[j["tail"]:]           # tail through end (up to '        if (capturing)')

assert svc_block.endswith("            }\n        }\n\n"), "service block suffix unexpected"
svc_body = svc_block[: -len("        }\n\n")]   # keep the last inner '            }'

# ---- orchestrator that replaces the old loop+tail ------------------------------
ORCH = """        RfCtx c;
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
            c.pending_bo = comb.p;
            c.pending_inj = inject.p;
            dflash_pend_layer = l;
            rf_service_step(l, c);
        }
        rf_tail(c);

"""

# ---- the five phase members ----------------------------------------------------
FNS = """    // ---- P3 phases of record_forward (map: kernel_registry.cuh) --------------------------------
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
""" + ple_block + """    }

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
""" + att_block + """    }

    template <class LPF>
    void rf_ffn_half(int l, RfCtx& c, LPF&& LP) {
        LayerW& w = L[l];
        const int T = c.T;
        const uint8_t* host_pack = c.host_pack;
        CpuMoePool* cpu_pool = c.cpu_pool;
""" + ffn_block + """    }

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
""" + svc_body + """    }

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
""" + tail_block + """    }

"""

# ---- apply ----------------------------------------------------------------------
s = s[:i0] + ORCH + s[i1:]                                   # loop+tail -> orchestrator
s = s.replace(A_INSERT, "    }\n" + FNS + "    static inline long long g_dbg_miss = 0, g_dbg_grp = 0;")
s = s.replace(A_INC, A_INC + '#include "kernel_registry.cuh"   // P3: RfCtx + phase map for record_forward\n')

# sanity: phases wired, kernels still present exactly once
assert s.count("rf_ple_layer(l, c);") == 1
assert s.count("rf_attention_half(l, c, LP);") == 1
assert s.count("rf_ffn_half(l, c, LP);") == 1
assert s.count("rf_service_step(l, c);") == 1
assert s.count("rf_tail(c);") == 1
assert s.count("router_gate_top10_fused") == 1
assert s.count("void record_forward(") == 1

out = s.replace("\n", "\r\n") if crlf else s
Path(dst).write_bytes(out.encode("utf-8", errors="surrogateescape"))
print("P3 split OK: %d -> %d lines (crlf=%s)" % (n0, s.count("\n"), crlf))