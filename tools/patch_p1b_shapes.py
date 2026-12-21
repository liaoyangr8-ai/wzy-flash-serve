#!/usr/bin/env python3
"""P1b: wire the remote kernels_v2.cuh constants block to wzy_shapes.cuh.

The remote wzy_kernels_v2.cuh carries engine-side evolutions (router_gate_top10_fused, tree parent
snaps) that must NOT be overwritten; only the shape-constants block (identical to the local repo
copy) is replaced here. wzy_shapes.cuh and model_profile.cuh are scp'd separately (new file /
session-synced file, no remote-only edits).
"""
import os
import shutil
from pathlib import Path

K = "/home/liaoyang/wzy-flash-serve/src/wzy_kernels_v2.cuh"

# Defense: verify hardcoded path resolves within the project src tree
_rr = os.path.realpath("/home/liaoyang/wzy-flash-serve/src/")
_rk = os.path.realpath(K)
assert _rk == _rr or _rk.startswith(_rr + os.sep), "path escapes src: %s" % K

s = Path(K).read_text(encoding="utf-8", errors="surrogateescape")
shutil.copy2(K, "/tmp/wzy_kernels_v2.cuh.bak-p1b")
s = s.replace("\r\n", "\n")

old = """static constexpr int NE = 2560, HC = 4, HCLR = 320, HCD = HC * NE;
static constexpr int QH = 24, KVH = 2, HD = 256, QD = QH * HD, KVD = KVH * HD;
static constexpr int GH = 16, VH = 48, ST = 128, GQ = GH * ST, GV = VH * ST, QKV = 2 * GQ + GV;
static constexpr int NFF = 640, NEXP = 512, TOPK = 10, NVOCAB = 248320;
static constexpr int NROT = 64, IDX_DIM = 128, IDX_HEADS = 4, IDX_BLK = 4, IDX_TOPK = 2048;
static constexpr int MAX_W = 8; // max verify window tokens in decode / MTP (1 + 7 drafts)
static constexpr float ROPE_THETA = 1e7f, EPS = 1e-6f;
static constexpr size_t PER = 2764816;              // one NVFP4 expert blob (2.76 MB)
static constexpr int GU_ROW = NE / 64 * 36, D_ROW = NFF / 64 * 36;
static constexpr int PLE_HEAD = 160, PLE_HEADS = 16, PLE_NG = 3, PLE_HPN = 8, PLE_KERN = 4;
static constexpr int PLE_HIST = (PLE_KERN - 1) * PLE_NG;      // 9
static constexpr int PLE_EOS = 248044;
"""

new = """#include "wzy_shapes.cuh"    // P1b: every shape is a -D-overridable macro; defaults = Flash-Next

static constexpr int NE = WZY_NE, HC = WZY_HC, HCLR = WZY_HCLR, HCD = WZY_HCD;
static constexpr int QH = WZY_QH, KVH = WZY_KVH, HD = WZY_HD, QD = WZY_QD, KVD = WZY_KVD;
static constexpr int GH = WZY_GH, VH = WZY_VH, ST = WZY_ST, GQ = WZY_GQ, GV = WZY_GV, QKV = WZY_QKV;
static constexpr int NFF = WZY_NFF, NEXP = WZY_NEXP, TOPK = WZY_TOPK, NVOCAB = WZY_NVOCAB;
static constexpr int NROT = WZY_NROT, IDX_DIM = WZY_IDX_DIM, IDX_HEADS = WZY_IDX_HEADS, IDX_BLK = WZY_IDX_BLK, IDX_TOPK = WZY_IDX_TOPK;
static constexpr int MAX_W = WZY_MAX_W; // max verify window tokens in decode / MTP (1 + 7 drafts)
static constexpr float ROPE_THETA = 1e7f, EPS = 1e-6f;
static constexpr size_t PER = WZY_PER;               // one NVFP4 expert blob (~2.76 MB for Flash-Next)
static constexpr int GU_ROW = WZY_GU_ROW, D_ROW = WZY_D_ROW;
static constexpr int PLE_HEAD = WZY_PLE_HEAD, PLE_HEADS = WZY_PLE_HEADS, PLE_NG = WZY_PLE_NG, PLE_HPN = WZY_PLE_HPN, PLE_KERN = WZY_PLE_KERN;
static constexpr int PLE_HIST = WZY_PLE_HIST;        // 9
static constexpr int PLE_EOS = WZY_PLE_EOS;
"""

assert s.count(old) == 1, "constants block anchor not found (count=%d)" % s.count(old)
s = s.replace(old, new)

Path(K).write_text(s, encoding="utf-8", errors="surrogateescape")
print("P1b shapes wiring applied to remote kernels_v2.cuh")