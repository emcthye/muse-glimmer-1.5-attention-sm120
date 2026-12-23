"""Muse Glimmer 1.5 full-attention PREFILL over an NVFP4 paged KV cache -- step P6 (P5 + a cheaper unpack), plain
CuTe DSL kernels (the unpack's byte permutes and packed bf16 FMAs are PTX prmt.b32 / fma.rn.bf16x2 via the DSL's
llvm inline_asm, as cute.arch does).

P6 lever (against P5): the e2m1 x E4M3 -> bf16 unpack costs ~2.7 thread instructions per value instead of ~11.5,
with the same staged layout (bf16 rows read by ldmatrix), the same once-per-page unpack for all 16 blocks of the unit
and the same values (see _unpack_rows): two 8-entry prmt byte tables map 4 nibbles to the bytes 64 + 2 v (v = the
e2m1 value), a third prmt widens them to the bf16 values 192 + 2 v, and one fma.rn.bf16x2 per pair applies the
scale exactly (r = (192 + 2 v) * s/2 - 96 s = v s, a single rounding). The per-16 scale factors s/2 and -96 s are
built from the E4M3 byte by a prmt/shift/mask to the bf16 pair s * 2^-120 and two exact bf16 multiplies. Every
(code, scale byte) pair gives the reference value; only the sign of an exact zero may differ from P5 (+0 here), which
no mma result can see: the output is bitwise P5's.

P5 lever (against P4): the global-load latency of the page fill leaves the critical path. Each thread fetches the raw
bytes it will itself unpack (its 32 bytes of e2m1 data and its E4M3 scale word of the page's row for the unit's KV
head, i.e. exactly the bytes P4 loads) with cp.async into its private slots of a 9,216-byte raw stage in shared
memory. Page p + 1 of the CTA's share (its block-table entry read at the top of page p) is fetched while all 8 warps
multiply page p in lockstep: issued between the warp's two heads, after page p's raw bytes were unpacked. At the top
of page p + 1 the thread waits for its own copy (cp.async.wait_group 0: a thread's own cp.async writes are visible to
it, no extra barrier) and unpacks from shared memory. The read-ahead crosses segment boundaries (the next unit's first
page, logical page 0) and stops at the end of the CTA's share: no block-table entry at or beyond a unit's last page
of the share and no page outside the block table is read. The unpack arithmetic, its order, the softmax, the work
split and the merge are P4's: the output is bitwise P4's.

P4 (a contract correction, no lever): the KV cache arrives as the server's own buffer kv_pages [NP, 18432] uint8, one
row = one page = K data (bytes 0..8191) | K scales (8192..9215) | V data (9216..17407) | V scales (17408..18431). The
kernels read it IN PLACE: the four parts are four pointers base + 0 / 8192 / 9216 / 17408 into the one buffer (all
16-byte aligned), each viewed with P2's own per-page layout [64 tokens, 2 KV heads, 16 | 2 int32 words] but with the
page stride of the buffer, 18432 bytes = 4608 words, instead of the dense part's 8192 / 1024 bytes. Nothing else
differs from P2: no copy, repack or .contiguous() of any part, same work split, page loop, unpack, softmax, merge.

P2 lever (against P1): every SM does the same share of the call's work and all of them finish together.

The work unit is P1's CTA load: BQ = 16 query rows x the 16 query heads that share ONE KV head (256 query vectors =
16 m16 row blocks, all with the same rows, hence the same causal mask and the same last visible page). Units are
numbered u = 2 * mblk + kvh (mblk = row block, kvh = KV head); unit u visits the logical pages 0 .. n(mblk) - 1 with
n(mblk) = (kv_len - Q + last row of the block) // 64 + 1. The call's work is the sequence of (unit, page) steps in
that order, W = sum_u n(u) steps in all. The grid is G CTAs, G = the device's SM count (read once from the device
properties when the Model is built); CTA c takes the contiguous share [c W / G, (c + 1) W / G) (floor). Every CTA
computes its share ON THE DEVICE from kv_len: the prefix S(u) of the page counts has a closed form (n(m) =
(b + m) // 4 + 1 with b = (kv_len - Q + 15) // 16 for the full row blocks, plus the partial last block), and a binary
search over u finds the units holding the first and last step of the share. A share is the tail of one unit, zero or
more whole units and the head of another; the CTA walks them in order (one segment per unit).

Per segment the CTA runs P1 unchanged: load the warp's two heads of q, then per page (64 keys)
  load the page's k_data / k_scale (warps 0-3) and v_data / v_scale (warps 4-7) rows (P5: from the raw stage),
  dequantise EXACTLY to bf16 (e2m1 nibble x E4M3 scale per 16 values) into shared memory, sync; for each of the
  warp's two heads: S = q K^T (mma.sync m16n8k16 BF16 -> FP32, K by ldmatrix); causal / kv_len mask; online softmax
  in FP32; P -> bf16 (the row sums add these rounded weights); O = O * alpha + P V (BF16 mma into a fresh per-page
  accumulator, FP32 FFMA into the running O); sync.
A segment that covers its whole unit writes out = O / sum -> bf16 directly. A segment that covers only part of its
unit writes its partial state (row max, row sum, unnormalised FP32 O of the 256 query vectors) to the workspace slot
(c, 0) if it is the CTA's first segment, else (c, 1) (only the first and the last segment of a share can be partial).
A second kernel merges each cut unit: its pieces are the CTAs c(S(u)) .. c(S(u + 1) - 1), c(w) = ((w + 1) G - 1) // W,
combined in increasing c (online max / rescale, FP32), then out = O / sum -> bf16. Fixed order, no atomics: bitwise
deterministic. A piece may start on the unit's last page, where a row can see no key at all: the softmax clamps the
max it subtracts to -3e38 so such a row keeps max = -inf, sum = 0, O = 0 (no NaN) and gets weight 0 in the merge.

The grids (G, and ceil(Q / 16) * 2 x 32 for the merge) depend only on Q and the device. torch is used only to
allocate the output and the workspace and to read pointers / shapes / strides; all arithmetic runs in the CuTe DSL
kernels.
"""
import torch
import torch.nn as nn

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

HQ, HKV, D, PAGE = 32, 2, 128, 64
GROUP = HQ // HKV                 # 16 query heads share one KV head
BQ = 16                           # query rows per unit (one m16 row block per head)
NWARPS = 8
NTHREADS = 32 * NWARPS            # warps 0-3 unpack K, warps 4-7 unpack V; every warp computes two heads
HPW = GROUP // NWARPS             # heads per warp
PV_N = 16                         # output columns per P V chunk (fresh accumulator of 8 fp32 per thread)
LDS = D + 8                       # padded smem row (bf16): 272-byte rows keep ldmatrix bank-conflict free
WORDS = D // 8                    # int32 words of e2m1 nibbles per (token, KV head) row
SWORDS = D // 64                  # int32 words of E4M3 scales per (token, KV head) row
PAGE_BYTES = 18432                # one page of the server's buffer: K data | K scales | V data | V scales
PAGE_WORDS = PAGE_BYTES // 4      # page stride of every part, in int32 words
KD_OFF, KS_OFF, VD_OFF, VS_OFF = 0, 8192, 9216, 17408    # byte offset of each part inside a page (16-aligned)
SCALE_LOG2 = 1.4426950408889634 / (D ** 0.5)    # softmax scale folded into exp2
_I32 = lambda x: x - (1 << 32) if x >= (1 << 31) else x  # a 32-bit pattern as an int32 constant
TP_LO, TP_HI = 0x06040200, 0x18100C08   # prmt table: 2 x for magnitude code 0..7 (x = 2 |e2m1| = 0 1 2 3 4 6 8 12)
TN_LO, TN_HI = 0x3D3E3F40, 0x34383A3C   # prmt table: 64 - x
C43 = 0x43434343                        # high byte of bf16 128 + LL
SC_SEL = 0x8080                         # prmt: (sign(b), b, sign(b), b) for scale byte b = byte 0
SC_MASK = _I32(0x87F087F0)              # sign + the 7 E4M3 bits, in the bf16 sign / exponent / mantissa fields
BF2_2P119 = 0x7B007B00                  # bf16x2 (2^119, 2^119)
BF2_M96P120 = _I32(0xFEC0FEC0)          # bf16x2 (-1.5 * 2^126, -1.5 * 2^126) = -96 * 2^120
BF2_NEG0 = _I32(0x80008000)             # bf16x2 (-0, -0): a * b + (-0) = a * b
NEG_INF = float("-inf")
NEG_BIG = -3.0e38                 # finite floor of the subtracted max (a row with no visible key in a piece)
RAW_BYTES = NTHREADS * (2 * 16 + 4)  # raw stage: per thread 2 x 16 bytes of e2m1 data + 1 scale word
SMEM_BYTES = 2 * PAGE * LDS * 2 + RAW_BYTES + 256
SEARCH_STEPS = 10                 # binary search over <= 1024 units (Q <= 16384)
MERGE_Y = GROUP * BQ // NWARPS    # merge CTAs per unit: 8 query vectors (one per warp) each


@cute.jit
def _fetch_raw(mData, mScale, pg, kvh, tok, half, tidx, sRawD, sRawS, atom_d, atom_s):
    """cp.async (no cache hint) of the raw bytes thread (tok, half) unpacks from physical page pg: its 32 bytes of
    e2m1 data (2 x 16 bytes) and its E4M3 scale word -> its own slots of the raw stage (thread-strided, so the 16-byte
    copies and reads of 8 consecutive lanes cover 128 contiguous bytes)."""
    for j in cutlass.range_constexpr(2):
        cute.copy(atom_d, cute.local_tile(mData[pg, tok, kvh, None], (4,), (2 * half + j,)), sRawD[j, tidx, None])
    cute.copy(atom_s, cute.local_tile(mScale[pg, tok, kvh, None], (1,), (half,)), cute.local_tile(sRawS, (1,), (tidx,)))


@dsl_user_op
def _prmt(a, b, sel, *, loc=None, ip=None):
    """PTX prmt.b32: byte k of the result = byte (nibble k of sel) of {b, a} (bytes 0-3 = a); a nibble with bit 3 set
    gives the sign of that byte replicated (0x00 / 0xFF)."""
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(a).ir_value(loc=loc, ip=ip), cutlass.Int32(b).ir_value(loc=loc, ip=ip),
                  cutlass.Int32(sel).ir_value(loc=loc, ip=ip)],
        "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _fma_bf16x2(a, b, c, *, loc=None, ip=None):
    """PTX fma.rn.bf16x2 on raw 32-bit words: (a * b + c) per 16-bit half, one rounding (subnormals kept)."""
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(a).ir_value(loc=loc, ip=ip), cutlass.Int32(b).ir_value(loc=loc, ip=ip),
                  cutlass.Int32(c).ir_value(loc=loc, ip=ip)],
        "fma.rn.bf16x2 $0, $1, $2, $3;", "=r,r,r,r",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@cute.jit
def _unpack_rows(sRawD, sRawS, tidx, tok, half, sDst):
    """Thread (tok, half) dequantises values [64 * half, 64 * half + 64) of token tok of the staged page (its own raw
    slots) into sDst[tok, :] (bf16). Value 2b is the low nibble of byte b; 1 E4M3 scale per 16 values.

    P6 unpack (same values, fewer instructions; every product e2m1 x E4M3 is exact in bf16, so the bf16 bits are the
    exact product as in P5 -- only the sign of an exact zero may differ, which no mma result can see):
      per 4 values (16 bits of a data word): two byte lookups with prmt (the 4 nibbles are the selector):
        Y = TP[code] (2 x for a positive code, 0 for a negative one: sign-replicate of a byte < 0x80),
        Z = TN[code & 7] (64 - x), x = 2 |v| = 0 1 2 3 4 6 8 12, so Y + Z = 64 + 2 v (52..76, no carry between bytes);
      two prmt put each byte under a 0x43 high byte: bf16 0x43LL = 128 + LL = 192 + 2 v, exact;
      one fma.rn.bf16x2 per 2 values: (192 + 2 v) * (s / 2) + (-96 s) = v s (exact real result, one rounding).
    per scale byte b (per 16 values): prmt (b, sign(b) replicated) -> (<< 4) & 0x87F087F0 = the bf16 pair whose bits are
    the E4M3 fields (value s * 2^-120, subnormal for E4M3 subnormals); two fma.rn.bf16x2 scale it exactly to
    (s / 2, s / 2) and (-96 s, -96 s). Every scale byte keeps the reference's value (0x7F = 480, bit 7 = sign).
    The 4 groups of 16 values run as a rolled loop (the words rotate through registers)."""
    words = cute.make_rmem_tensor((8,), cutlass.Int32)
    for j in cutlass.range_constexpr(2):
        cute.autovec_copy(sRawD[j, tidx, None], cute.local_tile(words, (4,), (j,)))
    sw = sRawS[tidx]
    dst_row = cute.recast_tensor(sDst, cutlass.Int32)[tok, None]     # 64 words = the row's 128 bf16
    w0, w1, w2, w3, w4, w5, w6, w7 = words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7]
    for g4 in cutlass.range(4, unroll=1):                  # 4 groups of 16 values
        sp = (_prmt(sw, sw, SC_SEL) << 4) & SC_MASK        # bf16 pair (s, s) * 2^-120 from the E4M3 bit fields
        sa = _fma_bf16x2(sp, BF2_2P119, BF2_NEG0)          # (s / 2, s / 2)
        sc = _fma_bf16x2(sp, BF2_M96P120, BF2_NEG0)        # (-96 s, -96 s)
        for j2 in cutlass.range_constexpr(2):
            w = w0 if j2 == 0 else w1
            wm = w & 0x77777777                            # magnitude codes only
            out = cute.make_rmem_tensor((4,), cutlass.Int32)
            for hh in cutlass.range_constexpr(2):          # values 4 hh .. 4 hh + 3 of the word
                sel = w if hh == 0 else (w >> 16)
                selm = wm if hh == 0 else (wm >> 16)
                lo = _prmt(TP_LO, TP_HI, sel) + _prmt(TN_LO, TN_HI, selm)    # bytes 64 + 2 v
                out[2 * hh] = _fma_bf16x2(_prmt(lo, C43, 0x4140), sa, sc)
                out[2 * hh + 1] = _fma_bf16x2(_prmt(lo, C43, 0x4342), sa, sc)
            cute.autovec_copy(out, cute.local_tile(dst_row, (4,), (half * 8 + 2 * g4 + j2,)))
        w0, w1, w2, w3, w4, w5 = w2, w3, w4, w5, w6, w7
        sw = sw >> 8


@cute.jit
def _online_softmax(acc_S, row_max, row_sum, row_alpha):
    """acc_S: this thread's S values of rows g (r = 0) and g + 8 (r = 1) of its warp's 16 rows; flat index i holds
    row half (i >> 1) & 1. Turns acc_S into unnormalised probabilities exp2((s - max) * scale * log2 e), rescales
    row_sum and returns the rescale factor of O, exp2((old max - new max) * scale * log2 e), in row_alpha.
    A row whose keys are all masked so far keeps max = -inf; the subtracted max is clamped to NEG_BIG so its weights
    and alpha are exp2(-inf) = 0 instead of NaN (identical arithmetic for every finite max)."""
    for r in cutlass.range_constexpr(2):
        m_old = row_max[r]
        mx = m_old
        for i in cutlass.range_constexpr(cute.size(acc_S)):
            if ((i >> 1) & 1) == r:
                mx = cute.arch.fmax(mx, acc_S[i])
        mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=1))   # the 4 lanes of a quad share a row
        mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=2))
        m_use = cute.arch.fmax(mx, NEG_BIG)
        alpha = cute.arch.exp2((m_old - m_use) * SCALE_LOG2)   # m_old = -inf -> 0
        m_scaled = m_use * SCALE_LOG2
        for i in cutlass.range_constexpr(cute.size(acc_S)):
            if ((i >> 1) & 1) == r:
                acc_S[i] = cute.arch.exp2(acc_S[i] * SCALE_LOG2 - m_scaled)
        row_sum[r] = row_sum[r] * alpha
        row_max[r] = mx
        row_alpha[r] = alpha


@cute.jit
def _block_pages(first, n_q, mblk):
    """Pages row block mblk visits: through the last key its last (real) row sees."""
    last_row = cutlass.min(mblk * BQ + BQ - 1, n_q - 1)
    return (first + last_row) // PAGE + 1


@cute.jit
def _tri4(n):
    """sum_{k < n} k // 4 (n >= 0)."""
    q4 = n // 4
    return 2 * q4 * (q4 - 1) + (n - 4 * q4) * q4


@cute.jit
def _blocks_prefix(first, n_q, nb):
    """Pages visited by row blocks 0 .. nb - 1 (0 <= nb <= ceil(Q / 16)). A full block m sees through key
    first + 16 m + 15, so it visits (b + m) // 4 + 1 pages with b = (first + 15) // 16; the partial last block (Q % 16
    != 0) sees through key first + Q - 1."""
    n_full = n_q // BQ
    b = (first + BQ - 1) // BQ
    nf = cutlass.min(nb, n_full)
    s = nf + _tri4(b + nf) - _tri4(b)
    return s + (nb - nf) * ((first + n_q - 1) // PAGE + 1)    # nb - nf is 0 or 1


@cute.jit
def _unit_start(first, n_q, u):
    """S(u): (unit, page) steps before unit u = 2 * mblk + kvh."""
    mblk = u // 2
    return 2 * _blocks_prefix(first, n_q, mblk) + (u % 2) * _block_pages(first, n_q, mblk)


@cute.jit
def _find_unit(first, n_q, n_units, w):
    """The unit holding step w: the largest u with S(u) <= w (0 <= w < W)."""
    lo = cutlass.Int32(0)
    hi = n_units
    for _ in cutlass.range_constexpr(SEARCH_STEPS):
        mid = (lo + hi) // 2
        if _unit_start(first, n_q, mid) <= w:
            lo = mid
        else:
            hi = mid
    return lo


@cute.kernel
def _attn_kernel(mQ: cute.Tensor, mKd: cute.Tensor, mKs: cute.Tensor, mVd: cute.Tensor, mVs: cute.Tensor,
                 mBT: cute.Tensor, mKVL: cute.Tensor, mO: cute.Tensor, mWO: cute.Tensor, mWML: cute.Tensor,
                 n_q: cutlass.Int32, n_cta: cutlass.Int32, tiled_mma: cute.TiledMma):
    tidx, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    kv_len = mKVL[0]
    first = kv_len - n_q                                   # request position of query row 0
    n_mblk = (n_q + BQ - 1) // BQ
    n_units = 2 * n_mblk
    total = 2 * _blocks_prefix(first, n_q, n_mblk)         # W: (unit, page) steps of the call
    w_beg = cta * total // n_cta                           # this CTA's share [w_beg, w_end)
    w_end = (cta + 1) * total // n_cta
    nonempty = cutlass.min(w_end - w_beg, 1)
    u_beg = _find_unit(first, n_q, n_units, w_beg)
    u_last = _find_unit(first, n_q, n_units, cutlass.max(w_end - 1, w_beg))
    n_seg = (u_last - u_beg + 1) * nonempty

    smem = cutlass.utils.SmemAllocator()
    skv_layout = cute.make_layout((PAGE, D), stride=(LDS, 1))
    sK = smem.allocate_tensor(cutlass.BFloat16, skv_layout, 16)        # [key, dim]
    sV = smem.allocate_tensor(cutlass.BFloat16, skv_layout, 16)        # [key, dim]
    sVt = cute.make_tensor(sV.iterator, cute.make_layout((D, PAGE), stride=(1, LDS)))   # [dim, key] view
    # Raw stage of one page: thread t's data chunk j at words [4 (j NTHREADS + t), +4), its scale word at t.
    sRawD = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2, NTHREADS, 4), stride=(4 * NTHREADS, 4, 1)), 16)
    sRawS = smem.allocate_tensor(cutlass.Int32, cute.make_layout((NTHREADS,)), 16)
    atom_d = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), cutlass.Int32,
                                 num_bits_per_copy=128)
    atom_s = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS), cutlass.Int32,
                                 num_bits_per_copy=32)

    thr_mma = tiled_mma.get_slice(lane)                    # every warp runs the same single-warp mma on its heads

    sQshape = cute.local_tile(sK, (BQ, D), (0, 0))         # only gives the (BQ, D) A-operand shape
    tQcQ = thr_mma.partition_A(cute.make_identity_tensor((BQ, D)))
    rQ = []
    for hh in cutlass.range_constexpr(HPW):
        rQ.append(thr_mma.make_fragment_A(thr_mma.partition_A(sQshape)))

    # K and V fragments come from shared memory through ldmatrix (V transposed).
    tiled_copy_K = cute.make_tiled_copy_B(
        cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16), tiled_mma)
    thr_copy_K = tiled_copy_K.get_slice(lane)
    tSsK = thr_copy_K.partition_S(sK)
    tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
    tSrK_cv = thr_copy_K.retile(tSrK)
    tiled_copy_V = cute.make_tiled_copy_B(
        cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), cutlass.BFloat16), tiled_mma)
    thr_copy_V = tiled_copy_V.get_slice(lane)
    tOsV = []                                              # one (PV_N, PAGE) chunk of V^T per output-column chunk
    for c in cutlass.range_constexpr(D // PV_N):
        tOsV.append(thr_copy_V.partition_S(cute.local_tile(sVt, (PV_N, PAGE), (c, 0))))
    sVt_c0 = cute.local_tile(sVt, (PV_N, PAGE), (0, 0))
    tOrV = thr_mma.make_fragment_B(thr_mma.partition_B(sVt_c0))
    tOrV_cv = thr_copy_V.retile(tOrV)

    acc_shape_S = thr_mma.partition_shape_C((BQ, PAGE))
    acc_shape_O = thr_mma.partition_shape_C((BQ, D))
    acc_shape_Pv = thr_mma.partition_shape_C((BQ, PV_N))
    # P as the A operand of O += P V: its flat order equals acc_S's (C of n-blocks 2k, 2k+1 = A of k-block k).
    tOrP = thr_mma.make_fragment_A(thr_mma.partition_A(cute.local_tile(sK, (BQ, PAGE), (0, 0))))
    tScS = thr_mma.partition_C(cute.make_identity_tensor((BQ, PAGE)))
    tOcO = thr_mma.partition_C(cute.make_identity_tensor((BQ, D)))
    acc_O = []
    row_max = []
    row_sum = []
    row_alpha = []
    for hh in cutlass.range_constexpr(HPW):
        acc_O.append(cute.make_rmem_tensor(acc_shape_O, cutlass.Float32))
        row_max.append(cute.make_rmem_tensor((2,), cutlass.Float32))
        row_sum.append(cute.make_rmem_tensor((2,), cutlass.Float32))
        row_alpha.append(cute.make_rmem_tensor((2,), cutlass.Float32))
    n_pv = cute.size(cute.make_rmem_tensor(acc_shape_Pv, cutlass.Float32))   # fp32 per thread per P V chunk

    is_k = tidx < NTHREADS // 2
    ut = tidx % (NTHREADS // 2)
    tok = ut // 2
    half = ut % 2
    # Prologue: fetch the share's first page (unit u_beg, logical page w_beg - S(u_beg)).
    if n_seg > 0:
        pg0 = mBT[w_beg - _unit_start(first, n_q, u_beg)]
        if is_k:
            _fetch_raw(mKd, mKs, pg0, u_beg % 2, tok, half, tidx, sRawD, sRawS, atom_d, atom_s)
        else:
            _fetch_raw(mVd, mVs, pg0, u_beg % 2, tok, half, tidx, sRawD, sRawS, atom_d, atom_s)
        cute.arch.cp_async_commit_group()
    for si in cutlass.range(0, n_seg, 1):                  # the share's segments, one per unit it touches
        u = u_beg + si
        mblk = u // 2
        kvh = u % 2
        m0 = mblk * BQ
        n_pages = _block_pages(first, n_q, mblk)
        s_u = 2 * _blocks_prefix(first, n_q, mblk) + kvh * n_pages
        p_beg = cutlass.max(w_beg - s_u, 0)
        p_end = cutlass.min(n_pages, w_end - s_u)
        diag = first + m0                                  # last key row 0 of the unit may see

        # q tiles of the warp's two heads -> registers (A operand of S = q K^T). Rows past Q re-read row Q - 1 and are
        # never stored.
        for hh in cutlass.range_constexpr(HPW):
            h = kvh * GROUP + warp * HPW + hh
            for i in cutlass.range_constexpr(cute.size(rQ[hh])):
                row = cutlass.min(m0 + tQcQ[i][0], n_q - 1)
                rQ[hh][i] = mQ[row, h, tQcQ[i][1]]
            acc_O[hh].fill(0.0)
            row_max[hh].fill(NEG_INF)
            row_sum[hh].fill(0.0)

        more_seg = cutlass.min(n_seg - 1 - si, 1)          # 1 if another segment (unit u + 1, from page 0) follows
        for p in cutlass.range(p_beg, p_end, 1):
            # The next page of the share: p + 1 of this unit, else page 0 of unit u + 1 (KV head 1 - kvh), else none.
            in_seg = cutlass.min(p_end - 1 - p, 1)
            nxt_kvh = kvh + (1 - in_seg) * (1 - 2 * kvh)
            pg_nxt = mBT[(p + 1) * in_seg]                 # entry p + 1 < p_end, or entry 0: always the request's
            cute.arch.cp_async_wait_group(0)               # this thread's raw bytes of page p have landed
            if is_k:
                _unpack_rows(sRawD, sRawS, tidx, tok, half, sK)
            else:
                _unpack_rows(sRawD, sRawS, tidx, tok, half, sV)
            cute.arch.sync_threads()

            for hh in cutlass.range_constexpr(HPW):
                acc_S = cute.make_rmem_tensor(acc_shape_S, cutlass.Float32)
                acc_S.fill(0.0)
                for k in cutlass.range_constexpr(D // 16):
                    cute.copy(tiled_copy_K, tSsK[None, None, k], tSrK_cv[None, None, k])
                    cute.gemm(tiled_mma, acc_S, rQ[hh][None, None, k], tSrK[None, None, k], acc_S)

                if p * PAGE + (PAGE - 1) > diag:           # the page crosses some row's last visible key
                    for i in cutlass.range_constexpr(cute.size(acc_S)):
                        if p * PAGE + tScS[i][1] > diag + tScS[i][0]:
                            acc_S[i] = NEG_INF

                _online_softmax(acc_S, row_max[hh], row_sum[hh], row_alpha[hh])

                rP = cute.make_rmem_tensor(acc_shape_S, cutlass.BFloat16)
                rP.store(acc_S.load().to(cutlass.BFloat16))
                # The row sums add the bf16-rounded weights the second mma uses, so out = sum p~ v / sum p~ stays a
                # true weighted average of V (the rounding error of V's common component cancels).
                acc_S.store(rP.load().to(cutlass.Float32))
                for r in cutlass.range_constexpr(2):
                    s = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(cute.size(acc_S)):
                        if ((i >> 1) & 1) == r:
                            s = s + acc_S[i]
                    row_sum[hh][r] = row_sum[hh][r] + s
                for i in cutlass.range_constexpr(cute.size(tOrP)):
                    tOrP[i] = rP[i]
                # This page's P V gets a fresh accumulator (4 mma k-steps per output column); the running O is
                # updated with an FP32 FFMA (round-to-nearest), so its error stays unbiased over thousands of pages.
                for c in cutlass.range_constexpr(D // PV_N):
                    acc_Pv = cute.make_rmem_tensor(acc_shape_Pv, cutlass.Float32)
                    acc_Pv.fill(0.0)
                    for k in cutlass.range_constexpr(PAGE // 16):
                        cute.copy(tiled_copy_V, tOsV[c][None, None, k], tOrV_cv[None, None, k])
                        cute.gemm(tiled_mma, acc_Pv, tOrP[None, None, k], tOrV[None, None, k], acc_Pv)
                    for i in cutlass.range_constexpr(n_pv):     # chunk c = flat elements [c n_pv, (c + 1) n_pv) of O
                        acc_O[hh][c * n_pv + i] = acc_O[hh][c * n_pv + i] * row_alpha[hh][(i >> 1) & 1] + acc_Pv[i]
                if hh == 0:
                    # Read-ahead of the next page's raw bytes, issued between the two heads so the copies leave
                    # the warp while its mma work is queued (issued before the first head it stalls the lockstep
                    # warps at the barrier / before their first mma); in flight during the second head.
                    if in_seg + more_seg > 0:
                        if is_k:
                            _fetch_raw(mKd, mKs, pg_nxt, nxt_kvh, tok, half, tidx, sRawD, sRawS, atom_d, atom_s)
                        else:
                            _fetch_raw(mVd, mVs, pg_nxt, nxt_kvh, tok, half, tidx, sRawD, sRawS, atom_d, atom_s)
                    cute.arch.cp_async_commit_group()
            cute.arch.sync_threads()                       # sK / sV are rewritten by the next page

        # Row sums over the quad (the 4 lanes of a row).
        for hh in cutlass.range_constexpr(HPW):
            for r in cutlass.range_constexpr(2):
                tot = row_sum[hh][r]
                tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1)
                tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=2)
                row_sum[hh][r] = tot
        if p_end - p_beg == n_pages:                       # the whole unit: out = O / sum -> bf16
            for hh in cutlass.range_constexpr(HPW):
                h = kvh * GROUP + warp * HPW + hh
                for r in cutlass.range_constexpr(2):
                    inv = 1.0 / row_sum[hh][r]
                    for i in cutlass.range_constexpr(cute.size(acc_O[hh])):
                        if ((i >> 1) & 1) == r:
                            acc_O[hh][i] = acc_O[hh][i] * inv
                rO = cute.make_rmem_tensor(acc_shape_O, cutlass.BFloat16)
                rO.store(acc_O[hh].load().to(cutlass.BFloat16))
                for i in cutlass.range_constexpr(cute.size(rO)):
                    row = m0 + tOcO[i][0]
                    if row < n_q:
                        mO[row, h, tOcO[i][1]] = rO[i]
        else:                                              # a piece: partial state -> workspace slot (cta, slot)
            slot = cutlass.min(si, 1)
            for hh in cutlass.range_constexpr(HPW):
                hl = warp * HPW + hh
                for i in cutlass.range_constexpr(cute.size(acc_O[hh])):
                    mWO[cta, slot, hl, tOcO[i][0], tOcO[i][1]] = acc_O[hh][i]
                if lane % 4 == 0:
                    for r in cutlass.range_constexpr(2):
                        mWML[cta, slot, hl, lane // 4 + 8 * r, 0] = row_max[hh][r]
                        mWML[cta, slot, hl, lane // 4 + 8 * r, 1] = row_sum[hh][r]


@cute.kernel
def _merge_kernel(mWO: cute.Tensor, mWML: cute.Tensor, mKVL: cute.Tensor, mO: cute.Tensor,
                  n_q: cutlass.Int32, n_cta: cutlass.Int32):
    """CTA (u, y): query vectors (head 16 kvh + y // 2, rows 8 (y % 2) + warp) of unit u; lane = 4 output columns."""
    tidx, _, _ = cute.arch.thread_idx()
    u, y, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    kv_len = mKVL[0]
    first = kv_len - n_q
    n_mblk = (n_q + BQ - 1) // BQ
    total = 2 * _blocks_prefix(first, n_q, n_mblk)
    mblk = u // 2
    kvh = u % 2
    n_pages = _block_pages(first, n_q, mblk)
    s_u = 2 * _blocks_prefix(first, n_q, mblk) + kvh * n_pages
    c_a = ((s_u + 1) * n_cta - 1) // total                 # CTA holding the unit's first step
    c_b = ((s_u + n_pages) * n_cta - 1) // total           # CTA holding its last step
    hl = y // 2
    row = (y % 2) * 8 + warp
    grow = mblk * BQ + row
    if c_a < c_b:                                          # the unit was cut
        if grow < n_q:
            m_run = cutlass.Float32(NEG_INF)
            l_run = cutlass.Float32(0.0)
            acc = cute.make_rmem_tensor((4,), cutlass.Float32)
            acc.fill(0.0)
            for c in cutlass.range(c_a, c_b + 1, 1):       # fixed order: increasing CTA index
                ws = c * total // n_cta
                we = (c + 1) * total // n_cta
                if ws < we:                                # CTA c holds a piece (shares can be empty when W < G)
                    slot = 1 - cutlass.min(cutlass.max(ws - s_u + 1, 0), 1)   # 0 if its share starts in unit u
                    m_i = mWML[c, slot, hl, row, 0]
                    l_i = mWML[c, slot, hl, row, 1]
                    o_i = cute.make_rmem_tensor((4,), cutlass.Float32)
                    cute.autovec_copy(cute.local_tile(mWO[c, slot, hl, row, None], (4,), (lane,)), o_i)
                    m_new = cute.arch.fmax(m_run, m_i)
                    m_use = cute.arch.fmax(m_new, NEG_BIG)
                    a = cute.arch.exp2((m_run - m_use) * SCALE_LOG2)
                    b = cute.arch.exp2((m_i - m_use) * SCALE_LOG2)
                    l_run = l_run * a + l_i * b
                    for k in cutlass.range_constexpr(4):
                        acc[k] = acc[k] * a + o_i[k] * b
                    m_run = m_new
            inv = 1.0 / l_run
            for k in cutlass.range_constexpr(4):
                acc[k] = acc[k] * inv
            ob = cute.make_rmem_tensor((4,), cutlass.BFloat16)
            ob.store(acc.load().to(cutlass.BFloat16))
            cute.autovec_copy(ob, cute.local_tile(mO[grow, kvh * GROUP + hl, None], (4,), (lane,)))


def _ws_layouts(n_cta):
    wo = cute.make_layout((n_cta, 2, GROUP, BQ, D), stride=(2 * GROUP * BQ * D, GROUP * BQ * D, BQ * D, D, 1))
    wml = cute.make_layout((n_cta, 2, GROUP, BQ, 2), stride=(2 * GROUP * BQ * 2, GROUP * BQ * 2, BQ * 2, 2, 1))
    return wo, wml


@cute.jit
def _attn_launch(q_ptr: cute.Pointer, kd_ptr: cute.Pointer, ks_ptr: cute.Pointer, vd_ptr: cute.Pointer,
                 vs_ptr: cute.Pointer, bt_ptr: cute.Pointer, kvl_ptr: cute.Pointer, o_ptr: cute.Pointer,
                 wo_ptr: cute.Pointer, wml_ptr: cute.Pointer, n_q: cutlass.Int32, n_pool: cutlass.Int32,
                 n_bt: cutlass.Int32, n_cta: cutlass.Int32, stream: cuda.CUstream):
    q_layout = cute.make_layout((n_q, HQ, D), stride=(HQ * D, D, 1))
    # The four parts are views of the one page buffer (pointers base + part offset): P2's per-page layouts with the
    # buffer's page stride of 4608 words (18432 bytes).
    data_layout = cute.make_layout((n_pool, PAGE, HKV, WORDS), stride=(PAGE_WORDS, HKV * WORDS, WORDS, 1))
    scale_layout = cute.make_layout((n_pool, PAGE, HKV, SWORDS), stride=(PAGE_WORDS, HKV * SWORDS, SWORDS, 1))
    wo_layout, wml_layout = _ws_layouts(n_cta)
    mQ = cute.make_tensor(q_ptr, q_layout)
    mO = cute.make_tensor(o_ptr, q_layout)
    mKd = cute.make_tensor(kd_ptr, data_layout)
    mKs = cute.make_tensor(ks_ptr, scale_layout)
    mVd = cute.make_tensor(vd_ptr, data_layout)
    mVs = cute.make_tensor(vs_ptr, scale_layout)
    mBT = cute.make_tensor(bt_ptr, cute.make_layout((n_bt,)))
    mKVL = cute.make_tensor(kvl_ptr, cute.make_layout((1,)))
    mWO = cute.make_tensor(wo_ptr, wo_layout)
    mWML = cute.make_tensor(wml_ptr, wml_layout)
    # One warp's mma: m16 rows x (n16 per ldmatrix.x4); each of the 8 warps applies it to its own two heads.
    tiled_mma = cute.make_tiled_mma(cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
                                    (1, 1, 1), permutation_mnk=(BQ, 16, 16))
    _attn_kernel(mQ, mKd, mKs, mVd, mVs, mBT, mKVL, mO, mWO, mWML, n_q, n_cta, tiled_mma).launch(
        grid=[n_cta, 1, 1], block=[NTHREADS, 1, 1], smem=SMEM_BYTES, stream=stream)


@cute.jit
def _merge_launch(wo_ptr: cute.Pointer, wml_ptr: cute.Pointer, kvl_ptr: cute.Pointer, o_ptr: cute.Pointer,
                  n_q: cutlass.Int32, n_cta: cutlass.Int32, stream: cuda.CUstream):
    wo_layout, wml_layout = _ws_layouts(n_cta)
    mWO = cute.make_tensor(wo_ptr, wo_layout)
    mWML = cute.make_tensor(wml_ptr, wml_layout)
    mKVL = cute.make_tensor(kvl_ptr, cute.make_layout((1,)))
    mO = cute.make_tensor(o_ptr, cute.make_layout((n_q, HQ, D), stride=(HQ * D, D, 1)))
    _merge_kernel(mWO, mWML, mKVL, mO, n_q, n_cta).launch(
        grid=[2 * ((n_q + BQ - 1) // BQ), MERGE_Y, 1], block=[NTHREADS, 1, 1], stream=stream)


_G = cute.AddressSpace.gmem


def _gptr(t, dtype, align):
    return make_ptr(dtype, t.data_ptr(), _G, assumed_align=align)


_COMPILED = {}
_SM_COUNT = {}


def _sm_count(dev):
    if dev not in _SM_COUNT:
        _SM_COUNT[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return _SM_COUNT[dev]


def _compiled(dev):
    """One compilation of each kernel for every Q, kv_len, pool size and block-table length (all dynamic)."""
    if dev not in _COMPILED:
        d = lambda t, a: make_ptr(t, 1 << 20, _G, assumed_align=a)
        stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        n_cta = _sm_count(dev)
        attn = cute.compile(_attn_launch, d(cutlass.BFloat16, 16), d(cutlass.Int32, 16), d(cutlass.Int32, 16),
                            d(cutlass.Int32, 16), d(cutlass.Int32, 16), d(cutlass.Int32, 4), d(cutlass.Int32, 4),
                            d(cutlass.BFloat16, 16), d(cutlass.Float32, 16), d(cutlass.Float32, 16),
                            2048, 1, 1, n_cta, stream)
        merge = cute.compile(_merge_launch, d(cutlass.Float32, 16), d(cutlass.Float32, 16), d(cutlass.Int32, 4),
                             d(cutlass.BFloat16, 16), 2048, n_cta, stream)
        _COMPILED[dev] = (attn, merge)
    return _COMPILED[dev]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            _sm_count(dev)                             # grid = SM count, a property of the card
            _compiled(dev)                             # compile once, outside any timed call

    def forward(self, q, kv_pages, block_table, kv_len):
        dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
        attn, merge = _compiled(dev)
        n_cta = _sm_count(dev)
        n_q = q.shape[0]
        # The server's page buffer, read in place: only its shape, strides and address are inspected here.
        assert kv_pages.dtype == torch.uint8 and kv_pages.dim() == 2 and kv_pages.shape[1] == PAGE_BYTES
        assert kv_pages.stride() == (PAGE_BYTES, 1) and kv_pages.data_ptr() % 16 == 0
        out = torch.empty((n_q, HQ, D), dtype=torch.bfloat16, device=q.device)
        # Partial states of cut units: 2 slots per CTA (its first and its last segment), FP32.
        ws_o = torch.empty((n_cta, 2, GROUP, BQ, D), dtype=torch.float32, device=q.device)
        ws_ml = torch.empty((n_cta, 2, GROUP, BQ, 2), dtype=torch.float32, device=q.device)
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        kvl = _gptr(kv_len, cutlass.Int32, 4)
        o = _gptr(out, cutlass.BFloat16, 16)
        wo = _gptr(ws_o, cutlass.Float32, 16)
        wml = _gptr(ws_ml, cutlass.Float32, 16)
        base = kv_pages.data_ptr()
        part = lambda off: make_ptr(cutlass.Int32, base + off, _G, assumed_align=16)   # a view, no copy
        attn(_gptr(q, cutlass.BFloat16, 16), part(KD_OFF), part(KS_OFF), part(VD_OFF), part(VS_OFF),
             _gptr(block_table, cutlass.Int32, 4), kvl, o, wo, wml,
             n_q, kv_pages.shape[0], block_table.shape[0], n_cta, stream)
        merge(wo, wml, kvl, o, n_q, n_cta, stream)
        return out
