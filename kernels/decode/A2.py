"""Muse Glimmer 1.5 full-attention DECODE over an NVFP4 paged KV cache: CuTe DSL implementation (step A2).

A2 = A1 + ONE lever: the step's work is split evenly over the SMs, so every SM does the same share and all finish
together.

Work unit (as A1's CTA): u = (request b, KV head g), all T token tiles, 8 warps. Units are ordered g-major,
u = g * B + b, and unit u owns npages(b) = ceil(seq_lens[b] / 64) consecutive (unit, page) steps of the sequence
  [unit 0 pages][unit 1 pages] ... [unit 2B-1 pages],   W = 2 * sum_b npages(b) steps.
Split kernel, grid = NC = the device's SM count (a card property read on the host once): CTA c owns the steps
[start(c), start(c + 1)), start(c) = floor(c * W / NC). Every CTA computes the page prefix sums from seq_lens ON THE
DEVICE (one int32 per thread, warp shuffle scan), so the shares follow whatever seq_lens / block_tables are in the
buffers (graph replay safe); no host read of either. A share is the tail of one unit, whole units, and the head of
another: for every unit segment the CTA runs A1's page loop unchanged (per page ONE stage: load K / V bytes + scales,
unpack exactly to bf16, barrier, smem, barrier, S = q K^T, mask, online softmax in fp32, O += P V; mma.sync BF16).
  * a unit wholly inside the share: O / sum -> bf16 written directly (as A1);
  * a unit cut across CTAs: the CTA writes its partial state (unnormalised O fp32, row max m, row sum l per query
    vector) to workspace slot (c, 0) if the unit started before the share, else (c, 1) (then it continues after it).
    A segment holding no key a token may see leaves m = -inf, l = 0, O = 0 for that token.
With g-major order and an even NC, CTAs c and c + NC / 2 hold the same request's pages for KV heads 0 and 1 at the
same time (A1's pairing of the two heads of a request).
Merge kernel, grid (B * T, 2): for a cut unit, combines the pieces of CTAs c_first .. c_last in increasing c (fixed
order, two passes: global max, then sum of exp2-weighted l and O; an empty piece weighs exactly 0, never NaN) and writes
the bf16 output. Units that were not cut return immediately. No atomics: bitwise deterministic.

Still as A1: no TMA, no cp.async read-ahead, no warp specialisation, no L2 policy, one pipeline stage per page.
B, T, NP, MAXP and NC are runtime values (one compilation per kernel). torch only allocates the output / workspace.
"""
import math

import torch
import torch.nn as nn

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr

try:  # cutlass.memory is the current home of the shared-memory allocator
    from cutlass.memory import SmemAllocator
except ImportError:  # pragma: no cover - older layout
    from cutlass.utils import SmemAllocator

HQ, HKV, D, PAGE = 32, 2, 128, 64
G = HQ // HKV                 # 16 query heads per KV head = the MMA M tile
NUM_WARPS = 8
NUM_THREADS = 32 * NUM_WARPS  # 256: threads 0..127 unpack K, 128..255 unpack V (2 threads per token row)
SLOTS = 2                     # tiles per warp
MAX_T = NUM_WARPS * SLOTS     # 16
MAX_B = NUM_THREADS           # the on-device page prefix holds one request per thread
DPAD = D + 8                  # smem row pitch (elements) of the K / V tiles: 272 B, conflict-free ldmatrix
SCALE_LOG2 = (1.0 / math.sqrt(D)) * 1.4426950408889634   # softmax in base 2: exp(x / sqrt(D)) = 2^(x * this)
NEG_INF = float("-inf")
MERGE_VEC = 8                 # merge kernel: each thread owns 8 consecutive dims of one query-head row


@cute.jit
def _page_prefix(mSL: cute.Tensor, B: cutlass.Int32, sIncl: cute.Tensor, sWarp: cute.Tensor, tidx: cutlass.Int32):
    """sIncl[i] = sum_{b <= i} ceil(seq_lens[b] / 64) for i < B (entries >= B repeat the total).
    The caller must barrier before reading sIncl."""
    warp = tidx // 32
    lane = tidx % 32
    npg = cutlass.Int32(0)
    if tidx < B:
        npg = (mSL[tidx] - 1) // PAGE + 1
    x = npg
    for k in cutlass.range_constexpr(5):
        y = cute.arch.shuffle_sync_up(x, 1 << k)
        if lane >= (1 << k):
            x = x + y
    if lane == 31:
        sWarp[warp] = x
    cute.arch.barrier()
    add = cutlass.Int32(0)
    for w in cutlass.range_constexpr(NUM_WARPS):
        if w < warp:
            add = add + sWarp[w]
    sIncl[tidx] = x + add


@cute.jit
def _share_start(c: cutlass.Int32, W: cutlass.Int32, NC: cutlass.Int32) -> cutlass.Int32:
    """First (unit, page) step of CTA c's share: floor(c * W / NC) (64-bit product)."""
    return cutlass.Int32((cutlass.Int64(c) * cutlass.Int64(W)) // cutlass.Int64(NC))


@cute.jit
def _unit_of(x: cutlass.Int32, S: cutlass.Int32, B: cutlass.Int32, sIncl: cute.Tensor) -> cutlass.Int32:
    """Unit (g-major, u = g * B + b) holding step x: g = x >= S, b = first b with prefix[b] > x - g * S."""
    g = cutlass.Int32(0)
    r = x
    if x >= S:
        g = cutlass.Int32(1)
        r = x - S
    lo = cutlass.Int32(0)
    hi = B - 1
    for _ in cutlass.range_constexpr(8):   # B <= 256
        mid = (lo + hi) // 2
        if sIncl[mid] > r:
            hi = mid
        else:
            lo = mid + 1
    return g * B + lo


@cute.kernel
def _attn_split_kernel(
    mQ: cute.Tensor,    # (B*T, 32, 128) bf16
    mKd: cute.Tensor,   # (NP, 64, 2, 2, 8) int32 view of k_data: [page, token, kv head, half row, word]
    mKs: cute.Tensor,   # (NP, 64, 2, 2) int32 view of k_scale: 4 E4M3 bytes per half row
    mVd: cute.Tensor,
    mVs: cute.Tensor,
    mBT: cute.Tensor,   # (B, MAXP) int32
    mSL: cute.Tensor,   # (B,) int32
    mO: cute.Tensor,    # (B*T, 32, 128) bf16
    mWO: cute.Tensor,   # (NC*2*T, 16, 128) fp32: partial unnormalised O, piece (c, slot, token)
    mWML: cute.Tensor,  # (NC*2*T, 16, 2) fp32: partial (row max, row sum)
    B: cutlass.Int32,
    T: cutlass.Int32,
    NC: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    c, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32

    # ------------------------------------------------------------------ shared memory
    smem = SmemAllocator()
    sKV = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((2 * PAGE, D), stride=(DPAD, 1)), 16)
    sLut4 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(16), 16)    # e2m1 nibble -> value
    sLut8 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256), 16)   # E4M3 byte -> value
    sIncl = smem.allocate_tensor(cutlass.Int32, cute.make_layout(MAX_B), 16)   # page prefix sums per request
    sWarp = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NUM_WARPS), 16)
    sK = cute.local_tile(sKV, (PAGE, D), (0, 0))                              # rows 0..63: K tile (key, dim)
    sV = cute.local_tile(sKV, (PAGE, D), (1, 0))                              # rows 64..127: V tile (key, dim)
    sVt = cute.make_tensor(sV.iterator, cute.make_layout((D, PAGE), stride=(1, DPAD)))   # V as (dim, key)
    sQd = cute.make_tensor(sKV.iterator, cute.make_layout((G, D), stride=(DPAD, 1)))      # shape-only views
    sPd = cute.make_tensor(sKV.iterator, cute.make_layout((G, PAGE), stride=(DPAD, 1)))

    # ------------------------------------------------------------------ dequantisation tables (exact)
    # E4M3 byte c: e = bits 6..3, m = bits 2..0; |v| = (8 + m) * 2^(e - 10), subnormal (e = 0): 2 m * 2^-10.
    e8 = (tidx >> 3) & 15
    m8 = tidx & 7
    iv8 = m8 * 2
    if e8 > 0:
        iv8 = (m8 + 8) << e8
    mag8 = cutlass.Float32(iv8) * cutlass.Float32(2.0 ** -10)
    if tidx >= 128:
        mag8 = -mag8
    sLut8[tidx] = mag8
    # e2m1 nibble c: magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign. 2|v| = m (e = 0), (2 + m) << (e - 1).
    if tidx < 16:
        c4 = tidx & 7
        e4 = c4 >> 1
        m4 = c4 & 1
        iv4 = m4
        if e4 > 0:
            iv4 = (m4 + 2) << (e4 - 1)
        mag4 = cutlass.Float32(iv4) * cutlass.Float32(0.5)
        if tidx >= 8:
            mag4 = -mag4
        sLut4[tidx] = mag4

    # ------------------------------------------------------------------ MMA setup: one warp per tile
    tiled_mma = cute.make_tiled_mma(
        cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
        (1, 1, 1),
    )
    thr_mma = tiled_mma.get_slice(lane)
    copy_K = cute.make_tiled_copy_B(
        cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), cutlass.BFloat16), tiled_mma)
    copy_V = cute.make_tiled_copy_B(
        cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 2), cutlass.BFloat16), tiled_mma)
    thr_copy_K = copy_K.get_slice(lane)
    thr_copy_V = copy_V.get_slice(lane)

    tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))          # (vals, 8 key tiles, 8 dim blocks)
    tSsK = thr_copy_K.partition_S(sK)
    tSrK_view = thr_copy_K.retile(tSrK)
    tOrV = thr_mma.make_fragment_B(thr_mma.partition_B(sVt))         # (vals, 16 dim tiles, 4 key blocks)
    tOsV = thr_copy_V.partition_S(sVt)
    tOrV_view = thr_copy_V.retile(tOrV)
    tOrP_proto = thr_mma.make_fragment_A(thr_mma.partition_A(sPd))   # ((2,2,2), 1, 4)

    acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((G, PAGE)), cutlass.Float32)   # ((2,2), 1, 8)
    rP = cute.make_rmem_tensor_like(acc_S, cutlass.BFloat16)
    # The m16n8 accumulators of key tiles 2 kk and 2 kk + 1 are exactly the A fragment of key block kk
    # (flat register index v0 + 2 v1 + 4 n == v0 + 2 v1 + 4 v2 + 8 kk): view rP as the A operand.
    tOrP = cute.make_tensor(rP.iterator, cute.make_layout(tOrP_proto.shape))
    tScS = thr_mma.partition_C(cute.make_identity_tensor((G, PAGE)))   # (query head, key in page) per S value

    # ------------------------------------------------------------------ this CTA's share of the step
    _page_prefix(mSL, B, sIncl, sWarp, tidx)

    tSrQ = []
    acc_O = []
    for s0 in cutlass.range_constexpr(SLOTS):
        tSrQ.append(thr_mma.make_fragment_A(thr_mma.partition_A(sQd)))   # ((2,2,2), 1, 8): q stays in registers
        acc_O.append(cute.make_rmem_tensor(thr_mma.partition_shape_C((G, D)), cutlass.Float32))

    m_run = cute.make_rmem_tensor((2 * SLOTS,), cutlass.Float32)   # running max (raw score units), [slot, row half]
    l_run = cute.make_rmem_tensor((2 * SLOTS,), cutlass.Float32)   # running per-thread partial sum

    u_row = tidx // 2                     # unpack mapping: row of sKV (K token 0..63, then V token 0..63)
    u_tok = u_row % PAGE
    u_half = tidx % 2                     # half of the token's 128 values
    is_k = tidx < NUM_THREADS // 2

    cute.arch.barrier()                   # tables and page prefix visible

    S = sIncl[B - 1]                      # pages of one KV head over all requests
    W = 2 * S                             # (unit, page) steps of the step
    st = _share_start(c, W, NC)
    en = _share_start(c + 1, W, NC)
    if st < en:
        u_first = _unit_of(st, S, B, sIncl)
        u_last = _unit_of(en - 1, S, B, sIncl)
        for u in cutlass.range(u_first, u_last + 1, unroll=1):
            g = cutlass.Int32(0)
            b = u
            if u >= B:
                g = cutlass.Int32(1)
                b = u - B
            pre = cutlass.Int32(0)
            if b > 0:
                pre = sIncl[b - 1]
            U0 = g * S + pre              # the unit's steps [U0, U1)
            U1 = g * S + sIncl[b]
            p0 = cutlass.Int32(0)         # this CTA's pages [p0, p1) of the unit
            if st > U0:
                p0 = st - U0
            p1 = U1 - U0
            if en < U1:
                p1 = en - U0
            whole = cutlass.Int32(1)      # the unit lies wholly in this share: finish it here
            slot = cutlass.Int32(1)       # else workspace slot: 0 = the unit started before the share
            if U0 < st:
                whole = cutlass.Int32(0)
                slot = cutlass.Int32(0)
            if U1 > en:
                whole = cutlass.Int32(0)
            sl = mSL[b]

            last = []
            lim = []
            for s0 in cutlass.range_constexpr(SLOTS):
                j0 = warp + NUM_WARPS * s0
                lk = sl - T + j0          # last key block token j0 sees
                lp = lk // PAGE + 1       # pages this tile visits
                if j0 < T:
                    gQ = cute.local_tile(mQ[b * T + j0, None, None], (G, D), (g, 0))   # heads 16 g .. 16 g + 15
                    cute.autovec_copy(thr_mma.partition_A(gQ), tSrQ[s0])
                else:
                    lp = cutlass.Int32(0)
                acc_O[s0].fill(0.0)
                last.append(lk)
                lim.append(lp)
            m_run.fill(NEG_INF)
            l_run.fill(0.0)

            for p in cutlass.range(p0, p1, unroll=1):
                phys = mBT[b, p]

                # ---- K (threads 0..127) or V (threads 128..255): load, unpack exactly to bf16, -> smem
                kw = cute.make_rmem_tensor((8,), cutlass.Int32)
                ksw = cutlass.Int32(0)
                if is_k:
                    cute.autovec_copy(mKd[phys, u_tok, g, u_half, None], kw)
                    ksw = mKs[phys, u_tok, g, u_half]
                else:
                    cute.autovec_copy(mVd[phys, u_tok, g, u_half, None], kw)
                    ksw = mVs[phys, u_tok, g, u_half]
                if p * PAGE + u_tok >= sl:        # key past the request's length: scale 0 (garbage never reaches P V)
                    ksw = cutlass.Int32(0)
                kv = cute.make_rmem_tensor((64,), cutlass.Float32)
                for grp in cutlass.range_constexpr(4):
                    sc = sLut8[(ksw >> (8 * grp)) & 0xFF]
                    for wi in cutlass.range_constexpr(2):
                        w = kw[2 * grp + wi]
                        for nib in cutlass.range_constexpr(8):
                            kv[16 * grp + 8 * wi + nib] = sLut4[(w >> (4 * nib)) & 0xF] * sc
                kb = cute.make_rmem_tensor((64,), cutlass.BFloat16)
                kb.store(kv.load().to(cutlass.BFloat16))
                cute.arch.barrier()               # previous page's reads of sKV are done
                cute.autovec_copy(kb, cute.local_tile(sKV[u_row, None], (64,), (u_half,)))
                cute.arch.barrier()               # K and V tiles visible

                for si in cutlass.range_constexpr(SLOTS):
                    if p < lim[si]:
                        # ---- S = q K^T over the page's 64 keys
                        acc_S.fill(0.0)
                        for k in cutlass.range_constexpr(D // 16):
                            cute.copy(copy_K, tSsK[None, None, k], tSrK_view[None, None, k])
                            cute.gemm(tiled_mma, acc_S, tSrQ[si][None, None, k], tSrK[None, None, k], acc_S)

                        # ---- mask keys the token may not see; row max over the quad
                        mx0 = cutlass.Float32(NEG_INF)
                        mx1 = cutlass.Float32(NEG_INF)
                        for i in cutlass.range_constexpr(cute.size(acc_S)):
                            key = p * PAGE + tScS[i][1]
                            sv = acc_S[i]
                            if key > last[si]:
                                sv = cutlass.Float32(NEG_INF)
                            acc_S[i] = sv
                            if ((i >> 1) & 1) == 0:
                                mx0 = cute.arch.fmax(mx0, sv)
                            else:
                                mx1 = cute.arch.fmax(mx1, sv)
                        for off in cutlass.range_constexpr(1, 3):
                            mx0 = cute.arch.fmax(mx0, cute.arch.shuffle_sync_bfly(mx0, off))
                            mx1 = cute.arch.fmax(mx1, cute.arch.shuffle_sync_bfly(mx1, off))

                        # ---- online softmax (FP32)
                        mn0 = cute.arch.fmax(m_run[2 * si], mx0)       # finite: the page holds a key this tile sees
                        mn1 = cute.arch.fmax(m_run[2 * si + 1], mx1)
                        alpha0 = cute.math.exp2((m_run[2 * si] - mn0) * SCALE_LOG2)
                        alpha1 = cute.math.exp2((m_run[2 * si + 1] - mn1) * SCALE_LOG2)
                        m_run[2 * si] = mn0
                        m_run[2 * si + 1] = mn1
                        ms0 = mn0 * SCALE_LOG2
                        ms1 = mn1 * SCALE_LOG2
                        sm0 = cutlass.Float32(0.0)
                        sm1 = cutlass.Float32(0.0)
                        for i in cutlass.range_constexpr(cute.size(acc_S)):
                            if ((i >> 1) & 1) == 0:
                                pv = cute.math.exp2(acc_S[i] * SCALE_LOG2 - ms0)
                                sm0 = sm0 + pv
                                acc_S[i] = pv
                            else:
                                pv = cute.math.exp2(acc_S[i] * SCALE_LOG2 - ms1)
                                sm1 = sm1 + pv
                                acc_S[i] = pv
                        l_run[2 * si] = l_run[2 * si] * alpha0 + sm0
                        l_run[2 * si + 1] = l_run[2 * si + 1] * alpha1 + sm1
                        rP.store(acc_S.load().to(cutlass.BFloat16))   # softmax weights rounded to bf16 for the second MMA
                        acc_o_s = acc_O[si]
                        for i in cutlass.range_constexpr(cute.size(acc_o_s)):
                            if ((i >> 1) & 1) == 0:
                                acc_o_s[i] = acc_o_s[i] * alpha0
                            else:
                                acc_o_s[i] = acc_o_s[i] * alpha1

                        # ---- O += P V over the page's 64 keys
                        for kk in cutlass.range_constexpr(PAGE // 16):
                            cute.copy(copy_V, tOsV[None, None, kk], tOrV_view[None, None, kk])
                            cute.gemm(tiled_mma, acc_o_s, tOrP[None, None, kk], tOrV[None, None, kk], acc_o_s)
            # -------------------------------------------------------------- finish the unit or write its piece
            for sf in cutlass.range_constexpr(SLOTS):
                jf = warp + NUM_WARPS * sf
                if jf < T:
                    lf0 = l_run[2 * sf]
                    lf1 = l_run[2 * sf + 1]
                    for off2 in cutlass.range_constexpr(1, 3):
                        lf0 = lf0 + cute.arch.shuffle_sync_bfly(lf0, off2)
                        lf1 = lf1 + cute.arch.shuffle_sync_bfly(lf1, off2)
                    acc_fin = acc_O[sf]
                    if whole == 1:
                        inv0 = cutlass.Float32(1.0) / lf0
                        inv1 = cutlass.Float32(1.0) / lf1
                        for i2 in cutlass.range_constexpr(cute.size(acc_fin)):
                            if ((i2 >> 1) & 1) == 0:
                                acc_fin[i2] = acc_fin[i2] * inv0
                            else:
                                acc_fin[i2] = acc_fin[i2] * inv1
                        rO = cute.make_rmem_tensor_like(acc_fin, cutlass.BFloat16)
                        rO.store(acc_fin.load().to(cutlass.BFloat16))
                        gO = cute.local_tile(mO[b * T + jf, None, None], (G, D), (g, 0))
                        cute.autovec_copy(rO, thr_mma.partition_C(gO))
                    else:
                        widx = (c * 2 + slot) * T + jf
                        cute.autovec_copy(acc_fin, thr_mma.partition_C(mWO[widx, None, None]))
                        if lane % 4 == 0:
                            r0 = lane // 4
                            mWML[widx, r0, 0] = m_run[2 * sf]
                            mWML[widx, r0, 1] = lf0
                            mWML[widx, r0 + 8, 0] = m_run[2 * sf + 1]
                            mWML[widx, r0 + 8, 1] = lf1


@cute.kernel
def _merge_kernel(
    mWO: cute.Tensor,   # (NC*2*T, 16, 128) fp32
    mWML: cute.Tensor,  # (NC*2*T, 16, 2) fp32
    mSL: cute.Tensor,   # (B,) int32
    mO: cute.Tensor,    # (B*T, 32, 128) bf16
    B: cutlass.Int32,
    T: cutlass.Int32,
    NC: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bj, g, _ = cute.arch.block_idx()
    b = bj // T
    j = bj - b * T

    smem = SmemAllocator()
    sIncl = smem.allocate_tensor(cutlass.Int32, cute.make_layout(MAX_B), 16)
    sWarp = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NUM_WARPS), 16)
    _page_prefix(mSL, B, sIncl, sWarp, tidx)
    cute.arch.barrier()

    S = sIncl[B - 1]
    W = 2 * S
    pre = cutlass.Int32(0)
    if b > 0:
        pre = sIncl[b - 1]
    U0 = g * S + pre
    U1 = g * S + sIncl[b]
    # CTA holding step U0: the largest c with floor(c * W / NC) <= U0
    c_first = cutlass.Int32((cutlass.Int64(U0 + 1) * cutlass.Int64(NC) - 1) // cutlass.Int64(W))
    if U1 > _share_start(c_first + 1, W, NC):          # the unit was cut: merge its pieces
        c_last = cutlass.Int32((cutlass.Int64(U1) * cutlass.Int64(NC) - 1) // cutlass.Int64(W))
        row = tidx // (D // MERGE_VEC)
        cblk = tidx % (D // MERGE_VEC)
        rM = cute.make_rmem_tensor((1,), cutlass.Float32)
        rL = cute.make_rmem_tensor((1,), cutlass.Float32)
        acc = cute.make_rmem_tensor((MERGE_VEC,), cutlass.Float32)
        ro = cute.make_rmem_tensor((MERGE_VEC,), cutlass.Float32)
        rM.fill(NEG_INF)
        rL.fill(0.0)
        acc.fill(0.0)
        for cc in cutlass.range(c_first, c_last + 1, unroll=1):     # pass 1: the row max over the pieces
            sc = _share_start(cc, W, NC)
            if sc < _share_start(cc + 1, W, NC):
                slot = cutlass.Int32(1)
                if U0 < sc:
                    slot = cutlass.Int32(0)
                widx = (cc * 2 + slot) * T + j
                rM[0] = cute.arch.fmax(rM[0], mWML[widx, row, 0])
        mx = rM[0]
        for cc in cutlass.range(c_first, c_last + 1, unroll=1):     # pass 2: weighted sums, fixed order
            sc = _share_start(cc, W, NC)
            if sc < _share_start(cc + 1, W, NC):
                slot = cutlass.Int32(1)
                if U0 < sc:
                    slot = cutlass.Int32(0)
                widx = (cc * 2 + slot) * T + j
                mc = mWML[widx, row, 0]
                f = cutlass.Float32(0.0)                      # a piece with no visible key weighs exactly 0
                if mc > cutlass.Float32(NEG_INF):
                    f = cute.math.exp2((mc - mx) * SCALE_LOG2)
                rL[0] = rL[0] + f * mWML[widx, row, 1]
                cute.autovec_copy(cute.local_tile(mWO[widx, row, None], (MERGE_VEC,), (cblk,)), ro)
                for i in cutlass.range_constexpr(MERGE_VEC):
                    acc[i] = acc[i] + f * ro[i]
        inv = cutlass.Float32(1.0) / rL[0]
        for i in cutlass.range_constexpr(MERGE_VEC):
            acc[i] = acc[i] * inv
        rb = cute.make_rmem_tensor((MERGE_VEC,), cutlass.BFloat16)
        rb.store(acc.load().to(cutlass.BFloat16))
        cute.autovec_copy(rb, cute.local_tile(mO[b * T + j, g * G + row, None], (MERGE_VEC,), (cblk,)))


def _tensors(q_ptr, kd_ptr, ks_ptr, vd_ptr, vs_ptr, bt_ptr, sl_ptr, o_ptr, wo_ptr, wml_ptr, B, T, NP, MAXP, NC):
    # Fixed inner strides (the cache layout is fixed); only the outer extents are runtime values.
    mQ = cute.make_tensor(q_ptr, cute.make_layout((B * T, HQ, D), stride=(HQ * D, D, 1)))
    mO = cute.make_tensor(o_ptr, cute.make_layout((B * T, HQ, D), stride=(HQ * D, D, 1)))
    data_layout = cute.make_layout((NP, PAGE, HKV, 2, 8), stride=(PAGE * HKV * 16, HKV * 16, 16, 8, 1))
    scale_layout = cute.make_layout((NP, PAGE, HKV, 2), stride=(PAGE * HKV * 2, HKV * 2, 2, 1))
    mKd = cute.make_tensor(kd_ptr, data_layout)
    mVd = cute.make_tensor(vd_ptr, data_layout)
    mKs = cute.make_tensor(ks_ptr, scale_layout)
    mVs = cute.make_tensor(vs_ptr, scale_layout)
    mBT = cute.make_tensor(bt_ptr, cute.make_layout((B, MAXP), stride=(MAXP, 1)))
    mSL = cute.make_tensor(sl_ptr, cute.make_layout((B,), stride=(1,)))
    mWO = cute.make_tensor(wo_ptr, cute.make_layout((NC * 2 * T, G, D), stride=(G * D, D, 1)))
    mWML = cute.make_tensor(wml_ptr, cute.make_layout((NC * 2 * T, G, 2), stride=(G * 2, 2, 1)))
    return mQ, mKd, mKs, mVd, mVs, mBT, mSL, mO, mWO, mWML


@cute.jit
def _split_launch(
    q_ptr: cute.Pointer, kd_ptr: cute.Pointer, ks_ptr: cute.Pointer, vd_ptr: cute.Pointer,
    vs_ptr: cute.Pointer, bt_ptr: cute.Pointer, sl_ptr: cute.Pointer, o_ptr: cute.Pointer,
    wo_ptr: cute.Pointer, wml_ptr: cute.Pointer,
    B: cutlass.Int32, T: cutlass.Int32, NP: cutlass.Int32, MAXP: cutlass.Int32, NC: cutlass.Int32,
    stream: cuda.CUstream,
):
    mQ, mKd, mKs, mVd, mVs, mBT, mSL, mO, mWO, mWML = _tensors(
        q_ptr, kd_ptr, ks_ptr, vd_ptr, vs_ptr, bt_ptr, sl_ptr, o_ptr, wo_ptr, wml_ptr, B, T, NP, MAXP, NC)
    _attn_split_kernel(mQ, mKd, mKs, mVd, mVs, mBT, mSL, mO, mWO, mWML, B, T, NC).launch(
        grid=(NC, 1, 1), block=(NUM_THREADS, 1, 1), stream=stream)


@cute.jit
def _merge_launch(
    q_ptr: cute.Pointer, kd_ptr: cute.Pointer, ks_ptr: cute.Pointer, vd_ptr: cute.Pointer,
    vs_ptr: cute.Pointer, bt_ptr: cute.Pointer, sl_ptr: cute.Pointer, o_ptr: cute.Pointer,
    wo_ptr: cute.Pointer, wml_ptr: cute.Pointer,
    B: cutlass.Int32, T: cutlass.Int32, NP: cutlass.Int32, MAXP: cutlass.Int32, NC: cutlass.Int32,
    stream: cuda.CUstream,
):
    mQ, mKd, mKs, mVd, mVs, mBT, mSL, mO, mWO, mWML = _tensors(
        q_ptr, kd_ptr, ks_ptr, vd_ptr, vs_ptr, bt_ptr, sl_ptr, o_ptr, wo_ptr, wml_ptr, B, T, NP, MAXP, NC)
    _merge_kernel(mWO, mWML, mSL, mO, B, T, NC).launch(
        grid=(B * T, HKV, 1), block=(NUM_THREADS, 1, 1), stream=stream)


_COMPILED = {}
_SM_COUNT = {}


def _sm_count(device):
    """Number of SMs of the device: a property of the card, read once on the host."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SM_COUNT:
        _SM_COUNT[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SM_COUNT[idx]


def _contig(x):
    return x if x.is_contiguous() else x.contiguous()


def _prepare(q, k_data, k_scale, v_data, v_scale, block_tables, seq_lens, nc):
    """Shape checks, output + workspace allocation and the launch arguments (shapes only, no tensor values)."""
    B, MAXP = block_tables.shape
    T = q.shape[0] // B
    NP = k_data.shape[0]
    assert q.dtype == torch.bfloat16 and tuple(q.shape[1:]) == (HQ, D)
    assert 1 <= T <= MAX_T and q.shape[0] == B * T, (q.shape, B)
    assert 1 <= B <= MAX_B, B
    assert tuple(k_data.shape[1:]) == (PAGE, HKV, D // 2) and tuple(k_scale.shape[1:]) == (PAGE, HKV, D // 16)
    assert block_tables.dtype == torch.int32 and seq_lens.dtype == torch.int32
    q, k_data, k_scale, v_data, v_scale, block_tables, seq_lens = (
        _contig(t) for t in (q, k_data, k_scale, v_data, v_scale, block_tables, seq_lens))
    dev = q.device
    out = torch.empty((B * T, HQ, D), dtype=torch.bfloat16, device=dev)
    ws_o = torch.empty((nc * 2 * T, G, D), dtype=torch.float32, device=dev)    # partial states, written before read
    ws_ml = torch.empty((nc * 2 * T, G, 2), dtype=torch.float32, device=dev)
    gm = cute.AddressSpace.gmem
    ptrs = (
        make_ptr(cutlass.BFloat16, q.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, k_data.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, k_scale.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, v_data.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, v_scale.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, block_tables.data_ptr(), gm, assumed_align=4),
        make_ptr(cutlass.Int32, seq_lens.data_ptr(), gm, assumed_align=4),
        make_ptr(cutlass.BFloat16, out.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Float32, ws_o.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Float32, ws_ml.data_ptr(), gm, assumed_align=16),
    )
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (*ptrs, cutlass.Int32(B), cutlass.Int32(T), cutlass.Int32(NP), cutlass.Int32(MAXP), cutlass.Int32(nc),
            stream)
    return out, (ws_o, ws_ml), args


def _compiled(name, args):
    fn = _COMPILED.get(name)
    if fn is None:   # one compilation for every shape: B, T, NP, MAXP and NC are runtime arguments
        fn = cute.compile(_split_launch if name == "split" else _merge_launch, *args)
        _COMPILED[name] = fn
    return fn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self._nc = _sm_count(torch.device("cuda")) if torch.cuda.is_available() else None

    def forward(self, q, k_data, k_scale, v_data, v_scale, block_tables, seq_lens):
        nc = self._nc if self._nc is not None else _sm_count(q.device)
        out, ws, args = _prepare(q, k_data, k_scale, v_data, v_scale, block_tables, seq_lens, nc)
        _compiled("split", args)(*args)
        _compiled("merge", args)(*args)
        return out
