"""Muse Glimmer 1.5 full-attention PREFILL over an NVFP4 paged KV cache -- step P1, plain CuTe DSL kernel.

P1 lever (against P0): one unpacked page serves 16 row blocks instead of 4. A CTA is BQ = 16 query rows x the 16
query heads that share ONE KV head (256 query vectors = 16 m16 row blocks, all with the SAME rows, hence the same
causal mask and the same last visible page). 8 warps; warp w carries heads 16 * kvh + 2w and 16 * kvh + 2w + 1 (two
m16 row blocks, q and O in registers). The CTA reads kv_len from device memory and walks the request's logical pages
p = 0 .. n_pages - 1 through block_table, stopping after the last page its rows can see. Per page (64 keys):

  load the page's k_data / k_scale (warps 0-3) and v_data / v_scale (warps 4-7) rows (global -> registers),
  dequantise EXACTLY to bf16 (e2m1 nibble x E4M3 scale per 16 values; every product is exact in bf16) into shared
  memory, sync; then for each of the warp's two heads:
  S = q K^T  (mma.sync m16n8k16 BF16 -> FP32, K fragments by ldmatrix);
  mask keys a row may not see (key > kv_len - Q + row: the causal diagonal and everything at or past kv_len);
  online softmax in FP32 (running max / running sum per row, rescale O when the max moves);
  P -> bf16 (the running sum adds these rounded weights);
  O = O * alpha + P V  (mma.sync BF16 -> FP32 into a fresh per-page accumulator, V fragments by transposed ldmatrix;
  the running O and the row sums are FP32 FFMA/FADD, round-to-nearest); sync.
Register fit (two heads' q = 64 and O = 128 registers per thread): the fresh P V accumulator is formed 16 output
columns at a time (8 chunks of 8 fp32 registers instead of one of 64) and the unpack runs its 4 groups of 16 values as
a rolled loop; both only bound the live registers, every value and every output element sees exactly P0's arithmetic.

At the end out = O / sum -> bf16; rows past Q are never stored. One pipeline stage, no TMA, no warp specialisation,
no persistent scheduling, no split of the key range, no atomics (deterministic).

The grid (ceil(Q / 16), 2 KV heads) depends only on Q. torch is used only to allocate the output and to read
pointers / shapes; all arithmetic runs in the CuTe DSL kernel.
"""
import torch
import torch.nn as nn

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import make_ptr

HQ, HKV, D, PAGE = 32, 2, 128, 64
GROUP = HQ // HKV                 # 16 query heads share one KV head
BQ = 16                           # query rows per CTA (one m16 row block per head)
NWARPS = 8
NTHREADS = 32 * NWARPS            # warps 0-3 unpack K, warps 4-7 unpack V; every warp computes two heads
HPW = GROUP // NWARPS             # heads per warp
PV_N = 16                         # output columns per P V chunk (fresh accumulator of 8 fp32 per thread)
LDS = D + 8                       # padded smem row (bf16): 272-byte rows keep ldmatrix bank-conflict free
WORDS = D // 8                    # int32 words of e2m1 nibbles per (token, KV head) row
SWORDS = D // 64                  # int32 words of E4M3 scales per (token, KV head) row
SCALE_LOG2 = 1.4426950408889634 / (D ** 0.5)    # softmax scale folded into exp2
E2M1_X2 = 0xC8643210 - (1 << 32)  # nibble x of this int32 = 2 * |e2m1| for magnitude code x: 0 1 2 3 4 6 8 12
NEG_INF = float("-inf")
SMEM_BYTES = 2 * PAGE * LDS * 2 + 256


@cute.jit
def _unpack_rows(mData, mScale, pg, kvh, tok, half, sDst):
    """Thread (tok, half) dequantises values [64 * half, 64 * half + 64) of token tok of physical page pg into
    sDst[tok, :] (bf16). Value 2b is the low nibble of byte b; 1 E4M3 scale per 16 values. The 4 groups of 16 values
    run as a rolled loop (the words rotate through registers) so the unpack needs few registers next to q and O."""
    words = cute.make_rmem_tensor((8,), cutlass.Int32)
    cute.autovec_copy(cute.local_tile(mData[pg, tok, kvh, None], (8,), (half,)), words)
    sw = mScale[pg, tok, kvh, half]
    dst_row = sDst[tok, None]
    w0, w1, w2, w3, w4, w5, w6, w7 = words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7]
    for g4 in cutlass.range(4, unroll=1):                  # 4 groups of 16 values
        b = sw & 0xFF                                      # E4M3: sign 7, exponent 6..3 (bias 7), mantissa 2..0
        e = (b >> 3) & 15
        nz = (e + 15) >> 4                                 # 0 for subnormal (e == 0), else 1
        sc_int = ((b & 7) + 8 * nz) << (e + 1 - nz)        # value = sc_int * 2^-10 (exact)
        sc_half = cutlass.Float32(sc_int * (1 - 2 * (b >> 7))) * (2.0 ** -11)   # scale / 2
        for j2 in cutlass.range_constexpr(2):
            w = w0 if j2 == 0 else w1
            vals = cute.make_rmem_tensor((8,), cutlass.Float32)
            for n in cutlass.range_constexpr(8):
                c = (w >> (4 * n)) & 15                    # e2m1 code: sign bit 3, magnitude code 2..0
                m2 = (cutlass.Int32(E2M1_X2) >> ((c & 7) << 2)) & 15
                vals[n] = cutlass.Float32(m2 * (1 - 2 * (c >> 3))) * sc_half
            bv = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            bv.store(vals.load().to(cutlass.BFloat16))     # exact: <= 6 significant bits
            cute.autovec_copy(bv, cute.local_tile(dst_row, (8,), (half * 8 + 2 * g4 + j2,)))
        w0, w1, w2, w3, w4, w5 = w2, w3, w4, w5, w6, w7
        sw = sw >> 8


@cute.jit
def _online_softmax(acc_S, row_max, row_sum, row_alpha):
    """acc_S: this thread's S values of rows g (r = 0) and g + 8 (r = 1) of its warp's 16 rows; flat index i holds
    row half (i >> 1) & 1. Turns acc_S into unnormalised probabilities exp2((s - max) * scale * log2 e), rescales
    row_sum and returns the rescale factor of O, exp2((old max - new max) * scale * log2 e), in row_alpha."""
    for r in cutlass.range_constexpr(2):
        m_old = row_max[r]
        mx = m_old
        for i in cutlass.range_constexpr(cute.size(acc_S)):
            if ((i >> 1) & 1) == r:
                mx = cute.arch.fmax(mx, acc_S[i])
        mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=1))   # the 4 lanes of a quad share a row
        mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=2))
        alpha = cute.arch.exp2((m_old - mx) * SCALE_LOG2)  # m_old = -inf on the first page -> 0
        m_scaled = mx * SCALE_LOG2                         # finite: every row sees key 0 on page 0
        for i in cutlass.range_constexpr(cute.size(acc_S)):
            if ((i >> 1) & 1) == r:
                acc_S[i] = cute.arch.exp2(acc_S[i] * SCALE_LOG2 - m_scaled)
        row_sum[r] = row_sum[r] * alpha
        row_max[r] = mx
        row_alpha[r] = alpha


@cute.kernel
def _attn_kernel(mQ: cute.Tensor, mKd: cute.Tensor, mKs: cute.Tensor, mVd: cute.Tensor, mVs: cute.Tensor,
                 mBT: cute.Tensor, mKVL: cute.Tensor, mO: cute.Tensor, n_q: cutlass.Int32,
                 tiled_mma: cute.TiledMma):
    tidx, _, _ = cute.arch.thread_idx()
    mblk, kvh, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    m0 = mblk * BQ
    kv_len = mKVL[0]
    first = kv_len - n_q                                   # request position of query row 0
    last_row = cutlass.min(m0 + BQ - 1, n_q - 1)
    n_pages = (first + last_row) // PAGE + 1               # <= len(block_table)
    diag = first + m0                                      # last key row 0 of the tile may see

    smem = cutlass.utils.SmemAllocator()
    skv_layout = cute.make_layout((PAGE, D), stride=(LDS, 1))
    sK = smem.allocate_tensor(cutlass.BFloat16, skv_layout, 16)        # [key, dim]
    sV = smem.allocate_tensor(cutlass.BFloat16, skv_layout, 16)        # [key, dim]
    sVt = cute.make_tensor(sV.iterator, cute.make_layout((D, PAGE), stride=(1, LDS)))   # [dim, key] view

    thr_mma = tiled_mma.get_slice(lane)                    # every warp runs the same single-warp mma on its heads

    # q tiles of the warp's two heads -> registers (A operand of S = q K^T). Rows past Q re-read row Q - 1 and are
    # never stored.
    sQshape = cute.local_tile(sK, (BQ, D), (0, 0))         # only gives the (BQ, D) A-operand shape
    tQcQ = thr_mma.partition_A(cute.make_identity_tensor((BQ, D)))
    heads = []
    rQ = []
    for hh in cutlass.range_constexpr(HPW):
        h = kvh * GROUP + warp * HPW + hh
        heads.append(h)
        tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQshape))
        for i in cutlass.range_constexpr(cute.size(tSrQ)):
            row = cutlass.min(m0 + tQcQ[i][0], n_q - 1)
            tSrQ[i] = mQ[row, h, tQcQ[i][1]]
        rQ.append(tSrQ)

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
    acc_O = []
    row_max = []
    row_sum = []
    row_alpha = []
    for hh in cutlass.range_constexpr(HPW):
        a = cute.make_rmem_tensor(acc_shape_O, cutlass.Float32)
        a.fill(0.0)
        acc_O.append(a)
        mx = cute.make_rmem_tensor((2,), cutlass.Float32)
        mx.fill(NEG_INF)
        row_max.append(mx)
        sm = cute.make_rmem_tensor((2,), cutlass.Float32)
        sm.fill(0.0)
        row_sum.append(sm)
        row_alpha.append(cute.make_rmem_tensor((2,), cutlass.Float32))
    n_pv = cute.size(cute.make_rmem_tensor(acc_shape_Pv, cutlass.Float32))   # fp32 per thread per P V chunk

    is_k = tidx < NTHREADS // 2
    ut = tidx % (NTHREADS // 2)
    tok = ut // 2
    half = ut % 2
    for p in cutlass.range(0, n_pages, 1):
        pg = mBT[p]
        if is_k:
            _unpack_rows(mKd, mKs, pg, kvh, tok, half, sK)
        else:
            _unpack_rows(mVd, mVs, pg, kvh, tok, half, sV)
        cute.arch.sync_threads()

        for hh in cutlass.range_constexpr(HPW):
            acc_S = cute.make_rmem_tensor(acc_shape_S, cutlass.Float32)
            acc_S.fill(0.0)
            for k in cutlass.range_constexpr(D // 16):
                cute.copy(tiled_copy_K, tSsK[None, None, k], tSrK_cv[None, None, k])
                cute.gemm(tiled_mma, acc_S, rQ[hh][None, None, k], tSrK[None, None, k], acc_S)

            if p * PAGE + (PAGE - 1) > diag:               # the page crosses some row's last visible key
                for i in cutlass.range_constexpr(cute.size(acc_S)):
                    if p * PAGE + tScS[i][1] > diag + tScS[i][0]:
                        acc_S[i] = NEG_INF

            _online_softmax(acc_S, row_max[hh], row_sum[hh], row_alpha[hh])

            rP = cute.make_rmem_tensor(acc_shape_S, cutlass.BFloat16)
            rP.store(acc_S.load().to(cutlass.BFloat16))
            # The row sums add the bf16-rounded weights the second mma uses, so out = sum p~ v / sum p~ stays a true
            # weighted average of V (the rounding error of V's common component cancels).
            acc_S.store(rP.load().to(cutlass.Float32))
            for r in cutlass.range_constexpr(2):
                s = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(cute.size(acc_S)):
                    if ((i >> 1) & 1) == r:
                        s = s + acc_S[i]
                row_sum[hh][r] = row_sum[hh][r] + s
            for i in cutlass.range_constexpr(cute.size(tOrP)):
                tOrP[i] = rP[i]
            # This page's P V gets a fresh accumulator (4 mma k-steps per output column); the running O is updated
            # with an FP32 FFMA (round-to-nearest), so its error stays unbiased over thousands of pages.
            for c in cutlass.range_constexpr(D // PV_N):
                acc_Pv = cute.make_rmem_tensor(acc_shape_Pv, cutlass.Float32)
                acc_Pv.fill(0.0)
                for k in cutlass.range_constexpr(PAGE // 16):
                    cute.copy(tiled_copy_V, tOsV[c][None, None, k], tOrV_cv[None, None, k])
                    cute.gemm(tiled_mma, acc_Pv, tOrP[None, None, k], tOrV[None, None, k], acc_Pv)
                for i in cutlass.range_constexpr(n_pv):     # chunk c = flat elements [c * n_pv, (c + 1) * n_pv) of O
                    acc_O[hh][c * n_pv + i] = acc_O[hh][c * n_pv + i] * row_alpha[hh][(i >> 1) & 1] + acc_Pv[i]
        cute.arch.sync_threads()                           # sK / sV are rewritten by the next page

    # out = O / sum -> bf16
    tOcO = thr_mma.partition_C(cute.make_identity_tensor((BQ, D)))
    for hh in cutlass.range_constexpr(HPW):
        for r in cutlass.range_constexpr(2):
            tot = row_sum[hh][r]
            tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=1)
            tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=2)
            inv = 1.0 / tot
            for i in cutlass.range_constexpr(cute.size(acc_O[hh])):
                if ((i >> 1) & 1) == r:
                    acc_O[hh][i] = acc_O[hh][i] * inv
        rO = cute.make_rmem_tensor(acc_shape_O, cutlass.BFloat16)
        rO.store(acc_O[hh].load().to(cutlass.BFloat16))
        for i in cutlass.range_constexpr(cute.size(rO)):
            row = m0 + tOcO[i][0]
            if row < n_q:
                mO[row, heads[hh], tOcO[i][1]] = rO[i]


@cute.jit
def _attn_launch(q_ptr: cute.Pointer, kd_ptr: cute.Pointer, ks_ptr: cute.Pointer, vd_ptr: cute.Pointer,
                 vs_ptr: cute.Pointer, bt_ptr: cute.Pointer, kvl_ptr: cute.Pointer, o_ptr: cute.Pointer,
                 n_q: cutlass.Int32, n_pool: cutlass.Int32, n_bt: cutlass.Int32, stream: cuda.CUstream):
    q_layout = cute.make_layout((n_q, HQ, D), stride=(HQ * D, D, 1))
    data_layout = cute.make_layout((n_pool, PAGE, HKV, WORDS), stride=(PAGE * HKV * WORDS, HKV * WORDS, WORDS, 1))
    scale_layout = cute.make_layout((n_pool, PAGE, HKV, SWORDS),
                                    stride=(PAGE * HKV * SWORDS, HKV * SWORDS, SWORDS, 1))
    mQ = cute.make_tensor(q_ptr, q_layout)
    mO = cute.make_tensor(o_ptr, q_layout)
    mKd = cute.make_tensor(kd_ptr, data_layout)
    mKs = cute.make_tensor(ks_ptr, scale_layout)
    mVd = cute.make_tensor(vd_ptr, data_layout)
    mVs = cute.make_tensor(vs_ptr, scale_layout)
    mBT = cute.make_tensor(bt_ptr, cute.make_layout((n_bt,)))
    mKVL = cute.make_tensor(kvl_ptr, cute.make_layout((1,)))
    # One warp's mma: m16 rows x (n16 per ldmatrix.x4); each of the 8 warps applies it to its own two heads.
    tiled_mma = cute.make_tiled_mma(cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
                                    (1, 1, 1), permutation_mnk=(BQ, 16, 16))
    _attn_kernel(mQ, mKd, mKs, mVd, mVs, mBT, mKVL, mO, n_q, tiled_mma).launch(
        grid=[(n_q + BQ - 1) // BQ, HKV, 1], block=[NTHREADS, 1, 1], smem=SMEM_BYTES, stream=stream)


def _ptrs(q, k_data, k_scale, v_data, v_scale, block_table, kv_len, out):
    g = cute.AddressSpace.gmem
    return (make_ptr(cutlass.BFloat16, q.data_ptr(), g, assumed_align=16),
            make_ptr(cutlass.Int32, k_data.data_ptr(), g, assumed_align=16),
            make_ptr(cutlass.Int32, k_scale.data_ptr(), g, assumed_align=16),
            make_ptr(cutlass.Int32, v_data.data_ptr(), g, assumed_align=16),
            make_ptr(cutlass.Int32, v_scale.data_ptr(), g, assumed_align=16),
            make_ptr(cutlass.Int32, block_table.data_ptr(), g, assumed_align=4),
            make_ptr(cutlass.Int32, kv_len.data_ptr(), g, assumed_align=4),
            make_ptr(cutlass.BFloat16, out.data_ptr(), g, assumed_align=16))


_COMPILED = {}


def _compiled(dev):
    """One compilation for every Q, kv_len, pool size and block-table length (all dynamic)."""
    if dev not in _COMPILED:
        g = cute.AddressSpace.gmem
        dummy = [make_ptr(t, 1 << 20, g, assumed_align=a) for t, a in
                 ((cutlass.BFloat16, 16), (cutlass.Int32, 16), (cutlass.Int32, 16), (cutlass.Int32, 16),
                  (cutlass.Int32, 16), (cutlass.Int32, 4), (cutlass.Int32, 4), (cutlass.BFloat16, 16))]
        stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        _COMPILED[dev] = cute.compile(_attn_launch, *dummy, 2048, 1, 1, stream)
    return _COMPILED[dev]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        if torch.cuda.is_available():
            _compiled(torch.cuda.current_device())     # compile once, outside any timed call

    def forward(self, q, k_data, k_scale, v_data, v_scale, block_table, kv_len):
        n_q = q.shape[0]
        out = torch.empty((n_q, HQ, D), dtype=torch.bfloat16, device=q.device)
        fn = _compiled(q.device.index if q.device.index is not None else torch.cuda.current_device())
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        fn(*_ptrs(q, k_data, k_scale, v_data, v_scale, block_table, kv_len, out),
           n_q, k_data.shape[0], block_table.shape[0], stream)
        return out
