"""Muse Glimmer 1.5 full-attention DECODE over an NVFP4 paged KV cache: CuTe DSL implementation (step A0).

The plain starting point of the ladder. ONE kernel, one CTA per (request b, block token j, KV head g):

  * the CTA holds the 16 query vectors of heads 16 g .. 16 g + 15 of row b * T + j (one m16 MMA tile),
  * reads seq_lens[b] from device memory: its token sees keys 0 .. last = seq_lens[b] - T + j,
  * walks the request's logical pages p = 0 .. last // 64 through block_tables[b] (never an entry at or beyond
    ceil(seq_lens[b] / 64)), and per page (64 keys), with ONE pipeline stage:
      load K bytes + scales of KV head g -> unpack exactly to bf16 (e2m1 table x E4M3 table) -> smem -> sync
      S = q K^T (mma.sync m16n8k16 BF16 -> FP32, 4 warps x 16 keys), mask keys > last
      online softmax in FP32 (running max / sum per query vector, cross-warp max and sum through smem)
      P rounded to bf16 -> smem
      load V bytes + scales -> unpack -> smem -> sync
      O += P V (mma.sync, 4 warps x 32 output dims)
  * out = O / sum -> bf16.

No TMA, no cp.async pipeline, no warp specialisation, no split of a request's keys, no persistent scheduling,
no atomics (deterministic). One configuration for every B, T and length; B, T, NP and MAXP are runtime values,
so a single compilation serves every shape, and seq_lens / block_tables are only read on the device.

torch is used only to allocate the output and to read tensor shapes / data pointers.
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
NUM_WARPS = 4
NUM_THREADS = 32 * NUM_WARPS  # 128: 2 threads unpack one (token, KV head) row of a page
DPAD = D + 8                  # smem row pitch (elements) of the Q / K / V tiles: 272 B, conflict-free ldmatrix
PPAD = PAGE + 8               # smem row pitch of the P tile: 144 B
SCALE_LOG2 = (1.0 / math.sqrt(D)) * 1.4426950408889634   # softmax in base 2: exp(x / sqrt(D)) = 2^(x * this)
NEG_INF = float("-inf")


@cute.kernel
def _attn_decode_kernel(
    mQ: cute.Tensor,    # (B*T, 32, 128) bf16
    mKd: cute.Tensor,   # (NP, 64, 2, 2, 8) int32 view of k_data: [page, token, kv head, half row, word]
    mKs: cute.Tensor,   # (NP, 64, 2, 2) int32 view of k_scale: 4 E4M3 bytes per half row
    mVd: cute.Tensor,
    mVs: cute.Tensor,
    mBT: cute.Tensor,   # (B, MAXP) int32
    mSL: cute.Tensor,   # (B,) int32
    mO: cute.Tensor,    # (B*T, 32, 128) bf16
    T: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    j, b, g = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32

    # ------------------------------------------------------------------ shared memory
    smem = SmemAllocator()
    sQ = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((G, D), stride=(DPAD, 1)), 16)
    sKV = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((PAGE, D), stride=(DPAD, 1)), 16)
    sP = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((G, PAGE), stride=(PPAD, 1)), 16)
    sRedMax = smem.allocate_tensor(cutlass.Float32, cute.make_layout((NUM_WARPS, G), stride=(G, 1)), 16)
    sRedSum = smem.allocate_tensor(cutlass.Float32, cute.make_layout((NUM_WARPS, G), stride=(G, 1)), 16)
    sLut4 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(16), 16)    # e2m1 nibble -> value
    sLut8 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256), 16)   # E4M3 byte -> value
    # V viewed as (dim, key) for the second MMA's B operand (same storage as the K tile)
    sVt = cute.make_tensor(sKV.iterator, cute.make_layout((D, PAGE), stride=(1, DPAD)))

    # ------------------------------------------------------------------ dequantisation tables (exact)
    # E4M3 byte c: e = bits 6..3, m = bits 2..0; |v| = (8 + m) * 2^(e - 10), subnormal (e = 0): 2 m * 2^-10.
    for hh in cutlass.range_constexpr(2):
        c = tidx + 128 * hh
        e8 = (c >> 3) & 15
        m8 = c & 7
        iv8 = m8 * 2
        if e8 > 0:
            iv8 = (m8 + 8) << e8
        mag8 = cutlass.Float32(iv8) * cutlass.Float32(2.0 ** -10)
        if hh == 1:
            mag8 = -mag8
        sLut8[c] = mag8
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

    # ------------------------------------------------------------------ this CTA's query tile -> smem
    row = b * T + j
    gQ = cute.local_tile(mQ[row, None, None], (G, D), (g, 0))       # (16, 128), heads 16 g .. 16 g + 15
    gO = cute.local_tile(mO[row, None, None], (G, D), (g, 0))
    q_h = tidx // 8
    q_c = tidx % 8
    rQ = cute.make_rmem_tensor((16,), cutlass.BFloat16)
    cute.autovec_copy(cute.local_tile(gQ[q_h, None], (16,), (q_c,)), rQ)
    cute.autovec_copy(rQ, cute.local_tile(sQ[q_h, None], (16,), (q_c,)))

    # ------------------------------------------------------------------ MMA setup
    # 4 warps along N: S tile (16 x 64 keys) -> each warp 2 n8 tiles; O tile (16 x 128) -> each warp 4 n8 tiles.
    tiled_mma = cute.make_tiled_mma(
        cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
        (1, NUM_WARPS, 1),
    )
    thr_mma = tiled_mma.get_slice(tidx)
    copy_A = cute.make_tiled_copy_A(
        cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16), tiled_mma)
    copy_K = cute.make_tiled_copy_B(
        cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), cutlass.BFloat16), tiled_mma)
    copy_V = cute.make_tiled_copy_B(
        cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 2), cutlass.BFloat16), tiled_mma)
    thr_copy_A = copy_A.get_slice(tidx)
    thr_copy_K = copy_K.get_slice(tidx)
    thr_copy_V = copy_V.get_slice(tidx)

    tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
    tSsQ = thr_copy_A.partition_S(sQ)
    tSrQ_view = thr_copy_A.retile(tSrQ)
    tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sKV))
    tSsK = thr_copy_K.partition_S(sKV)
    tSrK_view = thr_copy_K.retile(tSrK)
    tOrP = thr_mma.make_fragment_A(thr_mma.partition_A(sP))
    tOsP = thr_copy_A.partition_S(sP)
    tOrP_view = thr_copy_A.retile(tOrP)
    tOrV = thr_mma.make_fragment_B(thr_mma.partition_B(sVt))
    tOsV = thr_copy_V.partition_S(sVt)
    tOrV_view = thr_copy_V.retile(tOrV)
    tCsP = thr_mma.partition_C(sP)                                   # where this thread's P values go

    acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((G, PAGE)), cutlass.Float32)
    acc_O = cute.make_rmem_tensor(thr_mma.partition_shape_C((G, D)), cutlass.Float32)
    acc_O.fill(0.0)
    rP = cute.make_rmem_tensor_like(acc_S, cutlass.BFloat16)
    tScS = thr_mma.partition_C(cute.make_identity_tensor((G, PAGE)))  # (query head, key in page) per S value
    # accumulator value i of an m16n8 tile: bit 0 = column pair, bit 1 = row + 8 -> row slot (i >> 1) & 1
    row0 = tScS[0][0]
    row1 = tScS[2][0]

    m_run = cute.make_rmem_tensor((2,), cutlass.Float32)   # running max (raw score units) of rows row0 / row1
    l_run = cute.make_rmem_tensor((2,), cutlass.Float32)   # running sum
    m_run.fill(NEG_INF)
    l_run.fill(0.0)

    # ------------------------------------------------------------------ the request's keys
    last = mSL[b] - T + j                 # last key this block token sees (>= 0 since seq_lens[b] >= T)
    n_pages = last // PAGE + 1            # <= ceil(seq_lens[b] / 64): never a padding block-table entry
    u_tok = tidx // 2                     # unpack mapping: token of the page and half of its 128 values
    u_half = tidx % 2

    cute.arch.barrier()                   # tables and Q tile visible
    cute.copy(copy_A, tSsQ, tSrQ_view)    # Q fragments stay in registers for the whole walk

    for p in cutlass.range(n_pages, unroll=1):
        phys = mBT[b, p]

        # ---- K: load, unpack exactly to bf16, -> smem
        kw = cute.make_rmem_tensor((8,), cutlass.Int32)
        cute.autovec_copy(mKd[phys, u_tok, g, u_half, None], kw)
        ksw = mKs[phys, u_tok, g, u_half]
        kv = cute.make_rmem_tensor((64,), cutlass.Float32)
        for grp in cutlass.range_constexpr(4):
            sc = sLut8[(ksw >> (8 * grp)) & 0xFF]
            for wi in cutlass.range_constexpr(2):
                w = kw[2 * grp + wi]
                for nib in cutlass.range_constexpr(8):
                    kv[16 * grp + 8 * wi + nib] = sLut4[(w >> (4 * nib)) & 0xF] * sc
        kb = cute.make_rmem_tensor((64,), cutlass.BFloat16)
        kb.store(kv.load().to(cutlass.BFloat16))
        cute.arch.barrier()               # previous page's P V reads of sKV / sP are done
        cute.autovec_copy(kb, cute.local_tile(sKV[u_tok, None], (64,), (u_half,)))
        cute.arch.barrier()

        # ---- S = q K^T for this warp's 16 keys
        acc_S.fill(0.0)
        cute.copy(copy_K, tSsK, tSrK_view)
        for k in cutlass.range_constexpr(cute.size(tSrQ, mode=[2])):
            cute.gemm(tiled_mma, acc_S, tSrQ[None, None, k], tSrK[None, None, k], acc_S)

        # ---- mask keys the token may not see; local row max
        mx0 = cutlass.Float32(NEG_INF)
        mx1 = cutlass.Float32(NEG_INF)
        for i in cutlass.range_constexpr(cute.size(acc_S)):
            key = p * PAGE + tScS[i][1]
            s = acc_S[i]
            if key > last:
                s = cutlass.Float32(NEG_INF)
            acc_S[i] = s
            if ((i >> 1) & 1) == 0:
                mx0 = cute.arch.fmax(mx0, s)
            else:
                mx1 = cute.arch.fmax(mx1, s)
        for off in cutlass.range_constexpr(1, 3):
            mx0 = cute.arch.fmax(mx0, cute.arch.shuffle_sync_bfly(mx0, off))
            mx1 = cute.arch.fmax(mx1, cute.arch.shuffle_sync_bfly(mx1, off))
        if lane % 4 == 0:
            sRedMax[warp, row0] = mx0
            sRedMax[warp, row1] = mx1
        cute.arch.barrier()               # all warps' maxima visible; all S reads of the K tile done

        # ---- online softmax (FP32)
        pm0 = sRedMax[0, row0]
        pm1 = sRedMax[0, row1]
        for w2 in cutlass.range_constexpr(1, NUM_WARPS):
            pm0 = cute.arch.fmax(pm0, sRedMax[w2, row0])
            pm1 = cute.arch.fmax(pm1, sRedMax[w2, row1])
        mn0 = cute.arch.fmax(m_run[0], pm0)          # finite: every visited page holds a visible key
        mn1 = cute.arch.fmax(m_run[1], pm1)
        alpha0 = cute.math.exp2((m_run[0] - mn0) * SCALE_LOG2)
        alpha1 = cute.math.exp2((m_run[1] - mn1) * SCALE_LOG2)
        m_run[0] = mn0
        m_run[1] = mn1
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
        for off in cutlass.range_constexpr(1, 3):
            sm0 = sm0 + cute.arch.shuffle_sync_bfly(sm0, off)
            sm1 = sm1 + cute.arch.shuffle_sync_bfly(sm1, off)
        if lane % 4 == 0:
            sRedSum[warp, row0] = sm0
            sRedSum[warp, row1] = sm1
        rP.store(acc_S.load().to(cutlass.BFloat16))  # softmax weights rounded to bf16 for the second MMA
        cute.autovec_copy(rP, tCsP)
        for i in cutlass.range_constexpr(cute.size(acc_O)):
            if ((i >> 1) & 1) == 0:
                acc_O[i] = acc_O[i] * alpha0
            else:
                acc_O[i] = acc_O[i] * alpha1

        # ---- V: load, unpack exactly to bf16, -> smem (the K tile is no longer read)
        vw = cute.make_rmem_tensor((8,), cutlass.Int32)
        cute.autovec_copy(mVd[phys, u_tok, g, u_half, None], vw)
        vsw = mVs[phys, u_tok, g, u_half]
        vv = cute.make_rmem_tensor((64,), cutlass.Float32)
        for grp in cutlass.range_constexpr(4):
            sc = sLut8[(vsw >> (8 * grp)) & 0xFF]
            for wi in cutlass.range_constexpr(2):
                w = vw[2 * grp + wi]
                for nib in cutlass.range_constexpr(8):
                    vv[16 * grp + 8 * wi + nib] = sLut4[(w >> (4 * nib)) & 0xF] * sc
        vb = cute.make_rmem_tensor((64,), cutlass.BFloat16)
        vb.store(vv.load().to(cutlass.BFloat16))
        cute.autovec_copy(vb, cute.local_tile(sKV[u_tok, None], (64,), (u_half,)))
        cute.arch.barrier()               # V tile, P tile and the page sums visible

        ps0 = sRedSum[0, row0]
        ps1 = sRedSum[0, row1]
        for w2 in cutlass.range_constexpr(1, NUM_WARPS):
            ps0 = ps0 + sRedSum[w2, row0]
            ps1 = ps1 + sRedSum[w2, row1]
        l_run[0] = l_run[0] * alpha0 + ps0
        l_run[1] = l_run[1] * alpha1 + ps1

        # ---- O += P V for this warp's 32 output dims
        cute.copy(copy_A, tOsP, tOrP_view)
        cute.copy(copy_V, tOsV, tOrV_view)
        for k in cutlass.range_constexpr(cute.size(tOrP, mode=[2])):
            cute.gemm(tiled_mma, acc_O, tOrP[None, None, k], tOrV[None, None, k], acc_O)

    # ------------------------------------------------------------------ out = O / sum -> bf16
    inv0 = cutlass.Float32(1.0) / l_run[0]
    inv1 = cutlass.Float32(1.0) / l_run[1]
    for i in cutlass.range_constexpr(cute.size(acc_O)):
        if ((i >> 1) & 1) == 0:
            acc_O[i] = acc_O[i] * inv0
        else:
            acc_O[i] = acc_O[i] * inv1
    rO = cute.make_rmem_tensor_like(acc_O, cutlass.BFloat16)
    rO.store(acc_O.load().to(cutlass.BFloat16))
    cute.autovec_copy(rO, thr_mma.partition_C(gO))


@cute.jit
def _attn_decode_launch(
    q_ptr: cute.Pointer, kd_ptr: cute.Pointer, ks_ptr: cute.Pointer, vd_ptr: cute.Pointer,
    vs_ptr: cute.Pointer, bt_ptr: cute.Pointer, sl_ptr: cute.Pointer, o_ptr: cute.Pointer,
    B: cutlass.Int32, T: cutlass.Int32, NP: cutlass.Int32, MAXP: cutlass.Int32, stream: cuda.CUstream,
):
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
    _attn_decode_kernel(mQ, mKd, mKs, mVd, mVs, mBT, mSL, mO, T).launch(
        grid=(T, B, HKV), block=(NUM_THREADS, 1, 1), stream=stream)


_COMPILED = {}


def _ptrs(q, k_data, k_scale, v_data, v_scale, block_tables, seq_lens, out):
    gm = cute.AddressSpace.gmem
    return (
        make_ptr(cutlass.BFloat16, q.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, k_data.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, k_scale.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, v_data.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, v_scale.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, block_tables.data_ptr(), gm, assumed_align=4),
        make_ptr(cutlass.Int32, seq_lens.data_ptr(), gm, assumed_align=4),
        make_ptr(cutlass.BFloat16, out.data_ptr(), gm, assumed_align=16),
    )


def _contig(x):
    return x if x.is_contiguous() else x.contiguous()


class Model(nn.Module):
    def forward(self, q, k_data, k_scale, v_data, v_scale, block_tables, seq_lens):
        B, MAXP = block_tables.shape
        T = q.shape[0] // B
        NP = k_data.shape[0]
        assert q.dtype == torch.bfloat16 and tuple(q.shape[1:]) == (HQ, D)
        assert tuple(k_data.shape[1:]) == (PAGE, HKV, D // 2) and tuple(k_scale.shape[1:]) == (PAGE, HKV, D // 16)
        assert block_tables.dtype == torch.int32 and seq_lens.dtype == torch.int32
        q, k_data, k_scale, v_data, v_scale, block_tables, seq_lens = (
            _contig(t) for t in (q, k_data, k_scale, v_data, v_scale, block_tables, seq_lens))
        out = torch.empty((B * T, HQ, D), dtype=torch.bfloat16, device=q.device)
        ptrs = _ptrs(q, k_data, k_scale, v_data, v_scale, block_tables, seq_lens, out)
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        args = (*ptrs, cutlass.Int32(B), cutlass.Int32(T), cutlass.Int32(NP), cutlass.Int32(MAXP), stream)
        fn = _COMPILED.get("attn")
        if fn is None:   # one compilation for every shape: B, T, NP and MAXP are runtime arguments
            fn = cute.compile(_attn_decode_launch, *args)
            _COMPILED["attn"] = fn
        fn(*args)
        return out
