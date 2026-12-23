"""Muse Glimmer 1.5 full-attention DECODE over an NVFP4 paged KV cache: CuTe DSL implementation (step A1).

A1 = A0 + ONE lever: each key is read and unpacked ONCE for all the T block tokens of its request.
One CTA per (request b, KV head g), 8 warps:

  * tile j (0 <= j < T <= 16) = the 16 query vectors of heads 16 g .. 16 g + 15 of row b * T + j (one m16 MMA tile);
    tile j lives on warp j % 8 (slot j // 8): each warp carries up to 2 tiles, q fragments and the O accumulators
    in registers. Tiles j >= T do no work.
  * the CTA reads seq_lens[b] from device memory and walks the request's logical pages p = 0 .. (seq_lens[b] - 1) // 64
    through block_tables[b] (never an entry at or beyond ceil(seq_lens[b] / 64)). Per page (64 keys), ONE stage:
      load K and V bytes + scales of KV head g (threads 0..127 K, 128..255 V; 2 threads per token row)
      -> unpack exactly to bf16 (e2m1 table x E4M3 table, as A0) -> sync -> smem (K tile, V tile) -> sync
      every tile j whose last visible key (seq_lens[b] - T + j) is on or after this page:
        S = q K^T (mma.sync m16n8k16 BF16 -> FP32, the warp's 16 x 64 tile), mask keys > last
        online softmax in FP32 (the warp holds whole rows: quad shuffles only, no cross-warp reduction)
        P rounded to bf16 stays in registers as the A operand of the second MMA
        O += P V (mma.sync)
  * out = O / sum -> bf16.
  Keys at or beyond seq_lens[b] (tail of the last page) are unpacked with scale 0 so garbage there (even a NaN scale)
  cannot reach P V; the score mask keeps them out of the softmax.

No TMA, no cp.async pipeline, no warp specialisation, no split of a request's keys, no persistent scheduling,
no atomics (deterministic). One configuration for every B, T (1..16) and length; B, T, NP and MAXP are runtime values,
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
NUM_WARPS = 8
NUM_THREADS = 32 * NUM_WARPS  # 256: threads 0..127 unpack K, 128..255 unpack V (2 threads per token row)
SLOTS = 2                     # tiles per warp
MAX_T = NUM_WARPS * SLOTS     # 16
DPAD = D + 8                  # smem row pitch (elements) of the K / V tiles: 272 B, conflict-free ldmatrix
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
    b, g, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32

    # ------------------------------------------------------------------ shared memory
    smem = SmemAllocator()
    sKV = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((2 * PAGE, D), stride=(DPAD, 1)), 16)
    sLut4 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(16), 16)    # e2m1 nibble -> value
    sLut8 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256), 16)   # E4M3 byte -> value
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

    # ------------------------------------------------------------------ the request and this CTA's tiles
    sl = mSL[b]
    n_pages = (sl - 1) // PAGE + 1        # = ceil(seq_lens[b] / 64): never a padding block-table entry

    tSrQ = []
    acc_O = []
    last = []
    lim = []
    for s0 in cutlass.range_constexpr(SLOTS):
        j0 = warp + NUM_WARPS * s0
        rq = thr_mma.make_fragment_A(thr_mma.partition_A(sQd))        # ((2,2,2), 1, 8): q stays in registers
        ao_init = cute.make_rmem_tensor(thr_mma.partition_shape_C((G, D)), cutlass.Float32)
        ao_init.fill(0.0)
        lk = sl - T + j0                  # last key block token j0 sees
        lp = lk // PAGE + 1               # pages this tile visits
        if j0 < T:
            gQ = cute.local_tile(mQ[b * T + j0, None, None], (G, D), (g, 0))   # heads 16 g .. 16 g + 15
            cute.autovec_copy(thr_mma.partition_A(gQ), rq)
        else:
            lp = cutlass.Int32(0)
        tSrQ.append(rq)
        acc_O.append(ao_init)
        last.append(lk)
        lim.append(lp)

    m_run = cute.make_rmem_tensor((2 * SLOTS,), cutlass.Float32)   # running max (raw score units), [slot, row half]
    l_run = cute.make_rmem_tensor((2 * SLOTS,), cutlass.Float32)   # running per-thread partial sum
    m_run.fill(NEG_INF)
    l_run.fill(0.0)

    u_row = tidx // 2                     # unpack mapping: row of sKV (K token 0..63, then V token 0..63)
    u_tok = u_row % PAGE
    u_half = tidx % 2                     # half of the token's 128 values
    is_k = tidx < NUM_THREADS // 2

    cute.arch.barrier()                   # tables visible

    for p in cutlass.range(n_pages, unroll=1):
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

    # ------------------------------------------------------------------ out = O / sum -> bf16
    for sf in cutlass.range_constexpr(SLOTS):
        jf = warp + NUM_WARPS * sf
        if jf < T:
            lf0 = l_run[2 * sf]
            lf1 = l_run[2 * sf + 1]
            for off2 in cutlass.range_constexpr(1, 3):
                lf0 = lf0 + cute.arch.shuffle_sync_bfly(lf0, off2)
                lf1 = lf1 + cute.arch.shuffle_sync_bfly(lf1, off2)
            inv0 = cutlass.Float32(1.0) / lf0
            inv1 = cutlass.Float32(1.0) / lf1
            acc_fin = acc_O[sf]
            for i2 in cutlass.range_constexpr(cute.size(acc_fin)):
                if ((i2 >> 1) & 1) == 0:
                    acc_fin[i2] = acc_fin[i2] * inv0
                else:
                    acc_fin[i2] = acc_fin[i2] * inv1
            rO = cute.make_rmem_tensor_like(acc_fin, cutlass.BFloat16)
            rO.store(acc_fin.load().to(cutlass.BFloat16))
            gO = cute.local_tile(mO[b * T + jf, None, None], (G, D), (g, 0))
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
        grid=(B, HKV, 1), block=(NUM_THREADS, 1, 1), stream=stream)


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
        assert 1 <= T <= MAX_T and q.shape[0] == B * T, (q.shape, B)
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
