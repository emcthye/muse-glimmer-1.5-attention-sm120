"""Specification of Muse Glimmer 1.5's full-attention layers for one PREFILL chunk of one request (4-bit NVFP4 KV
cache, BF16 query). The reference is the contract.

13 of the model's 52 layers attend over the whole context. A request is prefilled in chunks of up to 2,048 tokens; the
chunk's own keys and values are already in the cache when attention runs. For a chunk of Q query tokens whose request
then holds kv_len keys (kv_len includes the chunk):

  K = dequant(k_data[block_table], k_scale[block_table])   (P * 64, 2, 128)  the request's keys in logical order
  V = dequant(v_data[block_table], v_scale[block_table])   (P * 64, 2, 128)
  query token i (0 <= i < Q) is the request's token kv_len - Q + i and sees keys 0 .. kv_len - Q + i (causal)
  query head h (0 <= h < 32) uses KV head h // 16 (grouped-query attention, 16 query heads per KV head)
  out[i, h] = softmax_j( q[i, h] . K[j, h // 16] / sqrt(128) ) @ V[:, h // 16]        -> bf16

Storage (as the server holds it): one page = 64 tokens. k_data / v_data [NP, 64, 2, 64] uint8: 128 values per (token,
KV head) as e2m1 nibbles, value 2b in the LOW nibble of byte b and value 2b + 1 in the high nibble; e2m1 magnitudes
{0, .5, 1, 1.5, 2, 3, 4, 6}, top bit = sign. k_scale / v_scale [NP, 64, 2, 8] uint8: one FP8 E4M3 scale per 16 values.
block_table [P] int32: physical page of the request's logical page p. Pages are not contiguous or ordered in general.
Keys at or beyond kv_len (the tail of the last page) and physical pages not in block_table hold other requests' data
or garbage and must not affect the result.

Inputs: q (Q, 32, 128) bf16; k_data, v_data (NP, 64, 2, 64) uint8; k_scale, v_scale (NP, 64, 2, 8) uint8;
block_table (P,) int32 with (P - 1) * 64 < kv_len <= P * 64; kv_len (1,) int32 ON THE DEVICE (it is data: it must not
be read back to the host), Q <= kv_len.
Returns out (Q, 32, 128) bf16.
Computed in fp32 (TF32 off), 64 query rows at a time, in a static form a CUDA graph can capture. It is the
specification, not a baseline. The stock kernel (FlashInfer FA2 paged prefill, BF16 math) is within 6.8e-4 to 1.1e-3
relative L2 of it on the recorded chunks.
"""
import torch
import torch.nn as nn

HQ, HKV, D, PAGE = 32, 2, 128, 64
SM_SCALE = 128 ** -0.5
ROWS = 64


def fp4_lut(device):
    """The 16 e2m1 values, built on the device so a CUDA graph can capture it (no host-to-device copy)."""
    c = torch.arange(16, device=device)
    m, e = (c & 1).float(), ((c >> 1) & 3).float()
    mag = torch.where(e == 0, 0.5 * m, (1 + 0.5 * m) * torch.exp2(e - 1))
    return torch.where(c >= 8, -mag, mag)


def e4m3_lut(device):
    """The 256 FP8 E4M3 values by byte (bias 7, 3 mantissa bits, subnormals at exponent 0), built on the device."""
    c = torch.arange(256, device=device)
    m, e = (c & 7).float(), ((c >> 3) & 15).float()
    mag = torch.where(e == 0, m * 2.0 ** -9, (1 + m / 8) * torch.exp2(e - 7))
    return torch.where(c >= 128, -mag, mag)


def dequant_kv(data, scale, lut4=None, lut8=None):
    """data (..., 64) uint8, scale (..., 8) uint8 -> (..., 128) fp32."""
    lut4 = fp4_lut(data.device) if lut4 is None else lut4
    lut8 = e4m3_lut(data.device) if lut8 is None else lut8
    v = torch.stack((lut4[(data & 15).long()], lut4[(data >> 4).long()]), -1).flatten(-2)
    return v * lut8[scale.long()].repeat_interleave(16, -1)


def split_pages(kv_pages):
    """kv_pages [NP, 18432] uint8, one row = one page as the server stores it -> K data, K scales, V data, V scales."""
    NP = kv_pages.shape[0]
    part = lambda off, c: kv_pages[:, off:off + PAGE * HKV * c].view(NP, PAGE, HKV, c)
    return part(0, 64), part(8192, 8), part(9216, 64), part(17408, 8)


class Model(nn.Module):
    def forward(self, q, kv_pages, block_table, kv_len):
        k_data, k_scale, v_data, v_scale = split_pages(kv_pages)
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            dev = q.device
            lut4, lut8 = fp4_lut(dev), e4m3_lut(dev)
            bt = block_table.long()
            K = dequant_kv(k_data[bt], k_scale[bt], lut4, lut8).flatten(0, 1)      # (N, 2, 128)
            V = dequant_kv(v_data[bt], v_scale[bt], lut4, lut8).flatten(0, 1)
            Q, N, G = q.shape[0], K.shape[0], HQ // HKV
            pos = torch.arange(N, device=dev)
            first = kv_len.long() - Q                                              # (1,): key index of query row 0
            out = torch.empty(Q, HQ, D, dtype=torch.float32, device=dev)
            ninf = torch.full((), float("-inf"), dtype=torch.float32, device=dev)
            for g in range(HKV):
                Kg, Vg = K[:, g].T.contiguous(), V[:, g].contiguous()
                for r0 in range(0, Q, ROWS):
                    r1 = min(r0 + ROWS, Q)
                    qq = q[r0:r1, g * G:(g + 1) * G].float().reshape(-1, D)
                    s = (qq @ Kg).mul_(SM_SCALE).view(r1 - r0, G, N)
                    last = first + torch.arange(r0, r1, device=dev)                # last key each row sees
                    s = torch.where(pos[None, None, :] > last[:, None, None], ninf, s)
                    p = torch.softmax(s, -1).view(-1, N)
                    out[r0:r1, g * G:(g + 1) * G] = (p @ Vg).view(r1 - r0, G, D)
            return out.to(torch.bfloat16)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old
