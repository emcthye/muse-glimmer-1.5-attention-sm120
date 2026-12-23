"""Specification of Muse Glimmer 1.5's full-attention layers for one DECODE step of B requests (4-bit NVFP4 KV cache,
BF16 query, parallel drafter on). The reference is the contract.

13 of the model's 52 layers attend over the whole context. With the drafter on, every request verifies a block of T
tokens per step (T = 16 with the stock 15 drafts; the last accepted token followed by T - 1 drafted tokens), so one
step carries B * T query tokens, request b owning rows b * T .. b * T + T - 1. The block's own keys and values are
already in the cache when attention runs. For request b holding seq_lens[b] keys (the block's T included):

  K = dequant(k_data[block_tables[b]], k_scale[block_tables[b]])   (MAXP * 64, 2, 128)  its keys in logical order
  V = dequant(v_data[block_tables[b]], v_scale[block_tables[b]])
  block token j (0 <= j < T) is the request's token seq_lens[b] - T + j and sees keys 0 .. seq_lens[b] - T + j
  query head h (0 <= h < 32) uses KV head h // 16 (grouped-query attention, 16 query heads per KV head)
  out[b * T + j, h] = softmax_i( q[b * T + j, h] . K[i, h // 16] / sqrt(128) ) @ V[:, h // 16]        -> bf16

Storage (as the server holds it): one page = 64 tokens. k_data / v_data [NP, 64, 2, 64] uint8: 128 values per (token,
KV head) as e2m1 nibbles, value 2c in the LOW nibble of byte c and value 2c + 1 in the high nibble; e2m1 magnitudes
{0, .5, 1, 1.5, 2, 3, 4, 6}, top bit = sign. k_scale / v_scale [NP, 64, 2, 8] uint8: one FP8 E4M3 scale per 16 values.
block_tables [B, MAXP] int32: physical page of request b's logical page p for p < ceil(seq_lens[b] / 64); the entries
after that are padding (0) and must not be used. Requests have different lengths. Keys at or beyond seq_lens[b] (the
tail of the last page) hold garbage and must not affect the result.

Inputs: q (B * T, 32, 128) bf16; k_data, v_data (NP, 64, 2, 64) uint8; k_scale, v_scale (NP, 64, 2, 8) uint8;
block_tables (B, MAXP) int32; seq_lens (B,) int32 ON THE DEVICE (they are data: they must not be read back to the
host), T <= seq_lens[b] <= MAXP * 64. B and T come from the shapes: B = block_tables.shape[0], T = q.shape[0] // B.
Returns out (B * T, 32, 128) bf16.
Computed in fp32 (TF32 off), one request at a time over all MAXP pages with the keys a row may not see masked out: a
static form a CUDA graph can capture. It is the specification, not a baseline. The stock kernel (FlashInfer XQA, BF16
math) is within 2.6e-3 to 3.1e-3 relative L2 of it on the recorded steps.
"""
import torch
import torch.nn as nn

HQ, HKV, D, PAGE = 32, 2, 128, 64
SM_SCALE = 128 ** -0.5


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
    def forward(self, q, kv_pages, block_tables, seq_lens):
        k_data, k_scale, v_data, v_scale = split_pages(kv_pages)
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            dev = q.device
            lut4, lut8 = fp4_lut(dev), e4m3_lut(dev)
            B, MAXP = block_tables.shape
            T, N, G = q.shape[0] // B, MAXP * PAGE, HQ // HKV
            pos = torch.arange(N, device=dev)
            step = torch.arange(T, device=dev)
            ninf = torch.full((), float("-inf"), dtype=torch.float32, device=dev)
            out = torch.empty(B * T, HQ, D, dtype=torch.float32, device=dev)
            for b in range(B):
                bt = block_tables[b].long()
                K = dequant_kv(k_data[bt], k_scale[bt], lut4, lut8).flatten(0, 1)      # (N, 2, 128)
                V = dequant_kv(v_data[bt], v_scale[bt], lut4, lut8).flatten(0, 1)
                last = seq_lens[b].long() - T + step                                   # last key each block token sees
                hide = pos[None, None, :] > last[:, None, None]                        # (T, 1, N)
                qq = q[b * T:(b + 1) * T].float()
                for g in range(HKV):
                    s = (qq[:, g * G:(g + 1) * G].reshape(-1, D) @ K[:, g].T).mul_(SM_SCALE).view(T, G, N)
                    p = torch.softmax(torch.where(hide, ninf, s), -1).view(-1, N)
                    out[b * T:(b + 1) * T, g * G:(g + 1) * G] = (p @ V[:, g]).view(T, G, D)
            return out.to(torch.bfloat16)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old
