"""Specification of Muse Glimmer 1.5's full-attention layers for one PREFILL chunk of one request, with the 8-BIT
MULTIPLY: every operand of the two matrix multiplies is rounded to FP8 E4M3 precision (4 significant bits) on its way
into the multiply. Nothing stored changes: the query, the 4-bit NVFP4 KV cache and the BF16 output keep their formats.
The reference is the contract.

Same call as muse_attn_prefill (13 of the 52 layers; a request is prefilled in chunks of up to 2,048 tokens; the
chunk's own keys and values are already in the cache). For a chunk of Q query tokens whose request then holds kv_len
keys (kv_len includes the chunk):

  r4(x)  = x rounded to the nearest value with 4 significant bits, 1.mmm x 2^e, ties to even (0 stays 0). This is
           FP8 E4M3's precision with its exponent range left open: range is the kernel's business (a power-of-two
           factor moved in or out of an operand never changes r4), and it must not cost precision.
  K = r4( dequant(k_data[block_table], k_scale[block_table]) )   (P * 64, 2, 128)   keys in logical order
  V = r4( dequant(v_data[block_table], v_scale[block_table]) )   (P * 64, 2, 128)
  query token i (0 <= i < Q) is the request's token kv_len - Q + i and sees keys 0 .. kv_len - Q + i (causal)
  query head h (0 <= h < 32) uses KV head h // 16 (grouped-query attention, 16 query heads per KV head)
  t[i, h, j] = ( r4(q[i, h]) . K[j, h // 16] ) * C          fp32 sum of exact products; C = fp32(log2(e) / sqrt(128)):
                                                            the score in the base-2 logarithm domain
  w[i, h, j] = r4( 2 ^ (t[i, h, j] - M[i, h]) ) for visible j, 0 otherwise; M[i, h] is ANY integer (r4 of a power-of-
               two multiple is that multiple of r4, so every integer M gives the same result: a running maximum can
               be kept as an integer and no row needs a second pass)
  out[i, h]  = ( sum_j w[i, h, j] * V[j, h // 16] ) / ( sum_j w[i, h, j] )     -> bf16
               the denominator sums the ROUNDED weights, so the weights of a row always add up to 1

Storage, inputs and the return value are those of muse_attn_prefill: q (Q, 32, 128) bf16; kv_pages (NP, 18432) uint8,
the server's page buffer in place (per page K data [64, 2, 64] at byte 0, two e2m1 values per byte, low nibble first;
K scales [64, 2, 8] at 8192, one FP8 E4M3 scale per 16 values; V data at 9216; V scales at 17408); block_table (P,)
int32 with (P - 1) * 64 < kv_len <= P * 64; kv_len (1,) int32 ON THE DEVICE (data: never read back to the host),
Q <= kv_len. Keys at or beyond kv_len and pages not in block_table are other requests' data or garbage and must not
affect the result. Returns out (Q, 32, 128) bf16.
Computed in fp32 (TF32 off), 64 query rows at a time, in a static form a CUDA graph can capture. ROUND picks the
rounded operands (the specification is "qkpv"; "" is the exact operator muse_attn_prefill; the others exist to
measure where the error comes from).
"""
import torch
import torch.nn as nn

HQ, HKV, D, PAGE = 32, 2, 128, 64
C_LOG2 = 1.4426950408889634 * 128 ** -0.5
ROWS = 64


def r4(x):
    """fp32 -> nearest value with 4 significant bits (ties to even), IN PLACE on the bits; 0, inf and sign kept."""
    b = x.view(torch.int32)
    tie = (b >> 20).bitwise_and_(1)
    b.add_(tie).add_(0x7FFFF).bitwise_and_(-0x100000)
    return x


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
    ROUND = "qkpv"

    def forward(self, q, kv_pages, block_table, kv_len):
        R = self.ROUND
        k_data, k_scale, v_data, v_scale = split_pages(kv_pages)
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            dev = q.device
            lut4, lut8 = fp4_lut(dev), e4m3_lut(dev)
            bt = block_table.long()
            K = dequant_kv(k_data[bt], k_scale[bt], lut4, lut8).flatten(0, 1)      # (N, 2, 128)
            V = dequant_kv(v_data[bt], v_scale[bt], lut4, lut8).flatten(0, 1)
            if "k" in R:
                r4(K)
            if "v" in R:
                r4(V)
            Q, N, G = q.shape[0], K.shape[0], HQ // HKV
            pos = torch.arange(N, device=dev)
            first = kv_len.long() - Q                                              # (1,): key index of query row 0
            out = torch.empty(Q, HQ, D, dtype=torch.float32, device=dev)
            for g in range(HKV):
                Kg, Vg = K[:, g].T.contiguous(), V[:, g].contiguous()
                for r0 in range(0, Q, ROWS):
                    r1 = min(r0 + ROWS, Q)
                    qq = q[r0:r1, g * G:(g + 1) * G].float().reshape(-1, D).contiguous()
                    if "q" in R:
                        r4(qq)
                    t = (qq @ Kg).mul_(C_LOG2).view(r1 - r0, G, N)
                    last = first + torch.arange(r0, r1, device=dev)                # last key each row sees
                    t.masked_fill_(pos[None, None, :] > last[:, None, None], float("-inf"))
                    w = t.sub_(t.amax(-1, keepdim=True).floor_()).exp2_().view(-1, N)
                    if "p" in R:
                        r4(w)
                    out[r0:r1, g * G:(g + 1) * G] = (w @ Vg).div_(w.sum(-1, keepdim=True)).view(r1 - r0, G, D)
            return out.to(torch.bfloat16)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old
