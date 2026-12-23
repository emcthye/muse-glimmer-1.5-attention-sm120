#!/usr/bin/env python3
"""How far two correct implementations of the 8-bit operator can be apart: the specification (fp32 sums) against the
same arithmetic with the score sums in fp64 and with a different integer M per row. The only freedom a kernel has is
the order of its fp32 sums; a weight that lands on a rounding boundary then goes either way. This sets the gate.
Usage: bench/run.sh <gpu> <tag> python bench/mg_q8_noise.py [--samples ...]"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mg_common as C  # noqa: E402

OP = C.ROOT / "bench" / "op" / "muse_attn_prefill_q8"
inm = C.load(OP / "input.py", "mg_q8_input")
refm = C.load(OP / "reference.py", "mg_q8_ref")
exm = C.load(C.ROOT / "bench" / "op" / "muse_attn_prefill" / "reference.py", "mg_pre_ref_exact")


def other(q, kv_pages, block_table, kv_len, shift=3, limit=False):
    """The specification with fp64 score and output sums and M lowered by `shift` (any integer M is allowed).
    limit=True: the weights of a row are held in plain E4M3 (no block exponent), the row's largest in [128, 256)."""
    k_data, k_scale, v_data, v_scale = refm.split_pages(kv_pages)
    dev = q.device
    bt = block_table.long()
    K = refm.r4(refm.dequant_kv(k_data[bt], k_scale[bt]).flatten(0, 1))
    V = refm.r4(refm.dequant_kv(v_data[bt], v_scale[bt]).flatten(0, 1))
    Q, N, G = q.shape[0], K.shape[0], 16
    pos = torch.arange(N, device=dev)
    first = kv_len.long() - Q
    out = torch.empty(Q, 32, 128, dtype=torch.float32, device=dev)
    for g in range(2):
        Kg, Vg = K[:, g].T.contiguous().double(), V[:, g].contiguous().double()
        for r0 in range(0, Q, 32):
            r1 = min(r0 + 32, Q)
            qq = refm.r4(q[r0:r1, g * G:(g + 1) * G].float().reshape(-1, 128).contiguous()).double()
            t = (qq @ Kg).float().mul_(refm.C_LOG2).view(r1 - r0, G, N)
            last = first + torch.arange(r0, r1, device=dev)
            t.masked_fill_(pos[None, None, :] > last[:, None, None], float("-inf"))
            w = t.sub_(t.amax(-1, keepdim=True).floor_() - shift).exp2_().view(-1, N)
            if limit:      # plain E4M3 with the row's largest weight in [128, 256): below 2^-6 the grid is 2^-9 wide
                w.mul_(2.0 ** (7 - shift))
                small = torch.round(w * 512.0) / 512.0
                w = torch.where(w < 2.0 ** -6, small, refm.r4(w))
            else:
                refm.r4(w)
            w = w.double()
            out[r0:r1, g * G:(g + 1) * G] = ((w @ Vg) / w.sum(-1, keepdim=True)).float().view(r1 - r0, G, 128)
    return out.to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="L00_d2K,L06_d2K,L12_d2K,L00_d64K,L06_d64K,L12_d64K,L00_d188K,L06_d188K,L12_d188K")
    a = ap.parse_args()
    tol = {"atol": 0.01, "rtol": 0.016, "max_rel_l2": 1.0, "max_mismatch_fraction": 1.0}
    with torch.no_grad():
        for s in a.samples.split(","):
            i = inm.make_inputs(s)
            args = [i[k] for k in inm.KEYS]
            spec = refm.Model()(*args)
            again = refm.Model()(*args)
            alt = other(*args)
            lim = other(*args, shift=0, limit=True)
            ex = lambda b: ((b.long() >> 3) & 15)
            ks, vs = ex(i["k_scale"]), ex(i["v_scale"])
            qa = i["q"].float().abs()
            qmax = qa.amax(-1, keepdim=True)
            rng = {"k_scale_exponent_field_min_max": [int(ks.min()), int(ks.max())], "v_scale_exponent_field_min_max": [int(vs.min()), int(vs.max())],
                   "q_abs_max": round(float(qa.max()), 3), "q_vector_max_min_max": [round(float(qmax.min()), 4), round(float(qmax.max()), 3)],
                   "q_fraction_below_2^-6_of_global_max": round(float((qa < qa.max() * 2.0 ** -6).float().mean()), 4),
                   "q_fraction_below_2^-14_of_global_max": round(float(((qa < qa.max() * 2.0 ** -14) & (qa > 0)).float().mean()), 6)}
            exact = exm.Model()(*args)
            _, g = C.grade(alt, spec, tol)
            _, ge = C.grade(spec, exact, tol)
            _, gl = C.grade(lim, spec, tol)
            print(json.dumps({"sample": s, "spec_repeat_bitwise": bool((spec == again).all()),
                              "other_order_vs_spec": g, "row_range_limited_weights_vs_spec": gl, "spec_vs_exact": ge, "ranges": rng}), flush=True)
            del i, args, spec, alt, exact, lim
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
