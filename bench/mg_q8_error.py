#!/usr/bin/env python3
"""Where the 8-bit multiply's error comes from, on the recorded prefill chunks (operator muse_attn_prefill_q8).
For each sample: the exact operator's output, then the output with the query / keys / weights / values rounded to 4
significant bits in the combinations below; relative L2 distance from the exact output, and (for reference) the
server's recorded BF16 output's distance from it. Runs on the CPU by default (the GPUs are busy with kernel steps).
Usage: python bench/mg_q8_error.py [--device cpu|cuda] [--threads 48] [--samples L06_d64K,...] [--out file.jsonl]
"""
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
VARIANTS = ("", "q", "qk", "pv", "qkpv")


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--samples", default="L00_d2K,L06_d2K,L12_d2K,L00_d64K,L06_d64K,L12_d64K,L06_d188K")
    ap.add_argument("--out", default=str(C.ROOT / "out" / "bench" / "mg_q8_error.jsonl"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = a.device
    # r4 against the textbook form
    x = torch.randn(1 << 20) * torch.exp2(torch.randint(-20, 20, (1 << 20,)).float())
    m, e = torch.frexp(x)
    assert torch.equal(refm.r4(x.clone()), torch.ldexp(torch.round(m * 16.0), e - 4)), "r4"
    fout = open(a.out, "a")
    with torch.no_grad():
        for s in a.samples.split(","):
            r = inm.call(s)
            P = r["k_data"].shape[0]
            pages = inm.pack_pages(r["k_data"], r["k_scale"], r["v_data"], r["v_scale"]).to(dev)
            args = (r["q"].to(dev), pages, torch.arange(P, dtype=torch.int32, device=dev), r["kv_len"].to(torch.int32).to(dev))
            exact = exm.Model()(*args)
            rec = {"sample": s, "kv_len": int(r["kv_len"]), "server_bf16_vs_exact": round(rel(r["out"].to(dev), exact), 6)}
            for v in VARIANTS:
                m = refm.Model()
                m.ROUND = v
                o = m(*args)
                rec["round_" + (v or "none")] = round(rel(o, exact), 6)
                if v == "qkpv":
                    d = (o.float() - exact.float()).abs()
                    vmax = exact.float().abs().amax(-1, keepdim=True).clamp_min(1e-30)
                    rec["qkpv_max_err_over_vecmax"] = round((d / vmax).max().item(), 4)
                    rr = (o.float() - exact.float()).norm(dim=-1) / exact.float().norm(dim=-1).clamp_min(1e-30)
                    rec["qkpv_row_rel_l2_p50_p99_max"] = [round(float(z), 5) for z in (rr.median(), rr.flatten().quantile(0.99) if rr.numel() < 16e6 else rr.flatten()[::8].quantile(0.99), rr.max())]
            print(json.dumps(rec), flush=True)
            fout.write(json.dumps(rec) + "\n"); fout.flush()


if __name__ == "__main__":
    main()
