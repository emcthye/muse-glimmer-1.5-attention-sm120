#!/usr/bin/env python3
"""Time the kernels with this bench on inputs made the way FlashInfer's own benchmark tool makes them (random numbers: keys and values normal, queries uniform for decode and normal for prefill; all
requests the same length, each request's pages in random order), to compare the two tools on the same kind of input.
Usage: bench/run.sh <gpu> fi-inputs python bench/mg_fi_inputs.py [--out F]     then scripts/fi_bench.sh for the tool itself"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mg_attn_decode_bench as D  # noqa: E402
import mg_attn_prefill_bench as P  # noqa: E402
import mg_common as C  # noqa: E402

DEC, PRE = dict(B=51, T=6, kv=198603), dict(B=1, T=2048, kv=188416)     # 198,603 = the recorded step's mean length at T = 6


def inputs(B, T, kv, seed=0):
    from flashinfer.fp4_quantization import nvfp4_quantize_paged_kv_cache
    torch.manual_seed(seed)
    per = (kv + 63) // 64
    NP = per * B
    one = torch.ones(1, device="cuda")     # no global scale: the kernels here, like vLLM's calls, read only the per-block scales
    pages = torch.empty(NP, 18432, dtype=torch.uint8, device="cuda")
    for a in range(0, NP, 4096):
        n = min(4096, NP - a)
        x = [torch.randn(n, 2, 64, 128, dtype=torch.bfloat16, device="cuda") for _ in range(2)]     # K, V: heads first, as the tool
        (k, v), (ks, vs), kg, vg = nvfp4_quantize_paged_kv_cache(*x, k_global_sf=one, v_global_sf=one)
        assert kg == vg == 1.0
        nhd = lambda t: t.view(torch.uint8).transpose(1, 2).contiguous()
        pages[a:a + n] = D.inm.pack_pages(nhd(k), nhd(ks), nhd(v), nhd(vs))
    table = torch.stack([torch.randperm(per) + b * per for b in range(B)]).to(torch.int32).cuda()
    i = {"q": (torch.rand if B > 1 else torch.randn)(B * T, 32, 128, dtype=torch.bfloat16, device="cuda"), "kv_pages": pages, **D.inm.split_pages(pages)}
    lens = torch.full((B,), kv, dtype=torch.int32, device="cuda")
    return {**i, "block_tables": table, "seq_lens": lens} if B > 1 else {**i, "block_table": table[0], "kv_len": lens}


def run(name, call, ref, tol, fl, shape, f):
    out = call().clone()
    torch.cuda.synchronize()
    ok, g = C.grade(out, ref, tol)
    ts, how = C.time_any(call, FLUSH)
    C.emit({"impl": name, **shape, "ok": ok, **g, **C.spread(ts), "timed_as": how, **fl, "samples_us": [round(t, 1) for t in ts]}, f)


ap = argparse.ArgumentParser()
ap.add_argument("--out", default="out/kernel-bench/fi-inputs.jsonl")
a = ap.parse_args()
FLUSH = C.flush_buf()
KDIR = C.ROOT / "kernels"
kern = lambda sub, alt, k: str(next(p for p in (KDIR / sub / f"{k}.py", KDIR / alt / f"{k}.py") if p.exists()))


def cand(i, inm, path):
    m = C.model_of("file:" + path)
    args = C.args_for(m, i, inm)[1]
    return lambda: m(*args)


def xqa_heads_first(i):
    """XQA on the tool's cache layout, [pages, heads, tokens, dim]. vLLM and the other rows here put tokens before heads."""
    from flashinfer.decode import xqa_batch_decode_with_kv_cache as xqa
    B, t, fp8 = i["block_tables"].shape[0], (lambda x: x.view(torch.uint8).transpose(1, 2).contiguous()), torch.float8_e4m3fn
    T, out, ws = i["q"].shape[0] // B, torch.empty_like(i["q"]), torch.zeros(256 << 20, dtype=torch.uint8, device="cuda")
    kw = dict(query=i["q"], kv_cache=(t(i["k_data"]), t(i["v_data"])), kv_cache_sf=(t(i["k_scale"]).view(fp8), t(i["v_scale"]).view(fp8)),
              workspace_buffer=ws, block_tables=i["block_tables"], seq_lens=i["seq_lens"], max_seq_len=DEC["kv"], bmm1_scale=128 ** -0.5,
              bmm2_scale=1.0, window_left=-1, out=out, sinks=None, kv_layout="HND", q_len_per_req=T, mask=D.xqa_mask(T, B), q_cu_seq_lens=None)

    def call():
        xqa(**kw)
        return out
    return call


with torch.no_grad(), open(a.out, "a") as f:
    i = inputs(**DEC)
    ref, fl = D.reference(i), D.floors(i)
    for n, mk in (("stock-xqa", lambda: D.stock_call(i, DEC["kv"])), ("stock-xqa-heads-first", lambda: xqa_heads_first(i)),
                  ("stock-fa2", lambda: D.paged_call(i, "fa2")),
                  ("A13", lambda: cand(i, D.inm, kern("decode", "decode", "A13")))):
        run(n, mk(), ref, D.TOL, fl, {"case": "decode", **DEC}, f)
        torch.cuda.empty_cache()
    del i, ref
    torch.cuda.empty_cache()
    i = inputs(**PRE)
    ref, fl = P.reference(i), P.floors(i)
    run("stock-fa2", P.stock_call(i), ref, P.TOL, fl, {"case": "prefill", **PRE}, f)
    run("P6", cand(i, P.inm, kern("prefill", "prefill", "P6")), ref, P.TOL, fl, {"case": "prefill", **PRE}, f)
    q8 = C.ROOT / "bench/op/muse_attn_prefill_q8"
    ref8 = C.load(q8 / "reference.py", "ref_q8").Model().cuda()(*[i[k] for k in P.inm.KEYS])
    run("Q5", cand(i, P.inm, kern("prefill_q8", "prefill_q8", "Q5")), ref8, C.tolerances(q8, P.TOL), fl, {"case": "prefill, 8-bit", **PRE}, f)
