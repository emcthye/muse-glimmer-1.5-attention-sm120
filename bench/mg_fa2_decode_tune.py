#!/usr/bin/env python3
"""Tune FlashInfer's FA2 kernel for the decode step (it is not what vLLM calls for decode on this card, but it is the
fastest FlashInfer path here): the split of a request's keys over CTAs. One line per setting, checked and timed.
Usage: bench/run.sh <gpu> fa2-tune python bench/mg_fa2_decode_tune.py [--out F]"""
import argparse, inspect, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mg_common as C
import mg_attn_decode_bench as D
from flashinfer import BatchDecodeWithPagedKVCacheWrapper as W

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out/kernel-bench/fa2-tune.jsonl"); a = ap.parse_args()
plan0 = W.plan
sig = inspect.signature(plan0).parameters
flush = C.flush_buf()
with torch.no_grad(), open(a.out, "a") as f:
    for T in (6, 4, 8):
        i = D.inm.make_inputs("L06_s60", T); ref = D.reference(i)
        for name, kw in [("default", {}), ("no split", {"disable_split_kv": True})] + [(f"split {s}", {"fixed_split_size": s}) for s in (512, 1024, 1536, 2048)]:
            W.plan = lambda self, *x, _kw=kw, **k: plan0(self, *x, **{**k, **_kw})
            rec = {"case": f"L06_s60_T{T}", "setting": name}
            try:
                call = D.paged_call(i, "fa2"); out = call().clone(); torch.cuda.synchronize()
                ok, g = C.grade(out, ref, D.TOL); ts, how = C.time_any(call, flush)
                rec.update({"ok": ok, **g, **C.spread(ts), "timed_as": how})
            except Exception as e:  # noqa: BLE001
                rec.update({"ok": False, "error": repr(e)[:300]})
            C.emit(rec, f); call = out = None; torch.cuda.empty_cache()
