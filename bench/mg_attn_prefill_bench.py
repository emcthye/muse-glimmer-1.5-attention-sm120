#!/usr/bin/env python3
"""Time and check implementations of the muse_attn_prefill operator (one 2,048-token prefill chunk of one request on a
full-attention layer, 4-bit NVFP4 KV cache, BF16 query).

  --stock              the server's kernel (FlashInfer FA2 paged prefill, planned as vLLM plans it) on every recorded
                       sample: must reproduce the server's recorded output bit for bit; graded against the fp32
                       reference (this sets the gate) and timed
  --impl file:<k.py>   a candidate on every case below, timed on the recorded samples
Cases: sample_<s> (the 12 recorded chunks: layers 0/6/12 at 2K, 64K, 128K, 188K keys); pages_shuffled (the same chunk
with its pages stored in a random physical order plus 7 spare garbage pages: the block table must be honoured);
tail_poison (kv_len 37 short of the last page end and every key past it filled with the largest finite values: keys
past kv_len must not be read into the result); last_1 / last_17 / last_300 (only the last 1, 17, 300 query rows of the
chunk: any Q); first_100 (a request's first 100 tokens: kv_len = Q = 100, two pages); replay_new_data (a CUDA graph
captured on one chunk, then the buffers overwritten in place with another layer's chunk and a different kv_len: the
replay must give the new answer - nothing may be decided on the host at capture time); repeat (bitwise determinism).
Floors per chunk: memory = every KV byte of the request once, kv_len x 288 B / 1537 GB/s; math = 2 FLOP x (QK + PV)
x 32 heads x 128 x visible (row, key) pairs / 432 TFLOP/s at BF16 (half that with an 8-bit query on the FP8 path).
Usage: bench/run.sh <gpu> <tag> python bench/mg_attn_prefill_bench.py --stock | --impl file:K.py
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mg_common as C  # noqa: E402

OPNAME = next((sys.argv[n + 1] for n, x in enumerate(sys.argv[:-1]) if x == "--op"), "muse_attn_prefill")
OP = C.ROOT / "bench" / "op" / OPNAME
inm = C.load(OP / "input.py", "mg_pre_input")
refm = C.load(OP / "reference.py", "mg_pre_ref")
TOL = C.tolerances(OP, {"atol": 0.05, "rtol": 0.05, "max_rel_l2": 0.01, "max_mismatch_fraction": 1e-4})
ref_model = refm.Model()


def reference(i):
    with torch.no_grad():
        return ref_model(*[i[k] for k in inm.KEYS])


def floors(i):
    Q, kv = i["q"].shape[0], int(i["kv_len"])
    pairs = Q * (kv - Q) + Q * (Q + 1) // 2
    bf16 = pairs * 32 * 128 * 4 / C.TFLOPS / 1e6
    return {"floor_mem_us": round(kv * 288 / C.GBPS / 1e3, 1), "floor_math_bf16_us": round(bf16, 1), "floor_math_fp8_us": round(bf16 / 2, 1)}


def stock_call(i, backend="fa2"):
    """FlashInfer FA2 planned and run as vLLM does on sm120 (flashinfer.py: plan(...), run(q, (k, v), kv_cache_sf=...))."""
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper
    Q, P, kv = i["q"].shape[0], i["block_table"].shape[0], int(i["kv_len"])
    w = BatchPrefillWithPagedKVCacheWrapper(torch.zeros(512 << 20, dtype=torch.uint8, device="cuda"), "NHD",
                                           **({"backend": "auto"} if backend == "fa2" else {"batch_invariant": True}))
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)
    w.plan(qo_indptr=i32([0, Q]), paged_kv_indptr=i32([0, P]), paged_kv_indices=i["block_table"],
           paged_kv_last_page_len=i32([kv - (P - 1) * 64]), seq_lens=i32([kv]), num_qo_heads=32, num_kv_heads=2,
           head_dim_qk=128, page_size=64, causal=True, sm_scale=128 ** -0.5, window_left=-1, logits_soft_cap=None,
           q_data_type=torch.bfloat16, kv_data_type=torch.uint8, o_data_type=torch.bfloat16, fixed_split_size=-1,
           disable_split_kv=False)
    out = torch.empty_like(i["q"])
    sf = (i["k_scale"].view(torch.float8_e4m3fn), i["v_scale"].view(torch.float8_e4m3fn))

    def call():
        w.run(i["q"], (i["k_data"], i["v_data"]), q_scale=1.0, k_scale=1.0, v_scale=1.0, out=out, kv_cache_sf=sf)
        return out
    return call


def poison_tail(i, kv):
    """Keys kv .. end of the last page: data 0xFF (-6, -6), scale 0x7E (448, the largest finite E4M3)."""
    P = i["block_table"].shape[0]
    last = int(i["block_table"][P - 1])
    off = kv - (P - 1) * 64
    for d, s in (("k_data", "k_scale"), ("v_data", "v_scale")):
        i[d] = i[d].clone(); i[s] = i[s].clone()
        i[d][last, off:] = 0xFF
        i[s][last, off:] = 0x7E
    i["kv_len"] = torch.tensor([kv], dtype=torch.int32, device="cuda")
    return inm.repack(i)


def cases():
    """Yields (name, inputs, timed)."""
    for s in inm.SAMPLES:
        yield f"sample_{s}", inm.make_inputs(s), True
    base = "L06_d64K"
    i = inm.make_inputs(base, seed=3)
    P = i["block_table"].shape[0]
    g = torch.Generator().manual_seed(11)
    perm = torch.randperm(P + 7, generator=g).cuda()                 # new physical index of old page p = perm[p]
    for k in inm.KV if hasattr(inm, "KV") else ("k_data", "k_scale", "v_data", "v_scale"):
        big = torch.randint(0, 256, (P + 7, *i[k].shape[1:]), dtype=torch.uint8, generator=g).cuda()
        if k.endswith("scale"):
            big.clamp_(max=0x7E)
        big[perm[:P]] = i[k]
        i[k] = big
    i["block_table"] = perm[i["block_table"].long()].to(torch.int32)
    yield "pages_shuffled", inm.repack(i), False
    i = inm.make_inputs(base)
    yield "tail_poison", poison_tail(dict(i), int(i["kv_len"]) - 37), False
    for n in (1, 17, 300):
        j = dict(inm.make_inputs(base)); j["q"] = j["q"][-n:].contiguous()
        yield f"last_{n}", j, False
    j = dict(inm.make_inputs("L06_d2K"))
    j["q"] = j["q"][:100].contiguous()
    for k in ("k_data", "k_scale", "v_data", "v_scale"):
        j[k] = j[k][:2].contiguous()
    j["block_table"] = j["block_table"][:2].contiguous()
    yield "first_100", poison_tail(j, 100), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", action="store_true")
    ap.add_argument("--impl")
    ap.add_argument("--backend", default="fa2", choices=("fa2", "bi"), help="with --stock: which FlashInfer path")
    ap.add_argument("--timed-only", action="store_true", help="only the timed cases (repeat rounds)")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--op", default="muse_attn_prefill", help="muse_attn_prefill (exact) | muse_attn_prefill_q8 (8-bit multiply)")
    ap.add_argument("--reps", type=int, default=C.REPS)
    ap.add_argument("--out", default=str(C.ROOT / "out" / "bench" / "mg_attn_prefill.jsonl"))
    a = ap.parse_args()
    if a.op != "muse_attn_prefill" and a.out.endswith("mg_attn_prefill.jsonl"):
        a.out = a.out.replace("mg_attn_prefill.jsonl", a.op + ".jsonl")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fout = open(a.out, "a")
    flush = C.flush_buf()
    name = "stock_" + a.backend if a.stock else Path(a.impl[5:]).stem
    model = None if a.stock else C.model_of(a.impl)
    allok = True
    with torch.no_grad():
        for cname, i, timed in cases():
            if (a.only and a.only not in cname) or (a.timed_only and not timed):
                continue
            if a.stock and not cname.startswith("sample_"):
                continue
            if a.stock:
                call = stock_call(i, a.backend)
            else:
                keys, args = C.args_for(model, i, inm)
                call = lambda args=args: model(*args)
            out = call().clone()
            torch.cuda.synchronize()
            ok, g = C.grade(out, reference(i), TOL)
            rec = {"impl": name, "round": a.round, "op": a.op, "case": cname, "layout": "server pages" if a.stock or keys == inm.KEYS else "dense parts", "Q": i["q"].shape[0], "kv_len": int(i["kv_len"]), "ok": ok, **g}
            if a.stock and a.backend == "fa2":
                srv = inm.call(cname[7:])["out"].cuda()
                rec["same_as_server"] = bool((out == srv).all())
                rec["max_abs_vs_server"] = round((out.float() - srv.float()).abs().max().item(), 6)
            elif not a.stock:
                rec["repeat_bitwise"] = bool((call() == out).all())
                ok = ok and rec["repeat_bitwise"]
            if timed:
                ts, how = C.time_any(call, flush, a.reps)
                rec.update({**C.spread(ts), "timed_as": how, **floors(i), "samples_us": [round(t, 1) for t in ts]})
            rec["ok"] = ok
            allok &= ok
            C.emit(rec, fout)
            del i, out
            torch.cuda.empty_cache()
        if not a.stock and not a.only and not a.timed_only:
            # A graph captured on one chunk, replayed after the buffers are overwritten with another chunk.
            A, Bn = inm.make_inputs("L06_d64K"), inm.make_inputs("L00_d64K")
            keys, args = C.args_for(model, A, inm)
            buf = {k: t.clone() for k, t in zip(keys, args)}
            holder = {}

            def call():
                holder["out"] = model(*[buf[k] for k in keys])
            g = C.capture(call)
            newkv = int(Bn["kv_len"]) - 37
            Bn = poison_tail(dict(Bn), newkv)
            for k in keys:
                buf[k].copy_(Bn[k])
            g.replay(); torch.cuda.synchronize()
            ok, gr = C.grade(holder["out"], reference(Bn), TOL)
            allok &= ok
            C.emit({"impl": name, "case": "replay_new_data", "ok": ok, **gr}, fout)
    print("ALL PASS" if allok else "FAILED", flush=True)
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
