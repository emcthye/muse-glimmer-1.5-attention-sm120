#!/usr/bin/env python3
"""Time and check implementations of the muse_attn_decode operator (one decode step of 51 requests x T block tokens on
a full-attention layer, 4-bit NVFP4 KV cache, BF16 query).

  --stock              the server's kernel (FlashInfer XQA, called as vLLM calls it) on the recorded steps: must
                       reproduce the server's recorded output bit for bit at T = 16 (the recording's 15 drafts);
                       graded against the fp32 reference (this sets the gate) and timed at T = 6 (5 drafts, the
                       target) on three layers and at T = 8 and 4 on one
  --impl file:<k.py>   a candidate on every case below, timed on the recorded steps
Cases: sample_<s>_T<t> (layers 0/6/12 at T = 6, timed; layer 6 at T = 8 and 4, timed; layers 0/6/12 at T = 16, not
timed); shuffled (the requests in
another order); first_1 / first_2 / first_7 (only that many requests: any B); ragged (requests cut to very different
lengths - T, T + 1, 64, 65, 4,097 and a spread up to full - with their unused block-table entries zeroed and every key
past each request's length in its last page filled with the largest finite values: lengths are per request and keys
past them must not reach the result); replay_new_data (a CUDA graph captured on one step, then q, block_tables and
seq_lens overwritten in place with the ragged step: the replay must give the new answer - nothing may be decided on
the host at capture time); repeat (bitwise determinism).
Floors per step: memory = every KV byte the requests hold once, sum(seq_lens) x 288 B / 1537 GB/s; math = 2 FLOP x
(QK + PV) x 32 heads x 128 x visible (token, key) pairs / 432 TFLOP/s at BF16.
Usage: bench/run.sh <gpu> <tag> python bench/mg_attn_decode_bench.py --stock | --impl file:K.py
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mg_common as C  # noqa: E402

OP = C.ROOT / "bench" / "op" / "muse_attn_decode"
inm = C.load(OP / "input.py", "mg_dec_input")
refm = C.load(OP / "reference.py", "mg_dec_ref")
TOL = C.tolerances(OP, {"atol": 0.05, "rtol": 0.05, "max_rel_l2": 0.01, "max_mismatch_fraction": 1e-4})
ref_model = refm.Model()
# The target is 51 users at 5 drafts (T = 6). T = 8 and 4 on one layer show how the time scales with T.
# T = 16 (the recording's own 15 drafts) is not a timed shape: it is kept only as a correctness case and, for the
# stock kernel, as the bit-for-bit check against the server's recorded output.
TIMED = (("L06_s60", 6), ("L00_s30", 6), ("L12_s90", 6), ("L06_s60", 8), ("L06_s60", 4))
SERVER_T = 16


def reference(i):
    with torch.no_grad():
        return ref_model(*[i[k] for k in inm.KEYS])


def floors(i):
    B = i["block_tables"].shape[0]
    T = i["q"].shape[0] // B
    sl = i["seq_lens"].long()
    pairs = int((sl * T).sum()) - B * (T * (T - 1) // 2)
    return {"floor_mem_us": round(int(sl.sum()) * 288 / C.GBPS / 1e3, 1),
            "floor_math_bf16_us": round(pairs * 32 * 128 * 4 / C.TFLOPS / 1e6, 1)}


def xqa_mask(T, B):
    """vLLM's packed causal draft-block mask (flashinfer.py _make_xqa_draft_block_mask), one row set per request."""
    npk = (T + 31) // 32
    qi = torch.arange(T, device="cuda").unsqueeze(1)
    ki = torch.arange(npk * 32, device="cuda").unsqueeze(0)
    bits = 1 << torch.arange(32, device="cuda", dtype=torch.int64)
    m = ((ki <= qi).view(T, npk, 32).to(torch.int64) * bits).sum(-1).to(torch.uint32)
    return m.view(torch.uint16).reshape(T, npk * 2).unsqueeze(0).expand(B, -1, -1).contiguous()


_ws = {}


def stock_call(i, max_seq_len):
    from flashinfer.decode import xqa_batch_decode_with_kv_cache as xqa
    if "ws" not in _ws:
        _ws["ws"] = torch.zeros(256 << 20, dtype=torch.uint8, device="cuda")
    B = i["block_tables"].shape[0]
    T = i["q"].shape[0] // B
    out = torch.empty_like(i["q"])
    kw = dict(query=i["q"], kv_cache=(i["k_data"], i["v_data"]),
              kv_cache_sf=(i["k_scale"].view(torch.float8_e4m3fn), i["v_scale"].view(torch.float8_e4m3fn)),
              workspace_buffer=_ws["ws"], block_tables=i["block_tables"], seq_lens=i["seq_lens"],
              max_seq_len=max_seq_len, bmm1_scale=128 ** -0.5, bmm2_scale=1.0, window_left=-1, out=out, sinks=None,
              kv_layout="NHD", q_len_per_req=T, mask=xqa_mask(T, B), q_cu_seq_lens=None)

    def call():
        xqa(**kw)
        return out
    return call


def paged_call(i, backend):
    """The same step through FlashInfer's paged decode wrapper: "fa2" (the kernel vLLM uses for prefill, planned for
    51 requests x T tokens) or "bi" (batch_invariant=True). Neither is what vLLM calls for decode on this card."""
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper as W
    B = i["block_tables"].shape[0]
    T = i["q"].shape[0] // B
    sl = i["seq_lens"].cpu()
    n = (sl + 63) // 64
    idx = torch.cat([i["block_tables"][b, :int(n[b])] for b in range(B)]).to(torch.int32)
    ptr = torch.cat([torch.zeros(1, dtype=torch.int32), n.cumsum(0).to(torch.int32)])
    kw = dict(use_tensor_cores=True, backend="fa2") if backend == "fa2" else dict(batch_invariant=True)
    w = W(torch.zeros(4 << 30, dtype=torch.uint8, device="cuda"), kv_layout="NHD", **kw)
    w.plan(ptr.cuda(), idx, (sl - (n - 1) * 64).to(torch.int32).cuda(), 32, 2, 128, 64, window_left=-1,
           q_data_type=torch.bfloat16, kv_data_type=torch.uint8, o_data_type=torch.bfloat16, sm_scale=128 ** -0.5,
           q_len_per_req=T)
    out = torch.empty_like(i["q"])
    sf = (i["k_scale"].view(torch.float8_e4m3fn), i["v_scale"].view(torch.float8_e4m3fn))

    def call():
        w.run(i["q"], (i["k_data"], i["v_data"]), kv_cache_sf=sf, out=out)
        return out
    return call


def ragged(i):
    """Requests cut to very different lengths; unused block-table entries zeroed; keys past each length poisoned."""
    i = dict(i)
    B, MAXP = i["block_tables"].shape
    T = i["q"].shape[0] // B
    sl = i["seq_lens"].long().clone()
    small = [T, T + 1, 64, 65, 4097]
    for b in range(B):
        sl[b] = small[b] if b < len(small) else max(T, int(sl[b]) * (b + 1) // (B + 3) - 5 * b)
    bt = i["block_tables"].clone()
    saved = []
    for b in range(B):
        n = (int(sl[b]) + 63) // 64
        last, off = int(bt[b, n - 1]), int(sl[b]) - (n - 1) * 64
        bt[b, n:] = 0
        for d, s in (("k_data", "k_scale"), ("v_data", "v_scale")):
            saved.append((d, last, i[d][last].clone())); saved.append((s, last, i[s][last].clone()))
            i[d][last, off:] = 0xFF
            i[s][last, off:] = 0x7E
    i["block_tables"], i["seq_lens"] = bt, sl.to(torch.int32)

    def restore():
        for k, p, v in saved:
            i[k][p] = v
    return i, restore


def cases():
    """Yields (name, inputs, timed, restore)."""
    for s, T in TIMED:
        yield f"sample_{s}_T{T}", inm.make_inputs(s, T), True, None
    for s in inm.SAMPLES:
        yield f"sample_{s}_T{SERVER_T}", inm.make_inputs(s, SERVER_T), False, None
    yield "shuffled", inm.make_inputs("L06_s60", 6, seed=5), False, None
    for n in (1, 2, 7):
        j = dict(inm.make_inputs("L06_s60", 6))
        j["q"], j["block_tables"], j["seq_lens"] = j["q"][:n * 6].contiguous(), j["block_tables"][:n].contiguous(), j["seq_lens"][:n].contiguous()
        yield f"first_{n}", j, False, None
    for T in (6, 16, 1):
        j, restore = ragged(inm.make_inputs("L06_s60", T))
        yield f"ragged_T{T}", j, False, restore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", action="store_true")
    ap.add_argument("--impl")
    ap.add_argument("--backend", default="xqa", choices=("xqa", "fa2", "bi"), help="with --stock: which FlashInfer path")
    ap.add_argument("--timed-only", action="store_true", help="only the timed cases (repeat rounds)")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--reps", type=int, default=C.REPS)
    ap.add_argument("--out", default=str(C.ROOT / "out" / "bench" / "mg_attn_decode.jsonl"))
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fout = open(a.out, "a")
    flush = C.flush_buf()
    name = "stock_" + a.backend if a.stock else Path(a.impl[5:]).stem
    model = None if a.stock else C.model_of(a.impl)
    allok = True
    with torch.no_grad():
        for cname, i, timed, restore in cases():
            if (a.only and a.only not in cname) or (a.timed_only and not timed):
                if restore:
                    restore()
                continue
            B = i["block_tables"].shape[0]
            T = i["q"].shape[0] // B
            if a.stock:
                s = cname[7:14] if cname.startswith("sample_") else "L06_s60"
                call = stock_call(i, int(inm.call(s)["max_seq_len"])) if a.backend == "xqa" else paged_call(i, a.backend)
            else:
                keys, args = C.args_for(model, i, inm)
                call = lambda args=args: model(*args)
            out = call().clone()
            torch.cuda.synchronize()
            ok, g = C.grade(out, reference(i), TOL)
            rec = {"impl": name, "round": a.round, "case": cname, "layout": "server pages" if a.stock or keys == inm.KEYS else "dense parts", "B": B, "T": T, "keys": int(i["seq_lens"].sum()), "ok": ok, **g}
            if a.stock and a.backend == "xqa" and cname.startswith("sample_") and T == 16:
                srv = inm.call(cname[7:14])["out"].cuda()
                rec["same_as_server"] = bool((out == srv).all())
                rec["max_abs_vs_server"] = round((out.float() - srv.float()).abs().max().item(), 6)
            rec["repeat_bitwise"] = bool((call() == out).all())
            if not a.stock:
                ok = ok and rec["repeat_bitwise"]
            if timed:
                ts, how = C.time_any(call, flush, a.reps)
                rec.update({**C.spread(ts), "timed_as": how, **floors(i), "samples_us": [round(t, 1) for t in ts]})
            rec["ok"] = ok
            allok &= ok
            C.emit(rec, fout)
            if restore:
                restore()
            del i, out, call
            if not a.stock:
                del args
        if not a.stock and not a.only and not a.timed_only:
            A = inm.make_inputs("L06_s60", 6)
            keys, args = C.args_for(model, A, inm)
            buf = {k: (t.clone() if k in ("q", "block_tables", "seq_lens") else t) for k, t in zip(keys, args)}
            holder = {}

            def call():
                holder["out"] = model(*[buf[k] for k in keys])
            g = C.capture(call)
            Bn, restore = ragged(inm.make_inputs("L06_s60", 6, seed=9))
            for k in ("q", "block_tables", "seq_lens"):
                buf[k].copy_(Bn[k])
            g.replay(); torch.cuda.synchronize()
            ok, gr = C.grade(holder["out"], reference(Bn), TOL)
            restore()
            allok &= ok
            C.emit({"impl": name, "case": "replay_new_data", "ok": ok, **gr}, fout)
    print("ALL PASS" if allok else "FAILED", flush=True)
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
