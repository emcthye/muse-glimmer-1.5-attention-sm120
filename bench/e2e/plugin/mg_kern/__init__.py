"""vLLM general plugin: Muse Glimmer 1.5's long-context (full attention, NVFP4 KV) layers on kernel files.

Every end-to-end arm loads this plugin, the baseline included, so the arms differ only in which kernel runs:
  MG_KERN_DECODE   = stock | <kernel.py>   operator muse_attn_decode  (bench/op/muse_attn_decode): the server's
                     FlashInfer XQA call `xqa_batch_decode_with_kv_cache`
  MG_KERN_PREFILL  = stock | <kernel.py>   operator muse_attn_prefill (bench/op/muse_attn_prefill): the server's
                     FlashInfer FA2 paged prefill `BatchPrefillWithPagedKVCacheWrapper.plan/run`
A kernel file gives Model().forward(q, kv_pages, block table(s), lengths) and returns the [rows, 32, 128] bf16 output.
kv_pages is the server's own KV page buffer [pages, 18432] uint8 (one page = K data, K scales, V data, V scales back to
back), handed over in place and read through the server's own block tables: no copy, no repack, no second cache.

A call goes to the kernel only inside the operator's contract: 32 query heads x 128, 2 KV heads, NHD pages of 64
tokens, no sliding window, no sinks, score scale 128 ** -0.5, value scale 1. Decode: any number of requests, any
tokens per request (the causal draft block). Prefill: causal, each request of the batch is one kernel call (its query
rows, its page list, its length). Anything else (the sliding-window layers, the drafter's own layers, other models)
goes to the stock kernel untouched. With a kernel on the prefill route the stock plan() is not run unless a call
falls back (it is run lazily then), so the kernel arm does not pay for a plan it does not use.

MG_KERN_VERIFY=<file> (use with --enforce-eager): on the first 2 calls of each (route, layer) and every 200th after
(MG_KERN_VERIFY_EVERY=<n> for every n-th),
the stock kernel is run as well and the relative L2 difference, worst absolute difference and both kernels' output
norms are appended to <file> as JSON lines. Slow; never on in a timed run.
MG_KERN_TIME=<file> (use with --enforce-eager): every routed call is timed with a device synchronise before and
after; per (route, kernel, rows) the count and total are rewritten to <file> every 500 calls. Changes the step time;
use it for the per-part shares only.
Every decision is logged once per (route, reason) at INFO through vLLM logger "vllm.mg_kern". Without MG_KERN_DECODE
and MG_KERN_PREFILL the plugin does nothing.
"""
import importlib.util
import os

_done = False
QH, D, KVH, PAGE = 32, 128, 2, 64
SM = 128 ** -0.5


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Model().cuda().eval()


def register():
    global _done
    dsel, psel = os.environ.get("MG_KERN_DECODE"), os.environ.get("MG_KERN_PREFILL")
    if _done or not (dsel or psel):
        return
    _done = True
    import inspect
    import json
    import time
    import torch
    from vllm.logger import init_logger
    import vllm.v1.attention.backends.flashinfer as fib
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper as PW

    log = init_logger("vllm.mg_kern")
    dsel, psel = dsel or "stock", psel or "stock"
    verify, timef = os.environ.get("MG_KERN_VERIFY"), os.environ.get("MG_KERN_TIME")
    every = int(os.environ.get("MG_KERN_VERIFY_EVERY", "200"))
    kern = {}                 # route -> Model, loaded at the first routed call (the device exists by then)
    said, lay, vcount, tsum = set(), {}, {}, {}
    ncall = [0]
    u8 = torch.uint8

    def say(route, why):
        if (route, why) not in said:
            said.add((route, why))
            log.info("mg_kern: %s: %s", route, why)

    def model(route, path):
        if route not in kern:
            kern[route] = _load(path, "mg_kern_" + route)
            log.info("mg_kern: %s kernel loaded from %s", route, path)
        return kern[route]

    def layer_of(kv):
        p = kv[0].data_ptr()
        if p not in lay:
            lay[p] = len(lay)
        return lay[p]

    def sample(route, li):
        if not verify or torch.cuda.is_current_stream_capturing():
            return False
        c = vcount[(route, li)] = vcount.get((route, li), 0) + 1
        return c <= 2 or c % every == 0

    def compare(route, li, rows, got, want, extra):
        g, w = got.float(), want.float()
        rec = {"route": route, "layer": li, "rows": rows, "call": vcount[(route, li)],
               "rel_l2": ((g - w).norm() / w.norm().clamp_min(1e-30)).item(), "max_abs": (g - w).abs().max().item(),
               "norm_kernel": g.norm().item(), "norm_stock": w.norm().item(), "finite": bool(torch.isfinite(g).all())}
        rec.update(extra)
        with open(verify, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def timed(route, name, rows, fn):
        if not timef or torch.cuda.is_current_stream_capturing():
            return fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        k = f"{route}|{name}|{rows}"
        c = tsum.setdefault(k, [0, 0.0])
        c[0] += 1
        c[1] += time.perf_counter() - t
        ncall[0] += 1
        if ncall[0] % 500 == 0:
            with open(timef + ".tmp", "w") as f:
                json.dump({k: {"calls": v[0], "ms_total": round(v[1] * 1e3, 3), "us_per_call": round(v[1] / v[0] * 1e6, 1)}
                           for k, v in sorted(tsum.items())}, f, indent=1)
            os.replace(timef + ".tmp", timef)
        return r

    dbg, dcount = os.environ.get("MG_KERN_DEBUG"), {}

    def debug(route, **kw):
        # MG_KERN_DEBUG=<n>: describe the first n routed calls of each route and synchronise after each (eager only)
        if not dbg or torch.cuda.is_current_stream_capturing():
            return False
        c = dcount[route] = dcount.get(route, 0) + 1
        if c > int(dbg):
            return False

        def d(v):
            if isinstance(v, torch.Tensor):
                r = f"{tuple(v.shape)} {v.dtype} contiguous={v.is_contiguous()} {v.device}"
                if v.dtype in (torch.int32, torch.int64) and v.numel():
                    r += f" min={int(v.min())} max={int(v.max())}"
                    if v.numel() <= 8:
                        r += f" values={v.tolist()}"
                return r
            return repr(v)
        log.info("mg_kern debug %s #%d: %s", route, c, "; ".join(f"{k}={d(v)}" for k, v in kw.items()))
        return True

    def pages_of(kd, ks, vd, vs):
        """The server's page buffer [pages, 18432] behind the four NVFP4 views (no copy), or None if the cache is not
        laid out as bench/op/muse_attn_*/input.py describes (one page = K data, K scales, V data, V scales, dense)."""
        b = kd.data_ptr()
        if (kd.stride() != (18432, 128, 64, 1) or vd.stride() != (18432, 128, 64, 1)
                or ks.stride() != (18432, 16, 8, 1) or vs.stride() != (18432, 16, 8, 1)
                or (ks.data_ptr() - b, vd.data_ptr() - b, vs.data_ptr() - b) != (8192, 9216, 17408)):
            return None
        return kd.as_strided((kd.shape[0], 18432), (18432, 1))

    def is_sm(v):
        return not isinstance(v, torch.Tensor) and v is not None and abs(float(v) - SM) < 1e-9

    def is_one(v):
        return v is None or (not isinstance(v, torch.Tensor) and float(v) == 1.0)

    # ---- decode (XQA)
    orig_xqa = fib.flashinfer_xqa_batch_decode_with_kv_cache

    def in_decode_contract(k):
        kv, sf, q = k.get("kv_cache"), k.get("kv_cache_sf"), k.get("query")
        if sf is None or not isinstance(kv, (tuple, list)) or q is None or q.dim() != 3:
            return "not an NVFP4 KV call"
        if q.shape[1] != QH or q.shape[2] != D or q.dtype != torch.bfloat16:
            return f"query {tuple(q.shape)} {q.dtype}"
        if k.get("kv_layout") != "NHD" or tuple(kv[0].shape[1:]) != (PAGE, KVH, D // 2):
            return f"KV layout {k.get('kv_layout')} {tuple(kv[0].shape)}"
        if k.get("window_left", -1) >= 0:
            return "sliding window"
        if k.get("sinks") is not None or k.get("q_cu_seq_lens") is not None:
            return "sinks or ragged query lengths"
        if not is_sm(k.get("bmm1_scale")) or not is_one(k.get("bmm2_scale")):
            return f"scales {k.get('bmm1_scale')} {k.get('bmm2_scale')}"
        T, B = k.get("q_len_per_req") or 1, k["block_tables"].shape[0]
        if q.shape[0] != B * T:
            return f"rows {q.shape[0]} != {B} requests x {T}"
        return None

    def xqa_w(*a, **k):
        if a:
            return orig_xqa(*a, **k)
        why = in_decode_contract(k)
        if why is not None:
            say("decode", "stock kernel: " + why)
            return orig_xqa(**k)
        rows = k["query"].shape[0]
        if dsel == "stock":
            say("decode", f"stock kernel (MG_KERN_DECODE=stock), first seen with {rows} rows")
            return timed("decode", "stock", rows, lambda: orig_xqa(**k))
        kv, sf = k["kv_cache"], k["kv_cache_sf"]
        pages = pages_of(kv[0].view(u8), sf[0].view(u8), kv[1].view(u8), sf[1].view(u8))
        if pages is None:
            say("decode", f"stock kernel: KV page layout {kv[0].stride()} {sf[0].stride()}")
            return orig_xqa(**k)
        m = model("decode", dsel)
        say("decode", f"kernel {dsel}: {k['block_tables'].shape[0]} requests x {k.get('q_len_per_req') or 1} tokens, "
                      f"cache {tuple(kv[0].shape)} {kv[0].dtype}, scales {sf[0].dtype}, block table "
                      f"{k['block_tables'].dtype}, lengths {k['seq_lens'].dtype}, "
                      f"capturing {torch.cuda.is_current_stream_capturing()}")
        bt, sl = k["block_tables"], k["seq_lens"]
        if bt.dtype != torch.int32:
            bt = bt.to(torch.int32)
        if sl.dtype != torch.int32:
            sl = sl.to(torch.int32)

        def run():
            d = debug("decode", query=k["query"], kv=kv[0], sf=sf[0], pages=pages, block_tables=bt, seq_lens=sl, out=k["out"],
                      q_len_per_req=k.get("q_len_per_req"),
                      other={x: (tuple(v.shape) if isinstance(v, torch.Tensor) else v) for x, v in k.items()
                             if x not in ("query", "kv_cache", "kv_cache_sf", "block_tables", "seq_lens", "out")})
            if d:
                torch.cuda.synchronize()
            o = m(k["query"], pages, bt, sl)
            if d:
                torch.cuda.synchronize()
                log.info("mg_kern debug decode: kernel returned %s %s", tuple(o.shape), o.dtype)
            k["out"].copy_(o)
            return None
        li = layer_of(kv)
        if sample("decode", li):
            want = torch.empty_like(k["out"])
            orig_xqa(**{**k, "out": want})
            run()
            compare("decode", li, rows, k["out"], want, {"requests": bt.shape[0]})
            return None
        return timed("decode", "kernel", rows, run)

    fib.flashinfer_xqa_batch_decode_with_kv_cache = xqa_w

    # ---- prefill (FA2 paged)
    p_plan, p_run = PW.plan, PW.run
    plan_sig = inspect.signature(p_plan)

    def in_prefill_contract(b):
        if b.get("num_qo_heads") != QH or b.get("num_kv_heads") != KVH or b.get("head_dim_qk") != D:
            return f"heads {b.get('num_qo_heads')}/{b.get('num_kv_heads')} x {b.get('head_dim_qk')}"
        if b.get("page_size") != PAGE or not b.get("causal") or b.get("window_left", -1) >= 0:
            return f"page {b.get('page_size')} causal {b.get('causal')} window {b.get('window_left')}"
        if not is_sm(b.get("sm_scale")) or b.get("logits_soft_cap"):
            return f"scale {b.get('sm_scale')} soft cap {b.get('logits_soft_cap')}"
        if b.get("kv_data_type") not in (u8, "uint8") or b.get("q_data_type") not in (torch.bfloat16, "bfloat16"):
            return f"types q {b.get('q_data_type')} kv {b.get('kv_data_type')}"
        return None

    def plan_w(self, *a, **k):
        self._mgk, self._mgk_plan = None, None
        try:
            b = plan_sig.bind(self, *a, **k).arguments
            why = in_prefill_contract(b)
        except Exception as e:  # noqa: BLE001
            b, why = None, f"plan arguments not understood: {e!r}"
        if why is not None:
            say("prefill", "stock kernel: " + why)
            return p_plan(self, *a, **k)
        qo, ip = b["qo_indptr"].tolist(), b["paged_kv_indptr"].tolist()
        last = b["paged_kv_last_page_len"].tolist()
        self._mgk = {"qo": qo, "ip": ip, "idx": b["paged_kv_indices"],
                     "kv_len": [(ip[i + 1] - ip[i] - 1) * PAGE + last[i] for i in range(len(qo) - 1)]}
        if psel == "stock":
            return p_plan(self, *a, **k)
        self._mgk_plan = (a, k)       # the stock plan runs only if a call falls back
        # the server checks these four on the wrapper after plan(); set them as the stock plan would
        self._causal, self._window_left = b.get("causal"), b.get("window_left", -1)
        self._sm_scale, self._logits_soft_cap = b.get("sm_scale"), b.get("logits_soft_cap") or 0.0
        return None

    def stock_run(self, q, kvc, a, k):
        if self._mgk_plan is not None:
            pa, pk = self._mgk_plan
            self._mgk_plan = None
            p_plan(self, *pa, **pk)
        return p_run(self, q, kvc, *a, **k)

    def run_w(self, q, paged_kv_cache, *a, **k):
        m = getattr(self, "_mgk", None)
        if m is None:
            return p_run(self, q, paged_kv_cache, *a, **k)
        sf = k.get("kv_cache_sf")
        why = None
        if a or sf is None or not isinstance(paged_kv_cache, (tuple, list)):
            why = "not an NVFP4 KV call"
        elif q.dim() != 3 or q.shape[1] != QH or q.shape[0] != m["qo"][-1] or q.dtype != torch.bfloat16:
            why = f"query {tuple(q.shape)} {q.dtype} for {m['qo'][-1]} planned rows"
        elif tuple(paged_kv_cache[0].shape[1:]) != (PAGE, KVH, D // 2):
            why = f"KV {tuple(paged_kv_cache[0].shape)}"
        elif not (is_one(k.get("q_scale")) and is_one(k.get("k_scale")) and is_one(k.get("v_scale"))):
            why = f"scales {k.get('q_scale')} {k.get('k_scale')} {k.get('v_scale')}"
        if why is not None:
            say("prefill", "stock kernel: " + why)
            return stock_run(self, q, paged_kv_cache, a, k)
        rows, nreq = q.shape[0], len(m["kv_len"])
        if psel == "stock":
            say("prefill", f"stock kernel (MG_KERN_PREFILL=stock), first seen with {rows} rows in {nreq} request(s)")
            return timed("prefill", "stock", rows, lambda: p_run(self, q, paged_kv_cache, **k))
        pages = pages_of(paged_kv_cache[0].view(u8), sf[0].view(u8), paged_kv_cache[1].view(u8), sf[1].view(u8))
        if pages is None:
            say("prefill", f"stock kernel: KV page layout {paged_kv_cache[0].stride()} {sf[0].stride()}")
            return stock_run(self, q, paged_kv_cache, a, k)
        mod = model("prefill", psel)
        say("prefill", f"kernel {psel}: {rows} rows in {nreq} request(s), depth {max(m['kv_len'])}, cache "
                       f"{tuple(paged_kv_cache[0].shape)} {paged_kv_cache[0].dtype}, scales {sf[0].dtype}")
        out = k.get("out")
        idx = m["idx"].to(device=q.device, dtype=torch.int32)
        lens = torch.tensor(m["kv_len"], dtype=torch.int32, device=q.device)

        def run():
            res = out if out is not None else torch.empty_like(q)
            d = debug("prefill", q=q, kv=paged_kv_cache[0], sf=sf[0], pages=pages, indices=idx, lens=lens, qo=m["qo"][:6],
                      indptr=m["ip"][:6], out=out, other={x: (tuple(v.shape) if isinstance(v, torch.Tensor) else v)
                                                          for x, v in k.items() if x not in ("kv_cache_sf", "out")})
            if d:
                torch.cuda.synchronize()
            for i in range(nreq):
                r0, r1 = m["qo"][i], m["qo"][i + 1]
                if r1 > r0:
                    res[r0:r1].copy_(mod(q[r0:r1], pages, idx[m["ip"][i]:m["ip"][i + 1]], lens[i:i + 1]))
                    if d:
                        torch.cuda.synchronize()
            if d:
                log.info("mg_kern debug prefill: %d request(s) done", nreq)
            return res
        li = layer_of(paged_kv_cache)
        if sample("prefill", li):
            want = stock_run(self, q, paged_kv_cache, a, {**k, "out": torch.empty_like(q)})
            res = run()
            compare("prefill", li, rows, res[:rows], want[:rows], {"requests": nreq, "depth": max(m["kv_len"])})
            return res
        return timed("prefill", "kernel", rows, run)

    PW.plan, PW.run = plan_w, run_w

    log.info("mg_kern: decode = %s, prefill = %s%s%s", dsel, psel, f", verify -> {verify}" if verify else "",
             f", timing -> {timef}" if timef else "")
