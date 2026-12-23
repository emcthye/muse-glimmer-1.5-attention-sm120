"""vLLM general plugin: record real Muse Glimmer 1.5 calls for the muse_* operators' inputs.

Two hooks, both on the target model's long-context (full attention) layers:
  dec  FlashInfer XQA decode (`xqa_batch_decode_with_kv_cache`) on a 4-bit (NVFP4) KV cache. For the layers in
       MG_DUMP_LAYERS (order of first appearance among the full-attention layers, default 0,6,12) the call of the
       MG_DUMP_DEC_STEPS-th qualifying step (one step per layer, default 30,60,90; qualifying = MG_DUMP_DEC_BATCH
       requests, default 51) goes to MG_DUMP/dec/L<idx>-s<step>.pt: query, block table, lengths, mask, scales, the
       kernel's answer, and the layer's whole KV cache (K/V data + block scales) as stored.
  pre  FlashInfer FA2 paged prefill (`BatchPrefillWithPagedKVCacheWrapper.plan/run`) on the same layers: the first
       single-request full-chunk call (MG_DUMP_PRE_ROWS query rows, default 2048) at or past each depth in
       MG_DUMP_PRE_DEPTHS (default 2048,64000,128000,188000) goes to MG_DUMP/pre/L<idx>-d<depth>.pt: query, plan
       arguments, scales, the answer, and that request's KV pages gathered in logical order.
Recording starts only once MG_DUMP/GO exists. Run with --enforce-eager so every call goes through Python.
Without MG_DUMP it does nothing.
"""
import os

_done = False


def register():
    global _done
    out_dir = os.environ.get("MG_DUMP")
    if _done or not out_dir:
        return
    _done = True
    import inspect
    import torch
    from vllm.logger import init_logger
    import vllm.v1.attention.backends.flashinfer as fib
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper as PW

    log = init_logger("vllm.mg_dump")
    go = os.path.join(out_dir, "GO")
    for d in ("dec", "pre"):
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)
    env = os.environ.get
    ints = lambda name, dflt: [int(x) for x in env(name, dflt).split(",") if x != ""]
    layers = ints("MG_DUMP_LAYERS", "0,6,12")
    dec_steps = ints("MG_DUMP_DEC_STEPS", "30,60,90")
    dec_batch = int(env("MG_DUMP_DEC_BATCH", "51"))
    pre_depths = ints("MG_DUMP_PRE_DEPTHS", "2048,64000,128000,188000")
    pre_rows = int(env("MG_DUMP_PRE_ROWS", "2048"))
    qheads = int(env("MG_DUMP_QHEADS", "32"))
    kvheads = int(env("MG_DUMP_KVHEADS", "2"))
    c = lambda t: t.detach().contiguous().cpu() if isinstance(t, torch.Tensor) else t
    on = lambda: os.path.exists(go) and not torch.cuda.is_current_stream_capturing()

    lay = {}          # K data pointer of a full-attention NVFP4 layer of the target model -> index

    def layer_of(kv, sf, n_kv_heads):
        if sf is None or not isinstance(kv, (tuple, list)) or n_kv_heads != kvheads:
            return None
        p = kv[0].data_ptr()
        if p not in lay:
            lay[p] = len(lay)
            log.info("mg_dump: full-attention layer %d: K %s %s scale %s", lay[p], tuple(kv[0].shape),
                     kv[0].dtype, tuple(sf[0].shape))
        return lay[p]

    # ---- decode (XQA)
    orig_xqa = fib.flashinfer_xqa_batch_decode_with_kv_cache
    dstep = {}        # layer -> qualifying steps seen
    ddone = set()

    def xqa_w(*a, **k):
        if a or not on():
            return orig_xqa(*a, **k)
        kv, sf, q = k.get("kv_cache"), k.get("kv_cache_sf"), k.get("query")
        if q is None or q.shape[1] != qheads or k.get("window_left", -1) >= 0:
            return orig_xqa(*a, **k)
        hnd = k.get("kv_layout") == "HND"
        li = layer_of(kv, sf, kv[0].shape[1 if hnd else 2]) if isinstance(kv, (tuple, list)) else None
        if li is None or k["block_tables"].shape[0] != dec_batch:
            return orig_xqa(*a, **k)
        n = dstep.get(li, 0)
        dstep[li] = n + 1
        r = orig_xqa(*a, **k)
        if li in layers and li not in ddone and n == dec_steps[layers.index(li) % len(dec_steps)]:
            ddone.add(li)
            name = os.path.join(out_dir, "dec", f"L{li:02d}-s{n}.pt")
            rec = {kk: c(k.get(kk)) for kk in ("query", "block_tables", "seq_lens", "mask", "q_cu_seq_lens", "sinks")}
            rec.update({kk: (float(k[kk]) if not isinstance(k.get(kk), torch.Tensor) else c(k[kk]))
                        for kk in ("bmm1_scale", "bmm2_scale") if kk in k})
            rec.update(layer=li, step=n, max_seq_len=int(k["max_seq_len"]), window_left=int(k.get("window_left", -1)),
                       kv_layout=k.get("kv_layout"), q_len_per_req=k.get("q_len_per_req"), out=c(k.get("out")),
                       k_data=c(kv[0]), v_data=c(kv[1]), k_scale=c(sf[0].view(torch.uint8)),
                       v_scale=c(sf[1].view(torch.uint8)))
            torch.save(rec, name)
            log.info("mg_dump: dec layer %d step %d q %s reqs %d max_seq_len %d q_len_per_req %s -> %s", li, n,
                     tuple(k["query"].shape), k["block_tables"].shape[0], rec["max_seq_len"], rec["q_len_per_req"], name)
        return r

    fib.flashinfer_xqa_batch_decode_with_kv_cache = xqa_w

    # ---- prefill (FA2 paged)
    p_plan, p_run = PW.plan, PW.run
    plan_sig = inspect.signature(p_plan)
    plock = {}        # depth -> kv length (tokens) of the step it locked onto
    pdone = set()

    def plan_w(self, *a, **k):
        self._mgd = None
        if on():
            try:
                b = plan_sig.bind(self, *a, **k).arguments
                ip = b["qo_indptr"]
                if ip.numel() == 2 and int(ip[1]) - int(ip[0]) == pre_rows and b.get("num_kv_heads") == kvheads \
                        and b.get("window_left", -1) < 0:
                    npg = int(b["paged_kv_indptr"][1])
                    kvlen = (npg - 1) * int(b["page_size"]) + int(b["paged_kv_last_page_len"][0])
                    self._mgd = {"kv_len": kvlen, "plan": {kk: (c(v).clone() if isinstance(v, torch.Tensor) else
                                 (str(v) if isinstance(v, torch.dtype) else v)) for kk, v in b.items() if kk != "self"}}
            except Exception as e:  # recording must never break serving
                log.warning("mg_dump: plan hook skipped: %r", e)
        return p_plan(self, *a, **k)

    def run_w(self, q, paged_kv_cache, *a, **k):
        r = p_run(self, q, paged_kv_cache, *a, **k)
        m = getattr(self, "_mgd", None)
        sf = k.get("kv_cache_sf")
        if m is None or sf is None or not on() or q.shape[1] != qheads:
            return r
        try:
            li = layer_of(paged_kv_cache, sf, kvheads)
            if li not in layers:
                return r
            L = m["kv_len"]
            for d in pre_depths:
                if d not in plock and L >= d and L not in plock.values():
                    plock[d] = L
                if plock.get(d) == L and (li, d) not in pdone:
                    pdone.add((li, d))
                    idx = m["plan"]["paged_kv_indices"][: int(m["plan"]["paged_kv_indptr"][1])].to(q.device).long()
                    name = os.path.join(out_dir, "pre", f"L{li:02d}-d{d}.pt")
                    out = k.get("out") if k.get("out") is not None else r
                    sc = lambda v: float(v) if v is not None and not isinstance(v, torch.Tensor) else c(v)
                    torch.save({"layer": li, "depth": d, "kv_len": L, "q": c(q), "out": c(out[: q.shape[0]]),
                                "q_scale": sc(k.get("q_scale")), "k_scale_f": sc(k.get("k_scale")),
                                "v_scale_f": sc(k.get("v_scale")), "plan": m["plan"],
                                "k_data": c(paged_kv_cache[0][idx]), "v_data": c(paged_kv_cache[1][idx]),
                                "k_scale": c(sf[0][idx].view(torch.uint8)), "v_scale": c(sf[1][idx].view(torch.uint8)),
                                "cache_shape": tuple(paged_kv_cache[0].shape)}, name)
                    log.info("mg_dump: pre layer %d depth %d kv_len %d q %s pages %d -> %s", li, d, L, tuple(q.shape),
                             idx.numel(), name)
                    break
        except Exception as e:
            log.warning("mg_dump: run hook skipped: %r", e)
        return r

    PW.plan, PW.run = plan_w, run_w

    log.info("mg_dump: layers %s, decode steps %s at %d requests, prefill depths %s (%d rows) -> %s "
             "once %s exists", layers, dec_steps, dec_batch, pre_depths, pre_rows,
             out_dir, go)
