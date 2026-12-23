# N users at once (unique ~IN-token natural prompts, OUT generated tokens), then staged measurement:
# once every user is decoding, measure W seconds; cancel one user; measure again; ... for each count in STAGES.
# usage: stage_bench.py <port> <model> <users> <in_tokens> <out_tokens> <tag>   env STAGES="51,50,49,48" SETTLE=20 WIN=60 SEED
import asyncio, json, random, re, sys, time, os, glob, urllib.request
import aiohttp
PORT, MODEL, N, IN, OUT, TAG = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
BASE = f"http://127.0.0.1:{PORT}"
STAGES = [int(x) for x in os.environ.get("STAGES", "51,50,49,48").split(",")]
SETTLE, WIN = float(os.environ.get("SETTLE", 20)), float(os.environ.get("WIN", 60))

def metrics():
    t = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode(); d = {"t": time.time()}
    for l in t.splitlines():
        if not l.startswith("vllm:"): continue
        k, v = l.rsplit(" ", 1); name = k.split("{")[0]
        if name in ("vllm:generation_tokens_total", "vllm:prompt_tokens_total", "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total"):
            d[name] = d.get(name, 0.0) + float(v)
        elif name.startswith("vllm:spec_decode") and not name.endswith("_created"):
            pos = re.search(r'position="(\d+)"', k); key = name + (f"[{pos.group(1)}]" if pos else "")
            d[key] = d.get(key, 0.0) + float(v)
    return d

def ntok(text):
    req = urllib.request.Request(BASE + "/tokenize", data=json.dumps({"model": MODEL, "prompt": text}).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())["count"]

DOCS = None
def corpus():
    global DOCS
    if DOCS is None:
        fs = sorted(glob.glob("vllm-src/docs/**/*.md", recursive=True)) + sorted(glob.glob("/usr/lib/python3*/**/*.py", recursive=True))[:3000]
        DOCS = [open(f, errors="ignore").read() for f in fs]; DOCS = [d for d in DOCS if 500 < len(d) < 200000]
    return DOCS

def fit(text, tail):
    lo, hi = 0, len(text)
    if ntok(text + tail) <= IN: raise SystemExit("corpus too short for IN")
    best = None
    while hi - lo > 64:
        mid = (lo + hi) // 2; n = ntok(text[:mid] + tail)
        if n <= IN:
            lo, best = mid, n
            if IN - n <= 300: break
        else: hi = mid
    return text[:lo] + tail, best

def make_prompt(i, rng):  # same construction as longctx_bench.py (natural corpus)
    head = f"Session {i}-{rng.random():.12f}. Below is a bundle of documents and source files.\n\n"
    docs = corpus()[:]; rng.shuffle(docs); text = head; k = 0
    while len(text) < IN * 6.0:
        text += docs[k % len(docs)] + "\n\n"; k += 1
    return fit(text, "\n\nQuestion: explain in detail what the documents above cover, section by section.")

state = {}
async def one(sess, i, prompt):
    body = {"model": MODEL, "max_tokens": OUT, "messages": [{"role": "user", "content": prompt}], "ignore_eos": True, "temperature": 1.0, "top_p": 1.0,
            "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
    st = state[i] = {"t0": time.time(), "t_first": None, "toks": 0, "ev": [], "done": False, "err": None}
    try:
        async with sess.post(BASE + "/v1/chat/completions", json=body) as r:
            if r.status != 200: st["err"] = f"HTTP {r.status}: {(await r.text())[:200]}"
            async for line in r.content:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"): continue
                u = json.loads(line[6:]).get("usage")
                if u and u.get("completion_tokens", 0) > 0:
                    if st["t_first"] is None: st["t_first"] = time.time()
                    st["toks"] = u["completion_tokens"]; st["ev"].append((time.time(), st["toks"]))
    except asyncio.CancelledError:
        st["err"] = "cancelled"; raise
    except Exception as e:
        st["err"] = repr(e)[:200]
    finally:
        st["done"] = True; st["t_end"] = time.time()

async def main():
    seed = os.environ.get("SEED", "51"); corpus()
    from concurrent.futures import ThreadPoolExecutor
    prompts = list(ThreadPoolExecutor(16).map(lambda i: make_prompt(i, random.Random(f"{seed}-{i}")), range(N)))
    print("prompts ready", time.strftime("%T"), "in_tokens min/max", min(n for _, n in prompts), max(n for _, n in prompts), flush=True)
    out = {"tag": TAG, "users": N, "in": IN, "out": OUT, "stages": []}; t0 = time.time(); loop = asyncio.get_running_loop()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as sess:
        tasks = [asyncio.create_task(one(sess, i, p)) for i, (p, _) in enumerate(prompts)]
        last = 0
        while True:  # wait until every user has its first token
            await asyncio.sleep(1)
            nf = sum(1 for s in state.values() if s["t_first"]); bad = [s["err"] for s in state.values() if s["err"]]
            if bad: print("ERROR", bad[:3], flush=True); break
            if any(s["done"] for s in state.values()): print("ERROR a user finished before all were decoding", flush=True); break
            if time.time() - last > 60:
                last = time.time(); print(f"t+{time.time()-t0:6.0f}s first-token users {nf}/{N}", flush=True)
            if nf == N: break
        out["all_decoding_after_s"] = time.time() - t0; out["ttft_s"] = sorted((s["t_first"] or 0) - s["t0"] for s in state.values())
        print("all decoding after", round(out["all_decoding_after_s"]), "s", flush=True)
        alive = list(range(N))
        for n in STAGES:
            while len(alive) > n:
                i = alive.pop(); tasks[i].cancel()
            await asyncio.sleep(SETTLE)
            a = await loop.run_in_executor(None, metrics); ta = {i: state[i]["toks"] for i in alive}
            await asyncio.sleep(WIN)
            b = await loop.run_in_executor(None, metrics); tb = {i: state[i]["toks"] for i in alive}
            dt = b["t"] - a["t"]; d = {k: b[k] - a.get(k, 0.0) for k in b if k.startswith("vllm:spec_decode")}
            drafts = d.get("vllm:spec_decode_num_drafts_total", 0.0); per = sorted((tb[i] - ta[i]) / dt for i in alive)
            gaps, tpot = [], []          # inside the window: time between a user's streamed chunks; time per token
            for i in alive:
                w = [(t, k) for t, k in state[i]["ev"] if a["t"] <= t <= b["t"]]
                gaps += [(y[0] - x[0]) * 1e3 for x, y in zip(w, w[1:])]
                if len(w) > 1 and w[-1][1] > w[0][1]: tpot.append((w[-1][0] - w[0][0]) * 1e3 / (w[-1][1] - w[0][1]))
            gaps.sort(); tpot.sort(); pq = lambda v, q: round(v[min(len(v) - 1, int(q * len(v)))], 2) if v else None
            rec = {"users": n, "tpot_ms_p50_p90_p99": [pq(tpot, .5), pq(tpot, .9), pq(tpot, .99)],
                   "chunk_gap_ms_p50_p90_p99": [pq(gaps, .5), pq(gaps, .9), pq(gaps, .99)], "chunks": len(gaps), "running": b.get("vllm:num_requests_running"), "waiting": b.get("vllm:num_requests_waiting"), "window_s": dt,
                   "gen_tok_s": (b["vllm:generation_tokens_total"] - a["vllm:generation_tokens_total"]) / dt,
                   "per_user_tok_s_min_med_max": [per[0], per[len(per) // 2], per[-1]] if per else None,
                   "drafts_per_s": drafts / dt, "draft_tokens_per_draft": d.get("vllm:spec_decode_num_draft_tokens_total", 0.0) / drafts if drafts else None,
                   "accepted_per_draft": d.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) / drafts if drafts else None,
                   "step_ms_est": 1000 * n / drafts * dt if drafts else None,
                   "accept_by_pos": [round(d[k] / drafts, 3) for k in sorted((k for k in d if "[" in k), key=lambda k: int(k.split("[")[1][:-1]))] if drafts else None,
                   "kv_usage": b.get("vllm:kv_cache_usage_perc"), "preemptions": b.get("vllm:num_preemptions_total"),
                   "finished_users": sum(1 for i in alive if state[i]["done"])}
            out["stages"].append(rec); print(json.dumps(rec), flush=True); json.dump(out, open(f"results/{TAG}.json", "w"), indent=1)
        for t in tasks: t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    print("done", time.strftime("%T"), flush=True)
asyncio.run(main())
