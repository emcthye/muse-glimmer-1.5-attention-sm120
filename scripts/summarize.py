#!/usr/bin/env python3
"""Write summary.md beside the raw results: results/kernel-bench (from its .jsonl files), results/flashinfer-bench
(from the tool's logs and project-bench.jsonl), results/server and results/quality (from their .json files) and
results/profiles (from counters.jsonl). usage: python3 scripts/summarize.py [results folder]"""
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results"
STOCK = {"dec": "stock-xqa@078", "pre": "stock-fa2@078"}
ORDER = {"dec": ["stock-xqa@078", "stock-xqa@077", "stock-fa2@078", *(f"A{i}" for i in range(14))],
         "pre": ["stock-fa2@078", "stock-fa2@077", *(f"P{i}" for i in range(7)), *(f"Q{i}" for i in range(1, 6))]}
CASES = {"dec": [(f"sample_{s}_T{t}", f"layer {int(s[1:3])}, T = {t}") for t in (6, 8, 4) for s in ("L06_s60", "L00_s30", "L12_s90")],
         "pre": [(f"sample_L{l}_d{d}", f"layer {int(l)}, {d} keys") for d in ("188K", "128K", "64K", "2K") for l in ("06", "00", "12")]}
TITLE = {"dec": "Decode attention, 51 requests, T tokens per request", "pre": "Prefill attention, one chunk of 2,048 tokens"}


def kernel(folder):
    """rows[op][clock][impl][case] = list of (median, p10, p90, round); one entry per round."""
    rows, checks = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))), {}
    for f in sorted(folder.glob("*.r*.jsonl")):
        name, rnd = f.name[:-6].rsplit(".r", 1)
        op, impl = name.split("-", 1)
        rs = [json.loads(x) for x in f.open()]
        if rnd == "1":
            checks[op, impl] = (sum(r["ok"] for r in rs), len(rs), max((r["rel_l2"] for r in rs if r["case"].startswith("sample")), default=math.nan))
        for r in rs:
            if r.get("us"):
                rows[op]["default" if rnd.startswith("default") else "locked"][impl][r["case"]].append((r["us"], r["us_p10"], r["us_p90"], rnd))
                rows[op]["floor"][r["case"]]["x"] = [(r["floor_mem_us"], r["floor_math_bf16_us"], r.get("floor_math_fp8_us"))]
    L = ["# Kernel Bench", "", "Median time per call in µs, with the 10th and 90th percentiles in brackets. Each round takes 20 samples. When a kernel ran in several "
         "rounds, the cell shows the median of the round medians and the widest percentiles. Made by `scripts/summarize.py` from the `.jsonl` files here.", ""]
    for op in ("dec", "pre"):
        for clock in ("locked", "default"):
            R = rows[op][clock]
            impls = [i for i in ORDER[op] if i in R]
            cases = [(c, n) for c, n in CASES[op] if any(c in R[i] for i in impls)]
            if not cases:
                continue
            L += [f"## {TITLE[op]}, " + ("SM clock locked at 2,250 MHz" if clock == "locked" else "no clock lock"), "",
                  "| Kernel | Rounds | " + " | ".join(n for _, n in cases) + " |", "|---|---|" + "---|" * len(cases)]
            for i in impls:
                cell = []
                for c, _ in cases:
                    v = R[i].get(c)
                    cell.append(f"{st.median(x[0] for x in v):,.1f} ({min(x[1] for x in v):,.1f}–{max(x[2] for x in v):,.1f})" if v else "")
                L.append(f"| {i} | {max(len(v) for v in R[i].values())} | " + " | ".join(cell) + " |")
            if clock == "locked":
                fl = rows[op]["floor"]
                for k, n in ((0, "Floor: memory"), (1, "Floor: BF16 math"), (2, "Floor: 8-bit math")):
                    if all(fl[c]["x"][0][k] for c, _ in cases):
                        L.append(f"| {n} | | " + " | ".join(f"{fl[c]['x'][0][k]:,.1f}" for c, _ in cases) + " |")
            L.append("")
    L += ["## Correctness", "", "| Kernel | Cases passed | Largest relative L2 error on the recorded inputs |", "|---|---|---|"]
    L += [f"| {op}-{i} | {checks[op, i][0]} of {checks[op, i][1]} | {checks[op, i][2]:.6f} |" for op in ("dec", "pre") for i in ORDER[op] if (op, i) in checks]
    if (folder / "fa2-tune.jsonl").exists():
        T = [json.loads(x) for x in (folder / "fa2-tune.jsonl").open()]
        cs = list(dict.fromkeys(r["case"] for r in T))
        L += ["", "## Tuning FA2 For Decode", "", "FA2 splits a long request over several blocks. Median time in µs per split setting; the split size is in pages of 64 tokens.", "",
              "| Setting | " + " | ".join(f"layer {int(c[1:3])}, T = {c.split('_T')[1]}" for c in cs) + " |", "|---|" + "---|" * len(cs)]
        L += [f"| {n} | " + " | ".join(f"{next(r['us'] for r in T if r['case'] == c and r['setting'] == n):,.1f}" for c in cs) + " |" for n in dict.fromkeys(r["setting"] for r in T)]
    (folder / "summary.md").write_text("\n".join(L) + "\n")


def adds_up(bench, arm):
    """The savings per call in the kernel bench, summed over the server's calls, beside the savings the server shows."""
    us = {(k, r["case"]): r["us"] for k in ("dec-stock-xqa@078", "dec-A13", "pre-stock-fa2@078", "pre-Q5") for r in map(json.loads, (bench / f"{k}.rdefault0.jsonl").open()) if r.get("us")}
    step = 13 * (us["dec-stock-xqa@078", "sample_L06_s60_T6"] - us["dec-A13", "sample_L06_s60_T6"]) / 1e3
    D = [(k * 1024, d) for k, d in ((2, "2K"), (64, "64K"), (128, "128K"), (184, "188K"))]

    def call(k, n):                                                          # µs of one chunk whose last token is key n: a straight line between the timed depths
        P = [(x, us[k, f"sample_L06_d{d}"]) for x, d in D]
        (x0, y0), (x1, y1) = next((q for q in zip(P, P[1:]) if n <= q[1][0]), (P[-2], P[-1]))
        return y0 + (y1 - y0) * (n - x0) / (x1 - x0)
    pre = {k: 13 * sum(call(k, min(n + 2048, 190000)) for n in range(0, 190000, 2048)) / 1e6 for k in ("pre-stock-fa2@078", "pre-Q5")}
    s, a, b = arm["stock-stock"], arm["A13-stock"], arm["A13-Q5"]
    return ["", "## Do The Numbers Add Up?", "", "The model has 13 of these layers. The predictions use the kernel bench without the clock lock, because the server has none.", "",
            "| Saving | Predicted from the kernel bench | Measured in the server |", "|---|---|---|",
            f"| A13, per decode step | {step:.1f} ms | {s['step_ms_est'] - a['step_ms_est']:.1f} ms |",
            f"| Q5, until all 51 users are decoding | {51 * (pre['pre-stock-fa2@078'] - pre['pre-Q5']):.0f} s | {a['fill'] - b['fill']:.0f} s |", "",
            f"For Q5, a prompt of 190,000 tokens is 93 chunks. Reading between the four timed context lengths gives {pre['pre-stock-fa2@078']:.1f} s of attention per prompt with the stock kernel and {pre['pre-Q5']:.1f} s with Q5."]


def server(folder):
    arms = defaultdict(list)
    for f in sorted(folder.glob("rel-*.json")):
        d = json.loads(f.read_text())
        w = d["stages"]
        q = sorted(d["ttft_s"])
        arms[f.stem.rsplit("-r", 1)[0][4:]].append({
            "run": f.stem, "fill": d["all_decoding_after_s"], "ttft50": st.median(q), "ttft99": q[min(len(q) - 1, math.ceil(.99 * len(q)) - 1)],
            **{k: st.mean(x[k] for x in w) for k in w[0] if isinstance(w[0][k], (int, float)) and all(isinstance(x.get(k), (int, float)) for x in w)},
            **{f"{k[:-15]}_{p}": st.mean(x[k][j] for x in w) for k in ("tpot_ms_p50_p90_p99", "chunk_gap_ms_p50_p90_p99") for j, p in enumerate(("p50", "p90", "p99"))}})
    keys = [k for k in next(iter(arms.values()))[0] if k != "run"]
    L = ["# Server Runs", "", "Each cell is the median over the runs of an arm, with the lowest and highest run in brackets. A run's value is the mean of its three measuring windows. "
         "An arm's name gives its decode kernel, then its prefill kernel; `d15` is stock with vLLM's default of 15 draft tokens instead of 5. Made by `scripts/summarize.py` from the `.json` files here.", "", "| Measure | " + " | ".join(f"{a} ({len(r)} run{'s' if len(r) > 1 else ''})" for a, r in arms.items()) + " |", "|---|" + "---|" * len(arms)]
    for k in keys:
        L.append(f"| {k} | " + " | ".join((lambda v: f"{st.median(v):,.2f}" + (f" ({min(v):,.2f}–{max(v):,.2f})" if len(v) > 1 else ""))([x[k] for x in r]) for r in arms.values()) + " |")
    L += adds_up(folder.parent / "kernel-bench", {a: {k: st.median(x[k] for x in r) for k in ("step_ms_est", "fill")} for a, r in arms.items()})
    (folder / "summary.md").write_text("\n".join(L) + "\n")


def fi_tool(folder):
    """FlashInfer's own tool (its [PERF] lines) beside this project's bench on inputs made the same way."""
    import re
    T = {}
    for f in ("decode", "decode-autotune", "prefill", "prefill-autotune"):
        for b, ms in re.findall(r"^\[PERF\] ([\w-]+)[^:]*:: median time ([\d.]+) ms", (folder / f"{f}.log").read_text(), re.M):
            T.setdefault((f.split("-")[0], b), {})["auto" if f.endswith("autotune") else "plain"] = float(ms) * 1000
    rows = [json.loads(x) for x in (folder / "project-bench.jsonl").open()]
    L = ["# FlashInfer's Own Benchmark Tool", "", "Median time per call in µs on random inputs, made the way the tool makes them: 51 requests of 198,603 keys and 6 tokens for decode, one chunk of "
         "2,048 tokens and 188,416 keys for prefill. The SM clock is locked at 2,250 MHz for both. Made by `scripts/summarize.py` from the files here.", "",
         "| Call | Kernel | The tool | The tool, autotuned | This project's bench (p10–p90) | Relative L2 error | Within the limits |", "|---|---|---|---|---|---|---|"]
    n = lambda v: f"{v:,.1f}" if v else ""
    for op in ("decode", "prefill"):
        mine = {r["impl"].removeprefix("stock-"): r for r in rows if r["case"].startswith(op)}
        for b in dict.fromkeys([k for o, k in T if o == op] + list(mine)):
            t, m = T.get((op, b), {}), mine.get(b)
            L.append(f"| {op} | {b} | {n(t.get('plain'))} | {n(t.get('auto'))} | " + (f"{n(m['us'])} ({n(m['us_p10'])}–{n(m['us_p90'])}) | {m['rel_l2']:.6f} | {'yes' if m['ok'] else 'no'} |" if m else "| | |"))
    L += ["", "- **The two XQA columns differ because of the cache layout.** The tool stores the cache with heads first; vLLM stores it with tokens first, and this project's bench follows vLLM. "
          + (f"Timed in the tool's layout, this bench gives {next(r['us'] for r in rows if r['impl'] == 'stock-xqa-heads-first'):,.1f} µs for XQA." if any(r["impl"] == "stock-xqa-heads-first" for r in rows) else ""),
          "- **The tool can't time FA2 for decode here.** It skips FA2 when a request has several draft tokens.",
          "- **FA2 and P6 miss the project's prefill limit of 0.0016 on these inputs, by the same amount.** The limit was set on recorded calls. Random keys and values average out to outputs near zero, "
          "and no error is larger than 1/128 of the largest value in its output row, which is one rounding step of the 16-bit output format. Because the outputs are this small, the limit on single elements says little here."]
    (folder / "summary.md").write_text("\n".join(L) + "\n")


def spread(x):
    """Mean change in perplexity over the documents, in percent, and the half-width of its 95% interval (Student's t over documents)."""
    t = {24: 2.069}[len(x)]
    return 100 * (math.exp(st.mean(x)) - 1), 100 * t * st.stdev(x) / math.sqrt(len(x))


def quality(folder):
    C = {n: json.loads((folder / f"compare-{n}.json").read_text()) for n in ("plain", "chat", "decode", "humming") if (folder / f"compare-{n}.json").exists()}
    L = ["# Quality Check", "", "An arm's name gives the group, then its decode kernel, then its prefill kernel. The groups `plain`, `chat` and `decode` ran with vLLM's Marlin kernel for the 4-bit linear "
         "layers, `humming` with this vLLM's default. Made by `scripts/summarize.py` from the `.json` files here.", "",
         "## Document Scoring", "", "24 documents of about 190,000 tokens. The change is the mean over the documents, with a 95% interval from the spread between documents. Lower perplexity is better.", "",
         "| Arm | Scored as | Perplexity | Change from stock | Documents better than stock | Most likely token differs from stock's |", "|---|---|---|---|---|---|"]
    for n, k, w in (("plain", "scoring_plain_text", "plain text"), ("chat", "scoring", "chat prompt"), ("humming", "scoring_plain_text", "plain text"), ("humming", "scoring", "chat prompt")):
        for a, r in C.get(n, {}).items():
            x = r[k]["per_document"]
            L.append(f"| {a} | {w} | {r[k]['perplexity']:.4f} | " + ("{:+.2f}% ± {:.2f} | {} of {} | {:.1f}% |".format(*spread(x), sum(v < 0 for v in x), len(x), r[k]["top_choice_differs_percent"]) if any(x) else "| | |"))
    L += ["", "## Retrieval", "", "40 questions about codes hidden in each document.", "", "| Arm | Right answers | Mean probability of the right code |", "|---|---|---|"]
    for n in ("chat", "decode", "humming"):
        for a, r in C.get(n, {}).items():
            if n != "decode" or not a.startswith("chat-"):
                L.append(f"| {a} | {r['retrieval']['correct']} of {r['retrieval']['asked']} | {r['answer_confidence']['probability_of_right_code_percent']:.2f}% |")
    L += ["", "## Images And Videos", "", "The stock server described 15 images and videos in the `humming` group, and every arm of both groups scored those same descriptions. The change is per token of description; the interval is over the items.", "",
          "| Arm | Change in negative log-likelihood |", "|---|---|"]
    L += [f"| {a} | {r['media']['nll_minus_baseline']:+.3f} ± {r['media']['ci95_over_items']:.3f} |" for n in ("chat", "humming") for a, r in C.get(n, {}).items() if r["media"]["nll_minus_baseline"]]
    R = json.loads((folder / "score-repeats.json").read_text())
    L += ["", "## Do The Scores Repeat?", "", "The stock server scored the same two documents several times, as plain text, over three server starts.", "",
          "| Kernel for the 4-bit linear layers | Document | Run | Loss per token | First token whose score differs from the first run |", "|---|---|---|---|---|"]
    L += [f"| {r['linear_layers']} | {r['document']} | {r['run']} | {r['loss_per_token']:.5f} | {r['first_different_token'] or 'none'} |" for r in R]
    V = json.loads((folder / "output-against-stock.json").read_text())
    L += ["", "## Kernel Output Against The Stock Kernel, In The Server", "", "Every 50th call was also computed by the stock kernel.", "", "| Arm | Route | Calls compared | Largest relative L2 difference | Layer |", "|---|---|---|---|---|"]
    L += [f"| {a} | {k} | {r['calls_compared']} | {r['largest_rel_l2']:.4f} | {r['layer']} |" for a, v in V.items() for k, r in v.items() if r["largest_rel_l2"]]
    (folder / "summary.md").write_text("\n".join(L) + "\n")


def profiles(folder):
    R = {r["kernel"]: r for r in map(json.loads, (folder / "counters.jsonl").read_text().splitlines())}
    L = ["# Profiler Counters", "", "Nsight Compute counters for one call of each kept step on layer 6: decode at 6 tokens per user, prefill at 188,416 keys, SM clock locked at 2,250 MHz. `stock` is the kernel vLLM calls. "
         "The profiles were taken while each step was developed, with FlashInfer 0.7.7, so the times differ a little from the final bench. For Q4 and Q5 they cover the main kernel, not the short one that unpacks the pages first. "
         "Made by `scripts/summarize.py` from `counters.jsonl`, which `scripts/profile_counters.py` read from the reports.", "",
         "| Kernel | Time, µs | Blocks | Registers per thread | Multiply units busy | SMs active | Instructions, billions | Stack accesses, millions | Read from DRAM, MB |", "|---|---|---|---|---|---|---|---|---|"]
    for s, names in (("dec", ["stock", *(f"A{i}" for i in range(14))]), ("pre", ["stock", *(f"P{i}" for i in range(7)), *(f"Q{i}" for i in range(1, 6))])):
        for r in (R[f"{s}-{n}"] for n in names if f"{s}-{n}" in R):
            L.append(f"| {r['kernel']} | {r['time_us']:,.0f} | {r['blocks']:.0f} | {r['registers']:.0f} | {r['tensor_core_busy_pct']:.1f}% | {100 * r['sm_cycles_active_avg'] / r['cycles']:.0f}% | {r['instructions'] / 1e9:.2f} | {r['stack_requests'] / 1e6:.1f} | {r['dram_read_bytes'] / 1e6:,.0f} |")
    (folder / "summary.md").write_text("\n".join(L) + "\n")


for sub, fn, pat in (("profiles", profiles, "counters.jsonl"), ("quality", quality, "compare-*.json"), ("kernel-bench", kernel, "*.jsonl"), ("flashinfer-bench", fi_tool, "project-bench.jsonl"), ("server", server, "rel-*.json")):
    if any((RES / sub).glob(pat)):
        fn(RES / sub)
        print("wrote", RES / sub / "summary.md")
