#!/usr/bin/env python3
"""Compare quality_bench.py arms against a baseline arm. Usage: quality_compare.py <baseline tag> <tag> [<tag> ...]
Per arm: document scoring (negative log-likelihood per token, the paired difference with a 95% interval from blocks of
2,000 tokens, the perplexity ratio, how often the model's top choice differs from the baseline's), retrieval (correct
per type, paired wins and losses, exact two-sided sign test), media (paired difference in the description's negative
log-likelihood, description tokens only)."""
import glob
import json
import math
import os
import sys

import numpy as np

base, others = sys.argv[1], sys.argv[2:]
R = "results/quality-"


def load(tag, name):
    z = np.load(f"{R}{tag}/{name}")
    return z["lp"], z["top"], z["act"]


def paired(d, block=2000):
    """mean and 95% half-width of d from block means (tokens next to each other are not independent)."""
    n = len(d) // block
    if n < 4:
        return float(d.mean()), float(1.96 * d.std(ddof=1) / math.sqrt(max(len(d), 2)))
    b = d[:n * block].reshape(n, block).mean(1)
    return float(d.mean()), float(1.96 * b.std(ddof=1) / math.sqrt(n))


def sign_p(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def scoring(tag, rec, kind, key):
    ds, flips, n, nll = [], 0, 0, []
    for f in sorted(glob.glob(f"{R}{tag}/{kind}-doc*.npz")):
        name = os.path.basename(f)
        if not os.path.exists(f"{R}{base}/{name}"):
            continue
        lp, top, act = load(tag, name)
        lb, tb, ab = load(base, name)
        assert (act == ab).all(), "arms did not see the same tokens: " + name
        ok = ~np.isnan(lp) & ~np.isnan(lb)
        ds.append((lb - lp)[ok].astype(np.float64))                 # arm's NLL minus the baseline's, per token
        nll.append(-lp[ok].astype(np.float64))
        flips += int((top != tb)[ok].sum())
        n += int(ok.sum())
    if ds:
        d = np.concatenate(ds)
        m, h = paired(d)
        allnll = np.concatenate(nll)
        rec[key] = {"tokens": n, "nll_per_token": round(float(allnll.mean()), 5), "perplexity": round(math.exp(allnll.mean()), 4),
                          "nll_minus_baseline": round(m, 6), "ci95": round(h, 6), "perplexity_change_percent": round(100 * (math.exp(m) - 1), 3),
                          "ci95_percent": round(100 * h, 3), "top_choice_differs_percent": round(100 * flips / n, 3),
                          "per_document": [round(float(x.mean()), 6) for x in ds]}


out = {}
for tag in [base] + others:
    S = json.load(open(f"{R}{tag}.json"))
    rec = out[tag] = {}
    for kind, key in (("nllraw", "scoring_plain_text"), ("nll", "scoring")):
        scoring(tag, rec, kind, key)
    Sb = json.load(open(f"{R}{base}.json"))
    items = [(i, j) for a, b_ in zip(S["docs"], Sb["docs"]) if "items" in a and "items" in b_ for i, j in zip(a["items"], b_["items"])]
    if items:
        q = {"asked": len(items), "correct": sum(i["ok"] for i, _ in items), "baseline_correct": sum(j["ok"] for _, j in items)}
        for ty in ("single", "two_step", "revision"):
            q[ty] = f"{sum(i['ok'] for i, _ in items if i['type'] == ty)}/{sum(i['type'] == ty for i, _ in items)}"
        b = sum((not i["ok"]) and j["ok"] for i, j in items)
        c = sum(i["ok"] and not j["ok"] for i, j in items)
        q.update({"lost_vs_baseline": b, "gained_vs_baseline": c, "sign_test_p": round(sign_p(b, c), 4)})
        rec["retrieval"] = q
        # how sure the arm was of the right code (log-probability of the answer's own tokens), paired with the baseline
        pr = [(i["answer_lp"], j["answer_lp"]) for i, j in items if i["type"] != "quote" and i.get("answer_lp") is not None and j.get("answer_lp") is not None]
        if pr:
            x = np.array([u - v for u, v in pr])
            rec["answer_confidence"] = {"paired_items": len(pr), "probability_of_right_code_percent": round(100 * float(np.mean([math.exp(u) for u, _ in pr])), 3),
                                        "baseline_percent": round(100 * float(np.mean([math.exp(v) for _, v in pr])), 3),
                                        "log_probability_minus_baseline": round(float(x.mean()), 5), "ci95": round(float(1.96 * x.std(ddof=1) / math.sqrt(len(x))), 5),
                                        "lower": int((x < -1e-4).sum()), "higher": int((x > 1e-4).sum()), "sign_test_p": round(sign_p(int((x < -1e-4).sum()), int((x > 1e-4).sum())), 4)}
        qs = [(i, j) for i, j in items if i["type"] == "quote" and "similarity" in i and "similarity" in j]
        if qs:
            x = np.array([i["similarity"] - j["similarity"] for i, j in qs])
            y = np.array([i["prefix_chars"] - j["prefix_chars"] for i, j in qs])
            rec["quote_back"] = {"passages": len(qs), "similarity": round(float(np.mean([i["similarity"] for i, _ in qs])), 4),
                                 "baseline_similarity": round(float(np.mean([j["similarity"] for _, j in qs])), 4),
                                 "similarity_minus_baseline": round(float(x.mean()), 4), "ci95": round(float(1.96 * x.std(ddof=1) / math.sqrt(len(x))), 4),
                                 "exact_characters": round(float(np.mean([i["prefix_chars"] for i, _ in qs])), 1),
                                 "baseline_exact_characters": round(float(np.mean([j["prefix_chars"] for _, j in qs])), 1),
                                 "worse": int((x < -0.005).sum()), "better": int((x > 0.005).sum()), "sign_test_p": round(sign_p(int((x < -0.005).sum()), int((x > 0.005).sum())), 4),
                                 "exact_start_shorter": int((y < 0).sum()), "exact_start_longer": int((y > 0).sum())}
    ms = []
    for f in sorted(glob.glob(f"{R}{tag}/media-*.npz")):
        name = os.path.basename(f)
        if not os.path.exists(f"{R}{base}/{name}"):
            continue
        lp, top, act = load(tag, name)
        lb, tb, ab = load(base, name)
        if len(act) != len(ab) or not (act == ab).all():
            continue
        ok = ~np.isnan(lp) & ~np.isnan(lb)
        vals, cnt = np.unique(act[ok], return_counts=True)
        pad = vals[cnt.argmax()]                                     # the media placeholder: the most frequent token
        lastpad = np.nonzero(act == pad)[0].max()
        ok[:lastpad + 1] = False
        ms.append((name, (lb - lp)[ok].astype(np.float64), -lp[ok].astype(np.float64), int(((top != tb) & ok).sum())))
    if ms:
        d = np.concatenate([m[1] for m in ms])
        per = np.array([m[1].mean() for m in ms])
        rec["media"] = {"items": len(ms), "description_tokens": int(len(d)), "nll_per_token": round(float(np.concatenate([m[2] for m in ms]).mean()), 5),
                        "nll_minus_baseline": round(float(d.mean()), 6), "ci95_over_items": round(float(1.96 * per.std(ddof=1) / math.sqrt(len(per))), 6) if len(per) > 1 else None,
                        "top_choice_differs_percent": round(100 * sum(m[3] for m in ms) / len(d), 3)}
print(json.dumps(out, indent=1))
