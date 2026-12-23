#!/usr/bin/env python3
"""In-model quality check of a prefill attention kernel (or arithmetic) in the real server. One run = one arm.

Three parts, all with fixed seeds so that every arm sees exactly the same tokens:
  nll    Document scoring. A natural-text document of about IN tokens (the full-house prompt size) inside the chat
         format is sent with prompt_logprobs=1: the server returns, for every prompt token, the probability the model
         gave it and the model's top choice. This runs wholly through the PREFILL path. Compared across arms: mean
         negative log-likelihood per token (perplexity) and how often the top choice changes.
  qa     Retrieval at depth. The same document carries 70 short record notes at random depths; 40 questions per
         document ask for a code from them: 20 single lookups, 10 two-step lookups (note A names a person, note B gives
         that person's code), 10 revision lookups (the same item is stated three times with different codes; the
         question asks for one revision). The document's KV is reused from the scoring request (prefix cache), so
         the answers are read from a cache that the arm's own prefill wrote. Greedy; scored by exact code match.
  media  Images and videos. The baseline arm (MEDIA_REF absent) writes a greedy description per item; every arm then
         scores that same description after the same picture (prompt_logprobs=1): mean negative log-likelihood of the
         description tokens.
Usage: quality_bench.py <port> <model> <tag>      env DOCS=3 IN=190000 PARTS=nll,qa,media CONC=8
Outputs: results/quality-<tag>.json and results/quality-<tag>/*.npz. Compare arms with quality_compare.py.
"""
import asyncio
import base64
import glob
import json
import os
import random
import sys
import time
import difflib
import re
import urllib.request

import aiohttp
import numpy as np

PORT, MODEL, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"
NDOC, IN = int(os.environ.get("DOCS", 3)), int(os.environ.get("IN", 190000))
PARTS = os.environ.get("PARTS", "nll,qa,media").split(",")
CONC = int(os.environ.get("CONC", 8))
KW = {"reasoning_effort": "low"}
OUTD = f"results/quality-{TAG}"
DOCD = "results/quality-docs"
MEDIA_REF = "results/quality-media-ref.json"
os.makedirs(OUTD, exist_ok=True)
os.makedirs(DOCD, exist_ok=True)
summary = {"tag": TAG, "in_tokens": IN, "docs": [], "media": []}


def post(path, body, timeout=7200):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def tok_chat(content):
    return post("/tokenize", {"model": MODEL, "messages": [{"role": "user", "content": content}],
                              "add_generation_prompt": True, "chat_template_kwargs": KW}, 600)["tokens"]


def tok_text(text):
    """Plain text with the model's start token in front (no chat frame)."""
    return post("/tokenize", {"model": MODEL, "prompt": text, "add_special_tokens": True}, 600)["tokens"]


def tok_raw(text):
    return post("/tokenize", {"model": MODEL, "prompt": text, "add_special_tokens": False}, 600)["tokens"]


def save():
    with open(f"results/quality-{TAG}.json", "w") as f:
        json.dump(summary, f, indent=1)


# ---------------------------------------------------------------- documents
ADJ = "amber basalt cobalt dusky ember fallow gilded hollow indigo jasper keen lunar mossy northern opal pale quartz russet silver tawny umber vivid western yonder zephyr".split()
NOUN = "harbor ridge meadow canyon delta summit orchard quarry lagoon prairie glacier isthmus mesa tundra estuary plateau grotto fjord atoll savanna".split()
FIRST = "Marta Ilan Sorin Edda Kofi Nadia Pavel Lucia Tomas Greta Anders Mirela Joaquin Selma Viktor Amara Bruno Ines Rafael Tilda".split()
LAST = "Ilves Varga Okoro Lindqvist Moreau Petrov Santoro Hale Kimura Duarte Novak Brandt Castellan Mbeki Aldana Fischer Rowe Sandoval Teller Ulloa".split()
ALPHA = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def corpus():
    fs = sorted(glob.glob("vllm-src/docs/**/*.md", recursive=True)) + sorted(glob.glob("/usr/lib/python3*/**/*.py", recursive=True))[:3000]
    docs = [open(f, errors="ignore").read() for f in fs]
    return [d for d in docs if 500 < len(d) < 200000]


def build(d):
    """Document d: text with the record notes in place, and its 40 questions. Cached on disk: every arm reads the same."""
    path = f"{DOCD}/doc{d}-{IN}.json"
    if os.path.exists(path):
        return json.load(open(path))
    rng = random.Random(7000 + d)
    code = lambda: "".join(rng.choice(ALPHA) for _ in range(4)) + "-" + "".join(rng.choice(ALPHA) for _ in range(4))
    names = rng.sample([f"{a.capitalize()} {n.capitalize()}-{rng.randint(11, 98)}" for a in ADJ for n in NOUN], 40)
    people = rng.sample([f"{a} {b}" for a in FIRST for b in LAST], 10)
    notes, items = [], []
    for n in names[:20]:
        c = code()
        notes.append(f"Record note: the registry code of the {n} depot is {c}.")
        items.append({"type": "single", "q": f"What is the registry code of the {n} depot?", "answer": c})
    for n, p in zip(names[20:30], people):
        c = code()
        notes.append(f"Record note: the {n} depot is supervised by {p}.")
        notes.append(f"Record note: {p} carries the badge number {c}.")
        items.append({"type": "two_step", "q": f"What is the badge number carried by the supervisor of the {n} depot?", "answer": c})
    for n in names[30:40]:
        cs = [code() for _ in range(3)]
        for r in range(3):
            notes.append(f"Record note: in revision {r + 1} of the ledger, the seal number of the {n} vault is {cs[r]}.")
        r = rng.randrange(3)
        items.append({"type": "revision", "q": f"What is the seal number of the {n} vault in revision {r + 1} of the ledger?", "answer": cs[r]})
    docs = corpus()
    rng.shuffle(docs)
    text, k = "", 0
    while len(text) < IN * 6.0:
        text += docs[k % len(docs)].strip() + "\n\n"
        k += 1
    head = "Below is a bundle of documents and source files, with short record notes in between.\n\n"
    tail = "\n\nQuestion: " + items[0]["q"] + " Reply with the code only."
    room = sum(len(tok_raw(s)) + 4 for s in notes) + 64
    lo, hi = 0, len(text)                                           # longest prefix that leaves room for the notes
    while hi - lo > 2000:
        mid = (lo + hi) // 2
        if len(tok_chat(head + text[:mid] + tail)) + room <= IN:
            lo = mid
        else:
            hi = mid
    text = text[:lo]
    cuts = [i for i in range(len(text) - 2) if text[i:i + 2] == "\n\n" and text[i + 2] != "\n"]
    where = sorted(rng.sample(cuts, len(notes)))
    rng.shuffle(notes)
    out, prev = [], 0
    for w, s in zip(where, notes):
        out.append(text[prev:w] + "\n\n" + s)
        prev = w
    body = "".join(out) + text[prev:]
    body = body.rstrip() + "\n\nEnd of the bundle."
    doc = {"text": head + body, "items": items}
    json.dump(doc, open(path, "w"))
    return doc


def find(hay, needle):
    n = len(needle)
    for i in range(len(hay) - n, -1, -1):
        if hay[i:i + n] == needle:
            return i
    return -1


def quote_items(doc, d):
    """Ten passages to quote back: the text right after a record note. The truth is the document itself, so no arm is favoured."""
    rng, text, out = random.Random(9000 + d), doc["text"], []
    notes = list(re.finditer(r"Record note: ([^\n]+)\n\n", text))
    for m in rng.sample(notes, len(notes)):
        truth = text[m.end():m.end() + 700]
        if "Record note:" in truth or len(truth.strip()) < 600 or text.count(m.group(1)) != 1:
            continue
        out.append({"type": "quote", "truth": truth, "answer": "",
                    "q": f'Which text comes directly after the line "Record note: {m.group(1)}" in the bundle?'})
        if len(out) == 10:
            break
    return out


def tail(it):
    end = " Reply with the next 100 words exactly as written, and nothing else." if it["type"] == "quote" else " Reply with the code only."
    return "\n\nQuestion: " + it["q"] + end


def prompts(doc, items):
    """Token ids of the chat prompt for every question, sharing one tokenisation of the document."""
    tails = [tail(it) for it in items]
    ids0 = tok_chat(doc["text"] + tails[0])
    t0 = tok_raw(tails[0])
    p = find(ids0, t0)
    if p < 0:                                                        # the tail does not tokenise on its own: do it fully
        return [ids0] + [tok_chat(doc["text"] + t) for t in tails[1:]]
    return [ids0] + [ids0[:p] + tok_raw(t) + ids0[p + len(t0):] for t in tails[1:]]


def unpack(pl):
    """prompt_logprobs list -> (logprob of the actual token, the model's top token, the actual token); NaN/-1 at None."""
    n = len(pl)
    lp, top, act = np.full(n, np.nan, np.float32), np.full(n, -1, np.int32), np.full(n, -1, np.int32)
    for i, e in enumerate(pl):
        if not e:
            continue
        ks = list(e.items())
        a = ks[0] if len(ks) == 1 else next((k for k in ks if k[1].get("rank") != 1), ks[0])
        t = next((k for k in ks if k[1].get("rank") == 1), a)
        lp[i], top[i], act[i] = a[1]["logprob"], int(t[0]), int(a[0])
    return lp, top, act


def span_lp(ch, a, b):
    """Sum of the log-probabilities of the generated tokens that overlap characters [a, b) of the text, and their count."""
    lg = ch.get("logprobs") or {}
    off, s, n = 0, 0.0, 0
    for t, l in zip(lg.get("tokens") or [], lg.get("token_logprobs") or []):
        if off < b and off + len(t) > a and l is not None:
            s, n = s + l, n + 1
        off += len(t)
    return round(s, 5), n


norm = lambda x: " ".join(x.split())


async def ask(sess, sem, ids, it):
    async with sem:
        t = time.time()
        quote = it["type"] == "quote"
        async with sess.post(BASE + "/v1/completions", json={"model": MODEL, "prompt": ids, "max_tokens": 700 if quote else 400,
                                                             "temperature": 0.0, "logprobs": 1}) as r:
            j = await r.json()
        ch = j["choices"][0] if "choices" in j else {"text": "ERROR " + json.dumps(j)[:300]}
        txt = ch["text"]
        it.update({"text": txt[-900:], "seconds": round(time.time() - t, 1),
                   "cached": ((j.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")})
        start = txt.rfind("to=user") + 7 if "to=user" in txt else 0     # the final answer follows the reasoning part
        if quote:
            g, tr = norm(txt[start:]), norm(it["truth"])
            pre = next((i for i, (x, y) in enumerate(zip(g, tr)) if x != y), min(len(g), len(tr)))
            lp, n = span_lp(ch, start, len(txt))
            it.update({"answer_chars": len(g), "prefix_chars": pre, "similarity": round(difflib.SequenceMatcher(None, tr[:len(g)], g, autojunk=False).ratio(), 4) if g else 0.0,
                       "answer_lp": lp, "answer_tokens": n, "ok": pre >= 300})
        else:
            a = txt.lower().rfind(it["answer"].lower())
            lp, n = span_lp(ch, a, a + len(it["answer"])) if a >= 0 else (None, 0)
            it.update({"ok": a >= 0, "answer_lp": lp, "answer_tokens": n})


async def qa(ps, items):
    sem = asyncio.Semaphore(CONC)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=7200)) as sess:
        await ask(sess, sem, ps[0], items[0])                        # alone first: it shows whether the cache was reused
        await asyncio.gather(*[ask(sess, sem, p, it) for p, it in zip(ps[1:], items[1:])])


def documents():
    for d in range(NDOC):
        doc = build(d)
        allitems = [dict(it) for it in doc["items"]] + (quote_items(doc, d) if "quote" in PARTS else [])
        ps = prompts(doc, allitems)
        rec = {"doc": d, "prompt_tokens": len(ps[0])}
        summary["docs"].append(rec)
        if "nll" in PARTS:
            t = time.time()
            j = post("/v1/completions", {"model": MODEL, "prompt": ps[0], "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1})
            lp, top, act = unpack(j["choices"][0]["prompt_logprobs"])
            np.savez_compressed(f"{OUTD}/nll-doc{d}.npz", lp=lp, top=top, act=act)
            ok = ~np.isnan(lp)
            rec.update({"nll_seconds": round(time.time() - t, 1), "scored_tokens": int(ok.sum()), "nll": float(-lp[ok].mean()),
                        "top_is_actual": float((top[ok] == act[ok]).mean())})
            print(json.dumps(rec), flush=True)
            save()
        if "nllraw" in PARTS:                                        # the same document as plain text, no chat frame
            t = time.time()
            j = post("/v1/completions", {"model": MODEL, "prompt": tok_text(doc["text"]), "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1})
            lp, top, act = unpack(j["choices"][0]["prompt_logprobs"])
            np.savez_compressed(f"{OUTD}/nllraw-doc{d}.npz", lp=lp, top=top, act=act)
            ok = ~np.isnan(lp)
            rec.update({"raw_seconds": round(time.time() - t, 1), "raw_tokens": int(ok.sum()), "raw_nll": float(-lp[ok].mean()),
                        "raw_top_is_actual": float((top[ok] == act[ok]).mean())})
            print(json.dumps({k: v for k, v in rec.items() if k != "items"}), flush=True)
            save()
        if "qa" in PARTS:
            t = time.time()
            items = allitems
            asyncio.run(qa(ps, items))
            rec.update({"qa_seconds": round(time.time() - t, 1), "first_question_seconds": items[0]["seconds"],
                        "first_question_cached_tokens": items[0]["cached"], "items": items,
                        "correct": {ty: [sum(i["ok"] for i in items if i["type"] == ty), sum(i["type"] == ty for i in items)]
                                    for ty in ("single", "two_step", "revision", "quote")}})
            print(json.dumps({k: v for k, v in rec.items() if k != "items"}), flush=True)
            save()


# ---------------------------------------------------------------- is the score itself healthy?
def short():
    """Six 3K-token slices of document 0, each scored three ways: as plain text, inside the user's turn, and inside the
    assistant's turn. The same tokens are compared (the first 300 of each slice are left out as warm-up)."""
    text, rng = build(0)["text"], random.Random(5)
    for i in range(6):
        s0 = rng.randrange(1000, len(text) - 20000)
        sl = text[s0:s0 + 12000]
        ids = tok_raw(sl)
        needle, n = ids[300:316], len(ids) - 340
        row = {"slice": i, "tokens": n}
        for name in ("plain", "user", "assistant"):
            if name == "assistant":
                j = post("/v1/chat/completions", {"model": MODEL, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1, "chat_template_kwargs": KW,
                                                  "messages": [{"role": "user", "content": "Print the next part of the bundle."},
                                                               {"role": "assistant", "content": sl}, {"role": "user", "content": "Thanks."}]})
                lp, top, act = unpack(j["prompt_logprobs"])
            else:
                j = post("/v1/completions", {"model": MODEL, "prompt": tok_text(sl) if name == "plain" else tok_chat(sl),
                                             "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1})
                lp, top, act = unpack(j["choices"][0]["prompt_logprobs"])
            p = find(act.tolist(), needle)
            if p < 0:
                row[name] = None
                continue
            row[name] = round(float(-lp[p:p + n].mean()), 4)
            row[name + "_top"] = round(float((top[p:p + n] == act[p:p + n]).mean()), 4)
            row[name + "_over5"] = round(float((-lp[p:p + n] > 5).mean()), 4)
        summary.setdefault("short", []).append(row)
        print(json.dumps(row), flush=True)
        save()


# ---------------------------------------------------------------- media
def b64(f):
    return base64.b64encode(open(f, "rb").read()).decode()


def media_items():
    out = [("image", f"media/img_{i}.jpg") for i in range(6)] + [("image", f"media/small_{i}.jpg") for i in range(10, 16)]
    return out + [("video", f"media/vid60_{i}.mp4") for i in range(3)]


def part(kind, f):
    if kind == "image":
        return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64(f)}}
    return {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + b64(f)}}


def media():
    ask_ = "Describe what is shown in detail, in about 80 words."
    ref = json.load(open(MEDIA_REF)) if os.path.exists(MEDIA_REF) else {}
    made = False
    for kind, f in media_items():
        user = {"role": "user", "content": [part(kind, f), {"type": "text", "text": ask_}]}
        if f not in ref:
            j = post("/v1/chat/completions", {"model": MODEL, "messages": [user], "max_tokens": 700, "temperature": 0.0,
                                              "chat_template_kwargs": KW})
            ref[f] = (j["choices"][0]["message"].get("content") or "").strip()
            made = True
            json.dump(ref, open(MEDIA_REF, "w"), indent=1)
        msgs = [user, {"role": "assistant", "content": ref[f]}, {"role": "user", "content": "Thanks."}]
        j = post("/v1/chat/completions", {"model": MODEL, "messages": msgs, "max_tokens": 1, "temperature": 0.0,
                                          "prompt_logprobs": 1, "chat_template_kwargs": KW})
        lp, top, act = unpack(j["prompt_logprobs"])
        name = os.path.basename(f).split(".")[0]
        np.savez_compressed(f"{OUTD}/media-{name}.npz", lp=lp, top=top, act=act)
        ok = ~np.isnan(lp)
        rec = {"file": f, "prompt_tokens": int(len(lp)), "wrote_reference": made, "nll_all": float(-lp[ok].mean()),
               "reference_words": len(ref[f].split())}
        summary["media"].append(rec)
        print(json.dumps(rec), flush=True)
        save()


if __name__ == "__main__":
    t0 = time.time()
    if "short" in PARTS:
        short()
    if "nll" in PARTS or "nllraw" in PARTS or "qa" in PARTS:
        documents()
    if "media" in PARTS:
        media()
    summary["seconds"] = round(time.time() - t0, 1)
    save()
    print("DONE", TAG, summary["seconds"], flush=True)
