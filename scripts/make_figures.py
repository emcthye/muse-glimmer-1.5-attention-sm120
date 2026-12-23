#!/usr/bin/env python3
"""Draw the figures from the results files, as SVG (no plotting library needed).

  fig1-server.svg          server with 51 users: decode step, output, and time until all users are decoding (median and range of 3 runs)
  fig2-decode.svg          decode time per call at 4, 6 and 8 tokens per user: XQA, FA2, A13 and the floor
  fig3-prefill.svg         prefill time per call at four context lengths: FA2, P6, Q5 and the floors
  fig4-decode-ladder.svg   decode time per call after each kept step
  fig5-prefill-ladder.svg  prefill time per call after each kept step
  fig6-roofline.svg        tensor-core work done per second, against the measured limits of the card

Usage: scripts/make_figures.py [out_dir]       (default: figures)
PNG for sharing, at twice the size: any SVG converter, for example rsvg-convert -z 2 in.svg -o out.png
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"

# Static images, so one mode. A color stays with its kernel in every figure; the orders used here pass the color-vision checks.
# Orange, aqua and yellow are under 3:1 on white, so every value is also in results/*/summary.md.
SURF, INK, INK2, GRID, AXIS, GRAY = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8f8f8f"
C_XQA, C_FA2, C_NEW, C_P6 = "#f47230", "#00b894", "#257de0", "#f2a600"
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
W, H = 1200, 675
GPU = "RTX PRO 6000 Blackwell Server Edition"
METHOD = "Layer 6, median of 20 samples per round. Clock locked at 2,250 MHz, L2 cache emptied before each sample."
TAB = 'font-variant-numeric="tabular-nums"'


def kernels():
    """(kernel, case) -> median of the round medians, lowest p10, highest p90, in ms; and the floors per case."""
    t, fl = {}, {}
    for f in sorted((RES / "kernel-bench").glob("*.r[123].jsonl")):
        for r in map(json.loads, f.open()):
            if r.get("us"):
                t.setdefault((f.name.rsplit(".r", 1)[0], r["case"]), []).append(r)
                fl[r["case"]] = {"mem": r["floor_mem_us"] / 1000, "bf16": r["floor_math_bf16_us"] / 1000, "fp8": (r.get("floor_math_fp8_us") or 0) / 1000}
    return {k: (st.median(r["us"] for r in v) / 1000, min(r["us_p10"] for r in v) / 1000, max(r["us_p90"] for r in v) / 1000) for k, v in t.items()}, fl


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("'", "&apos;")


class Svg:
    def __init__(self, title, subtitle, source):
        self.p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}" role="img" aria-label="{esc(title)}">',
                  f'<title>{esc(title)}</title>', f'<rect width="{W}" height="{H}" fill="{SURF}"/>']
        self.text(40, 46, title, 22, INK, weight=600)
        self.text(40, 74, subtitle, 14, INK2)
        self.text(40, H - 20, source, 12, INK2)

    def add(self, s):
        self.p.append(s)

    def text(self, x, y, s, size=13, fill=INK, anchor="start", weight=400, extra="", halo=False):
        a = f'x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {extra}'
        if halo:                                    # its own element: some viewers ignore paint-order
            self.add(f'<text {a} fill="{SURF}" stroke="{SURF}" stroke-width="5" stroke-linejoin="round">{esc(s)}</text>')
        self.add(f'<text {a} fill="{fill}">{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke, width=1, dash=None):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"{da}/>')

    def bar(self, x, w, y_top, y_base, fill, r=4):
        r = min(r, y_base - y_top, w / 2)
        self.add(f'<path d="M{x:.1f},{y_base:.1f} V{y_top + r:.1f} Q{x:.1f},{y_top:.1f} {x + r:.1f},{y_top:.1f} H{x + w - r:.1f} '
                 f'Q{x + w:.1f},{y_top:.1f} {x + w:.1f},{y_top + r:.1f} V{y_base:.1f} Z" fill="{fill}"/>')

    def whisker(self, x, y1, y2):
        self.line(x, y1, x, y2, INK)
        self.line(x - 4, y1, x + 4, y1, INK)
        self.line(x - 4, y2, x + 4, y2, INK)

    def key(self, x, y, fill, label):
        if fill is None:
            self.line(x, y - 4, x + 18, y - 4, INK2, 1.5, "6 4")
        else:
            self.add(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="2" fill="{fill}"/>')
        dx = 24 if fill is None else 18
        self.text(x + dx, y, label)
        return x + dx + 6.9 * len(label) + 26

    def y_axis(self, x0, x1, ytop, ybase, vmax, step, label=None):
        for i in range(round(vmax / step) + 1):
            v = i * step
            y = ybase - (ybase - ytop) * v / vmax
            self.line(x0, y, x1, y, AXIS if v == 0 else GRID)
            self.text(x0 - 10, y + 4, f"{v:,.0f}", 12, INK2, "end", extra=TAB)
        if label:
            xl, yl = x0 - 52, (ytop + ybase) / 2
            self.text(xl, yl, label, 13, INK2, "middle", extra=f'transform="rotate(-90 {xl:.1f} {yl:.1f})"')

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text("\n".join(self.p + ["</svg>"]) + "\n")
        print("wrote", OUT / name)


def server():
    arms = {}
    for f in sorted((RES / "server").glob("rel-*-r[123].json")):
        d = json.loads(f.read_text())
        m = lambda k: st.mean(w[k] for w in d["stages"])
        arms.setdefault(f.stem[4:-3], []).append((m("step_ms_est"), m("gen_tok_s"), d["all_decoding_after_s"] / 60))
    svg = Svg(f"51 users with 190,000 tokens each, {GPU}",
              "Muse Glimmer 1.5 30B in vLLM, 5 draft tokens. Median of 3 runs per arm; whiskers show the lowest and highest run.",
              "Source: results/server/. Every arm uses the same settings and differs only in the attention kernels.")
    names = [("stock-stock", "Stock", GRAY), ("A13-stock", "A13", C_NEW), ("A13-Q5", "A13 and Q5", C_NEW)]
    panels = [("Decode step, ms", "Lower is better", 150, 50, ".1f"), ("Output of all users, tokens per second", "Higher is better", 1500, 500, ",.0f"),
              ("Time until all users are decoding, minutes", "Lower is better", 30, 10, ".1f")]
    pw, ytop, ybase = (W - 80) / 3, 170, H - 120
    for j, (title, sub, vmax, step, f) in enumerate(panels):
        x0, x1 = 40 + pw * j + 46, 40 + pw * (j + 1) - 24
        y = lambda v: ybase - (ybase - ytop) * v / vmax
        svg.text(x0 - 40, 122, title, 15, INK, weight=600)
        svg.text(x0 - 40, 142, sub, 12, INK2)
        svg.y_axis(x0, x1, ytop, ybase, vmax, step)
        base = st.median(r[j] for r in arms["stock-stock"])
        for i, (a, n, c) in enumerate(names):
            v = [r[j] for r in arms[a]]
            assert len(v) == 3, a
            cx, mid = x0 + (x1 - x0) * (i + .5) / 3, st.median(v)
            svg.bar(cx - 12, 24, y(mid), ybase, c)
            svg.whisker(cx, y(max(v)), y(min(v)))
            svg.text(cx, y(max(v)) - 9, format(mid, f), 14, INK, "middle", 600, halo=True)
            svg.text(cx, ybase + 24, n, 13, INK, "middle")
            if i:
                ch = (mid / base - 1) * 100
                svg.text(cx, ybase + 44, f"{'+' if ch > 0 else '−'}{abs(ch):.1f}%", 13, INK2, "middle")
    svg.save("fig1-server.svg")


def groups(name, title, subtitle, t, cases, series, floors, vmax, step, notes, xlabel):
    svg = Svg(title, subtitle, "Source: results/kernel-bench/. Lower is better. Whiskers show the 10th to 90th percentile.")
    x0, x1, ytop, ybase = 100, W - 40, 150, H - 130
    y = lambda v: ybase - (ybase - ytop) * v / vmax
    svg.y_axis(x0, x1, ytop, ybase, vmax, step, "ms per call")
    lx = x0
    for _, c, label in series:
        lx = svg.key(lx, 112, c, label)
    svg.key(lx, 112, None, "Floor for the kernel's arithmetic" if len(set(floors.values())) > 1 else "Floor")
    gw, bw, gap = (x1 - x0) / len(cases), 24, 2
    for i, (c, label) in enumerate(cases):
        cx = x0 + gw * (i + .5)
        width = len(series) * bw + (len(series) - 1) * gap
        left = cx - width / 2
        for j, (k, col, _) in enumerate(series):
            mid, lo, hi = t[k, c]
            bx = left + j * (bw + gap)
            svg.bar(bx, bw, y(mid), ybase, col)
            svg.whisker(bx + bw / 2, y(hi), y(lo))
        k = series[-1][0]
        svg.text(left + width + 8, y(t[k, c][0]) + 4, f"{t[k, c][0]:.2f} ms", 13, INK, weight=600, halo=True)
        for j, (k, _, _) in enumerate(series):
            fl = FL[c]
            v = max(fl["mem"], fl[floors[k]])
            svg.line(left + j * (bw + gap) - 1, y(v), left + j * (bw + gap) + bw + 1, y(v), INK, 1.5, "6 4")
        svg.text(cx, ybase + 24, label, 13, INK, "middle")
        for m, s in enumerate(notes(c)):
            svg.text(cx, ybase + 46 + 20 * m, s, 14 if m == 0 else 13, INK if m == 0 else INK2, "middle", 600 if m == 0 else 400)
    svg.text((x0 + x1) / 2, H - 42, xlabel, 12, INK2, "middle")
    svg.save(name)


def ladder(name, title, t, case, steps, refs, vmax, step, keys=()):
    svg = Svg(title, METHOD, "Source: results/kernel-bench/. Lower is better.")
    x0, x1, ytop, ybase = 100, W - 250, 110, H - 90
    y = lambda v: ybase - (ybase - ytop) * v / vmax
    svg.y_axis(x0, x1, ytop, ybase, vmax, step, "ms per call")
    ys = []
    for v, label in sorted(refs, reverse=True):
        svg.line(x0, y(v), x1, y(v), INK2, 1.5, "6 4")
        ly = max(y(v) + 4, ys[-1] + 18) if ys else y(v) + 4
        ys.append(ly)
        svg.text(x1 + 10, ly, f"{label}: {v:.2f}", 13, INK)
    lx = x1 - 330
    for col, label in keys:
        lx = svg.key(lx, ytop + 26, col, label)
    gw = (x1 - x0) / len(steps)
    for i, (k, n, col) in enumerate(steps):
        cx, v = x0 + gw * (i + .5), t[k, case][0]
        svg.bar(cx - 12, 24, y(v), ybase, col)
        svg.text(cx, y(v) - 8, f"{v:.2f}", 13, INK, "middle", 600, halo=True)
        svg.text(cx, ybase + 24, n, 14, INK, "middle", 600)
    svg.text((x0 + x1) / 2, ybase + 46, "Kept steps, in order. What each one changed is in the README.", 12, INK2, "middle")
    svg.save(name)


def roofline(t):
    peak = {}
    for f, k in (("dram", "gbps"), ("mma", "tflops"), ("mma8", "tflops")):
        peak[f] = max(r[k] for r in map(json.loads, (RES / f"microbench/{f}.jsonl").open()) if k in r)
    svg = Svg(f"How close the kernels come to the card's limits, {GPU}",
              "Tensor-core work per second against work per byte of cache read. Both axes are logarithmic. Layer 6, 6 tokens per user and 188,416 keys.",
              "Source: results/kernel-bench/ and results/microbench/. Higher is better.")
    x0, x1, ytop, ybase = 100, W - 170, 110, H - 100
    lx0, lx1, ly0, ly1 = math.log10(100), math.log10(1e6), math.log10(50), math.log10(1200)
    X = lambda v: x0 + (x1 - x0) * (math.log10(v) - lx0) / (lx1 - lx0)
    Y = lambda v: ybase - (ybase - ytop) * (math.log10(v) - ly0) / (ly1 - ly0)
    for v in (50, 100, 200, 400, 800):
        svg.line(x0, Y(v), x1, Y(v), AXIS if v == 50 else GRID)
        svg.text(x0 - 10, Y(v) + 4, str(v), 12, INK2, "end", extra=TAB)
    for v in (100, 1000, 10000, 100000, 1000000):
        svg.text(X(v), ybase + 22, f"{v:,}", 12, INK2, "middle", extra=TAB)
    svg.text((x0 + x1) / 2, ybase + 46, "Floating-point operations per byte read", 13, INK2, "middle")
    svg.text(x0 - 52, (ytop + ybase) / 2, "TFLOP per second", 13, INK2, "middle", extra=f'transform="rotate(-90 {x0 - 52} {(ytop + ybase) / 2:.1f})"')
    bw = peak["dram"] / 1000                                                  # TB/s: operations per byte times TB/s gives TFLOP/s
    svg.line(X(100), Y(100 * bw), X(peak["mma8"] / bw), Y(peak["mma8"]), INK2, 2)
    svg.line(X(peak["mma"] / bw), Y(peak["mma"]), x1, Y(peak["mma"]), INK2, 2)
    svg.line(X(peak["mma8"] / bw), Y(peak["mma8"]), x1, Y(peak["mma8"]), INK2, 2)
    svg.text(x1 + 10, Y(peak["mma"]) + 4, f"16-bit: {peak['mma']:.0f}", 13)
    svg.text(x1 + 10, Y(peak["mma8"]) + 4, f"8-bit: {peak['mma8']:.0f}", 13)
    svg.text(x0 + 10, Y(100 * bw) + 26, f"Memory: {peak['dram']:,.0f} GB/s", 13, halo=True)
    D, P = "sample_L06_s60_T6", "sample_L06_d188K"
    pts = [("dec-stock-xqa@078", D, "bf16", GRAY, "XQA, decode"), ("dec-stock-fa2@078", D, "bf16", GRAY, "FA2, decode"), ("dec-A13", D, "bf16", C_NEW, "A13, decode"),
           ("pre-stock-fa2@078", P, "bf16", GRAY, "FA2, prefill"), ("pre-P6", P, "bf16", C_NEW, "P6, prefill"), ("pre-Q5", P, "fp8", C_NEW, "Q5, prefill")]
    for k, c, fl, col, label in pts:
        roof = peak["mma8" if fl == "fp8" else "mma"]
        rate, inten = roof * FL[c][fl] / t[k, c][0], roof * FL[c][fl] / FL[c]["mem"] / bw
        svg.add(f'<circle cx="{X(inten):.1f}" cy="{Y(rate):.1f}" r="7" fill="{col}" stroke="{SURF}" stroke-width="2"/>')
        near = "stock-xqa" in k
        svg.text(X(inten) + 14, Y(rate) + (16 if near else 0 if "fa2@078" in k and c == D else 4), f"{label}: {rate:.0f} ({100 * rate / roof:.0f}% of its limit)", 13, halo=True)
    svg.save("fig6-roofline.svg")


if __name__ == "__main__":
    T, FL = kernels()
    server()
    dec = lambda n: f"sample_L06_s60_T{n}"
    groups("fig2-decode.svg", f"Decode attention, {GPU}", "51 users with about 199,000 keys each. " + METHOD, T,
           [(dec(n), f"{n} tokens per user") for n in (4, 6, 8)],
           [("dec-stock-xqa@078", C_XQA, "XQA, the kernel vLLM calls"), ("dec-stock-fa2@078", C_FA2, "FA2, the fastest stock kernel"), ("dec-A13", C_NEW, "A13")],
           {k: "bf16" for k in ("dec-stock-xqa@078", "dec-stock-fa2@078", "dec-A13")}, 10, 2,
           lambda c: (f"{T['dec-stock-xqa@078', c][0] / T['dec-A13', c][0]:.2f}× faster than XQA", f"{T['dec-stock-fa2@078', c][0] / T['dec-A13', c][0]:.2f}× faster than FA2"),
           "The server checks 6 tokens per user: 5 drafts and the last accepted token")
    r = lambda a, b, c: T[a, c][0] / T[b, c][0]
    groups("fig3-prefill.svg", f"Prefill attention, {GPU}", "One chunk of 2,048 tokens. " + METHOD, T,
           [(f"sample_L06_d{d}", f"{d} keys") for d in ("2K", "64K", "128K", "188K")],
           [("pre-stock-fa2@078", C_FA2, "FA2, the kernel vLLM calls"), ("pre-P6", C_P6, "P6, exact"), ("pre-Q5", C_NEW, "Q5, 8-bit")],
           {"pre-stock-fa2@078": "bf16", "pre-P6": "bf16", "pre-Q5": "fp8"}, 25, 5,
           lambda c: (f"Q5: {r('pre-stock-fa2@078', 'pre-Q5', c):.2f}× the speed of FA2", f"P6: {r('pre-stock-fa2@078', 'pre-P6', c):.2f}×"),
           "Tokens of the prompt already in the cache")
    ladder("fig4-decode-ladder.svg", f"Decode, step by step, {GPU}", T, dec(6),
           [(f"dec-A{i}", f"A{i}", C_NEW) for i in (0, 1, 2, 4, 5, 6, 7, 8, 9, 12, 13)],
           [(T["dec-stock-xqa@078", dec(6)][0], "XQA (vLLM)"), (T["dec-stock-fa2@078", dec(6)][0], "FA2"), (FL[dec(6)]["bf16"], "Floor")], 20, 5)
    p = "sample_L06_d188K"
    ladder("fig5-prefill-ladder.svg", f"Prefill at 188,416 keys, step by step, {GPU}", T, p,
           [(f"pre-P{i}", f"P{i}", C_P6) for i in (0, 1, 2, 4, 5, 6)] + [(f"pre-Q{i}", f"Q{i}", C_NEW) for i in range(1, 6)],
           [(T["pre-stock-fa2@078", p][0], "FA2 (vLLM)"), (FL[p]["bf16"], "Floor, exact"), (FL[p]["fp8"], "Floor, 8-bit")], 40, 10, ((C_P6, "Exact arithmetic"), (C_NEW, "8-bit multiply")))
    roofline(T)
