"""Shared pieces of the Muse Glimmer operator benches (bench/mg_*_bench.py): module loading, the timing method and the
grade. Timing: one CUDA graph per call, a read-only 512 MiB L2 flush queued before each replay, start and end events
queued around the replay; the median of the replays is reported with their 10th and 90th percentiles. A call that cannot be captured in a
graph (a stock kernel with host-side planning) is timed the same way around the eager launch."""
import importlib.util
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
FLUSH_MIB, REPS = 512, 20
GBPS, TFLOPS = 1537.0, 432.0       # DRAM stream and BF16 tensor-core peak of this card at the 2,250 MHz clock lock


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def flush_buf():
    return torch.zeros(FLUSH_MIB << 20, dtype=torch.uint8, device="cuda")


def _timed(run, flush, reps):
    ts = []
    for _ in range(reps):
        flush.sum()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); run(); e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1e3)
    return ts


def spread(ts):
    """{us: median, us_p10, us_p90, reps}: percentiles interpolate linearly between the sorted samples."""
    s = sorted(ts)

    def pct(p):
        x = p * (len(s) - 1)
        lo = int(x)
        return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (x - lo)
    return {"us": round(statistics.median(s), 1), "us_p10": round(pct(0.1), 1), "us_p90": round(pct(0.9), 1), "reps": len(s)}


def capture(call, warm=3):
    for _ in range(warm):
        call()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        call()
    for _ in range(2):
        g.replay()
    torch.cuda.synchronize()
    return g


def time_graph(call, flush, reps=REPS):
    """Microseconds of each CUDA-graph replay of call(), cold L2."""
    return _timed(capture(call).replay, flush, reps)


def time_eager(call, flush, reps=REPS):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    return _timed(call, flush, reps)


def time_any(call, flush, reps=REPS):
    """(list of microseconds, 'graph' | 'eager'): graph replay when the call can be captured, else the eager launch."""
    try:
        return time_graph(call, flush, reps), "graph"
    except Exception as ex:  # noqa: BLE001
        torch.cuda.synchronize()
        return time_eager(call, flush, reps), "eager (" + type(ex).__name__ + ")"


def tolerances(op_dir, default):
    try:
        return json.loads((Path(op_dir) / "metadata.json").read_text())["benchmark_contract"]["correctness_tolerances"]["output"]
    except Exception:  # noqa: BLE001
        return default


def grade(out, ref, tol):
    """Pass = finite, rel L2 <= max_rel_l2, and at most max_mismatch_fraction of the elements off by more than
    atol + rtol |ref|. Also reports the worst error against each output vector's largest value."""
    o, r = out.float(), ref.float().to(out.device)
    if o.shape != r.shape:
        return False, {"error": f"shape {tuple(o.shape)} vs {tuple(r.shape)}"}
    if not torch.isfinite(o).all():
        return False, {"error": "non-finite"}
    err = (o - r).abs()
    rel = ((o - r).norm() / r.norm().clamp_min(1e-30)).item()
    vmax = r.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    frac = (err > tol["atol"] + tol["rtol"] * r.abs()).float().mean().item()
    ok = rel <= tol["max_rel_l2"] and frac <= tol["max_mismatch_fraction"]
    return ok, {"rel_l2": round(rel, 6), "max_abs": round(err.max().item(), 5),
                "max_err_over_vecmax": round((err / vmax).max().item(), 5), "mismatch_fraction": round(frac, 8)}


def model_of(spec):
    """file:<path.py> -> its Model() on the GPU."""
    assert spec.startswith("file:"), spec
    return load(spec[5:], "cand_" + Path(spec[5:]).stem).Model().cuda().eval()


def emit(rec, fout=None):
    print(json.dumps(rec), flush=True)
    if fout:
        fout.write(json.dumps(rec) + "\n"); fout.flush()


def args_for(model, i, inm):
    """The tensors a kernel's forward takes, in order. A kernel written for the server's page buffer (forward has
    `kv_pages`) gets it in place; an older kernel gets the four parts as dense copies (made here, outside any timing)."""
    import inspect
    new = "kv_pages" in inspect.signature(model.forward).parameters
    keys = inm.KEYS if new else inm.DENSE_KEYS
    return keys, [i[k] if i[k].is_contiguous() else i[k].contiguous() for k in keys]

