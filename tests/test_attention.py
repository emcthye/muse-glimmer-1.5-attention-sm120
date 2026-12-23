"""The correctness checks of the three benches as pytest. Needs an sm_120 GPU with about 12 GB free and the recorded inputs.
Each final kernel must pass every case. A deliberately wrong kernel must fail, which shows that the check can fail."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sm120 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
data = all((ROOT / "out" / d).exists() for d in ("muse-attn-decode-data", "muse-attn-prefill-data"))
pytestmark = pytest.mark.skipif(not (sm120 and data), reason="needs an sm_120 GPU and the recorded inputs in out/")

DEC, PRE = "bench/mg_attn_decode_bench.py", "bench/mg_attn_prefill_bench.py"
FINAL = [(DEC, "kernels/decode/A13.py", []), (PRE, "kernels/prefill/P6.py", []),
         (PRE, "kernels/prefill_q8/Q5.py", ["--op", "muse_attn_prefill_q8"])]
WRONG = '''import importlib.util, sys
s = importlib.util.spec_from_file_location("right", {path!r}); m = importlib.util.module_from_spec(s); sys.modules["right"] = m
s.loader.exec_module(m)
class Model(m.Model):
    """Reads one key fewer per request than it should."""
    def forward(self, q, kv_pages, table, length):
        return super().forward(q, kv_pages, table, length - 1)
'''


def run(bench, kernel, extra, tmp_path, *more):
    r = subprocess.run([sys.executable, bench, "--impl", f"file:{kernel}", "--reps", "2", "--out", str(tmp_path / "r.jsonl"), *extra, *more],
                       cwd=ROOT, capture_output=True, text=True)
    return r, [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]


@pytest.mark.parametrize("bench,kernel,extra", FINAL)
def test_final_kernel_passes_every_case(bench, kernel, extra, tmp_path):
    r, rows = run(bench, kernel, extra, tmp_path)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert len(rows) >= 15 and all(x["ok"] for x in rows)


@pytest.mark.parametrize("bench,kernel,extra", FINAL)
def test_dropping_the_newest_key_is_caught(bench, kernel, extra, tmp_path):
    f = tmp_path / "wrong.py"
    f.write_text(WRONG.format(path=str(ROOT / kernel)))
    r, rows = run(bench, f, extra, tmp_path, "--only", "sample_L06")
    assert rows and r.returncode != 0 and not all(x["ok"] for x in rows)
