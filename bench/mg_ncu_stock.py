#!/usr/bin/env python3
"""Launch one stock kernel a few times on a recorded sample, cold L2 before each launch, for Nsight Compute.

Usage: bench/run.sh <gpu> <tag> tools/ncu.sh -o profiles/<name> --set full --kernel-name regex:<re> --launch-skip 2
           --launch-count 1 -- python bench/mg_ncu_stock.py <pre|dec> <sample> [T or rows]
  pre  FlashInfer FA2 paged prefill   kernel regex  .*Prefill.*
  dec  FlashInfer XQA decode          kernel regex  .*kernel_mha.*
A candidate: add file:<kernel.py> (and find its kernel name first with a plain run under ncu --set basic).
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mg_common as C  # noqa: E402

impl = [a for a in sys.argv[1:] if a.startswith("file:")]
sys.argv = [a for a in sys.argv if not a.startswith("file:")]
op, sample = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 0
if impl:  # a candidate kernel instead of the stock one: ... <op> <sample> [T or rows] file:<kernel.py>
    B = {"pre": "mg_attn_prefill_bench", "dec": "mg_attn_decode_bench"}[op]
    B = __import__(B)
    i = (B.inm.make_inputs(sample) if op == "pre" else B.inm.make_inputs(sample, n or 6))
    model = C.model_of(impl[0])
    args = C.args_for(model, i, B.inm)[1]
    call = lambda: model(*args)
    with torch.no_grad():
        call()  # compile outside the profiled launches
        torch.cuda.synchronize()
elif op == "pre":
    import mg_attn_prefill_bench as B
    call = B.stock_call(B.inm.make_inputs(sample))
else:
    import mg_attn_decode_bench as B
    call = B.stock_call(B.inm.make_inputs(sample, n or 16), int(B.inm.call(sample)["max_seq_len"]))
flush = C.flush_buf()
with torch.no_grad():
    for _ in range(4):
        flush.sum()
        call()
        torch.cuda.synchronize()
print("done", op, sample, n, flush=True)
