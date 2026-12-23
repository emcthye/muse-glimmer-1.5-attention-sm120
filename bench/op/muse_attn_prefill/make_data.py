#!/usr/bin/env python3
"""Build the muse_attn_prefill samples from a recording run (bench/e2e/plugin/mg_dump, MG_DUMP_PRE_DEPTHS).

The recording saves, for full-attention layers 0, 6 and 12 and the first 2,048-token chunk at or after each depth, the
chunk's queries, the server's output and the request's KV pages gathered in logical order. This writes one
<sample>.pt per (layer, depth): q, k_data, k_scale, v_data, v_scale (uint8), kv_len [1] int32 and out (the server's,
FlashInfer FA2), and prints the bytes that must be read and the two floors per chunk.
Usage: make_data.py <dump dir> [<out dir>]
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import input as inm  # noqa: E402

GBPS, TFLOPS = 1537.0, 432.0


def main():
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "out" / "muse-attn-prefill-data"
    dst.mkdir(parents=True, exist_ok=True)
    for s in inm.SAMPLES:
        layer, depth = int(s[1:3]), inm.DEPTHS[s.split("_d")[1]]
        r = torch.load(src / "pre" / f"L{layer:02d}-d{depth}.pt", weights_only=False)
        p = r["plan"]
        assert p["causal"] and p["window_left"] == -1 and p["page_size"] == 64 and p["num_kv_heads"] == 2
        assert abs(p["sm_scale"] - 128 ** -0.5) < 1e-9 and r["q_scale"] == r["k_scale_f"] == r["v_scale_f"] == 1.0
        kv_len, Q = int(r["kv_len"]), r["q"].shape[0]
        P = r["k_data"].shape[0]
        assert (P - 1) * 64 < kv_len <= P * 64 and Q <= kv_len
        u8 = lambda t: t.contiguous().view(torch.uint8) if t.dtype != torch.uint8 else t.contiguous()
        torch.save({"q": r["q"].contiguous(), "k_data": u8(r["k_data"]), "k_scale": u8(r["k_scale"]),
                    "v_data": u8(r["v_data"]), "v_scale": u8(r["v_scale"]),
                    "kv_len": torch.tensor([kv_len], dtype=torch.int32), "out": r["out"].contiguous()}, dst / f"{s}.pt")
        nbytes = kv_len * 288
        keys = Q * (kv_len - Q) + Q * (Q + 1) // 2                       # (query row, visible key) pairs
        flop = keys * 32 * 128 * 2 * 2                                   # QK and PV, 2 FLOP per multiply-add
        print(f"{s}: Q {Q} kv_len {kv_len} pages {P}  KV bytes {nbytes / 1e6:.1f} MB = {nbytes / GBPS / 1e3:.1f} us"
              f"  math {flop / 1e12:.2f} TFLOP = {flop / TFLOPS / 1e6 :.0f} us at BF16", flush=True)


if __name__ == "__main__":
    main()
