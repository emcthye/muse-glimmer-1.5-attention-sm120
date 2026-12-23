#!/usr/bin/env python3
"""Build the muse_attn_decode samples from a recording run (bench/e2e/plugin/mg_dump, MG_DUMP_DEC_BATCH=51).

The recording saves, for full-attention layers 0, 6 and 12, one decode step each with all 51 users generating: the
step's queries, block tables, sequence lengths, the server's output (FlashInfer XQA) and the layer's whole KV cache.
This keeps only the pages the 51 requests hold (in the cache's physical order, block tables renumbered, padding
entries set to 0) and writes per sample:
  <sample>.pt     q [816, 32, 128] bf16, block_tables [51, MAXP] int32, seq_lens [51] int32, out (the server's)
  <sample>.kv.pt  k_data, v_data [NP, 64, 2, 64] uint8; k_scale, v_scale [NP, 64, 2, 8] uint8
and prints the bytes that must be read and the two floors per step for 16, 8, 6 and 4 tokens per request.
Usage: make_data.py <dump dir> [<out dir>]
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
GBPS, TFLOPS, PAGE = 1537.0, 432.0, 64
FILES = {"L00_s30": "L00-s30.pt", "L06_s60": "L06-s60.pt", "L12_s90": "L12-s90.pt"}


def main():
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "out" / "muse-attn-decode-data"
    dst.mkdir(parents=True, exist_ok=True)
    for s, f in FILES.items():
        r = torch.load(src / "dec" / f, weights_only=False)
        assert r["q_len_per_req"] == 16 and r["window_left"] == -1 and r["sinks"] is None and r["kv_layout"] == "NHD"
        assert abs(r["bmm1_scale"] - 128 ** -0.5) < 1e-9 and r["bmm2_scale"] == 1.0 and r["q_cu_seq_lens"] is None
        bt, sl = r["block_tables"].long().cpu(), r["seq_lens"].long().cpu()
        B = bt.shape[0]
        assert r["query"].shape[0] == B * 16
        npg = (sl + PAGE - 1) // PAGE
        used = torch.cat([bt[b, :npg[b]] for b in range(B)])
        uniq = torch.unique(used)                                   # sorted: the cache's physical order
        assert uniq.numel() == used.numel(), "a page is shared by two requests"
        rank = torch.full((int(uniq.max()) + 1,), -1, dtype=torch.long)
        rank[uniq] = torch.arange(uniq.numel())
        nbt = torch.zeros(B, int(npg.max()), dtype=torch.int32)
        for b in range(B):
            nbt[b, :npg[b]] = rank[bt[b, :npg[b]]].to(torch.int32)
        u8 = lambda t: t.cpu()[uniq].contiguous().view(torch.uint8)
        torch.save({"k_data": u8(r["k_data"]), "k_scale": u8(r["k_scale"]), "v_data": u8(r["v_data"]),
                    "v_scale": u8(r["v_scale"])}, dst / f"{s}.kv.pt")
        torch.save({"q": r["query"].cpu().contiguous(), "block_tables": nbt, "seq_lens": sl.to(torch.int32),
                    "out": r["out"].cpu().contiguous(), "max_seq_len": torch.tensor([int(r["max_seq_len"])])},
                   dst / f"{s}.pt")
        tot = int(sl.sum())
        print(f"{s}: B {B} seq_lens {int(sl.min())}..{int(sl.max())} total {tot} pages {uniq.numel()} of "
              f"{r['k_data'].shape[0]} MAXP {nbt.shape[1]}", flush=True)
        for T in (16, 8, 6, 4):
            keys = sum(sum(int(sl[b]) - 16 + j + 1 for j in range(T)) for b in range(B))
            nbytes = (tot - B * (16 - T)) * 288
            flop = keys * 32 * 128 * 2 * 2
            print(f"   T {T:2d}: KV bytes {nbytes / 1e9:.2f} GB = {nbytes / GBPS / 1e6:.2f} ms   math "
                  f"{flop / 1e12:.2f} TFLOP = {flop / TFLOPS / 1e9:.2f} ms at BF16", flush=True)
        del r


if __name__ == "__main__":
    main()
