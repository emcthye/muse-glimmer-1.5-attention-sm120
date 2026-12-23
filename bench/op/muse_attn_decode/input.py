"""Inputs for Muse Glimmer 1.5's full-attention layers at DECODE (4-bit NVFP4 KV cache, BF16 query, parallel drafter
on), as served by vLLM on one RTX PRO 6000 Blackwell with 51 users each holding a document of about 190,000 tokens.

Geometry (the checkpoint's): 32 query heads x 128, 2 KV heads (16 query heads share one), 13 full-attention layers of
52, page = 64 tokens, 288 bytes per token per layer (K and V, data + scales): 2.8 GB of KV per layer per step at this
load.

Everything is real: one sample = one recorded attention call (bench/e2e/plugin/mg_dump) of a decode step with all 51
users generating from different natural-text documents, at full-attention layers 0, 6 and 12 (the first, a middle and
the last of the 13):
  q             [51 * T, 32, 128] bf16     the step's queries (after rotary and query norm), T tokens per request
  kv_pages      [NP, 18432] uint8          the layer's KV page buffer exactly as the server holds it, with the pages
                                           the 51 requests hold in the cache's own physical order (pages no request
                                           holds are dropped, block_tables renumbered). One row = one page of 64
                                           tokens = four dense parts back to back:
                                             bytes     0 ..  8191  K data   [64 tokens, 2 KV heads, 64 bytes]
                                             bytes  8192 ..  9215  K scales [64, 2, 8]  (FP8 E4M3, one per 16 values)
                                             bytes  9216 .. 17407  V data   [64, 2, 64]
                                             bytes 17408 .. 18431  V scales [64, 2, 8]
                                           (vLLM NVFP4AttentionSpec.split; FlashInfer is handed four strided views of
                                           this buffer, page stride 18,432 bytes, and reads it in place)
  block_tables  [51, MAXP] int32           physical page of each request's logical page (0 after its last page)
  seq_lens      [51] int32, on the device  keys each request holds, the block's T included
tokens = T: the recorded step has T = 16 (15 drafts, the stock setting). T = 8, 6, 4 (7, 5, 3 drafts) keep the first T
tokens of every request's block and shorten its seq_len by 16 - T: the same real queries and keys the server would
see with a shorter draft. The seed shuffles the requests (their q rows, block_tables rows and seq_lens together).
The samples are large (2.8 GB each), so they are not in git: make_data.py builds them from a recording run into
out/muse-attn-decode-data, or MG_ATTN_DECODE_DATA_DIR names the folder.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

SAMPLES = ("L00_s30", "L06_s60", "L12_s90")
T_REC = 16
_up = Path(__file__).resolve().parents
_REPO = _up[3] / "out" / "muse-attn-decode-data" if len(_up) > 3 else Path("/nonexistent")
HERE = Path(os.environ.get("MG_ATTN_DECODE_DATA_DIR",
                           _REPO if _REPO.exists() else Path(sys.prefix) / "share" / "muse_attn_decode"))
KEYS = ("q", "kv_pages", "block_tables", "seq_lens")
DENSE_KEYS = ("q", "k_data", "k_scale", "v_data", "v_scale", "block_tables", "seq_lens")   # the four parts of a page as separate tensors (kernels before the in-place steps)
KV = ("k_data", "k_scale", "v_data", "v_scale")
PAGE_BYTES = 18432
PARTS = (("k_data", 0, (64, 2, 64)), ("k_scale", 8192, (64, 2, 8)), ("v_data", 9216, (64, 2, 64)),
         ("v_scale", 17408, (64, 2, 8)))


def pack_pages(k_data, k_scale, v_data, v_scale, device="cuda"):
    """Four dense parts [NP, 64, 2, 64 | 8] -> the server's page buffer [NP, 18432] (contiguous) on the device."""
    NP = k_data.shape[0]
    buf = torch.empty(NP, PAGE_BYTES, dtype=torch.uint8, device=device)
    for (_, off, shp), t in zip(PARTS, (k_data, k_scale, v_data, v_scale)):
        n = shp[0] * shp[1] * shp[2]
        buf[:, off:off + n] = t.reshape(NP, n).to(device)
    return buf


def split_pages(kv_pages):
    """The server's four views of the page buffer (no copy): page stride 18,432 bytes, each part dense in its page."""
    NP = kv_pages.shape[0]
    return {name: kv_pages[:, off:off + shp[0] * shp[1] * shp[2]].view(NP, *shp) for name, off, shp in PARTS}
_kv: dict = {}
_c: dict = {}


def kv(sample: str) -> dict:
    if sample not in _kv:
        _kv.clear()
        d = torch.load(HERE / f"{sample}.kv.pt", weights_only=True)
        pages = pack_pages(*(d[k] for k in KV))
        del d
        _kv[sample] = {"kv_pages": pages, **split_pages(pages)}
    return _kv[sample]


def call(sample: str) -> dict:
    if sample not in _c:
        _c[sample] = torch.load(HERE / f"{sample}.pt", weights_only=True)
    return _c[sample]


def make_inputs(sample: str, tokens: int = T_REC, seed: int = 0) -> dict:
    assert sample in SAMPLES and 1 <= tokens <= T_REC, (sample, tokens)
    r, c = call(sample), kv(sample)
    B = r["block_tables"].shape[0]
    rows = torch.randperm(B, generator=torch.Generator().manual_seed(seed)) if seed else torch.arange(B)
    q = r["q"].view(B, T_REC, *r["q"].shape[1:])[rows, :tokens].flatten(0, 1)
    return {"q": q.cuda().contiguous(), "kv_pages": c["kv_pages"], **{k: c[k] for k in KV},
            "block_tables": r["block_tables"][rows].cuda().contiguous(),
            "seq_lens": (r["seq_lens"][rows] - (T_REC - tokens)).to(torch.int32).cuda()}


def _make_inputs(sample: str = "L06_s60", tokens: int = T_REC, seed: int = 0) -> dict:
    """One shape = one (sample, tokens per request). The keys match reference.Model.forward."""
    i = make_inputs(sample, tokens, seed)
    return {k: i[k] for k in KEYS}


def get_inputs(sample: str = "L06_s60", tokens: int = T_REC, seed: int = 0) -> list:
    i = make_inputs(sample, tokens, seed)
    return [i[k] for k in KEYS]
