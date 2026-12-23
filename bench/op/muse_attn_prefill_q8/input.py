"""Inputs for Muse Glimmer 1.5's full-attention layers at PREFILL (4-bit NVFP4 KV cache, BF16 query), as served by
vLLM on one RTX PRO 6000 Blackwell with 51 users each holding a document of about 190,000 tokens.

Geometry (the checkpoint's): 32 query heads x 128, 2 KV heads (16 query heads share one), 13 full-attention layers of
52, page = 64 tokens, 288 bytes per token per layer (K and V, data + scales).

Everything is real: one sample = one recorded attention call (bench/e2e/plugin/mg_dump) of one 2,048-token prefill
chunk of a natural-text document, at full-attention layers 0, 6 and 12 (the first, a middle and the last of the 13),
when the request holds about 2K, 64K, 128K and 188K tokens (kv_len 2,048 / 65,536 / 129,024 / 188,416: the chunk's own
keys included):
  q            [2048, 32, 128] bf16      the chunk's queries (after rotary and query norm)
  kv_pages     [P, 18432] uint8          the layer's KV page buffer exactly as the server holds it: one row = one
                                         page of 64 tokens = four dense parts back to back,
                                           bytes     0 ..  8191  K data   [64 tokens, 2 KV heads, 64 bytes]
                                           bytes  8192 ..  9215  K scales [64, 2, 8]  (FP8 E4M3, one per 16 values)
                                           bytes  9216 .. 17407  V data   [64, 2, 64]
                                           bytes 17408 .. 18431  V scales [64, 2, 8]
                                         (vLLM NVFP4AttentionSpec.split; FlashInfer is handed four strided views of
                                         this buffer, page stride 18,432 bytes, and reads it in place)
  block_table  [P] int32                 physical page of logical page p
  kv_len       [1] int32, on the device  keys the request holds, the chunk included
Seed 0 keeps the pages in the request's order (block_table = 0..P-1, close to what the server's allocator gives a
single request). Any other seed stores the pages in a random physical order (block_table = that permutation), as when
several requests fill at once. The result must be the same.
The samples are large (54 MB per 188K sample per K or V), so they are not in git: make_data.py builds them from a
recording run into out/muse-attn-prefill-data, or MG_ATTN_PREFILL_DATA_DIR names the folder.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

DEPTHS = {"2K": 2048, "64K": 64000, "128K": 128000, "188K": 188000}
SAMPLES = tuple(f"L{l:02d}_d{d}" for l in (0, 6, 12) for d in DEPTHS)
_up = Path(__file__).resolve().parents
_REPO = _up[3] / "out" / "muse-attn-prefill-data" if len(_up) > 3 else Path("/nonexistent")
HERE = Path(os.environ.get("MG_ATTN_PREFILL_DATA_DIR",
                           _REPO if _REPO.exists() else Path(sys.prefix) / "share" / "muse_attn_prefill"))
KEYS = ("q", "kv_pages", "block_table", "kv_len")
DENSE_KEYS = ("q", "k_data", "k_scale", "v_data", "v_scale", "block_table", "kv_len")   # the four parts of a page as separate tensors (kernels before the in-place steps)
PAGE_BYTES = 18432
PARTS = (("k_data", 0, (64, 2, 64)), ("k_scale", 8192, (64, 2, 8)), ("v_data", 9216, (64, 2, 64)),
         ("v_scale", 17408, (64, 2, 8)))


def pack_pages(k_data, k_scale, v_data, v_scale):
    """Four dense parts [P, 64, 2, 64 | 8] -> the server's page buffer [P, 18432] (contiguous)."""
    P = k_data.shape[0]
    buf = torch.empty(P, PAGE_BYTES, dtype=torch.uint8, device=k_data.device)
    for (_, off, shp), t in zip(PARTS, (k_data, k_scale, v_data, v_scale)):
        n = shp[0] * shp[1] * shp[2]
        buf[:, off:off + n] = t.reshape(P, n)
    return buf


def split_pages(kv_pages):
    """The server's four views of the page buffer (no copy): page stride 18,432 bytes, each part dense in its page."""
    P = kv_pages.shape[0]
    return {name: kv_pages[:, off:off + shp[0] * shp[1] * shp[2]].view(P, *shp) for name, off, shp in PARTS}


def repack(i):
    """Rebuild kv_pages from i's four parts and make the parts views of it again (after a part was replaced)."""
    i["kv_pages"] = pack_pages(*(i[name] for name, _, _ in PARTS))
    i.update(split_pages(i["kv_pages"]))
    return i
_c: dict = {}


def call(sample: str) -> dict:
    if sample not in _c:
        _c[sample] = torch.load(HERE / f"{sample}.pt", weights_only=True)
    return _c[sample]


def make_inputs(sample: str, seed: int = 0) -> dict:
    assert sample in SAMPLES, sample
    r = call(sample)
    P = r["k_data"].shape[0]
    if seed:
        bt = torch.randperm(P, generator=torch.Generator().manual_seed(seed))
        inv = torch.empty_like(bt)
        inv[bt] = torch.arange(P)
        pages = lambda t: t[inv].cuda().contiguous()      # physical page bt[p] holds logical page p
    else:
        bt = torch.arange(P)
        pages = lambda t: t.cuda()
    return repack({"q": r["q"].cuda(), "k_data": pages(r["k_data"]), "k_scale": pages(r["k_scale"]),
                   "v_data": pages(r["v_data"]), "v_scale": pages(r["v_scale"]),
                   "block_table": bt.to(torch.int32).cuda(), "kv_len": r["kv_len"].to(torch.int32).cuda()})


def _make_inputs(sample: str = "L06_d188K", seed: int = 0) -> dict:
    """One shape = one sample (shapes.json). The keys match reference.Model.forward."""
    i = make_inputs(sample, seed)
    return {k: i[k] for k in KEYS}


def get_inputs(sample: str = "L06_d188K", seed: int = 0) -> list:
    i = make_inputs(sample, seed)
    return [i[k] for k in KEYS]
