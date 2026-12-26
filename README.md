# Attention Kernels For Muse Glimmer 1.5 On RTX PRO 6000 Blackwell Server Edition (sm_120)

This repo holds two GPU kernels for the long-context attention layers of Muse Glimmer 1.5 30B, written in NVIDIA's CuTe DSL. Both read the 4-bit (NVFP4) key-value cache that vLLM keeps for this model, in place.

- **A13** serves decode: every user adds a few draft tokens and checks them against their whole context.
- **Q5** serves prefill: a prompt is read in chunks of 2,048 tokens. It multiplies in 8 bits, so its output is close to the stock kernel's but not the same. **P6** is the version with exact arithmetic.

- **Decode:** A13 takes **3.13 ms** per layer. The kernel vLLM calls takes 5.49 ms, so A13 is 1.76× faster. FlashInfer has a second kernel, FA2, that vLLM doesn't use for decode on this card. It takes 5.18 ms, so against the fastest stock kernel A13 is **1.66× faster**.
- **Prefill, with 188,416 keys:** Q5 takes **10.26 ms** against 24.84 ms for the stock kernel, which makes it **2.42× faster**. With exact arithmetic, P6 takes 19.90 ms (1.25×).
- **In a full vLLM server (51 users, about 190,000 tokens each):** with both kernels a decode step takes **93.1 ms** instead of 120.4 ms, and all users are decoding after **20.1 minutes** instead of 28.2. Output rises from 1,118 to 1,459 tokens per second.

![Server result: decode step, output, and time until all users are decoding, for stock, A13, and A13 with Q5](figures/fig1-server.svg)

## What The Kernels Compute

Muse Glimmer 1.5 has 13 layers that attend to the full context, and these two calls are where the time goes at long context. The load here is 51 users who each hold a document of about 190,000 tokens. The model proposes 5 tokens ahead for each user, so a decode step checks 6 tokens per user, 306 in all.

| | Decode | Prefill |
|---|---|---|
| Requests in one call | 51 | 1 |
| Query tokens per request | 6 | 2,048 |
| Keys per request | About 199,000 | Up to 188,416 |
| Query heads, key-value heads, head size | 32, 2, 128 | 32, 2, 128 |
| Cache | NVFP4, pages of 64 tokens | NVFP4, pages of 64 tokens |
| Kernel vLLM calls on this card | FlashInfer XQA | FlashInfer FA2 |

## Result

![Decode time per call for XQA, FA2 and A13 at 4, 6 and 8 tokens per user](figures/fig2-decode.svg)

![Prefill time per call for FA2, P6 and Q5 at four context lengths](figures/fig3-prefill.svg)

Median time per call in µs for layer 6, on calls recorded from a server with 51 users. The clock is locked at 2,250 MHz, and the GPU's L2 cache is emptied before every sample.

**Decode, 51 users:**

| Tokens per user | XQA (vLLM's choice) | FA2 | **A13** | A13 against XQA | A13 against FA2 | Floor |
|---|---|---|---|---|---|---|
| 6 | 5,491.7 | 5,178.3 | **3,126.2** | 1.76× | 1.66× | 2,304.9 |
| 8 | 8,046.6 | 5,185.5 | **4,032.5** | 2.00× | 1.29× | 3,073.2 |
| 4 | 5,334.0 | 3,174.4 | **2,504.7** | 2.13× | 1.27× | 1,897.9 |

**Prefill, one chunk of 2,048 tokens:**

| Keys | FA2 (vLLM's choice) | P6, exact | **Q5, 8-bit** | P6 against FA2 | Q5 against FA2 | Floor, exact | Floor, 8-bit |
|---|---|---|---|---|---|---|---|
| 188K | 24,842.2 | 19,900.4 | **10,259.4** | 1.25× | 2.42× | 14,555.2 | 7,277.6 |
| 128K | 16,999.4 | 13,605.9 | **7,018.5** | 1.25× | 2.42× | 9,942.1 | 4,971.0 |
| 64K | 8,595.5 | 6,887.4 | **3,563.5** | 1.25× | 2.41× | 5,010.8 | 2,505.4 |
| 2K | 207.9 | 207.8 | **291.8** | 1.00× | 0.71× | 79.6 | 39.8 |

- **The floor** is the time the card needs just for the tensor-core work, or just to read the cache once, whichever is longer, at the rates measured in `results/microbench/`.
- **The stock kernels had their settings checked.** FA2's default split of long requests is its fastest for decode: running without a split and four fixed split sizes were all slower. XQA is called exactly as vLLM calls it. Moving from FlashInfer 0.7.7 to 0.7.8 changes neither XQA's decode time nor FA2's prefill time.
- **Without the clock lock the gain is the same.** At 6 tokens per user A13 is 1.76× faster than XQA and 1.65× faster than FA2. At 188K keys Q5 is 2.42× faster than FA2.
- **Every other FlashInfer kernel for this card was ruled out:** it either can't read a 4-bit cache or can't check several draft tokens per user. FlashInfer's batch-invariant mode can do both, but it raises an error on sm_120.

[`results/kernel-bench/summary.md`](results/kernel-bench/summary.md) has all three recorded layers, with the spread of each timing.

![Tensor-core work per second of each kernel against the measured limits of the card](figures/fig6-roofline.svg)

## Server Runs

51 users each send a prompt of about 190,000 tokens at the same moment, and the server then decodes for all of them. Every arm ran three times, in rotated order, on vLLM main. Each cell gives the median of the three runs, with the lowest and highest run in brackets. No run had a request waiting or evicted while it was measured.

| Measure | Stock | A13 | A13 and Q5 | Change with A13 | Change with both |
|---|---|---|---|---|---|
| Decode step, ms | 120.4 (120.3–120.6) | 93.1 (93.0–93.1) | 93.1 (93.1–93.2) | −22.7% | −22.6% |
| Output of all users, tokens per second | 1,118 (1,114–1,119) | 1,421 (1,417–1,427) | 1,459 (1,420–1,464) | +27.0% | +30.4% |
| Time per output token, median, ms | 45.2 (44.6–45.5) | 35.5 (35.5–35.5) | 34.9 (34.6–35.7) | −21.5% | −22.9% |
| Time per output token, 99th percentile, ms | 60.9 (60.1–62.5) | 47.6 (47.1–47.6) | 46.7 (45.8–47.8) | −21.9% | −23.3% |
| Time to first token, median, s | 775 (775–790) | 761 (760–763) | 557 (556–569) | −1.8% | −28.1% |
| Time until all 51 users are decoding, s | 1,694 (1,694–1,714) | 1,628 (1,627–1,635) | 1,207 (1,205–1,217) | −3.8% | −28.7% |
| Draft tokens accepted per step, of 5 | 1.64 (1.63–1.64) | 1.59 (1.59–1.60) | 1.66 (1.59–1.67) | −2.9% | +1.5% |

- **The baseline was tuned first.** vLLM's default for this model is 15 draft tokens. With all 51 users decoding, that gives 530 tokens per second in one run, against 1,118 with 5. Every arm in the table uses 5, so none of the change in the table comes from this setting.
- **The step time is the cleanest measure of A13.** Tokens per second also depends on how many draft tokens the model happens to accept, and that differs a little from run to run.
- **The time until all users are decoding is a cold start.** All prompts arrive at once and nothing is cached, so the last user waits for everyone else's prompt.
- **The server used FlashInfer 0.7.7,** the version this vLLM commit asks for. The kernel bench uses 0.7.8. The stock kernels take the same time in both.

[`results/server/summary.md`](results/server/summary.md) has every measure.

## Correctness

The limits below are this project's own choice, not a standard. "Relative error" is the size of the difference to a 32-bit reference, divided by the size of the reference (relative L2 error).

| Kernel | Limit on relative error | Compared with |
|---|---|---|
| A13 | 0.0045 | Exact arithmetic |
| P6 | 0.0016 | Exact arithmetic |
| Q5 | 0.0006 | The same 8-bit arithmetic, done in 32-bit floating point |

- **Q5 is graded against 8-bit arithmetic.** It rounds the queries, keys, values and attention weights to 8 bits before it multiplies them. FlashInfer's prefill kernels for sm_100 and sm_103 round the same four things (see Prior Work). On the recorded calls (layers 0, 6 and 12) that rounding alone moves the output 0.02 to 0.04 away from the exact result. In a running server, over all 13 layers, Q5's output is up to 0.07 away from the stock kernel's. Layer 2 differs most. Whether the model still answers as well is a separate question, covered under Answer Quality.
- **The cases** include the recorded calls, shuffled pages, shuffled requests, requests of very different lengths, and the largest possible values behind each request's last token.
- **The check can fail:** `tests/test_attention.py` also runs each kernel with its newest key left out, which has to be rejected.
- **NVIDIA's `compute-sanitizer`** found no invalid memory accesses, data races, synchronisation errors or reads of unwritten memory in A13, P6 and Q5. The race check of A13 on the full-size input with unequal request lengths ran out of time, so a smaller input covers that case. P6 and Q5 were checked on the input with 2,048 keys only. `results/sanitizer/summary.md` lists every run.

## Answer Quality

Q5 rounds its inputs to 8 bits, so the question is whether the model still answers as well. The check runs in the vLLM server on 24 documents of about 190,000 tokens each. P6 is the yardstick: its arithmetic is exact, so its distance from stock shows how much plain rounding moves a score.

| Measure | Stock | Q5, 8-bit | P6, exact |
|---|---|---|---|
| Perplexity on plain text, change from stock | 2.151 | −0.06% ± 0.29 | −0.32% ± 0.35 |
| Perplexity of the same documents inside a chat prompt, change from stock | 4.422 | −3.52% ± 1.13 | +0.80% ± 1.14 |
| Questions about codes hidden in the documents, right answers | 960 of 960 | 959 of 960 | 960 of 960 |
| Mean probability the model gives the right code | 95.4% | 95.6% | 95.5% |
| Descriptions of 15 images and videos, change in loss per token | | −0.020 ± 0.029 | −0.007 ± 0.054 |

Lower perplexity and lower loss are better. The stock server wrote the descriptions once, and every arm scored the same text. The ± values are 95% intervals, taken from the spread between documents or between images.

- **On plain text Q5 shows no measurable difference from stock.** The difference is smaller than its interval, and smaller than the difference of the exact kernel P6.
- **Q5 missed one question.** The model looked for a code that is in the document, didn't find it, and ran out of room to answer. Stock and P6 found it. One miss in 960 is too few to tell a small loss from chance.
- **Inside a chat prompt Q5 scores better than stock,** on 22 of 24 documents. The reason isn't known, so this is not counted as a gain.
- **The linear layers were set to vLLM's Marlin kernel for this check.** This vLLM picks another kernel, Humming, for the 4-bit linear layers. With Humming, the stock server gave the same document a different score each time. With Marlin, two documents scored five times each, over three server starts, gave the same score for every token. With Humming, Q5 scored −1.32% ± 0.42 on plain text and answered 960 of 960 questions. That lower perplexity doesn't show up with Marlin, so it isn't a gain of Q5 either.
- **A13 was checked with the same questions.** The answers are written by the decode kernel. The server answered 960 of 960 with A13 alone and 960 of 960 with A13 and Q5 together.

The server timings above use this vLLM's default, Humming, in every arm. [`results/quality/summary.md`](results/quality/summary.md) has every arm.

## How It Got There

Times are for layer 6, at 6 query tokens per user (decode) and at 188,416 keys (prefill). `results/kernel-bench/summary.md` has every case.

![Decode time per call after each kept step](figures/fig4-decode-ladder.svg)

![Prefill time per call after each kept step](figures/fig5-prefill-ladder.svg)

**Decode:**

| Step | Time, µs | What changed |
|---|---|---|
| XQA, the kernel vLLM calls | 5,492 |  |
| FA2, the fastest stock kernel | 5,178 |  |
| A0 | 15,989 | Plain version: one block per user, token and key-value head. It unpacks every key 6 times |
| A1 | 12,288 | Each key is read and unpacked once for all 6 tokens of a user |
| A2 | 6,080 | The keys are split evenly over all of the GPU's processors (SMs) |
| A4 | 4,746 | The next page is fetched and unpacked while the current one is multiplied. The kernel also reads vLLM's cache pages in place |
| A5 | 4,227 | The multiply work of a page is spread evenly over the four schedulers of an SM |
| A6 | 4,016 | Unpacking goes to the less busy half of each SM |
| A7 | 3,867 | Cheaper unpacking |
| A8 | 3,495 | Pages are fetched by two hardware bulk copies |
| A9 | 3,273 | Less work between the two multiplies, such as skipping the softmax rescale when no row's maximum changed. Four changes, timed together |
| A12 | 3,144 | The way pages are handed over is chosen by the number of draft tokens |
| A13 | 3,126 | The row maximum takes one exchange round instead of two |

**Prefill, exact arithmetic:**

| Step | Time, µs | What changed |
|---|---|---|
| FA2, the kernel vLLM calls | 24,842 |  |
| P0 | 32,975 | Plain version: 64 query rows and one head per block |
| P1 | 34,773 | One unpacked page serves 16 groups of rows instead of 4. Slower by itself, and kept as the base for P2 |
| P2 | 23,646 | The work is split evenly over all SMs |
| P4 | 23,643 | Reads vLLM's cache pages in place. Not meant to be faster |
| P5 | 22,494 | The next page's packed bytes are fetched ahead |
| P6 | 19,900 | Cheaper unpacking |

**Prefill, 8-bit multiply:**

| Step | Time, µs | What changed |
|---|---|---|
| Q1 | 19,358 | P6 with both multiplies in 8 bits |
| Q2 | 14,093 | Results are summed over 64 pages inside the multiply step |
| Q3 | 13,671 | Shorter softmax code |
| Q4 | 11,320 | The cache pages are unpacked once per call into a 99 MB buffer that all blocks read |
| Q5 | 10,259 | One synchronization per page instead of two, and a third staging buffer |

The last decode step is small: A13 is 0.6% faster than A12 on this layer, about the size of the spread between samples.
Step numbers that are missing were attempts that brought no gain, or were folded into the next step. [`results/failed-attempts.md`](results/failed-attempts.md) lists them, and [`results/profiles/summary.md`](results/profiles/summary.md) has the profiler counters of every kept step.

## Prior Work

- **FlashInfer already does what Q5 does, on other GPUs.** Release 0.7.8 has 33 builds of a prefill kernel for a paged 4-bit cache, all for the Blackwell architectures sm_100 and sm_103. The section below compares them with Q5.
- **FlashInfer's [`cake` decode kernels](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.8/csrc/cake_fmha_super_nvfp4/decode_mtp_kernel.cuh#L17-L38) for sm_100 come closest to A13.** They use the same head counts and a 4-bit cache, and they read each page once for a group of up to 8 query tokens. They give every SM an equal share of the pages, and join cut requests in a small second kernel. They take an 8-bit query and pages of 128 tokens, and need multiply units that this card doesn't have.
- FlashInfer's experimental `balanced_gqa_decode` already reads each key-value block once per request for all of its query tokens, and spreads requests of different lengths over the whole card. Steps A1 and A2 use the same two ideas. That kernel reads a 16-bit cache and doesn't support this GPU.
- FlashInfer pull request [10152](https://github.com/flashinfer-ai/flashinfer/pull/10152) proposes decode over a paged 4-bit cache for an older architecture, sm_90, with a page layout of its own.
- FlashInfer's `deco_attention` runs on this GPU with a 4-bit cache for image generation. It has no paged cache.
- FlashInfer issue [4858](https://github.com/flashinfer-ai/flashinfer/issues/4858) asks for paged prefill on this GPU with 8-bit multiplies, over a cache that isn't compressed.

### Q5 Next To FlashInfer's 8-Bit Prefill Kernel

Both round the queries, keys, values and attention weights to the same 8-bit format (E4M3). The links go to FlashInfer's source.

| Part of the kernel | FlashInfer 0.7.8 on sm_100 and sm_103 | Q5 on sm_120 | Same? |
|---|---|---|---|
| Queries | 8 bits, [already rounded by the caller](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.8/flashinfer/cake_fmha.py#L9228-L9234) | 8 bits, rounded inside the kernel | Same format, different place |
| Keys and values | 4-bit number times its scale, [rounded once to 8 bits](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.8/csrc/cake_fmha_context_nvfp4/cake_fmha_context_nvfp4_611ee6aa818250537852_kernel.cu#L322-L324) | 4-bit number times its scale, rounded once to 8 bits | Yes |
| Softmax | [32 bits](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.8/csrc/cake_fmha_context_nvfp4/cake_fmha_context_nvfp4_611ee6aa818250537852_kernel.cu#L1030-L1038) | 32 bits | Yes |
| Attention weights | [Rounded to 8 bits](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.8/csrc/cake_fmha_context_nvfp4/cake_fmha_context_nvfp4_611ee6aa818250537852_kernel.cu#L1089-L1090) after the softmax | Rounded to 8 bits after the softmax | Yes |
| Both multiplies | [8-bit inputs](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.8/csrc/cake_fmha_context_nvfp4/cake_fmha_context_nvfp4_611ee6aa818250537852_kernel.cu#L3086), 32-bit sums | 8-bit inputs, 32-bit sums | Yes |
| Scale that keeps the weights in range | [One per query token and head](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.8/csrc/cake_fmha_context_nvfp4/cake_fmha_context_nvfp4_611ee6aa818250537852_kernel.cu#L1017), set by the largest weight so far | One for every 32 keys | No |
| Total the weights are divided by | Sum of the weights [before rounding](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.8/csrc/cake_fmha_context_nvfp4/cake_fmha_context_nvfp4_611ee6aa818250537852_kernel.cu#L1083) | Sum of the rounded weights | No |
| Output | [Rounded to 8 bits](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.8/csrc/cake_fmha_context_nvfp4/cake_fmha_context_nvfp4_611ee6aa818250537852_kernel.cu#L2880-L2881) | 16 bits | No |
| Unpacking the cache | Inside the attention kernel, for each piece of work. FlashInfer's second prefill kernel, for sm_100 only, [unpacks once per call](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.8/csrc/cake_fmha_super_nvfp4/prefill.cu#L16-L17) in a kernel of its own | Once per call, in a small kernel of its own | Only for the second kernel |

FlashInfer's kernels can't run on this card. They are built for other architectures, and they expect pages of 16 or 128 tokens where this cache has 64. The two were compared by reading the code, not by measuring speed or accuracy.

## Reproduce

### What You Need

- **GPU:** one RTX PRO 6000 Blackwell Server Edition with nothing else running on it.
- **Root access:** `sudo` for locking the GPU clock.
- **Software:** Linux, driver 620.85.02, CUDA Toolkit 13.2 and [uv](https://docs.astral.sh/uv/). All versions are in [`env/versions.md`](env/versions.md).
- **Recorded inputs:** the attention calls recorded from the server, 0.7 GB for prefill and 8.8 GB for decode. `scripts/fetch_inputs.sh` downloads them from the `v1.0` release into `out/`. The documents behind them are vLLM's documentation and the source of Python's standard library.
- **For the server runs only:** the two checkpoints, side by side in one folder.

| Checkpoint | Revision |
|---|---|
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `10be8b0abc62ea899ac715f7d9ad29517b203604` |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | `29586efd3008f8df8f0c6fd573ec283e3cd85e43` |

### Run

Run these from the top folder of the repo. `GPU` is the card's UUID from `nvidia-smi -L`.

| What | Command |
|---|---|
| Install | `env/setup.sh` |
| Download the recorded inputs | `scripts/fetch_inputs.sh` |
| Correctness tests | `. env/activate.sh && pytest tests` |
| One kernel | `bench/run.sh $GPU quick python bench/mg_attn_decode_bench.py --impl file:kernels/decode/A13.py --timed-only` |
| Kernel bench | `GPU=$GPU scripts/kernel_chain.sh` |
| Split sizes of FA2 for decode, after the kernel bench | `PYTHONPATH=$PWD/.venv-fi078 bench/run.sh $GPU fa2-tune python bench/mg_fa2_decode_tune.py` |
| FlashInfer's own benchmark | `GPU=$GPU FI_SRC=<FlashInfer 0.7.8 source> scripts/fi_bench.sh` |
| Card limits | `microbench/run.sh $GPU` |
| Summaries and figures, from the results in this repo | `python3 scripts/summarize.py && python3 scripts/make_figures.py` |
| Server runs | `GPU=$GPU MODEL_DIR=<folder> VLLM_SRC=$PWD/out/vllm bench/e2e/server_chain.sh` |
| Quality check | The same variables, with `bench/e2e/quality_chain.sh`, then `bench/e2e/quality_chain_decode.sh` |

The scripts stop if another program is using the GPU.

**A rerun writes to `out/`, but the summaries and figures are made from `results/`.** To get them for your own run, copy its files over first, leaving out the lines for parts you didn't run:

```bash
cp out/kernel-bench/*.jsonl results/kernel-bench/
cp out/fi-bench/*.csv out/fi-bench/*.log out/fi-bench/*.jsonl results/flashinfer-bench/
cp out/microbench/*.jsonl results/microbench/
cp out/server/results/rel-*.json results/server/
python3 scripts/summarize.py && python3 scripts/make_figures.py
```

`git diff results` then shows how your run differs, and `git checkout results figures` brings the published files back.

**The quality runs are compared with their own script.** The first name is the baseline, and the output is JSON with one value per document. The ± values under Answer Quality are the spread of those values:

```bash
cd out/server
../../.venv/bin/python ../../bench/e2e/quality_compare.py marlin-stock marlin-Q5 marlin-P6          # plain text
../../.venv/bin/python ../../bench/e2e/quality_compare.py marlin2-stock marlin2-Q5 marlin2-P6       # chat prompt, questions, images
../../.venv/bin/python ../../bench/e2e/quality_compare.py marlin2-stock marlin3-A13 marlin3-A13-Q5  # questions with A13
```

## Limits

- The kernels were tested on one model, one GPU and one load. They are compiled for sm_120.
- Q5 is slower than the stock kernel when the context is short: at 2,048 keys the stock kernel wins.
- Q5 changes the arithmetic. P6 is the choice where the output has to stay as exact as the stock kernel's.
- A13 doesn't handle three rare inputs. It reads an invalid (NaN) scale in the cache as a normal number. If all scores of one page overflow, the whole output row becomes NaN. A request of length 0 between other requests may make the kernel wait forever. The first two were reproduced on another version of the same code. The third was shown with a model of the schedule, not on a GPU. None of the three occurs in the recorded calls.

## Layout

| Folder | Contents |
|---|---|
| `kernels/` | Every kept step: `decode` (A0 to A13), `prefill` (P0 to P6), `prefill_q8` (Q1 to Q5) |
| `bench/` | Benches, references and correctness cases; the server test and the vLLM plug-in are in `bench/e2e/` |
| `figures/` | The figures, drawn from the results by `scripts/make_figures.py` |
| `microbench/` | Programs that measure the card's limits |
| `scripts/` | The commands that produced the results, and the summaries |
| `tests/` | The correctness checks as pytest |
| `tools/` | Clock lock, profiler and memory-checker wrappers |
| `env/` | Setup and versions |
| `results/` | Raw results and summaries |

The [`v1.0` release](https://github.com/emcthye/muse-glimmer-1.5-attention-sm120/releases/tag/v1.0) holds the files that are too large for git: the recorded inputs, and the 24 Nsight Compute reports behind [`results/profiles/summary.md`](results/profiles/summary.md) (4.0 GB). Host names, addresses and folder names in the reports were replaced by `redacted`. Their metrics and assembly code are unchanged.

## License

Apache-2.0. See [LICENSE](LICENSE).
