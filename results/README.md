# Results

| Folder | What it holds | Made by |
|---|---|---|
| `kernel-bench/` | One line per kernel and case, with all 20 samples; `summary.md` has the tables | `scripts/kernel_chain.sh`, then `scripts/summarize.py` |
| `server/` | One file per server run; `summary.md` compares the arms | `bench/e2e/server_chain.sh`, then `scripts/summarize.py` |
| `quality/` | Scores and answers of the server with each kernel; `summary.md` compares the arms | `bench/e2e/quality_chain.sh` and `quality_chain_decode.sh`, `bench/e2e/quality_compare.py`, then `scripts/summarize.py` |
| `flashinfer-bench/` | Output of FlashInfer's own benchmark tool | FlashInfer 0.7.8 |
| `profiles/` | Nsight Compute counters for each kept step; `summary.md` has the table | `tools/ncu.sh`, `scripts/profile_counters.py`, then `scripts/summarize.py` |
| `microbench/` | Measured limits of the card: DRAM, L2 and tensor-core rates | `microbench/run.sh` |

A file name in `kernel-bench/` reads `<dec or pre>-<kernel>.r<round>.jsonl`. Round 1 runs every correctness case, rounds 2 and 3 repeat the timing in another order, and `default0` is the pass without the clock lock. `@077` and `@078` give the FlashInfer version.

`failed-attempts.md` lists the steps that brought no gain, with what was measured.

The rates in `microbench/` were measured in an earlier session on a card of the same model.

The files in `quality/` are shortened. The text of an answer is kept only when the answer was wrong, and the score of every single token is left out. The images and videos aren't in this repo either, so that part of the check needs your own.
