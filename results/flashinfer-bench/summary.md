# FlashInfer's Own Benchmark Tool

Median time per call in µs on random inputs, made the way the tool makes them: 51 requests of 198,603 keys and 6 tokens for decode, one chunk of 2,048 tokens and 188,416 keys for prefill. The SM clock is locked at 2,250 MHz for both. Made by `scripts/summarize.py` from the files here.

| Call | Kernel | The tool | The tool, autotuned | This project's bench (p10–p90) | Relative L2 error | Within the limits |
|---|---|---|---|---|---|---|
| decode | xqa | 5,291.0 | 5,290.0 | 5,525.5 (5,499.1–5,545.4) | 0.003346 | yes |
| decode | trtllm-native | 5,291.0 | 5,291.0 | | | |
| decode | xqa-heads-first |  |  | 5,289.0 (5,286.7–5,293.1) | 0.003346 | yes |
| decode | fa2 |  |  | 5,302.2 (5,295.1–5,305.5) | 0.003208 | yes |
| decode | A13 |  |  | 3,107.8 (3,098.4–3,121.1) | 0.002552 | yes |
| prefill | fa2 | 24,892.0 | 24,883.0 | 24,908.8 (24,875.0–24,922.5) | 0.002590 | no |
| prefill | auto | 24,866.0 | 24,870.0 | | | |
| prefill | P6 |  |  | 19,896.3 (19,892.2–19,900.6) | 0.002564 | no |
| prefill | Q5 |  |  | 10,257.4 (10,250.4–10,261.5) | 0.000532 | yes |

- **The two XQA columns differ because of the cache layout.** The tool stores the cache with heads first; vLLM stores it with tokens first, and this project's bench follows vLLM. Timed in the tool's layout, this bench gives 5,289.0 µs for XQA.
- **The tool can't time FA2 for decode here.** It skips FA2 when a request has several draft tokens.
- **FA2 and P6 miss the project's prefill limit of 0.0016 on these inputs, by the same amount.** The limit was set on recorded calls. Random keys and values average out to outputs near zero, and no error is larger than 1/128 of the largest value in its output row, which is one rounding step of the 16-bit output format. Because the outputs are this small, the limit on single elements says little here.
