# Server Runs

Each cell is the median over the runs of an arm, with the lowest and highest run in brackets. A run's value is the mean of its three measuring windows. An arm's name gives its decode kernel, then its prefill kernel; `d15` is stock with vLLM's default of 15 draft tokens instead of 5. Made by `scripts/summarize.py` from the `.json` files here.

| Measure | A13-Q5 (3 runs) | A13-stock (3 runs) | stock-stock-d15 (1 run) | stock-stock (3 runs) |
|---|---|---|---|---|
| fill | 1,207.07 (1,205.07–1,217.05) | 1,628.50 (1,627.47–1,634.53) | 2,186.04 | 1,693.58 (1,693.56–1,713.58) |
| ttft50 | 557.08 (555.89–568.55) | 760.81 (760.06–763.16) | 898.12 | 774.52 (774.52–790.44) |
| ttft99 | 1,206.81 (1,203.99–1,216.08) | 1,627.98 (1,627.20–1,633.75) | 2,185.35 | 1,693.09 (1,692.96–1,712.74) |
| users | 51.00 (51.00–51.00) | 51.00 (51.00–51.00) | 51.00 | 51.00 (51.00–51.00) |
| chunks | 11,219.67 (10,489.00–11,543.00) | 10,744.00 (10,506.00–11,442.67) | 11,057.00 | 11,916.00 (11,474.33–12,172.00) |
| running | 51.00 (51.00–51.00) | 51.00 (51.00–51.00) | 51.00 | 51.00 (51.00–51.00) |
| waiting | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 | 0.00 (0.00–0.00) |
| window_s | 60.78 (60.77–60.80) | 60.76 (60.74–60.80) | 60.66 | 60.76 (60.68–60.83) |
| gen_tok_s | 1,458.80 (1,419.66–1,463.97) | 1,420.52 (1,417.12–1,426.59) | 530.10 | 1,118.34 (1,113.51–1,119.16) |
| drafts_per_s | 547.74 (547.45–547.92) | 547.99 (547.54–548.30) | 192.83 | 423.70 (422.74–423.88) |
| draft_tokens_per_draft | 5.00 (5.00–5.00) | 5.00 (5.00–5.00) | 15.00 | 5.00 (5.00–5.00) |
| accepted_per_draft | 1.66 (1.59–1.67) | 1.59 (1.59–1.60) | 1.75 | 1.64 (1.63–1.64) |
| step_ms_est | 93.11 (93.08–93.16) | 93.07 (93.02–93.15) | 264.49 | 120.37 (120.32–120.64) |
| kv_usage | 0.61 (0.61–0.61) | 0.61 (0.61–0.61) | 0.61 | 0.61 (0.61–0.61) |
| preemptions | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 | 0.00 (0.00–0.00) |
| finished_users | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 | 0.00 (0.00–0.00) |
| tpot_p50 | 34.89 (34.61–35.73) | 35.50 (35.48–35.53) | 93.71 | 45.24 (44.61–45.48) |
| tpot_p90 | 41.48 (41.34–43.98) | 43.48 (43.44–44.69) | 127.20 | 56.20 (54.78–56.63) |
| tpot_p99 | 46.71 (45.80–47.78) | 47.56 (47.07–47.65) | 150.24 | 60.89 (60.06–62.52) |
| chunk_gap_p50 | 277.74 (269.43–291.69) | 284.85 (273.93–295.78) | 278.54 | 259.57 (252.86–270.16) |
| chunk_gap_p90 | 293.33 (286.05–313.71) | 303.16 (291.96–317.53) | 283.61 | 272.64 (262.01–279.88) |
| chunk_gap_p99 | 322.94 (307.29–355.14) | 327.91 (316.99–349.97) | 303.88 | 291.16 (274.37–296.76) |

## Do The Numbers Add Up?

The model has 13 of these layers. The predictions use the kernel bench without the clock lock, because the server has none.

| Saving | Predicted from the kernel bench | Measured in the server |
|---|---|---|
| A13, per decode step | 28.8 ms | 27.3 ms |
| Q5, until all 51 users are decoding | 418 s | 421 s |

For Q5, a prompt of 190,000 tokens is 93 chunks. Reading between the four timed context lengths gives 14.1 s of attention per prompt with the stock kernel and 5.9 s with Q5.
