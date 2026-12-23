# Profiler Counters

Nsight Compute counters for one call of each kept step on layer 6: decode at 6 tokens per user, prefill at 188,416 keys, SM clock locked at 2,250 MHz. `stock` is the kernel vLLM calls. The profiles were taken while each step was developed, with FlashInfer 0.7.7, so the times differ a little from the final bench. For Q4 and Q5 they cover the main kernel, not the short one that unpacks the pages first. Made by `scripts/summarize.py` from `counters.jsonl`, which `scripts/profile_counters.py` read from the reports.

| Kernel | Time, µs | Blocks | Registers per thread | Multiply units busy | SMs active | Instructions, billions | Stack accesses, millions | Read from DRAM, MB |
|---|---|---|---|---|---|---|---|---|
| dec-stock | 5,545 | 306 | 214 | 43.2% | 81% | 3.01 | 0.0 | 2,952 |
| dec-A0 | 15,755 | 612 | 128 | 14.3% | 78% | 6.82 | 0.0 | 3,275 |
| dec-A1 | 12,079 | 102 | 255 | 18.6% | 51% | 2.42 | 58.3 | 2,926 |
| dec-A2 | 5,919 | 188 | 255 | 38.2% | 98% | 2.36 | 27.9 | 2,927 |
| dec-A4 | 4,746 | 188 | 255 | 48.7% | 100% | 2.53 | 15.2 | 2,923 |
| dec-A5 | 4,184 | 188 | 255 | 54.7% | 100% | 2.63 | 16.5 | 2,924 |
| dec-A6 | 4,012 | 188 | 255 | 57.6% | 100% | 2.60 | 16.5 | 2,924 |
| dec-A7 | 3,867 | 188 | 255 | 59.8% | 99% | 2.32 | 24.1 | 2,924 |
| dec-A8 | 3,513 | 188 | 255 | 66.2% | 100% | 2.19 | 16.5 | 2,924 |
| dec-A9 | 3,280 | 188 | 255 | 70.8% | 100% | 1.94 | 9.0 | 2,924 |
| dec-A12 | 3,183 | 188 | 254 | 73.7% | 99% | 1.67 | 0.0 | 2,923 |
| dec-A13 | 3,178 | 188 | 254 | 74.2% | 98% | 1.67 | 0.0 | 2,924 |
| pre-stock | 24,545 | 512 | 246 | 60.1% | 88% | 11.40 | 0.0 | 71 |
| pre-P0 | 32,452 | 1024 | 254 | 44.1% | 92% | 22.73 | 0.0 | 71 |
| pre-P1 | 33,736 | 256 | 255 | 42.0% | 68% | 10.81 | 84.0 | 71 |
| pre-P2 | 23,326 | 188 | 255 | 61.6% | 99% | 11.41 | 266.9 | 71 |
| pre-P4 | 23,347 | 188 | 255 | 61.5% | 99% | 11.41 | 266.9 | 71 |
| pre-P5 | 22,255 | 188 | 255 | 64.5% | 99% | 11.39 | 60.0 | 71 |
| pre-P6 | 19,760 | 188 | 255 | 73.1% | 100% | 8.50 | 60.0 | 71 |
| pre-Q1 | 19,099 | 188 | 255 | 39.0% | 97% | 7.35 | 276.2 | 72 |
| pre-Q2 | 13,999 | 188 | 255 | 53.3% | 99% | 7.40 | 51.0 | 72 |
| pre-Q3 | 13,573 | 188 | 255 | 54.9% | 99% | 7.49 | 21.0 | 72 |
| pre-Q4 | 11,195 | 188 | 255 | 66.8% | 99% | 5.96 | 6.4 | 157 |
| pre-Q5 | 10,338 | 188 | 255 | 73.7% | 99% | 6.00 | 6.4 | 157 |
