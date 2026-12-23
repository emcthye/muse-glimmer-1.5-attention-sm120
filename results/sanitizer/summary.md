# compute-sanitizer runs

Run on 23 December 2026 on one RTX PRO 6000 Blackwell Server Edition (driver 620.85.02, CUDA 13.2), with `tools/sanitize.sh`. Each log is `<case>_<tool>.log`.

| Case | Input | memcheck | racecheck | synccheck | initcheck |
|---|---|---|---|---|---|
| `A13-1user` | decode, `first_1`: 1 request, 6 query tokens | 0 errors | 0 hazards | 0 errors | 0 errors |
| `A13-ragged` | decode, `ragged_T1`: requests of unequal length | 0 errors | no result | 0 errors | 0 errors |
| `A13-ragged-small` | decode, 5 requests of up to about 9,000 tokens, 1 and 6 query tokens | not run | 0 hazards | not run | not run |
| `P6-2K` | prefill, `sample_L06_d2K` | 0 errors | 0 hazards | 0 errors | 0 errors |
| `Q5-2K` | prefill, `sample_L06_d2K` | 0 errors | 0 hazards | 0 errors | 0 errors |

- **No result:** racecheck on `A13-ragged` was stopped at its limit of 3,000 seconds, before it could report. `A13-ragged-small` covers unequal lengths at a size that finishes. It uses generated input from a script that is not in this repo.
- **Skipped kernels:** racecheck left out PyTorch's own kernels, which only build the reference and compare the outputs.
