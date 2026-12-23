# Environment

Every timing in `results/kernel-bench/` and `results/server/` was measured on this stack.

| Part | Version |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition: architecture sm_120, 128 MiB L2 cache, 96 GB GDDR7 |
| Clock | Locked at 2,250 MHz for kernel timing (`bench/run.sh`). The server runs have no clock lock |
| Driver | 620.85.02 |
| CUDA Toolkit | 13.2 |
| Python | 3.12.14 |
| PyTorch, Triton | 2.14.0+cu132, 3.8.0 |
| CuTe DSL | nvidia-cutlass-dsl 4.8.0 |
| vLLM | main at commit `de6c57b3a1b586527be2f66134be88f963e6b5dc` |
| FlashInfer in the server | 0.7.7, the version that vLLM commit pins |
| FlashInfer in the kernel bench | 0.7.8. Its XQA and FA2 kernels are also timed at 0.7.7 |

`packages.txt` lists the installed Python packages. It leaves out one client library that vLLM installs and nothing in this repo uses.

**Root access.** The driver lets only an administrator lock the GPU's clock and read its performance counters. `tools/clocks.sh` and `tools/ncu.sh` therefore call `sudo`.
