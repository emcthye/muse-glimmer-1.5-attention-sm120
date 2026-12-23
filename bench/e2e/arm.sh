#!/bin/bash
# One arm: start its server, run one client, stop that server (only the process started here).
# usage: GPU=<uuid> ./arm.sh <tag> <decode> <prefill> smoke|full|quality      A13, Q5, P6, stock
T=$1 M=$4 P=${PORT:-8467}; cd "$(dirname "$0")/../.."; R=$PWD; K=$R/kernels; mkdir -p out/server/{results,logs}; ln -sfn "${VLLM_SRC:?a vLLM checkout: its docs are the prompt text}" out/server/vllm-src; cd out/server; rm -f logs/$T.done
path() { case $1 in stock) echo stock;; A*) echo $K/decode/$1.py;; P*) echo $K/prefill/$1.py;; Q*) echo $K/prefill_q8/$1.py;; esac; }
USED=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits); [ "$USED" -lt 100 ] || { echo "$T: GPU in use ($USED MiB)"; exit 3; }
export MG_KERN_DECODE=$(path $2) MG_KERN_PREFILL=$(path $3) PORT=$P
case $M in smoke) export EAGER=1 MG_KERN_VERIFY=$PWD/logs/$T.verify MG_KERN_VERIFY_EVERY=7; rm -f logs/$T.verify;; quality) export EAGER=1 GMU=0.60 MNS=16;; esac
setsid $R/bench/e2e/serve.sh $T & S=$!
for i in $(seq 1 900); do curl -sf -m 3 localhost:$P/health >/dev/null && break; kill -0 $S 2>/dev/null || { echo "$T: server died"; tail -5 logs/serve-$T.log; break; }; sleep 3; done
if curl -sf -m 3 localhost:$P/health >/dev/null; then echo "$T up $(date -u +%T)"; case $M in
  smoke) STAGES=4 SETTLE=3 WIN=10 SEED=71 $R/.venv/bin/python $R/bench/e2e/stage_bench.py $P muse-glimmer-1.5 4 60000 300 $T;;
  full) STAGES=51,51,51 SETTLE=20 WIN=60 SEED=${SEED:-51} $R/.venv/bin/python $R/bench/e2e/stage_bench.py $P muse-glimmer-1.5 51 190000 72000 $T;;
  quality) $R/.venv/bin/python $R/bench/e2e/quality_bench.py $P muse-glimmer-1.5 $T;; esac > logs/$T-client.out 2>&1; else echo "$T: not healthy, no client run"; fi
kill -- -$S 2>/dev/null; for i in $(seq 1 60); do kill -0 $S 2>/dev/null || break; sleep 1; done
for i in $(seq 1 60); do [ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ] && break; sleep 1; done
echo "$T done $(date -u +%T) $(tail -1 logs/$T-client.out | cut -c1-200)"; echo DONE > logs/$T.done
