#!/bin/bash
# Kernel bench, one session on one card: every arm on the recorded inputs, SM clock locked at 2,250 MHz.
#   round 1   every kernel of the ladder and every FlashInfer path, all correctness cases, then the timed cases
#   rounds 2-3   baselines, final kernels and the small-gain steps again (timed cases only), order rotated
#   default   baselines and final kernels once with no clock lock
# usage: GPU=<uuid> ./kernel_chain.sh
: "${GPU:?}"; cd "$(dirname "$0")/.."; O=${OUT:-out/kernel-bench}; mkdir -p $O; rm -f $O/DONE
FI8=$PWD/.venv-fi078
arm() { # arm <round> <extra args> <name>
  local r=$1 x=$2 n=$3 pp= b f o
  case $n in
    dec-*@078|pre-*@078) pp=$FI8;; esac
  case $n in
    dec-stock-*) b=${n#dec-stock-}; b=${b%@*}; f="bench/mg_attn_decode_bench.py --stock --backend $b"; o=dec;;
    dec-*) f="bench/mg_attn_decode_bench.py --impl file:kernels/decode/${n#dec-}.py"; o=dec;;
    pre-stock-*) b=${n#pre-stock-}; b=${b%@*}; f="bench/mg_attn_prefill_bench.py --stock --backend $b"; o=pre;;
    pre-Q*) f="bench/mg_attn_prefill_bench.py --op muse_attn_prefill_q8 --impl file:kernels/prefill_q8/${n#pre-}.py"; o=pre;;
    pre-*) f="bench/mg_attn_prefill_bench.py --impl file:kernels/prefill/${n#pre-}.py"; o=pre;;
  esac
  local t0=$SECONDS
  PYTHONPATH=$pp bench/run.sh "$GPU" "rel-$r-$n" python $f --round ${r//[!0-9]/0} $x --out "$O/$n.r$r.jsonl" > "$O/$n.r$r.log" 2>&1
  echo "$(date -u +%T) round $r $n rc=$? $((SECONDS-t0))s $(tail -1 $O/$n.r$r.log | cut -c1-120)"
}
LADDER="dec-A0 dec-A1 dec-A2 dec-A4 dec-A5 dec-A6 dec-A7 dec-A8 dec-A9 dec-A12 dec-A13 pre-P0 pre-P1 pre-P2 pre-P4 pre-P5 pre-P6 pre-Q1 pre-Q2 pre-Q3 pre-Q4 pre-Q5"
STOCK="dec-stock-xqa@078 dec-stock-xqa@077 dec-stock-fa2@078 pre-stock-fa2@078 pre-stock-fa2@077"
CORE=(dec-stock-xqa@078 dec-stock-fa2@078 dec-A13 dec-A12 dec-A4 dec-A2 pre-stock-fa2@078 pre-P6 pre-P4 pre-P2 pre-Q5 pre-Q4)
for n in ${ONLY:-$STOCK $LADDER}; do arm 1 "" $n; done
[ -n "${ONLY:-}" ] && exit
N=${#CORE[@]}
for r in 2 3; do for ((k=0;k<N;k++)); do arm $r --timed-only ${CORE[$(((k*(r==2?1:N-1)+r*3)%N))]}; done; done
export SM_MHZ=default
for n in dec-stock-xqa@078 dec-stock-fa2@078 dec-A13 pre-stock-fa2@078 pre-P6 pre-Q5; do arm default0 --timed-only $n; done
echo DONE > $O/DONE
