#!/bin/bash
# FlashInfer 0.7.8's own benchmark tool at this project's two shapes, on the tool's own random inputs, with and without autotune.
# Prefill lists only fa2 and auto: cute-dsl-prims, the packed FP8 kernel, raises an error on a 4-bit cache and stops the tool.
# FI_SRC = a FlashInfer 0.7.8 source folder (its benchmarks/ are not in the installed package).   usage: GPU=<uuid> ./fi_bench.sh
: "${GPU:?}"; : "${FI_SRC:?a FlashInfer 0.7.8 source folder}"
cd "$(dirname "$0")/.."; O=$PWD/out/fi-bench; mkdir -p $O; rm -f $O/DONE $O/project-bench.jsonl; W=$PWD
export PYTHONPATH=$W/.venv-fi078:$FI_SRC/benchmarks
COMMON="--page_size 64 --num_qo_heads 32 --num_kv_heads 2 --head_dim_qk 128 --head_dim_vo 128 --q_dtype bfloat16 --kv_dtype nvfp4 --out_dtype bfloat16 --num_iters 20 --use_cuda_events --refcheck --allow_output_mismatch -v"
one() { # one <name> <args>
  local n=$1; shift
  "$W/bench/run.sh" "$GPU" "fi-$n" python $FI_SRC/benchmarks/flashinfer_benchmark.py $COMMON "$@" --output_path $O/$n.csv > $O/$n.log 2>&1
  echo "$(date -u +%T) $n rc=$? $(grep -cE '^\[PERF\]' $O/$n.log) PERF lines"
}
D="--routine BatchDecodeWithPagedKVCacheWrapper --backends xqa trtllm-native fa2 fa2_tc cudnn --batch_size 51 --s_qo 6 --s_kv 198603 --spec_dec_mask causal"
P="--routine BatchPrefillWithPagedKVCacheWrapper --backends fa2 auto --batch_size 1 --s_qo 2048 --s_kv 188416 --causal"
one decode $D; one decode-autotune $D --autotune; one prefill $P; one prefill-autotune $P --autotune
"$W/bench/run.sh" "$GPU" fi-inputs python bench/mg_fi_inputs.py --out $O/project-bench.jsonl > $O/project-bench.log 2>&1; echo "$(date -u +%T) project bench rc=$?"
echo DONE > $O/DONE
