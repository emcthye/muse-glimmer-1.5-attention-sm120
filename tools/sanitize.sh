#!/usr/bin/env bash
# Run a command under compute-sanitizer's four tools (memcheck, racecheck, synccheck, initcheck), one after another.
# Usage: tools/sanitize.sh <command ...>
#        e.g. tools/sanitize.sh python bench/mg_attn_decode_bench.py --impl file:kernels/decode/A13.py --only first_1 --reps 1
# Env:   SANITIZE_OUT (default out/sanitize) for <tool>.log; SANITIZE_TOOLS to run only some of the four.
# Exit code 0 only if every tool reports 0 errors.
set -uo pipefail
cd "$(dirname "$0")/.."
. env/activate.sh
OUTDIR=${SANITIZE_OUT:-out/sanitize}
mkdir -p "$OUTDIR"
rc=0
for tool in ${SANITIZE_TOOLS:-memcheck racecheck synccheck initcheck}; do
  # Racecheck slows a kernel down by orders of magnitude, so it skips PyTorch's own kernels (the reference and the
  # comparison). The other tools check everything; initcheck has to, because it follows every write.
  opts=(); [ "$tool" = racecheck ] && opts=(--kernel-name-exclude kernel_substring=2at6native)
  # --report-api-errors no: libraries probe for CUDA versions newer than the driver (13.2) and get "invalid
  # value" back by design; those API return codes are not kernel bugs. Device-side errors are still all reported.
  "$CUDA_HOME/bin/compute-sanitizer" --tool "$tool" "${opts[@]}" --error-exitcode 99 --target-processes all \
    --report-api-errors no --print-limit 1000 "$@" > "$OUTDIR/$tool.log" 2>&1
  r=$?
  echo "$tool: exit $r, $(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY' "$OUTDIR/$tool.log" | tail -1 | sed 's/^=* *//')"
  [ $r -eq 0 ] || rc=1
done
exit $rc
