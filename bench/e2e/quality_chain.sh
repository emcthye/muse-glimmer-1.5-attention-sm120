#!/bin/bash
# The quality check with Marlin for the weight-only 4-bit linear layers. This vLLM picks Humming by default, and with it the same server gives
# the same document a different score each time. With Marlin the scores repeat bit for bit, so a difference between arms comes from the kernel.
# Pass 1 is plain-text scoring; pass 2 is scoring in the chat frame, retrieval and media.
: "${GPU:?}"; cd "$(dirname "$0")"; O=$(cd ../..; pwd)/out/server/logs; mkdir -p "$O"
export DOCS=24 MG_KERN_VERIFY_EVERY=50 EXTRA='--kernel-config {"linear_backend_per_quant":{"nvfp4_w4a16":"marlin"}}'
run() { for k in stock Q5 P6; do MG_KERN_VERIFY=$([ $k = stock ] || echo $O/$1-$k.verify) PARTS=$2 ./arm.sh $1-$k stock $k quality; done; }
run marlin nllraw; echo PASS1_DONE
run marlin2 nll,qa,media
