#!/bin/bash
# The 960 retrieval questions with the decode kernel A13: alone, and together with Q5. Same setup as pass 2 of quality_chain.sh.
: "${GPU:?}"; cd "$(dirname "$0")"; O=$(cd ../..; pwd)/out/server/logs; mkdir -p "$O"
export DOCS=24 PARTS=qa MG_KERN_VERIFY_EVERY=50 EXTRA='--kernel-config {"linear_backend_per_quant":{"nvfp4_w4a16":"marlin"}}'
MG_KERN_VERIFY=$O/marlin3-A13.verify ./arm.sh marlin3-A13 A13 stock quality
MG_KERN_VERIFY=$O/marlin3-A13-Q5.verify ./arm.sh marlin3-A13-Q5 A13 Q5 quality
