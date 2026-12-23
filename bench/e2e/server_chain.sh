#!/bin/bash
# Three arms, three runs each, in rotated order, then one stock run at the default 15 drafts (what tuning the baseline gives).
: "${GPU:?}"; cd "$(dirname "$0")"
for a in "stock stock 1" "A13 stock 1" "A13 Q5 1" "A13 stock 2" "A13 Q5 2" "stock stock 2" "A13 Q5 3" "stock stock 3" "A13 stock 3"; do set -- $a; SEED=51 ./arm.sh rel-$1-$2-r$3 $1 $2 full; done
DRAFTS=15 SEED=51 ./arm.sh rel-stock-stock-d15 stock stock full
