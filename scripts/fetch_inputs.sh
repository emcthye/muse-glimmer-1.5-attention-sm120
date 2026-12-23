#!/usr/bin/env bash
# Download the recorded attention inputs from this repo's v1.0 release, check them, and put them where the benches look.
# Usage: scripts/fetch_inputs.sh [decode|prefill|all]     (default all: 0.7 GB for prefill, 8.8 GB for decode)
# Large files are stored in two parts (<name>.part0, .part1), because a release file can hold at most 2 GB.
# Files that are already in place are kept. Env: BASE_URL to download from somewhere else.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE_URL=${BASE_URL:-https://github.com/emcthye/muse-glimmer-1.5-attention-sm120/releases/download/v1.0}
SETS=${1:-all}; [ "$SETS" != all ] || SETS="decode prefill"
mkdir -p out/inputs-download; cd out/inputs-download
get() { [ -f "$1" ] || { curl -fL --retry 5 -C - -o "$1.tmp" "$BASE_URL/$1" && mv "$1.tmp" "$1"; }; }
rm -f SHA256SUMS; get SHA256SUMS
check() {
  [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$(awk -v f="$1" '$2 == f {print $1}' SHA256SUMS)" ] ||
    { echo "$1 is damaged; delete out/inputs-download/$1 and run this again" >&2; exit 1; }
}
for s in $SETS; do
  case $s in decode|prefill) ;; *) echo "unknown set: $s" >&2; exit 2;; esac
  dst=../muse-attn-$s-data; mkdir -p "$dst"
  # In the release the files carry the set's name, e.g. decode-L06_s60.pt
  for a in $(awk '{print $2}' SHA256SUMS | grep "^$s-.*\.pt" | sed 's/\.part[0-9]$//' | sort -u); do
    f=$dst/${a#"$s"-}
    [ -f "$f" ] && continue
    parts=$(awk '{print $2}' SHA256SUMS | grep -E "^$a(\.part[0-9])?\$" | sort)
    for p in $parts; do get "$p"; check "$p"; done
    # shellcheck disable=SC2086
    cat $parts > "$f.tmp"; mv "$f.tmp" "$f"; rm -f $parts
    echo "$f"
  done
done
echo "inputs ready"
