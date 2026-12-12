#!/bin/bash
# Local conversion only. The upstream exporter is MIT licensed (see Sources/CohereV2Metal/LICENSE).
set -euo pipefail
if [ "$#" != 4 ]; then
    echo "Usage: $0 COHERE_METAL_CHECKOUT 2B_SNAPSHOT 2B_COREML_DIR NEW_OUTPUT_DIR" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
upstream=03ee5b8c0597c8bd414875944ddacbac96985d58
test -f "$2/config.json"
test -f "$3/cohere_v2.json"
test ! -e "$4" || { echo "Choose an unused output folder" >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git -C "$1" show "$upstream:tools/export.py" > "$tmp/export.py"
patch -s "$tmp/export.py" < "$here/compact.patch"
python3 "$tmp/export.py" --model-dir "$2" --out "$tmp/model" --encoder-quant q4b16 --decoder-quant q8
python3 "$here/package.py" "$tmp/model" "$3" "$4"
