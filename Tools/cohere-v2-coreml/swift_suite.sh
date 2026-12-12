#!/bin/zsh
# The three parity sets through the Swift pipeline (`fluidaudiocli cohere-v2-parity`) for one model folder, then the
# checks against the fp32 PyTorch reference and against another Swift run (the Mac fp16 build by default).
#
#   swift_suite.sh <model folder> <out folder> [cohere-v2-parity flags, e.g. --encoder-compute ane]
#
# Sets: the 990-clip quick-set subset (quick1000.jsonl), the 250 multilingual parity clips (clips.jsonl) and the 11
# long files. Runs from Datasets/cohere-v2-coreml; resumes a stopped run (the CLI skips finished clips).
# COMPARE=<folder of another run with quick.jsonl, parity.jsonl, long/> (default nano/fp16), SIZE=nano|2b.
set -euo pipefail
here=${0:A:h}
repo=${here:h:h}
model=${1:A}
out=${2:A}
shift 2
size=${SIZE:-nano}
data=$repo/Datasets/cohere-v2-coreml
compare=${${COMPARE:-$data/$size/fp16}:A}
cli=$repo/.build/release/fluidaudiocli
quick_python=$HOME/Documents/mac_apps/FluidSpeechTraining/Tools/speech-quick-set/.venv/bin/python
mkdir -p $out
cd $data
export HF_HUB_OFFLINE=1

[[ -x $cli ]] || (cd $repo && swift build -c release --product fluidaudiocli)
long=($repo/Datasets/cohere-v2-longaudio/files/*.wav)
long_flags=()
for f in $long; do long_flags+=(--long $f); done

$cli cohere-v2-parity --model-dir $model --clips clips.jsonl --out $out/parity.jsonl --long-out $out/long \
    $long_flags "$@" > $out/parity.log 2>&1
$cli cohere-v2-parity --model-dir $model --clips quick1000.jsonl --out $out/quick.jsonl "$@" > $out/quick.log 2>&1

.venv-ref/bin/python $here/swift_check.py --ref $size/ref --swift $out/parity.jsonl --out $out/parity_summary.json \
    > $out/parity_check.txt 2>&1
.venv-ref/bin/python $here/long_check.py --ref $size/ref-long --swift $out/long --out $out/long_check.json \
    > $out/long_check.txt 2>&1
$quick_python $here/quick_subset_check.py --ref $size/quick-ref/summary.jsonl --swift $out/quick.jsonl \
    --out $out/quick_subset.json > $out/quick_check.txt 2>&1
.venv-ref/bin/python $here/compare_runs.py --a $compare --b $out --out $out/compare.json > $out/compare.txt 2>&1
rg "^(all|mean)|load|footprint" $out/parity_check.txt $out/quick_check.txt $out/parity.log $out/quick.log || true
cat $out/compare.txt
