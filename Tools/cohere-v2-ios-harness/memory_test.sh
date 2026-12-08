#!/bin/zsh
# Memory on the phone, step by step: load, one window of each shape (twice), a live transcription.
#
#   memory_test.sh <device id> <model folder> <tag> [harness flags, e.g. --heads-compute ane]
#
# SKIP_BUILD=1 reuses the installed app. Log: Datasets/cohere-v2-coreml/phone-runs/<device>/<model>-mem-<tag>/log.txt.
# The phone must be unlocked.
set -euo pipefail
here=${0:A:h}
repo=${here:h:h}
device=$1
model=${2:A}
tag=$3
shift 3
name=${model:t}
bundle=com.fluidvoice.cohere-bench
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
data=$repo/Datasets/cohere-v2-coreml
runs=$data/phone-runs/$device
derived=${TMPDIR:-/tmp}/cohere-bench-dd
mkdir -p $runs

if [[ -z ${SKIP_BUILD:-} ]]; then
    (cd $here && xcodegen generate -q)
    xcodebuild -project $here/CohereBench.xcodeproj -scheme CohereBench -configuration Release \
        -destination 'generic/platform=iOS' -derivedDataPath $derived build -quiet
    xcrun devicectl device install app --device $device $derived/Build/Products/Release-iphoneos/CohereBench.app
fi
xcrun devicectl device copy to --device $device --domain-type appDataContainer --domain-identifier $bundle \
    --source $model --destination Documents/models/$name --timeout 600 >/dev/null
xcrun devicectl device copy to --device $device --domain-type appDataContainer --domain-identifier $bundle \
    --source $data/phone-set/long --destination Documents/long --timeout 600 >/dev/null

out=$name-mem-$tag
xcrun devicectl device process launch --terminate-existing --device $device $bundle -- \
    --model $name --memory-steps long/longB_en.wav --load-only --out $out "$@" >/dev/null
pulled=$runs/$out
rm -rf $pulled
for attempt in {1..120}; do
    if xcrun devicectl device copy from --device $device --domain-type appDataContainer \
        --domain-identifier $bundle --source Documents/results/$out --destination $pulled \
        --timeout 120 >/dev/null 2>&1 && [[ -f $pulled/done ]]; then
        break
    fi
    rm -rf $pulled
    sleep 10
done
[[ -f $pulled/done ]] || { echo "no results from the phone for $out"; exit 1; }
xcrun devicectl device process launch --terminate-existing --device $device $bundle >/dev/null
echo "== $out"
cat $pulled/log.txt
