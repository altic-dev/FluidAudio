#!/bin/zsh
# One command for the phone: build and install the harness, copy a Cohere v2 model folder and the phone clip set,
# run the clips (first launch = cold Neural Engine compile, then a second, warm launch), pull the results and check
# them against the PyTorch reference and against the Mac run of the same build.
#
#   phone_test.sh <device id> <model folder> [harness flags, e.g. --decoder-compute gpu]
#
# DEVICE ids: Barath's 17 Pro Max F119CFCD-C602-5F2E-A338-8F414EBF8217, Prachi's 15 Pro
# 5119969E-273D-548C-AB1D-C299D143BE42. MAC_RUN=<swift_suite.sh output of the same build> adds the phone-vs-Mac line.
# Results: Datasets/cohere-v2-coreml/phone-runs/<device>/<model>-{cold,warm}/. The phone must be unlocked.
set -euo pipefail
here=${0:A:h}
repo=${here:h:h}
device=$1
model=${2:A}
shift 2
name=${model:t}
mac_run=${MAC_RUN:+${MAC_RUN:A}}
bundle=com.fluidvoice.cohere-bench
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
data=$repo/Datasets/cohere-v2-coreml
set_dir=$data/phone-set
runs=$data/phone-runs/$device
derived=${TMPDIR:-/tmp}/cohere-bench-dd
mkdir -p $runs

[[ -f $set_dir/phone_clips.jsonl ]] || $data/.venv-ref/bin/python $here/make_phone_set.py
(cd $here && xcodegen generate -q)
xcodebuild -project $here/CohereBench.xcodeproj -scheme CohereBench -configuration Release \
    -destination 'generic/platform=iOS' -derivedDataPath $derived build -quiet
xcrun devicectl device install app --device $device $derived/Build/Products/Release-iphoneos/CohereBench.app

copy_to() {
    xcrun devicectl device copy to --device $device --domain-type appDataContainer --domain-identifier $bundle \
        --source $1 --destination $2 --timeout 600
}
copy_to $model Documents/models/$name
copy_to $set_dir/clips Documents/clips
copy_to $set_dir/phone_clips.jsonl Documents/phone_clips.jsonl
copy_to $set_dir/long Documents/long

run() {
    local tag=$1
    shift
    xcrun devicectl device process launch --terminate-existing --device $device $bundle -- \
        --model $name --clips ${CLIPS:-phone_clips.jsonl} --long long/long12_ja.wav --long long/longB_en.wav \
        --stream long/longB_en.wav --stream long/long12_ja.wav \
        --out $name-$tag "$@"
    local pulled=$runs/$name-$tag
    rm -rf $pulled
    for attempt in {1..240}; do
        if xcrun devicectl device copy from --device $device --domain-type appDataContainer \
            --domain-identifier $bundle --source Documents/results/$name-$tag --destination $pulled \
            --timeout 120 >/dev/null 2>&1 && [[ -f $pulled/done ]]; then
            break
        fi
        rm -rf $pulled
        sleep 15
    done
    [[ -f $pulled/done ]] || { echo "no results from the phone for $tag"; exit 1; }
    cat $pulled/log.txt
}

run cold --load-probe "$@"
run warm "$@"
xcrun devicectl device process launch --terminate-existing --device $device $bundle

cd $data
for tag in cold warm; do
    pulled=$runs/$name-$tag
    .venv-ref/bin/python $repo/Tools/cohere-v2-coreml/swift_check.py --ref nano/ref --swift $pulled/results.jsonl \
        --out $pulled/parity_summary.json > $pulled/parity_check.txt 2>&1 || true
    if [[ -n $mac_run ]]; then
        mkdir -p $pulled/as-run
        cp $pulled/results.jsonl $pulled/as-run/parity.jsonl
        cp $pulled/results.jsonl $pulled/as-run/quick.jsonl
        cp -R $pulled/long $pulled/as-run/long 2>/dev/null || true
        .venv-ref/bin/python $repo/Tools/cohere-v2-coreml/compare_runs.py --a $mac_run --b $pulled/as-run \
            > $pulled/compare_mac.txt 2>&1 || true
        cat $pulled/compare_mac.txt
    fi
    rg "^all" $pulled/parity_check.txt || true
done
