#!/usr/bin/env bash
set -euo pipefail
b=/data/di-ps/deployment-hardware-20261210-mx1
deadline=$((SECONDS+7200))
until [[ -s "$b/records/fast-native2/exit" ]]; do
    (( SECONDS < deadline )) || exit 74
    sleep 5
done
[[ "$(cat "$b/records/fast-native2/exit")" = 0 ]]
test -s "$b/control/measurement-policy.json"
test -s "$b/records/fast-native2/formal-window.json"
read -r duration delay steps < <(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["windowSeconds"], d["slowWorkerDelaySeconds"],d["steps"])' "$b/control/measurement-policy.json")
for arm in normal slow; do
  lag=0
  if [[ "$arm" = slow ]]; then lag=$delay; fi
  tag="$arm-native1"
  test ! -e "$b/jobs/$tag"
  bash "$b/tools/run-with-window.sh" "$tag" 2 "$steps" "$lag" "$duration" > "$b/launch-logs/$tag.log" 2>&1
  test -s "$b/records/$tag/window.json"
done
