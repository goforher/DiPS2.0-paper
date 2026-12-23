#!/usr/bin/env bash
# Called locally after the owner-local job has exited and its observer has finished.
set -euo pipefail
tag=$1
n=$2
[[ "$tag" =~ ^[a-z0-9-]+$ ]] && [[ "$n" = 1 || "$n" = 2 ]]
dir=$(cd "$(dirname "$0")/.." && pwd)
target="$dir/$tag"
mkdir -p "$target"
extra=""
if [[ "$n" == 2 ]]; then extra="jobs/$tag/worker2.json"; fi
for ((worker=1; worker<=n; worker++)); do
  for rank in 0 1 2 3; do
    extra+=" jobs/$tag/runs/worker$worker/training/rank-$rank.json"
  done
done
ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes ailab@10.201.6.9 \
  "cd /data/di-ps/deployment-hardware-20261210-mx1 && tar -czf - control/runtime-patch.json control/measurement-policy.json records/$tag jobs/$tag/master.json jobs/$tag/launch.json jobs/$tag/ps0.json jobs/$tag/state/master.json jobs/$tag/worker1.json jobs/$tag/runs/ps0/result.json $extra" \
  > "$target/receipts.tgz"
tar -xzf "$target/receipts.tgz" -C "$target"
