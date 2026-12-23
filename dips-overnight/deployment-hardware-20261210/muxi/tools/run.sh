#!/usr/bin/env bash
set -euo pipefail
base=/data/di-ps/deployment-hardware-20261210-mx1
prior=/data/di-ps/overnight-20261202
tag=$1
workers=$2
steps=$3
delay=${4:-0}
window=${5:-0}
role_timeout=${6:-0}
[[ "$tag" =~ ^[a-z0-9-]+$ ]]
[[ "$workers" = 1 || "$workers" = 2 ]]
test -s "$base/control/database.dsn"
mkdir -p "$base/records/$tag"
exec 9>"$base/control/c500-allocation.lock"
flock -n 9
mx-smi >"$base/records/$tag/before-smi.txt"
grep -q 'no process found' "$base/records/$tag/before-smi.txt"
flags=(--pull never --network host --init --rm --user 1001:1001 --group-add 44 --shm-size 12g --ulimit memlock=-1:-1
 --mount "type=bind,src=$base,dst=$base" --mount "type=bind,src=$base/runtime,dst=/frozen,readonly"
 --mount "type=bind,src=$prior/layout-h/jobs/h181-b1,dst=/template,readonly"
 --mount "type=bind,src=/home/ailab/fzg/git/Di-PS-Distribute/migrations,dst=/migrations,readonly"
 --mount "type=bind,src=$prior/layout-h/provenance/vendor-qwen2.json,dst=/worker-contract.json,readonly"
 --mount "type=bind,src=$prior/shared,dst=/shared,readonly" --mount "type=bind,src=/data/di-ps/models/Qwen2.5-7B-Instruct,dst=/run-local/model,readonly"
 --mount "type=bind,src=/opt/mxdriver,dst=/opt/mxdriver,readonly"
 -e PYTHONPATH=/frozen/src -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp
 -e DI_PS_WORKER_IMAGE_CONTRACT=/worker-contract.json -e DI_PS_MEGATRON_SOURCE=/opt/di-ps/megatron -e DI_PS_ISOLATE_OPTIONAL_PACKAGES=1
 -e DI_PS_DATA_AUDIT=1 -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
 -e LD_LIBRARY_PATH=/opt/mxdriver/lib:/opt/maca/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib
 -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo -e MCCL_SOCKET_IFNAME=lo -e MCCL_P2P_DISABLE=0 -e MCCL_SHM_DISABLE=1 -e MACA_SMALL_PAGESIZE_ENABLE=1
 -e "DIPS_STUDY_SLOW_SECONDS=$delay")
image=sha256:912c1213ff84d82807907cf82690e6eef9ffdee1e2303c15bfeb3b6081d3f53d
py=/opt/di-ps-venv/bin/python
prepare="$base/tools/prepare.py"
if [[ "$role_timeout" != 0 ]]; then
    prepare="$base/tools/prepare-io-budget.py"
fi
docker run "${flags[@]}" --entrypoint "$py" "$image" "$prepare" "$tag" "$workers" "$steps" "$role_timeout"
if [[ "$window" != 0 ]]; then
    test -f "$base/control/capture_at_genesis.py"
    test -f "$base/control/contributions.py"
    docker run "${flags[@]}" --name "dips-mxobs-$tag" --entrypoint "$py" "$image" "$base/control/capture_at_genesis.py" \
      --job "$base/jobs/$tag" --seconds "$window" --out "$base/records/$tag/window.json" \
      > "$base/records/$tag/observer.log" 2>&1 &
    observer=$!
fi
date -u +%FT%TZ > "$base/records/$tag/start-utc"
set +e
docker run "${flags[@]}" --device /dev/dri --device /dev/mxcd --name "dips-mxdep-$tag" --entrypoint "$py" "$image" -m di_ps.distributed launch --plan "$base/jobs/$tag/launch.json"
status=$?
set -e
date -u +%FT%TZ > "$base/records/$tag/end-utc"
echo "$status" > "$base/records/$tag/exit"
mx-smi >"$base/records/$tag/after-smi.txt"
if [[ "$window" != 0 ]]; then
    if (( status != 0 )); then
        docker stop "dips-mxobs-$tag" >/dev/null 2>&1 || true
    fi
    wait "$observer" || { [[ "$status" != 0 ]] || exit 75; }
fi
exit "$status"
