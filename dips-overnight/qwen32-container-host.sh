#!/usr/bin/env bash
set -euo pipefail
mode=$1
tag=$2
[[ "$tag" = smoke-host || "$tag" = long-host || "$tag" = regression-host ]]
root=/data/di-ps/overnight-20261202/qwen3-32b-performance-20261208
source=$root/source-host-moments
flags=(--pull never --network none --init --rm --user 1001:1001 --group-add 44 --shm-size 12g --ulimit memlock=-1:-1
 --mount "type=bind,src=$root,dst=/trial"
 --mount "type=bind,src=$source,dst=/frozen,readonly"
 --mount "type=bind,src=/opt/mxdriver,dst=/opt/mxdriver,readonly"
 -e PYTHONPATH=/frozen/src -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp
 -e DI_PS_WORKER_IMAGE_CONTRACT=/trial/vendor.json -e DI_PS_MEGATRON_SOURCE=/opt/di-ps/megatron
 -e DI_PS_ISOLATE_OPTIONAL_PACKAGES=1 -e DI_PS_DATA_AUDIT=1 -e DI_PS_MATCHED_DEVICE_ADAM=1
 -e DI_PS_GPU_ADAM_HOST_MOMENT_BYTES=8589934592 -e "DI_PS_GPU_ADAM_HOST_LOG=/trial/jobs/$tag/optimizer-host-metrics"
 -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
 -e LD_LIBRARY_PATH=/opt/mxdriver/lib:/opt/maca/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib
 -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo -e MCCL_SOCKET_IFNAME=lo
 -e MCCL_P2P_DISABLE=0 -e MCCL_SHM_DISABLE=1 -e MACA_SMALL_PAGESIZE_ENABLE=1
 -e "LAYOUT_RUN_ID=qwen32-$tag" -e "LAYOUT_EVENTS=/trial/jobs/$tag/ps-events.jsonl")
if [[ "$mode" = prepare ]]; then
 command=(/trial/tools/qwen32-prepare-host.py "$tag" "${3:-100000}")
elif [[ "$mode" = regression ]]; then
 flags+=(--device /dev/dri --device /dev/mxcd --name dips-qwen32-6h-regression-host --label dips.experiment=qwen32-6h-20261208)
 command=(/trial/tools/qwen32-regression-host.py)
elif [[ "$mode" = run ]]; then
 test -s "$root/DOWNLOAD-READY.json"
 flags+=(--device /dev/dri --device /dev/mxcd --name "dips-qwen32-6h-$tag" --label dips.experiment=qwen32-6h-20261208)
 command=(-m di_ps.distributed launch --plan "/trial/jobs/$tag/launch.json")
else exit 2
fi
exec docker run "${flags[@]}" --entrypoint /opt/di-ps-venv/bin/python sha256:912c1213ff84d82807907cf82690e6eef9ffdee1e2303c15bfeb3b6081d3f53d "${command[@]}"
