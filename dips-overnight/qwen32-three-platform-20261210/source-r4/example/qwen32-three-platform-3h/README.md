# Qwen3-32B three-platform bounded run

CPU Master/PS: Biren. Workers: MetaX C500, Ascend 910B2, Kunlun P800; eight devices each, TP8/PP1/DP1. Fixed WikiText-2 equal partitions; BF16 compute with GPU FP32 Adam and 8 GiB host moment storage per rank.

Commands (already executed by coordinator; do not repeat on existing output): python3 run.py setup --model-host-path /data/di-ps/overnight-20261210/qwen32-three-platform/model ; python3 run.py train.

Results: /data/di-ps/overnight-20261202/qwen32-three-platform-20261210/artifacts/verification/q32-three-20261210-r4
Source/input provenance and earlier failed attempts: /data/di-ps/overnight-20261202/qwen32-three-platform-20261210
Hard deadline: 2026-12-10 16:33:16 Asia/Shanghai, inherited from r1. Model-only snapshots, not full optimizer resume. r4 restores MetaX small-page runtime flag, no training-core change from r3.
