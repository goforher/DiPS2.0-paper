# Control communicator warmup: bounded hypothesis test

Observed old long-host failure: 16 finite local steps, all eight uploads complete, PS publishes v1, 131 GB model snapshot completes, then control broadcast fails before any v1 download. Earliest logged traceback is worker.log:77 rank6; rank7 follows at110, rank0 at143, rank5 at176. No prior OOM/PS error is present in these logs. Elastic reports rank6 first observed; this is not proof of the underlying failing hardware rank.

host_control.py:20-30 calls slow PS request only on rank0 before all-rank broadcast_object_list. torch_execution.py:61-66 constructs a distinct collective group without exercising it. For this non-resume job, its first use is aggregate at tp_run_worker.py:635. Other ranks therefore may enter first communicator setup while rank0 remains in a long host operation.

PS aggregate_begin unix1796669094.975355; aggregate_end/published1796669507.209; model_snapshot_end1796669686.479. Aggregate service412.2337 s plus synchronous snapshot179.2599 s means rank0 returns roughly591.5 s after others begin control broadcast. First elastic rank6/7 failure02:54:56 Beijing is roughly601 s after aggregate start. Config explicitly uses ioTimeoutSeconds1800 and control group1860 s, so this is NOT evidence of the configured process-group timeout. Proxy Setup failure and 600 s interval support a vendor lazy connection/setup timeout hypothesis; no vendor stack/socket trace proves it. Keep mechanism unconfirmed pending controlled replay.

The patch eagerly broadcasts one tiny control object through that exact NCCL/HCCL group while all ranks are ready, before any PS operation. It leaves optimizer math, PS rules, collective backend, timeouts, training input, and snapshot behavior unchanged. It adds no fallback backend. GPU replay has NOT been performed by this audit agent.

Apply only to a new isolated source copy based on source-host-moments: patch -p1 < control-warmup.patch. Never patch old frozen source or old jobs. Prefer replay H16 with same initial state and same snapshot behavior, logging successful warmup and first v1 download/step17. If success, evidence supports this intervention but does not by itself prove vendor timeout internals.

CPU mock checks validate positive rank0/rank3 operation ordering and destruction on warmup failure/corruption; they cannot validate NCCL/HCCL runtime behavior. See control-warmup-check.json for original/patched hashes, exact events and timing.
