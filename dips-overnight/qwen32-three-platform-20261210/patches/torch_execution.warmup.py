"""Torch device and rank-group services, owned by an execution backend."""

import datetime
from contextlib import contextmanager
from typing import Any


def configure_device(manifest: dict[str, Any], device: int) -> None:
    import torch

    from di_ps.platform.device_services import configure_megatron_device

    configure_megatron_device(torch, manifest, device)


class TorchControlChannel:
    def __init__(self, group: Any, rank: int, backend: str):
        self.group, self.rank, self.backend = group, rank, backend

    def request(self, operation):
        from di_ps.training.host_control import coordinator_request

        return coordinator_request(
            operation, rank=self.rank, group=self.group, backend=self.backend
        )


class TorchExecution:
    def __init__(self, device: int, manifest: dict[str, Any] | None = None):
        self.device = device
        self.manifest = manifest or {}

    def device_services(self):
        import torch

        from di_ps.platform.device_services import hardware_device_services

        return hardware_device_services(torch, self.manifest)

    def barrier(self) -> None:
        import torch

        torch.distributed.barrier(device_ids=[self.device])

    def synchronize(self) -> None:
        self.device_services().synchronize()

    def memory_metrics(self) -> dict[str, int]:
        metrics = self.device_services().memory_metrics()
        return dict(
            metrics,
            maxCudaAllocatedBytes=metrics["deviceMaxAllocatedBytes"],
            maxCudaReservedBytes=metrics["deviceMaxReservedBytes"],
        )

    @contextmanager
    def control_channel(self, manifest, rank):
        import torch

        backend = manifest.get("_collectiveBackend", "nccl")
        group = torch.distributed.new_group(
            backend=backend,
            timeout=datetime.timedelta(seconds=manifest.get("ioTimeoutSeconds", 1800) + 60),
        )
        try:
            # Build the control communicator collectively before rank zero waits on PS.
            packet = [{"controlWarmup": 1} if rank == 0 else None]
            torch.distributed.broadcast_object_list(
                packet, src=0, group=group,
                device=torch.device("cuda", torch.cuda.current_device()),
            )
            self.synchronize()
            if packet[0] != {"controlWarmup": 1}:
                raise RuntimeError("control channel warmup payload differs")
            yield TorchControlChannel(group, rank, backend)
        finally:
            torch.distributed.destroy_process_group(group)

    def parameter_transport(self, manifest):
        import torch

        from di_ps.communication.parameter_transport import StreamParameterTransport
        from di_ps.platform.device_services import hardware_parameter_staging

        return StreamParameterTransport(None, lambda: hardware_parameter_staging(torch, manifest))
