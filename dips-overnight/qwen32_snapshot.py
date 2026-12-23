"""Model-only PS snapshots under the existing commit lock; not optimizer resume."""
import json
import os
from pathlib import Path
import time
from di_ps.distributed.checkpoint_files import save_array
from di_ps.distributed.common import atomic_json

def capture(ps,event):
    job=Path(os.environ['LAYOUT_EVENTS']).parent
    master=json.loads((job/'master.json').read_text())
    last=master['steps']//master['stepsPerSync']
    requested=(job/'SAVE-MODEL-REQUEST').exists()
    if ps.version!=1 and ps.version!=last and ps.version%16 and not requested:
        return
    root=job/'model-snapshots'/f'v{ps.version}'
    if root.exists():raise RuntimeError('Refuse to overwrite PS model snapshot')
    root.mkdir(parents=True)
    start=time.monotonic()
    event('model_snapshot_begin',version=ps.version,bytes=int(ps.current.nbytes))
    entry=save_array(root/'ps.npy',ps.current)
    descriptor={k:ps.manifest[k] for k in ('config','tensors','parameterDtype','canonicalLayout','layoutContract') if k in ps.manifest}
    descriptor.update(version=ps.version,shape=list(ps.current.shape),dtype=str(ps.current.dtype),
                      semantics='PS canonical flat parameter array after aggregation; no Worker optimizer or RNG state',
                      file=entry,seconds=time.monotonic()-start)
    atomic_json(root/'manifest.json',descriptor)
    atomic_json(job/'MODEL-SNAPSHOT-LATEST.json',dict(version=ps.version,root=str(root),file=entry,seconds=descriptor['seconds']))
    if requested:(job/'SAVE-MODEL-REQUEST').unlink()
    event('model_snapshot_end',version=ps.version,seconds=descriptor['seconds'])
