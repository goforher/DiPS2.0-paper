"""Independent hard deadline, restricted to containers labelled for this experiment."""
import json
from pathlib import Path
import subprocess
import time
ROOT=Path('/data/di-ps/overnight-20261202/qwen3-32b-performance-20261208')
deadline=json.loads((ROOT/'BUDGET.json').read_text())['deadlineUnix']
label='dips.experiment=qwen32-6h-20261208'
def owned():
    r=subprocess.run(['docker','ps','-q','--filter','label='+label],capture_output=True,text=True,timeout=10)
    return r.stdout.split() if r.returncode==0 else []
while time.time()<deadline-90:time.sleep(min(10,max(0.1,deadline-90-time.time())))
for cid in owned():
    subprocess.Popen(['docker','stop','--time','60',cid])
while time.time()<deadline:time.sleep(min(5,max(0.1,deadline-time.time())))
for cid in owned():
    subprocess.run(['docker','kill',cid],timeout=15)
(ROOT/'DEADLINE-ENFORCED.json').write_text(json.dumps({'deadlineUnix':deadline,'checkedUnix':time.time(),'remainingContainerIds':owned()},indent=2))
