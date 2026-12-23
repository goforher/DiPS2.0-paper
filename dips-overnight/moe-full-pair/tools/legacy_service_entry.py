#!/usr/bin/env python3
"""DRAFT: production Master/PS entry with external observation hooks."""
import os
import runpy
import sys
from pathlib import Path

assert os.environ.get('PS_FRAMEWORK') == 'cpu_ps'
# In raw 251747b unsupported FRAMEWORK only sets an unused error message; it does
# not import Megatron. This explicit service environment avoids worker patching.
# Preserve that behavior in the receipt; do not claim cpu_ps is a documented API.
role = sys.argv[1]
assert role in ('master', 'ps')
sys.path.insert(0, '/legacy/3dps')
if role == 'ps':
    from legacy_observe import install_ps
    install_ps()
entry = Path('/legacy/3dps') / ('launch_master.py' if role == 'master' else 'launch_ps.py')
sys.argv = [str(entry)] + (['--ps_id', '0'] if role == 'ps' else [])
runpy.run_path(str(entry), run_name='__main__')
