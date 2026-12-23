#!/usr/bin/env python3
"""Regenerate the local evidence hash manifest without network access."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
files = sorted(p for p in root.iterdir() if p.is_file() and p.name != 'SHA256SUMS')
(root / 'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest() + '  ' + p.name + '\n' for p in files))
print('Hashed', len(files), 'files')
