"""Pinned, resumable parallel range download; execute only on the MuXi host."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import urllib.request

ROOT = Path('/data/di-ps/overnight-20261202/qwen3-32b-performance-20261208')
SOURCE = Path('/home/ailab/fzg/git/Di-PS-Distribute-3nodes/example/qwen3-32b-hf-wikitext')
OUT = ROOT / 'model'
OUT.mkdir(exist_ok=True)
PARTS = OUT / '.download-parts'
PARTS.mkdir(exist_ok=True)
lock = json.loads((SOURCE / 'hf-assets.lock.json').read_text())
(ROOT / 'hf-assets.lock.json').write_text(json.dumps(lock, indent=2))

def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)

meta = get('https://modelscope.cn/api/v1/models/Qwen/Qwen3-32B/repo/files?Revision=master&Recursive=true')
(ROOT / 'modelscope-files.json').write_text(json.dumps(meta, indent=2))
ms = {x['Path']: x for x in meta['Data']['Files']}
urls = {}
for item in lock['files']:
    name = item['path']
    record = ms.get(name, {})
    mirror = f"https://hf-mirror.com/{lock['repository']}/resolve/{lock['revision']}/{name}"
    if record.get('Sha256') == item['sha256'] and record.get('Size') == item['sizeBytes']:
        urls[name] = [f"https://modelscope.cn/models/Qwen/Qwen3-32B/resolve/{record['Revision']}/{name}", mirror]
    else:
        urls[name] = [mirror]
(ROOT / 'download-sources.json').write_text(json.dumps(urls, indent=2))
print('LOCKED', lock['revision'], 'bytes', sum(x['sizeBytes'] for x in lock['files']), flush=True)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()

pending = []
for item in lock['files']:
    path = OUT / item['path']
    if path.exists():
        if path.stat().st_size != item['sizeBytes'] or sha(path) != item['sha256']:
            raise RuntimeError('Existing file does not match lock: ' + str(path))
        print('REUSED_VERIFIED', item['path'], flush=True)
    else:
        pending.append(item)

CHUNK = 64 << 20
tasks = []
for item in sorted(pending, key=lambda x: x['sizeBytes']):
    for start in range(0, item['sizeBytes'], CHUNK):
        tasks.append((item, start, min(start + CHUNK, item['sizeBytes']) - 1))
tasks.sort(key=lambda task: task[1])  # Spread connections across shards, not one object.
start_time = time.monotonic()
mutex = threading.Lock()
downloaded = 0

def fetch(task):
    global downloaded
    item, start, end = task
    name = item['path']
    part = PARTS / (name + '.' + str(start))
    size = end - start + 1
    if part.exists() and part.stat().st_size == size:
        return
    for attempt in range(6):
        choices = urls[name]
        preferred = (start // CHUNK) % len(choices)
        url = choices[(preferred + attempt // 2) % len(choices)]
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
            with urllib.request.urlopen(req, timeout=90) as r:
                content_range = r.headers.get('Content-Range')
                if r.status == 206:
                    assert content_range == f"bytes {start}-{end}/{item['sizeBytes']}", content_range
                elif not (r.status == 200 and start == 0 and size == item['sizeBytes']):
                    raise RuntimeError('Range not honored')
                total = 0
                tmp = part.with_suffix(part.suffix + '.tmp')
                with tmp.open('wb') as f:
                    while b := r.read(1 << 20):
                        total += len(b)
                        if total > size:
                            raise RuntimeError('Oversized response')
                        f.write(b)
                assert total == size, (total, size)
                tmp.replace(part)
            with mutex:
                downloaded += total
                dt = time.monotonic() - start_time
                print(json.dumps(dict(event='chunk', file=name, start=start, bytes=downloaded,
                                      elapsed=round(dt, 2), MBps=round(downloaded / dt / 1e6, 2))), flush=True)
            return
        except Exception as e:
            print('RETRY', name, start, attempt, repr(e), flush=True)
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 8))

with cf.ThreadPoolExecutor(max_workers=64) as pool:
    list(pool.map(fetch, tasks))

for item in pending:
    path = OUT / item['path']
    tmp = OUT / (item['path'] + '.assembling')
    h = hashlib.sha256()
    size = 0
    with tmp.open('wb') as f:
        for start in range(0, item['sizeBytes'], CHUNK):
            with (PARTS / (item['path'] + '.' + str(start))).open('rb') as chunk:
                while b := chunk.read(8 << 20):
                    h.update(b)
                    size += len(b)
                    f.write(b)
    assert size == item['sizeBytes'] and h.hexdigest() == item['sha256'], item['path']
    tmp.replace(path)
    for start in range(0, item['sizeBytes'], CHUNK):
        (PARTS / (item['path'] + '.' + str(start))).unlink()
    print('VERIFIED', item['path'], h.hexdigest(), flush=True)
shutil.copyfile(SOURCE / 'di-ps-weights.lock.json', OUT / 'di-ps-weights.lock.json')
(ROOT / 'DOWNLOAD-READY.json').write_text(json.dumps(dict(model=str(OUT), revision=lock['revision'],
    verifiedFiles=len(lock['files']), totalBytes=sum(x['sizeBytes'] for x in lock['files']),
    seconds=time.monotonic()-start_time), indent=2))
print('READY', OUT, flush=True)
