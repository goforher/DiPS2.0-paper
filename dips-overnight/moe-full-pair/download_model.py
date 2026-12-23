#!/usr/bin/env python3
"""Pinned resumable mirror download. Run on MuXi; never downloads model code."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.request

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'model';OUT.mkdir(exist_ok=True)
PARTS=OUT/'.download-parts';PARTS.mkdir(exist_ok=True)
LOCK=json.loads((ROOT/'hf-assets.lock.json').read_text())
CHUNK=64<<20
started=time.monotonic()
mutex=threading.Lock()
downloaded=0
reused=0


def verify(path,item):
    sha=hashlib.sha256();git=hashlib.sha1()
    git.update(('blob '+str(item['sizeBytes'])+'\0').encode())
    with path.open('rb') as f:
        for data in iter(lambda:f.read(8<<20),b''):sha.update(data);git.update(data)
    assert path.stat().st_size==item['sizeBytes'],item['path']
    if item['sha256']:assert sha.hexdigest()==item['sha256'],item['path']
    else:assert git.hexdigest()==item['gitBlob'],item['path']
    return sha.hexdigest()


def fetch(task):
    global downloaded
    item,start,end=task;size=end-start+1
    part=PARTS/(item['path']+'.'+str(start))
    if part.exists() and part.stat().st_size==size:return
    for attempt in range(6):
        choices=item['urls'];url=choices[(attempt//2)%len(choices)]
        try:
            request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
            with urllib.request.urlopen(request,timeout=90) as response:
                if response.status==206:
                    assert response.headers.get('Content-Range')==f'bytes {start}-{end}/{item["sizeBytes"]}'
                else:assert response.status==200 and start==0 and size==item['sizeBytes']
                tmp=part.with_suffix(part.suffix+'.tmp');total=0
                with tmp.open('wb') as f:
                    while data:=response.read(1<<20):
                        total+=len(data);assert total<=size;f.write(data)
                assert total==size;tmp.replace(part)
            with mutex:
                downloaded+=size
                progress=dict(status='DOWNLOADING',bytes_this_attempt=downloaded,bytes_total_completed=reused+downloaded,total_bytes=LOCK['totalBytes'],
                              elapsed=time.monotonic()-started,last_file=item['path'])
                temp=ROOT/'DOWNLOAD-STATUS.tmp';temp.write_text(json.dumps(progress));temp.replace(ROOT/'DOWNLOAD-STATUS.json')
            return
        except Exception as e:
            print(json.dumps(dict(event='retry',file=item['path'],start=start,attempt=attempt,error=repr(e))),flush=True)
            if attempt==5:raise
            time.sleep(min(2**attempt,8))


def main():
    global reused
    pending=[];verified={}
    for item in LOCK['files']:
        path=OUT/item['path']
        if path.exists():verified[item['path']]=verify(path,item)
        else:pending.append(item)
    tasks=[(item,start,min(start+CHUNK,item['sizeBytes'])-1)
           for item in sorted(pending,key=lambda v:v['sizeBytes']) for start in range(0,item['sizeBytes'],CHUNK)]
    tasks.sort(key=lambda v:v[1])
    reused=sum(item['sizeBytes'] for item in LOCK['files'] if item['path'] in verified)
    reused+=sum(end-start+1 for item,start,end in tasks
                if (PARTS/(item['path']+'.'+str(start))).exists()
                and (PARTS/(item['path']+'.'+str(start))).stat().st_size==end-start+1)
    print(json.dumps(dict(event='start',revision=LOCK['revision'],files=len(pending),chunks=len(tasks))),flush=True)
    with cf.ThreadPoolExecutor(max_workers=64) as pool:list(pool.map(fetch,tasks))
    for item in pending:
        tmp=OUT/(item['path']+'.assembling')
        with tmp.open('wb') as f:
            for start in range(0,item['sizeBytes'],CHUNK):
                with (PARTS/(item['path']+'.'+str(start))).open('rb') as block:
                    while data:=block.read(8<<20):f.write(data)
        verified[item['path']]=verify(tmp,item);tmp.replace(OUT/item['path'])
        for start in range(0,item['sizeBytes'],CHUNK):(PARTS/(item['path']+'.'+str(start))).unlink()
        print(json.dumps(dict(event='verified',file=item['path'],sha256=verified[item['path']])),flush=True)
    result=dict(status='READY',repository=LOCK['repository'],revision=LOCK['revision'],total_bytes=LOCK['totalBytes'],
                elapsed=time.monotonic()-started,files_sha256=verified)
    (ROOT/'DOWNLOAD-READY.json').write_text(json.dumps(result,indent=2))
    (ROOT/'DOWNLOAD-STATUS.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(event='ready',files=len(verified),seconds=result['elapsed'])),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as e:
        (ROOT/'DOWNLOAD-FAILED.json').write_text(json.dumps(dict(error=repr(e),elapsed=time.monotonic()-started)))
        raise
