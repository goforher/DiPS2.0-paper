"""Run on MuXi data venv; tokenize real WikiText-2 and lock its provenance."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT=Path('/data/di-ps/overnight-20261202/qwen3-32b-performance-20261208')
OUT=ROOT/'data'
OUT.mkdir(exist_ok=False)
lock=json.loads((ROOT/'hf-assets.lock.json').read_text())
assets=ROOT/'metadata'
assets.mkdir(exist_ok=True)
for item in lock['files']:
    if item['path'] not in ('config.json','tokenizer.json','tokenizer_config.json'):
        continue
    p=ROOT/'model'/item['path']
    if not p.exists(): p=ROOT/'model/.download-parts'/(item['path']+'.0')
    b=p.read_bytes()
    assert len(b)==item['sizeBytes'] and hashlib.sha256(b).hexdigest()==item['sha256']
    (assets/item['path']).write_bytes(b)
tokenizer=Tokenizer.from_file(str(assets/'tokenizer.json'))
cfg=json.loads((assets/'config.json').read_text())
eos=cfg['eos_token_id'];eos=eos[0] if isinstance(eos,list) else eos
paths={'train':Path('/data/di-ps/datasets/raw/qwen2-7b/wikitext-2-raw-train.parquet'),
       'validation':Path('/data/di-ps/datasets/multi-model/raw/wikitext-2-raw-validation.parquet')}
meta=dict(seed=42,sequenceLength=128,modelRevision=lock['revision'],workerCount=1,workerPartition='full dataset (single Worker)',splits={})
train_docs=set()
for split,path in paths.items():
    texts=pq.read_table(path,columns=['text']).column('text').to_pylist()
    order=np.random.default_rng(42).permutation(len(texts)) if split=='train' else range(len(texts))
    ids=[];spans=[];excluded=0
    for index in order:
        text=texts[int(index)];norm=' '.join(text.split()).casefold()
        if not norm:continue
        if split=='validation' and norm in train_docs:
            excluded+=1;continue
        if split=='train':train_docs.add(norm)
        encoded=tokenizer.encode(text,add_special_tokens=False).ids+[eos]
        start=len(ids);ids.extend(encoded)
        spans.append(dict(documentRow=int(index),start=start,stop=len(ids),normalizedSha256=hashlib.sha256(norm.encode()).hexdigest()))
    rows=len(ids)//129
    if split=='validation':rows=min(rows,64)
    tokens=np.asarray(ids[:rows*129],dtype=np.int64).reshape(rows,129)
    assert tokens.min()>=0 and tokens.max()<cfg['vocab_size']
    masks=np.ones((rows,128),dtype=np.float32)
    np.savez(OUT/(split+'.npz'),tokens=tokens,masks=masks)
    record=dict(rawPath=str(path),rawSha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                rows=rows,supervisedTokens=rows*128,excludedMatchingTrainDocuments=excluded,
                usedTokenStreamPrefix=rows*129,droppedOrUnusedTokens=len(ids)-rows*129,
                npzSha256=hashlib.sha256((OUT/(split+'.npz')).read_bytes()).hexdigest())
    meta['splits'][split]=record
    (OUT/(split+'-document-spans.json')).write_text(json.dumps(spans))
meta['tokenizerSha256']=hashlib.sha256((assets/'tokenizer.json').read_bytes()).hexdigest()
meta['note']='Fixed shuffled packed rows; one Worker; cyclic epochs counted as consumption, unique coverage separate. Validation first 64 packed rows after exact normalized train-text exclusion; evaluate 16 per sync, full 64 periodically.'
(OUT/'metadata.json').write_text(json.dumps(meta,indent=2))
print(json.dumps(meta,indent=2))
