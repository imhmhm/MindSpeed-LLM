"""Resumable mixed-order packing. Both tokenizers consume the same immutable ID order."""
import argparse
from collections import Counter
import hashlib
import inspect
from objective import surface_maps
import json
from multiprocessing import Pool
import os
from pathlib import Path
import time
from functools import lru_cache

import numpy as np
import orjson
from stream_v2 import Adapter,TAGS,digest

@lru_cache(maxsize=96)
def raw_handle(i):
    return (raw/f"{i:05d}.jsonl").open("rb")

def convert(job):
    kind,shard=job
    adapter=instances[kind]
    out=root/'parts'/kind/shard.stem
    out.mkdir(parents=True,exist_ok=True)
    marker=out/'receipt.json'
    if marker.exists():
        meta=json.loads(marker.read_text())
        if meta['version']!=signature: raise ValueError(f'Stale shard {marker}')
        if all((out/key).stat().st_size==size for key,size in meta['sizes'].items()):
            return meta
    hist=np.zeros(9,dtype=np.int64)
    count=tokens=nbytes=0
    changed=[];fragments=[];errors=[]
    with (out/'ids.u16').open('wb') as fi,(out/'cats.u8').open('wb') as fc,(out/'docs.jsonl').open('wb') as fd:
        for line in shard.read_bytes().splitlines():
            uid,source,i,off,size=orjson.loads(line)
            f=raw_handle(i)
            f.seek(off)
            row=json.loads(f.read(size))
            assert uid==row['id']
            try:
                ids,cats,n,fragment,normalized=adapter.training(row)
                if fragment: fragments.append([uid,fragment])
                if normalized: changed.append(uid)
            except Exception as e:
                errors.append([uid,str(e)[:240]])
                continue
            assert len(ids)==len(cats) and ids.dtype==np.uint16 and cats.dtype==np.uint8
            fi.write(ids.tobytes());fc.write(cats.tobytes())
            fd.write(orjson.dumps([uid,row.get('repo_key'),tokens,len(ids),n,source])+b'\n')
            tokens+=len(ids);nbytes+=n;count+=1
            hist+=np.bincount(cats[:-1],minlength=9)
    rec=dict(kind=kind,version=signature,shard=shard.stem,docs=count,tokens=tokens,args_bytes=nbytes,
             body_categories=hist.tolist(),changed=changed,fragments=fragments,errors=errors,
             sizes={name:(out/name).stat().st_size for name in ('ids.u16','cats.u8','docs.jsonl')})
    dst=marker if not errors else out/'rejects.json'
    tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(rec));tmp.replace(dst)
    return rec

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--workers',type=int,default=132)
    p.add_argument('--copy-shards',type=int,default=80)
    p.add_argument('--kind',choices=tuple(TAGS),
                   help='Pack all available shards for a single tokenizer, ignoring the dual-run copy limit.')
    p.add_argument('--max-shards',type=int)
    a=p.parse_args()
    root=a.root;raw=root/'raw'
    instances={k:Adapter(root/'hf_model'/tag,k) for k,tag in TAGS.items() if not a.kind or k==a.kind}
    signature={n:digest(Path(__file__).with_name(n)) for n in ['stream_v2.py','data.py','restore.py']}
    signature['surface_maps']=hashlib.sha256(inspect.getsource(surface_maps).encode()).hexdigest()
    for k,adapter in instances.items():
        asset=adapter.path/'conjugates.npy'
        if asset.is_file():
            if not np.array_equal(np.load(asset,allow_pickle=False),adapter.phi):
                raise ValueError(f'Conjugate map mismatch: {asset}')
        else:
            np.save(asset,adapter.phi)
    while not (raw/'ready.json').is_file():
        collisions=raw/'collisions.json'
        if collisions.exists() and json.loads(collisions.read_text()):raise ValueError('Inspect overlap ledger')
        time.sleep(3)
    info=json.loads((raw/'ready.json').read_text())
    signature['permutation']=info['sha256']
    jobs=[]
    shards=sorted((raw/'order').glob('*.jsonl'))
    assert len(shards)==info['shards']
    for i,shard in enumerate(shards[:a.max_shards]):
        if a.kind:
            jobs.append((a.kind,shard))
            continue
        jobs.append(('ailab',shard))
        if i<a.copy_shards: jobs.append(('copy',shard))
    print('jobs',len(jobs),signature,flush=True)
    began=time.monotonic()
    tokens=Counter();errors=0
    with Pool(a.workers) as pool:
        for i,r in enumerate(pool.imap_unordered(convert,jobs)):
            errors+=len(r['errors'])
            tokens[r['kind']]+=r['tokens']
            if r['errors']: print('rejects',r['shard'],r['kind'],r['errors'][:2],flush=True)
            if i%10==0 or i==len(jobs)-1: print(i+1,'of',len(jobs),round(time.monotonic()-began,1),tokens,'errors',errors,flush=True)
    if errors:raise ValueError('No release with unverified rows')
