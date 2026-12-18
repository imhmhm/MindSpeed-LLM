"""Join consecutive parts, checksum each file on both mounts, publish complete receipts last."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import time
import numpy as np
from stream_v2 import TAGS,digest

def save(path,content):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(content,indent=2)+'\n')
    tmp.replace(path)

def publish(src,dst,sha=None):
    expect=sha or digest(src)
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.is_file() and dst.stat().st_size==src.stat().st_size and digest(dst)==expect:
        return
    for retry in range(4):
        try:
            with src.open('rb') as r,dst.open('wb') as w:
                shutil.copyfileobj(r,w,8<<20)
            if dst.stat().st_size==src.stat().st_size and digest(dst)==expect:
                return
        except OSError as e:
            print('retry',src,e,flush=True)
        time.sleep(3+retry*3)
    raise IOError(f'Cannot verify {dst}')

def group(i,parts,folder):
    name=f"part-{i:03d}"
    record=folder/(name+'.json')
    if record.is_file():
        return json.loads(record.read_text())
    metas=[json.loads((part/'receipt.json').read_text()) for part in parts]
    assert all(not m['errors'] and m['version']==metas[0]['version'] for m in metas)
    n=sum(m['tokens'] for m in metas)
    files={}
    for key,width in (('ids.u16',2),('cats.u8',1),('docs.jsonl',0)):
        target=folder/f"{name}.{key}"
        h=hashlib.sha256()
        written=0
        with target.open('wb') as w:
            for part,meta in zip(parts,metas):
                origin=part/key
                assert origin.stat().st_size==meta['sizes'][key]
                with origin.open('rb') as f:
                    if width:
                        assert origin.stat().st_size==meta['tokens']*width
                        while chunk:=f.read(8<<20):
                            h.update(chunk); w.write(chunk)
                    else:
                        within=0
                        for line in f:
                            uid,repo,offset,length,count,source=json.loads(line)
                            assert offset==within
                            b=(json.dumps([uid,repo,written,length,count,source])+'\n').encode()
                            h.update(b);w.write(b)
                            written+=length; within+=length
                        assert within==meta['tokens']
        if width: assert target.stat().st_size==width*n
        else: assert written==n
        files[target.name]=h.hexdigest()
    result=dict(name=name,tokens=n,docs=sum(m['docs'] for m in metas),args_bytes=sum(m['args_bytes'] for m in metas),
                version=metas[0]['version'],body_categories=np.sum([m['body_categories'] for m in metas],axis=0).tolist(),
                normalized=sum(len(m['changed']) for m in metas),unpaired=sum(len(m['fragments']) for m in metas),
                files=files)
    save(record,result)
    return result

def finalize(groups,kind,folder,marker):
    validation=json.loads((folder.parent/'swe_dev_local'/'ready.json').read_text())
    assert all(m['version']==groups[0]['version'] for m in groups)
    meta={key:validation[key] for key in ['kind','tokenizer_sha256','template_sha256','bos','eos']}
    assert meta['kind']==kind
    count=Counter()
    h=hashlib.sha256()
    for g in groups:
        with (folder/(g['name']+'.docs.jsonl')).open() as f:
            for line in f:
                uid,repo,offset,length,n,source=json.loads(line)
                count[source]+=1;h.update(uid.encode()+b'\0')
    assert len(count)==21
    meta.update(rejected=0,session_order_sha256=h.hexdigest(),by_source=count,version=groups[0]['version'],
            body_categories=np.sum([m['body_categories'] for m in groups],axis=0).tolist(),
            parts=[dict(name=g['name'],tokens=g['tokens'],files=g['files']) for g in groups])
    for key in ['docs','tokens','args_bytes','normalized','unpaired']:
        meta[key]=sum(g[key] for g in groups)
    assert meta['docs']==sum(count.values())
    assert sum(meta['body_categories'])==meta['tokens']-meta['docs']
    if marker=='ready.json' and kind=='ailab':
        assert meta['docs']==1756559
        assert count=={s:v[0] for s,v in index['by_source'].items()}
    assert meta['tokens']>2_000_158_720
    save(folder/marker,meta)
    print('local',kind,marker,meta['tokens'],meta['docs'],flush=True)

def release(kind):
    tag=TAGS[kind]
    local=a.root/('ml_data__'+tag)
    remote=a.pfs/'ml_data'/local.name
    dest=local/'swe_pretrain_21mix'
    to=remote/dest.name
    if kind == "copy":
        for folder in (dest, to):
            marker = folder / "ready.json"
            if marker.is_file() and json.loads(marker.read_bytes())["docs"] > 65536:
                raise ValueError(f"Refusing to replace a full CopyTikTok release with a prefix: {marker}")
    dest.mkdir(exist_ok=True)
    for child in [a.root/'hf_model'/tag,local/'swe_dev_local',local/'swe_dev_original']:
        location=a.pfs/'hf_model'/tag if child.name==tag else remote/child.name
        for f in sorted(child.iterdir(),key=lambda f:f.name=='ready.json'):
            if f.is_file():publish(f,location/f.name)
    limit=index['shards'] if kind=='ailab' else 64
    groups=[];pending=[]
    for start in range(0,limit,16):
        chunks=[a.root/'parts'/kind/f'{j:05d}' for j in range(start,min(start+16,limit))]
        while not all((p/'receipt.json').exists() for p in chunks):
            for part in chunks:
                if (part/'rejects.json').exists() and not (part/'receipt.json').exists():
                    raise ValueError(f'Inspect {part}/rejects.json')
            time.sleep(5)
        g=group(start//16,chunks,dest)
        groups.append(g)
        for name,sha in g['files'].items():
            pending.append(uploads.submit(publish,dest/name,to/name,sha))
        if len(groups)==4 or start+16>=limit:
            marker='ready.json' if start+16>=limit else 'prefix_2b.json'
            finalize(groups,kind,dest,marker)
            for future in pending: future.result()
            publish(dest/marker,to/marker)
            print('PFS verified',kind,marker,flush=True)
        if (len(groups)%5)==0:print(kind,'bundles',len(groups),flush=True)
    return kind

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('pfs',type=Path)
    p.add_argument('--kind',choices=tuple(TAGS))
    a=p.parse_args()
    index=json.loads((a.root/'raw/ready.json').read_text())
    with ThreadPoolExecutor(6) as uploads,ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(release,k) for k in ([a.kind] if a.kind else TAGS)]
        for j in jobs:j.result()
