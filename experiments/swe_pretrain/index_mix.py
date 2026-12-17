"""Index immutable upstream gzip members and produce a seeded, source-mixed permutation."""
import argparse
import gzip
import hashlib
import json
import mmap
from multiprocessing import Pool
from pathlib import Path
import re
import orjson

def stage(job):
    packed, directory, name, lo, hi, index = job
    prefix = directory / f"{index:05d}"
    out = prefix.with_suffix(".jsonl")
    rows = prefix.with_suffix(".idx")
    if rows.exists() and out.stat().st_size == int(rows.read_bytes().splitlines()[-1]):
        return rows
    with packed.open('rb') as f:
        f.seek(lo)
        buf = gzip.decompress(f.read(hi-lo))
    assert not buf or buf.endswith(b'\n')
    out.write_bytes(buf)
    pos = 0
    with rows.with_suffix('.tmp').open('wb') as w:
        for line in buf.split(b'\n'):
            if not line:
                continue
            obj = orjson.loads(line)
            uid = obj['id']
            key = hashlib.blake2b(uid.encode(), digest_size=16, person=b'swe-22-r2').hexdigest()
            w.write(orjson.dumps([key,uid,name,index,pos,len(line),len(obj['text'].encode()),obj.get('repo_key')])+b'\n')
            pos += len(line)+1
        assert pos == len(buf)
        w.write(str(pos).encode()+b'\n')
    rows.with_suffix('.tmp').replace(rows)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('combined',type=Path)
    p.add_argument('dev',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=32)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    spec=json.loads((a.combined/'manifest.json').read_text())
    packed=a.combined/'sessions.jsonl.gz'
    cursor=0
    jobs=[]
    with packed.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as raw:
        for source in spec['sources']:
            end=cursor+source['gz_bytes']
            header=raw[cursor:cursor+10]
            assert header.hex()=='1f8b0800000000000403'
            while cursor<end:
                stop=raw.find(header,cursor+(64<<20),end)
                if stop<0: stop=end
                jobs.append((packed,a.out,source['source'],cursor,stop,len(jobs)))
                cursor=stop
        assert cursor==len(raw)
    print('indexed members',len(jobs), flush=True)
    norm=lambda s: re.sub(r'[/]+|__','_',s.strip().lower())
    with gzip.open(a.dev) as f:
        dev=[orjson.loads(line) for line in f]
    repos={norm(d['repo_key']) for d in dev}
    dev_ids={d['id'] for d in dev}
    records=[]
    sums={s['source']:[0,0] for s in spec['sources']}
    seen=set()
    errors=[]
    with Pool(a.workers) as pool:
        for i,r in enumerate(pool.imap_unordered(stage,jobs)):
            for line in r.read_bytes().splitlines()[:-1]:
                key,uid,name,idx,off,length,size,repo=orjson.loads(line)
                if uid in seen or uid in dev_ids or (repo and norm(repo) in repos):
                    errors.append([uid,name,repo])
                seen.add(uid)
                sums[name][0]+=1
                sums[name][1]+=size
                records.append((key,uid,name,idx,off,length))
            if i%50==0: print(i,len(records),len(errors),flush=True)
    (a.out/'collisions.json').write_text(json.dumps(errors))
    for s in spec['sources']:
        assert sums[s['source']]==[s['sessions'],s['bytes']]
    assert len(records)==spec['sessions'] and not errors, errors[:5]
    records.sort()
    dest=a.out/'order'
    dest.mkdir(exist_ok=True)
    digest=hashlib.sha256()
    for i in range(0,len(records),1024):
        rows=records[i:i+1024]
        buf=b''.join(orjson.dumps(r[1:])+b'\n' for r in rows)
        digest.update(buf)
        (dest/f'{i//1024:05d}.jsonl').write_bytes(buf)
    with packed.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==spec['gz_sha256']
    receipt=dict(sessions=len(records),by_source=sums,sha256=digest.hexdigest(),corpus=spec['gz_sha256'],
                 dev_overlap=0,duplicate_ids=0,shards=(len(records)+1023)//1024)
    (a.out/'ready.json').write_text(json.dumps(receipt,indent=2))
    print(receipt,flush=True)
if __name__=='__main__': main()
