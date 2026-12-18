"""Read back the actual contiguous prefixes, shard transitions, boundary masks and tail padding."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from packed import Packed,sha
from objective import valid_categories
from stream_v2 import TAGS

def audit(kind,marker,root):
    os.environ['SWE_TOKENIZER']=kind
    tag=TAGS[kind]
    src=root/('ml_data__'+tag)/'swe_pretrain_21mix'
    data=Packed(src,32768,root/'hf_model'/tag,marker,8)
    meta=data.meta
    bos,eos=meta['bos'],meta['eos']
    reports={}
    for tier,steps in [('400m',1526),('2b',7630)]:
        tokens=steps*262144
        hist=np.zeros(10,dtype=np.int64)
        ids_digest=hashlib.sha256()
        labels_digest=hashlib.sha256()
        used=Counter()
        seen=0
        for k,p in enumerate(data.parts):
            floor=0 if k==0 else data.ends[k-1]
            if floor>=tokens:break
            x,y=data.pair(k)
            with (src/(p['name']+'.docs.jsonl')).open() as f:
                for line in f:
                    uid,repo,start,length,n,source=json.loads(line)
                    if start+floor>=tokens:break
                    assert x[start]==bos and x[start+length-1]==eos
                    used[source]+=min(length,tokens-floor-start)
                    seen+=1
            for lo in range(0,min(p['tokens'],tokens-floor),1<<20):
                hi=min(lo+(1<<20),p['tokens'],tokens-floor)
                inp=x[lo:hi]
                ids_digest.update(inp)
                cats=y[lo+1:hi+1].copy()
                # File boundaries are also document boundaries.
                if hi==p['tokens']:
                    cats=np.append(cats,np.uint8(9))
                cats[(inp==eos)]=9
                nxt=x[lo+1:hi+1]
                cats[:len(nxt)][(nxt==eos)|(nxt==bos)]=9
                cats[(32767-floor-lo)%32768::32768]=9
                hist+=np.bincount(cats,minlength=10)
                labels_digest.update(cats)
        assert hist.sum()==sum(used.values())==tokens and len(used)==21
        reports[tier]=dict(steps=steps,tokens=tokens,rows_touched=seen,source_positions=used,
                          targets=hist.tolist(),argument_targets=int(hist[6]+hist[7]),
                          ids_sha256=ids_digest.hexdigest(),masked_categories_sha256=labels_digest.hexdigest())
    rows=set([0,len(data)-1,(data.total-1)//32768])
    for t in data.ends[:-1]:
        rows.add(t//32768)
    for i in rows:
        row=data[i]
        ids,tgt,cats=[row[k] for k in ('ids','targets','cats')]
        assert torch.equal(ids[1:],tgt[:-1])
        labels=valid_categories(ids,tgt,cats.long(),bos,eos)
        assert labels[-1].item()==9 and (labels[(ids==eos)|(tgt==eos)|(tgt==bos)]==9).all()
        remain=max(0,data.total-i*32768-1)
        assert (labels[remain:]==9).all()
    return dict(kind=kind,manifest=sha(src/marker),sessions_hash=meta['session_order_sha256'],
                rows_verified=len(rows),prefixes=reports)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    result = {}
    for kind, tag in TAGS.items():
        prefix = a.cache / ("ml_data__" + tag) / "swe_pretrain_21mix" / "prefix_2b.json"
        result[kind] = audit(kind, prefix.name if prefix.is_file() else "ready.json", a.cache)
    assert result['ailab']['sessions_hash']==result['copy']['sessions_hash']
    a.output.write_text(json.dumps(result,indent=2))
    print('Verified independent prefixes, source accounting and shard boundaries')
