"""Build independent original-text AgenticBPB and local-template validation streams."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from multiprocessing import Pool
import numpy as np
import data
from stream_v2 import Adapter,TAGS,digest
sys.path.insert(0,os.environ["SWE_UPSTREAM"])
from swe_pretrain import score

def offsets(raw,ends):
    # All tokens which split a multibyte character share that character.
    char_ends=np.flatnonzero((np.frombuffer(raw.encode(),dtype='u1')&192)!=128)
    starts=np.concatenate(([0],ends[:-1]))
    return np.stack((char_ends.searchsorted(starts,'right')-1,char_ends.searchsorted(ends,'left')),1)

def convert(row):
    text=row['text']
    ids=adapter.encode(text)
    ends=np.cumsum(adapter.lengths[ids])
    assert ends[-1]==len(text.encode())
    if adapter.kind=='ailab':
        assert adapter.tok.decode(ids.tolist())==text
    else:
        assert official.decode(ids.tolist())==text and official.encode(text)==ids.tolist()
    off=offsets(text,ends)
    if adapter.kind=='copy':
        ref_off=np.array(official.token_offsets(text))
    else:
        ref_off=off
    spans=score.assistant_spans(text)
    calls=score.tool_call_spans(text,spans)
    args=score.tool_args_spans(text,calls)
    def mask(o):
        return score.model_output_mask(text,o,spans)&score.model_output_mask(text,o,calls)&score.model_output_mask(text,o,args)
    cats=mask(ref_off)
    assert np.array_equal(cats,mask(off)) and len(cats)==len(ids)
    argbytes=score.span_bytes(text,args)
    original=(ids,cats.astype('u1')*6,argbytes)
    train_ids,train_cats,n,_,_=adapter.training(row)
    if n!=argbytes:raise ValueError(f"Argument bytes differ in Dev {row['id']}: {n} / {argbytes}")
    if adapter.kind=='copy':
        assert np.array_equal((train_cats[:-1]==6)|(train_cats[:-1]==7),cats)
    return row['id'],row['repo_key'],original,(train_ids,train_cats,n),len(calls)

def write(dest,rows,view):
    dest.mkdir(parents=True,exist_ok=True)
    n=b=0;hist=np.zeros(9,dtype=np.int64)
    with (dest/'ids.u16').open('wb') as fi,(dest/'cats.u8').open('wb') as fc,(dest/'docs.jsonl').open('w') as fd:
        for uid,repo,original,local,calls in rows:
            ids,cats,size=original if view=='original' else local
            fi.write(ids.tobytes());fc.write(cats.tobytes())
            print(json.dumps([uid,repo,n,len(ids),size]),file=fd)
            n+=len(ids);b+=size;hist+=np.bincount(cats,minlength=9)
    assert len(rows)==495 and b==6968299 and len(set(x[0] for x in rows))==495
    meta=dict(kind=adapter.kind,view=view,docs=len(rows),tokens=n,args_bytes=b,
              body_categories=hist.tolist(),tokenizer_sha256=adapter.sha,
              template_sha256=adapter.template_sha if view=='local' else digest(Path(os.environ["SWE_UPSTREAM"])/'data/build_splits.py'),
              bos=adapter.bos,eos=adapter.eos,rejected=0,
              calls=sum(r[-1] for r in rows),source_sha256=digest(args.dev),
              streams_sha256={name:digest(dest/name) for name in ['ids.u16','cats.u8','docs.jsonl']})
    (dest/'ready.json').write_text(json.dumps(meta,indent=2))
    print(adapter.kind,view,n,b,hist.tolist(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dev',type=Path)
    args=p.parse_args()
    from swe_pretrain.models.swarm_recipe import CopyTikTok
    official=CopyTikTok.load(str(args.root/'hf_model'/TAGS['copy']/'tokenizer.json'))
    for kind,tag in TAGS.items():
        adapter=Adapter(args.root/'hf_model'/tag,kind)
        with gzip.open(args.dev) as f,Pool(12) as pool:
            rows=list(pool.imap(convert,(json.loads(line) for line in f),chunksize=4))
        for view in ('original','local'):
            write(args.root/('ml_data__'+tag)/('swe_dev_'+view),rows,view)
