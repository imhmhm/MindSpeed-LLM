"""Audit 21-source restoration, CJK-sensitive calls and nonstandard payloads on the published order."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import numpy as np
import data
from restore import restore
from stream_v2 import Adapter,TAGS,NATIVE

@lru_cache(maxsize=80)
def handle(index):
    return (root/'raw'/f'{index:05d}.jsonl').open('rb')

def check(item):
    uid,source,i,off,size=item
    h=handle(i);h.seek(off)
    row=json.loads(h.read(size))
    assert row['id']==uid
    original=restore(row)
    actual=[c for m in original['messages'] for c in m.get('tool_calls',[])]
    values=[(c['name'],json.loads(c['arguments'])) for c in actual]
    ids,cats,n,partial,changed=adapter.training(row)
    text=adapter.tok.decode(ids[1:-1].tolist())
    frames=list(NATIVE.finditer(text.encode()))
    rebuilt=[]
    for frame in frames:
        if frame[1]!=b'assistant':continue
        for m in data.CALL.finditer(frame[2]):
            c=json.loads(m[0][len(b'<tool_call>\n'):-len(b'\n</tool_call>')])
            rebuilt.append((c['name'],c['arguments']))
    if values!=rebuilt:
        raise ValueError((uid,'changed arguments',len(values),len(rebuilt)))
    assert len(frames)==text.count('[extra_id_254]')==text.count('[extra_id_255]')
    result=sum(1 for m in original['messages'] if m['role']=='tool')
    responses=sum(frame[2].count(b'<tool_response>') for frame in frames if frame[1]==b'user')
    if responses!=result:raise ValueError((uid,'responses',result,responses))
    return Counter(docs=1,calls=len(values),results=result,partial=int(bool(partial)),normalized=int(changed),
                   typed=sum(not isinstance(v,dict) for _,v in values),**{'source_'+source:1})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument('output',type=Path)
    p.add_argument('--prior-census',type=Path)
    a=p.parse_args();root=a.root
    adapter=Adapter(root/'hf_model'/TAGS['ailab'],'ailab')
    selected={};counts=Counter()
    bad=set()
    for f in (root/'parts/rejected-ailab-before-escape').glob('*/rejects.json'):
        bad.update(u for u,e in json.loads(f.read_text())['errors'])
    rare=set()
    if a.prior_census:
        rare.update(v[1] for v in json.loads(a.prior_census.read_text())['repaired'])
    for f in sorted((root/'raw/order').glob('*.jsonl')):
        rec=root/'parts/ailab'/f.stem/'receipt.json'
        extra=set()
        if rec.is_file():
            info=json.loads(rec.read_text())
            extra.update(info['changed'])
            extra.update(v[0] for v in info['fragments'][:3])
        for line in f.read_bytes().splitlines():
            item=json.loads(line)
            if counts[item[1]]<50 or item[0] in rare or item[0] in bad or item[0] in extra:
                selected[item[0]]=item;counts[item[1]]+=1
    assert len(counts)==21 and bad.issubset(selected) and rare.issubset(selected)
    total=Counter()
    with ProcessPoolExecutor(12) as pool:
        for value in pool.map(check,selected.values(),chunksize=3):total.update(value)
    result=dict(total,typed_sessions_replayed=len(rare),previous_invalid_recovered=len(bad),mismatches=0)
    a.output.write_text(json.dumps(result,indent=2))
    print(result)
