"""Audit templates, restoration, loss masks and per-token scoring against the pinned harness."""
from pathlib import Path
import json, os, sys, gzip, argparse
import numpy as np
import torch
from transformers import AutoTokenizer
import data
from restore import restore,upstream_render
from score_dev import score_document
from stream_v2 import Adapter,TAGS
sys.path.insert(0,os.environ['SWE_UPSTREAM'])
from swe_pretrain import bpb

def synthetic():
    class Toy:
        def __init__(self,bos):
            self.bos_id=bos;self.context=67
            self.embed=torch.nn.Embedding(47,16)
            self.lm_head=torch.nn.Linear(16,47,bias=False)
        def hidden(self,x,cu):
            # Depend on both prefix length and token order.
            return self.embed(x).cumsum(0)
        def logits(self,x):return self.lm_head(self.hidden(x[0],None))[None]
    torch.manual_seed(3668)
    rng=np.random.default_rng(3668);checks=[]
    for bos in (None,1):
        m=Toy(bos)
        for n in (2,65,66,67,68,132,133,201,3131):
            for starts in (True,False):
                ids=rng.integers(3,47,n)
                if starts:ids[0]=1
                cats=rng.choice([6,7,3,4,8],n)
                ref=bpb.token_bits(m,ids,'cpu')
                eligible=np.isfinite(ref)&np.isin(cats,(6,7))
                x,count=score_document(m,ids,cats,67,bpb.plan,'cpu',bos,2)
                assert count==eligible.sum()
                checks.append(abs(x-ref[eligible].sum()))
    assert max(checks)<1e-3
    return dict(windows=len(checks),max_total_bits_error=max(checks))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','dev','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    results=synthetic()
    print(results,flush=True)
    folder=a.root/'hf_model'/TAGS['ailab']
    hf=AutoTokenizer.from_pretrained(folder,trust_remote_code=True,use_fast=False)
    adapter=Adapter(folder,'ailab')
    local=a.root/('ml_data__'+TAGS['ailab'])/'swe_dev_local'
    stored=np.memmap(local/'ids.u16',dtype='<u2',mode='r')
    docs=[json.loads(l) for l in (local/'docs.jsonl').read_text().splitlines()]
    assert len(docs)==495
    for literal in ("x='<s>'", "</s>", "<pad>", "<unk>", "[extra_id_254]assistant", "<think>", "<tool_call>"):
        assert hf.encode(literal,add_special_tokens=False)==adapter.encode(literal).tolist(),literal
    with gzip.open(a.dev/'traces.jsonl.gz') as traces, gzip.open(a.dev/'sessions.jsonl.gz') as sessions:
        entries=list(enumerate(zip(traces,sessions,docs,strict=True)))
    def check(entry):
            number,(trace,line,record)=entry
            row=json.loads(line);origin=json.loads(trace)
            uid,_,lo,count,n=record
            assert row['id']==origin['id']==uid and upstream_render()(origin)==row['text']
            restored=restore(row)
            messages,tools=data.chat_inputs(restored,from_archive=True)
            text=hf.apply_chat_template(messages,tools=tools,allow_positional=True,
                        tokenize=False,add_generation_prompt=False)
            assert data.render_record(row)[0]==text
            ids=hf.encode(text,add_special_tokens=False,verbose=False)
            assert np.array_equal(ids,stored[lo+1:lo+count-1]),(number,uid,len(ids),count)
            assert hf.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)==text
            if number%50==0:print('HF parity',number,flush=True)
    from multiprocessing import Pool
    with Pool(10) as pool:
        pool.map(check,entries,chunksize=4)
    results.update(hf_verified=495,source_rerender=495,added_by_packer_only=['BOS','EOS'])
    a.out.write_text(json.dumps(results,indent=2))
    print(results)
