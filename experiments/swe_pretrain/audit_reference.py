"""Compare the port with the pinned sr-49 training code without CUDA imports."""
import argparse, ast, base64, gzip, hashlib, json, os, re, sys, types
from pathlib import Path
from types import SimpleNamespace
from multiprocessing import Pool
import numpy as np
import torch
from stream_v2 import Adapter,TAGS,digest
from objective import valid_categories,role_weights,auxiliary_scale
from dev_v2 import score

def selected(path,names,ns):
    contents=ast.parse(path.read_text())
    for node in ast.walk(contents):
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
        elif isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id in names for x in node.targets):
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
    assert not names-ns.keys(),names-ns.keys()

def check(row):
    ids,cats,n,_,_=adapter.training(row)
    gold=ref.encode(row['text'])
    assert ref.decode(gold)==row['text'] and np.array_equal(gold,ids[:-1])
    expected=tagger.tag_session_slice(ids[:-1],0,len(ids)-1)
    bad=np.flatnonzero(expected!=cats[:-1])
    if len(bad): raise ValueError((row['id'],bad[:10],expected[bad[:10]],cats[bad[:10]]))
    return len(ids)-1

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('model','train','root','dev','report'):p.add_argument(k,type=Path)
    a=p.parse_args()
    assert digest(a.model)=='729e734ed307fc955c2b8eb10f19521f9d1b8e8414ab03559558e315e727f1d9'
    assert digest(a.train)=='24d9cdc4a00b1564f46b43ff1f7e6a5912682a2d2628bd9d3f2afd69afd9864e'
    m=types.ModuleType('ref')
    m.__dict__.update(np=np,re=re,json=json,base64=base64,torch=torch)
    selected(a.model,{'CopyTikTok','SYSTEM_HEADER','_RE_GUTTER_BYTES','rfc8259_escape_bytes','build_transducer_conjugate_tables'},m.__dict__)
    ns=dict(M=m,np=np,re=re,torch=torch,anneal_min_dead=.15,anneal_min_src=.5,
            args=SimpleNamespace(anneal_start=.60,stage2_end=.65,stage1_end=.12,
               w_args_synth=1.24,w_args_copy=.96,w_args=1.,beta_conj_max=.1,mtp2_weight=.12,mtp3_weight=.06),
            has_conj_vocab=True,use_mtp=True)
    selected(a.train,{'THINK_B','TOOL_B','ARGS_B','ToolArgsTokenTagger','build_dense_targets','compute_aux_schedules'},ns)
    tokdir=a.root/'hf_model'/TAGS['copy']
    ref=m.CopyTikTok.load(str(tokdir/'tokenizer.json'))
    tagger=ns['ToolArgsTokenTagger'](ref)
    adapter=Adapter(tokdir,'copy')
    assert np.array_equal(adapter.canon,tagger.canon_lut)
    assert np.array_equal(adapter.phi,tagger.phi_arr)
    delta=0.
    for t in np.linspace(0,1,1001):
        af=1-.85*max(0,(t-.6)/.4)
        dead,src,synth,copy,beta,m2,m3=ns['compute_aux_schedules'](t,af)
        expected=[.11*dead,.04*af,.28*af,.2*dead,.28*af,.36*af,synth,copy,.42*src,0]
        delta=max(delta, np.max(np.abs(np.array(role_weights(t))-expected)))
        assert np.allclose([beta,m2,m3],auxiliary_scale(t)*np.array([.1,.12,.06]))
    assert delta<1e-12
    rng=np.random.default_rng(3668)
    for kind in TAGS:
        bos,eos=(1,2) if kind=='ailab' else (ref.bos_id,ref.eos_id)
        ids=rng.integers(100,1000,(8,32768)); ids[:,5::97]=eos;ids[:,6::97]=bos
        cats=rng.integers(0,9,ids.shape)
        _,c,valid=ns['build_dense_targets'](ids,cats,ids!=bos,eos)
        got=torch.stack([valid_categories(torch.tensor(row),torch.tensor(np.roll(row,-1)),torch.tensor(np.roll(cc,-1)),bos,eos) for row,cc in zip(ids,cats)]).numpy().flatten()
        assert np.array_equal(got,np.where(valid,c,9))
    with gzip.open(a.dev) as f, Pool(10) as pool:
        checks=list(pool.imap(check,(json.loads(line) for line in f),chunksize=2))
    result=dict(dev=len(checks),copy_tokens=sum(checks),category_mismatches=0,role_schedule_max_abs=float(delta),
                dense_mask_positions=2*8*32768,mask_mismatches=0,conjugates=int((adapter.phi>=0).sum()),
                train_sha256=digest(a.train),model_sha256=digest(a.model))
    print(result,flush=True)
    a.report.write_text(json.dumps(result,indent=2))
