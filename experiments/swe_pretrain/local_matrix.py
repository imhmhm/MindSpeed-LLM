"""Run paired 22.8M experiments on the local eight-card node. Resume via the same command."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from local_wave import get_checkpoint,run,evaluate,FRAMEWORK,HERE
from stream_v2 import TAGS,digest
from timings import summarize

def dump(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)

def run_arm(kind,arm,tier,steps,seed,index):
    tag=TAGS[kind]
    name=f'{kind}_{arm}_{tier}_s{seed}'
    folder=results/name
    folder.mkdir(exist_ok=True)
    save=saves/name
    training=cache/('ml_data__'+tag)/'swe_pretrain_21mix'
    marker='prefix_2b.json' if kind=='ailab' else 'ready.json'
    while not (training/marker).is_file():
        if list((cache/'parts'/kind).glob('*/rejects.json')):
            raise RuntimeError(f'Unresolved data issue: {kind}')
        time.sleep(5)
    data=json.loads((training/marker).read_text())
    assert data['kind']==kind and data['docs']==65536 and len(data['by_source'])==21
    assert data['tokens']>steps*262144 and not data['rejected']
    if kind=='ailab':
        other=cache/('ml_data__'+TAGS['copy'])/'swe_pretrain_21mix/ready.json'
        assert data['session_order_sha256']==json.loads(other.read_text())['session_order_sha256']
    log=folder/'train.log'
    dev=training.parent/'swe_dev_original'
    env=dict(os.environ,SWE_DATA_FORMAT=a.data_format,SWE_ASSETS=str(cache),SWE_DATA=str(cache),SWE_DEV=str(training.parent/'swe_dev_local'),
             SWE_TOKENIZER=kind,SWE_ARM=arm,SWE_MANIFEST=marker,SWE_SAVE=str(save),SWE_REV='r2',
             SWE_ATTENTION='split',SWE_LOSS='swarm',MA_NUM_GPUS='8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
             MASTER_PORT=str(60501+index*2),SWE_UPSTREAM=str(root.parent/'hf_data/swe_pretrain_20261214/upstream'),
             PYTHONPATH=os.pathsep.join([str(FRAMEWORK),str(HERE),os.environ.get('PYTHONPATH','')]))
    indexed=a.data_format=='indexed'
    dataset='swe_pretrain_21mix_indexed' if indexed else 'swe_pretrain_21mix'
    prefix='part-000_text_document' if indexed else 'part-000.ids.u16'
    cmd=['bash','wisemlops/jobs/webstudio_pretrain_ailab_swe_22m.sh',arm,
         f'model_name={tag}',f'tokenizer_tag={tag}',f'dataset_name={dataset}',
         f'data_prefixes_and_weights=[{prefix}]','seq-length=32768',f'train-iters={steps}',
         f'eval-interval={steps}',f'save-interval={500 if steps<2000 else 1500}',f'seed={seed}']
    if kind=='copy':
        # No live tokenization. NullTokenizer reserves one EOD row internally.
        cmd+=['tokenizer-type=NullTokenizer','vocab-size=32767']
    plan=dict(name=name,tokenizer=kind,arm=arm,seed=seed,tokens=steps*262144,steps=steps,command=cmd,
              template_sha256=data['template_sha256'],tokenizer_sha256=data['tokenizer_sha256'],
              dev_sha256=digest(dev/'ready.json'),manifest_sha256=digest(training/marker),
              code=subprocess.check_output(['git','rev-parse','HEAD'],cwd=FRAMEWORK,text=True).strip(),
              source_hashes={n:digest(HERE/n) for n in ('train.py','models.py','objective.py','packed.py','score_dev.py','auxiliary.py')})
    if a.data_format=='indexed':
        manifest='indexed_prefix_2b.json' if kind=='ailab' else 'indexed.json'
        native=training.parent/'swe_pretrain_21mix_indexed'/manifest
        assert json.loads(native.read_text())['train']==data
        plan.update(data_format='indexed',indexed_sha256=digest(native))
        plan['source_hashes']['indexed_swe.py']=digest(HERE/'indexed_swe.py')
    receipt=folder/'plan.json'
    if receipt.is_file():
        prev=json.loads(receipt.read_text())
        if a.data_format=='indexed':
            assert prev['indexed_sha256']==plan['indexed_sha256']
        for key in ('manifest_sha256','tokenizer_sha256','dev_sha256','steps','seed','arm'):
            assert prev[key]==plan[key],key
    else:dump(receipt,plan)
    print('Arm',name,'positions',steps*262144,flush=True)
    final=get_checkpoint(save,steps)
    if not final:
        if not (save/'latest_checkpointed_iteration.txt').exists() and tier=='400m':
            run(cmd+['exit-interval=120','save-interval=120'],log,env)
            if not get_checkpoint(save,120): raise ValueError('Missing throughput checkpoint')
        if tier=='400m':
            m=summarize(log,True)
            if not m.get('valid'):raise ValueError('Invalid 20 + 100 timing receipt')
            dump(folder/'probe.json',m)
        run(cmd,log,env)
        final=get_checkpoint(save,steps)
    stats=summarize(log,True)
    if not final or not stats.get('valid') or stats['completed_step']!=steps:
        raise ValueError(f'Invalid endpoint {name}')
    dump(folder/'timings.json',stats)
    env['SWE_DEV']=str(dev)
    evaluate(arm,final,'original',env,folder,60502+index*2)
    if kind=='ailab':
        env['SWE_DEV']=str(training.parent/'swe_dev_local')
        evaluate(arm,final,'local',env,folder,60502+index*2)
    print('Complete',name,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--cache',type=Path,default=Path('/cache/swe22_r2'))
    p.add_argument('--data-format',choices=('packed','indexed'),default='packed')
    a=p.parse_args()
    root=a.root.resolve();cache=a.cache.resolve()
    results=root/'results/swe_pretrain/r2';saves=root/'checkpoints/swe22/r2'
    lock=(results.parent/'quality.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (results/'gates.ok').is_file() or not (results/'dev_audit.json').is_file():
        time.sleep(5)
    assert json.loads((results/'role_audit.json').read_text())['category_mismatches']==0
    if a.data_format=='indexed':
        results=results.parent/'r2_indexed'
        results.mkdir(exist_ok=True)
        saves=saves.parent/'r2_indexed'
    for i,(tier,steps,seed) in enumerate([('400m',1526,3668),('2b',7630,3668),('2b',7630,3669)]):
        for j,(kind,arm) in enumerate([('copy','d2'),('ailab','d2'),('copy','inkling'),('ailab','inkling')]):
            run_arm(kind,arm,tier,steps,seed,4*i+j)
        for kind in TAGS:
            subprocess.run([sys.executable,str(HERE/'compare_scores.py'),str(results/f'{kind}_d2_{tier}_s{seed}/original'),
                    str(results/f'{kind}_inkling_{tier}_s{seed}/original'),str(results/f'{kind}_{tier}_s{seed}_paired.json')],check=True)
