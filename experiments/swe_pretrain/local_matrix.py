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
from paired_budget import budget

def dump(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)

def prefix_marker(folder):
    return "prefix_2b.json" if (folder/"prefix_2b.json").is_file() else "ready.json"


def schedule(cache, results):
    pairs = budget(cache, cache, short=True)
    jobs = {}
    for tier, seed in (("400m", 3668), ("2b", 3668), ("2b", 3669)):
        match = pairs["tiers"][tier]
        for kind, arm in (("copy", "d2"), ("ailab", "d2"), ("copy", "inkling"), ("ailab", "inkling")):
            name = f"{kind}_{arm}_{tier}_s{seed}"
            path = results/name/"plan.json"
            old = json.loads(path.read_text()) if path.is_file() else None
            limit = dict(kind=kind, docs=match["docs"], tokens=match[kind]["tokens"],
                         session_order_sha256=match["session_order_sha256"])
            steps = match[kind]["steps"]
            if old:
                if old["manifest_sha256"] != pairs["manifest_sha256"][kind]:
                    raise ValueError(f"Changed data release: {name}")
                if "paired_prefix" not in old:
                    # A historical or running job owns its schedule and checkpoint.
                    steps, limit = old["steps"], None
                elif old["paired_prefix"] != limit or old["steps"] != steps:
                    raise ValueError(f"Cannot alter a started job: {name}")
            jobs[name] = dict(kind=kind, arm=arm, tier=tier, steps=steps, seed=seed,
                              index=len(jobs), limit=limit)
    return dict(budgets=pairs, jobs=jobs)


def run_arm(kind,arm,tier,steps,seed,index,limit=None):
    tag=TAGS[kind]
    name=f'{kind}_{arm}_{tier}_s{seed}'
    folder=results/name
    folder.mkdir(exist_ok=True)
    save=saves/name
    training=cache/('ml_data__'+tag)/'swe_pretrain_21mix'
    marker=prefix_marker(training)
    while not (training/marker).is_file():
        if list((cache/'parts'/kind).glob('*/rejects.json')):
            raise RuntimeError(f'Unresolved data issue: {kind}')
        time.sleep(5)
    data=json.loads((training/marker).read_text())
    assert data['kind']==kind and data['docs']==65536 and len(data['by_source'])==21
    assert data['tokens']>steps*262144 and not data['rejected']
    if kind=='ailab':
        other=cache/('ml_data__'+TAGS['copy'])/'swe_pretrain_21mix'
        other=other/prefix_marker(other)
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
    env.pop("SWE_PAIRED_PREFIX", None)
    if limit:
        env["SWE_PAIRED_PREFIX"] = json.dumps(limit, sort_keys=True)
        plan.update(paired_prefix=limit, padding=steps*262144-limit["tokens"])
        plan["source_hashes"]["paired_budget.py"] = digest(HERE/"paired_budget.py")
    if a.data_format=='indexed':
        manifest='indexed_prefix_2b.json' if marker=='prefix_2b.json' else 'indexed.json'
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
    p.add_argument("--plan-only", type=Path, help="Write all budgets without touching training or run metadata")
    a=p.parse_args()
    root=a.root.resolve();cache=a.cache.resolve()
    results=root/'results/swe_pretrain/r2';saves=root/'checkpoints/swe22/r2'
    if a.data_format=='indexed':
        results=results.parent/'r2_indexed'
        saves=saves.parent/'r2_indexed'
    queue = schedule(cache, results)
    if a.plan_only:
        dump(a.plan_only, queue)
        raise SystemExit(0)
    results.mkdir(exist_ok=True)
    lock=(results.parent/'quality.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (root/'results/swe_pretrain/r2/gates.ok').is_file() or not (root/'results/swe_pretrain/r2/dev_audit.json').is_file():
        time.sleep(5)
    assert json.loads((root/'results/swe_pretrain/r2/role_audit.json').read_text())['category_mismatches']==0
    dump(results/"matched_queue.json", queue)
    for name, job in queue["jobs"].items():
        # Do not rewrite completed runs or their paired scores.
        here=results/name
        views = ("original", "local") if job["kind"] == "ailab" else ("original",)
        if not ((here/"timings.json").is_file()
                and all((here/v/"summary.json").is_file() for v in views)):
            run_arm(**job)
        if job["arm"] != "inkling":
            continue
        kind, tier, seed = job["kind"], job["tier"], job["seed"]
        left = f"{kind}_d2_{tier}_s{seed}"
        out = results/f"{kind}_{tier}_s{seed}_paired.json"
        if queue["jobs"][left]["limit"] != job["limit"] or queue["jobs"][left]["steps"] != job["steps"]:
            print("Skipping unequal-budget architecture comparison", left, name, flush=True)
        elif not out.exists():
            subprocess.run([sys.executable,str(HERE/'compare_scores.py'),str(results/left/'original'),
                            str(here/'original'),str(out)],check=True)
