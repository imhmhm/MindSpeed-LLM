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
from matched_dev import check_dev, training_view
from d2_layout import DEFAULT, model_code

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


def run_arm(kind,arm,tier,steps,seed,index,limit=None,trial=None,preview=False,global_batch=8):
    tag=TAGS[kind]
    name=trial['name'] if trial else f'{kind}_{arm}_{tier}_s{seed}'
    if global_batch != 8:
        if (not trial or not limit or trial['mtp'] or trial.get("scheduler") == "sr49_fixed"
                or global_batch < 8 or global_batch % 8 or not name.endswith(f"_gbs{global_batch}")):
            raise ValueError("Accumulated LR runs need separate, no-MTP cosine trials")
        if steps != -(-limit['tokens'] // (32768 * global_batch)):
            raise ValueError("Recompute the horizon from the matched document prefix")
    positions = steps * 32768 * global_batch
    folder=results/name
    if not preview:
        folder.mkdir(exist_ok=True)
    save=saves/name
    training=cache/('ml_data__'+tag)/'swe_pretrain_21mix'
    marker="ready.json" if tier == "10b" else prefix_marker(training)
    if global_batch != 8 and not (training/marker).is_file():
        raise FileNotFoundError(training/marker)
    while not (training/marker).is_file():
        if list((cache/'parts'/kind).glob('*/rejects.json')):
            raise RuntimeError(f'Unresolved data issue: {kind}')
        time.sleep(5)
    data=json.loads((training/marker).read_text())
    assert data['kind']==kind and data['docs']==(1756559 if marker=="ready.json" and (global_batch != 8 or tier=="10b") else 65536) and len(data['by_source'])==21
    assert data['tokens']>positions and not data['rejected']
    if kind=='ailab':
        other=cache/('ml_data__'+TAGS['copy'])/'swe_pretrain_21mix'
        other=other/("ready.json" if data["docs"] == 1756559 else prefix_marker(other))
        assert data['session_order_sha256']==json.loads(other.read_text())['session_order_sha256']
    log=folder/'train.log'
    view=training_view(kind)
    dev=training.parent/('swe_dev_'+view)
    check_dev(data, json.loads((dev/'ready.json').read_text()))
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
    if global_batch != 8:
        cmd.append(f'global-batch-size={global_batch}')
    if kind=='copy':
        # No live tokenization. NullTokenizer reserves one EOD row internally.
        cmd+=['tokenizer-type=NullTokenizer','vocab-size=32767']
    plan=dict(name=name,tokenizer=kind,arm=arm,seed=seed,tokens=positions,steps=steps,command=cmd,
              template_sha256=data['template_sha256'],tokenizer_sha256=data['tokenizer_sha256'],
              evaluation_view=view,dev_sha256=digest(dev/'ready.json'),manifest_sha256=digest(training/marker),
              code=subprocess.check_output(['git','rev-parse','HEAD'],cwd=FRAMEWORK,text=True).strip(),
              source_hashes={n:digest(HERE/n) for n in ('train.py','models.py','d2_layout.py','objective.py','packed.py','matched_dev.py','score_dev.py','auxiliary.py')})
    if global_batch != 8:
        plan.update(global_batch=global_batch, accumulation=global_batch//8)
        plan["source_hashes"]["swe_batch.py"] = digest(HERE/"swe_batch.py")
        env["SWE_UPSTREAM"] = os.environ.get("SWE_UPSTREAM", env["SWE_UPSTREAM"])
    wsd = trial is not None and trial.get("scheduler") == "sr49_fixed"
    for key in ("SWE_PAIRED_PREFIX", "SWE_R3", "SWE_TIE", "SWE_MTP", "SWE_SR49_FIXED", "SWE_D2_PATTERN", "SWE_D2_ROPE", "SWE_EMBED_NO_WD"):
        env.pop(key, None)
    if trial:
        if not limit or limit["kind"] != kind:
            raise ValueError("All new trials require a matching document cutoff")
        env.update(SWE_R3="1", SWE_TIE=str(int(trial["tied"])), SWE_MTP=str(int(trial["mtp"])))
        if "pattern" in trial:
            env["SWE_D2_PATTERN"] = trial["pattern"]
        peak = trial["lr"]
        floor = peak * 0.015 if wsd else peak / 10
        cmd.extend([f"optimizer={trial['optimizer']}", f"lr={peak:.9f}", f"min-lr={floor:.9f}",
                    "untie-embeddings-and-output-weights=" + str(not trial["tied"]).lower()])
        if wsd:
            if trial["stage"] != 5 or tier != "2b":
                raise ValueError("Fixed-step WSD is a stage 5 comparison")
            env["SWE_SR49_FIXED"] = "1"
            cmd.extend(["lr-decay-style=WSD", "lr-wsd-decay-style=linear", "lr-warmup-fraction=null",
                        "lr-warmup-iters=30", f"lr-wsd-decay-iters={round(0.78 * steps)}"])
            plan["source_hashes"]["sr49_schedule.py"] = digest(HERE/"sr49_schedule.py")
        if trial["optimizer"] == "muon-legacy":
            cmd.extend([f"muon-legacy-matched-adamw-rms={trial.get('muon_rms', 0.2)}", "muon-legacy-momentum=0.95",
                        "muon-legacy-ns-steps=5"])
        if arm == "inkling" and tier == "2b":
            cmd[cmd.index("save-interval=1500")] = "save-interval=500"
        plan["trial"] = trial
        for path in (HERE/"r3_recipe.py", HERE/"local_matrix.py", HERE/"r3_matrix.py",
                     FRAMEWORK/"megatron/core/optimizer/__init__.py",
                     FRAMEWORK/"megatron/core/optimizer/muon.py",
                     FRAMEWORK/"wisemlops/configs/ailab_swe_22m.yaml",
                     FRAMEWORK/"wisemlops/jobs/webstudio_pretrain_ailab_swe_22m.sh"):
            plan["source_hashes"][str(path.relative_to(FRAMEWORK))] = digest(path)
        plan["actual_tokens"] = limit["tokens"]
    if limit:
        env["SWE_PAIRED_PREFIX"] = json.dumps(limit, sort_keys=True)
        plan.update(paired_prefix=limit, padding=positions-limit["tokens"])
        plan["source_hashes"]["paired_budget.py"] = digest(HERE/"paired_budget.py")
    if a.data_format=='indexed':
        manifest='indexed_prefix_2b.json' if marker=='prefix_2b.json' else 'indexed.json'
        native=training.parent/'swe_pretrain_21mix_indexed'/manifest
        assert json.loads(native.read_text())['train']==data
        plan.update(data_format='indexed',indexed_sha256=digest(native))
        plan['source_hashes']['indexed_swe.py']=digest(HERE/'indexed_swe.py')
    plan["model_code"] = model_code(arm, env.get("SWE_D2_PATTERN", DEFAULT))
    if preview:
        return plan
    receipt=folder/'plan.json'
    if receipt.is_file():
        prev=json.loads(receipt.read_text())
        if trial:
            for key in ("trial","paired_prefix","command","actual_tokens","padding"):
                if prev.get(key) != plan[key]:
                    raise ValueError("Refusing to change started run: " + key)
        if a.data_format=='indexed':
            assert prev['indexed_sha256']==plan['indexed_sha256']
        for key in ('manifest_sha256','template_sha256','tokenizer_sha256','steps','seed','arm'):
            assert prev[key]==plan[key],key
        # Old AILab plans recorded the original Dev digest even when both views were scored.
        if 'evaluation_view' not in prev and kind=='ailab':
            if prev['dev_sha256'] != digest(training.parent/'swe_dev_original/ready.json'):
                raise ValueError('Unrecognized legacy Dev receipt')
        elif prev.get('evaluation_view', view)!=view or prev['dev_sha256']!=plan['dev_sha256']:
            raise ValueError('Dev has changed')
    else:dump(receipt,plan)
    print('Arm',name,'positions',positions,flush=True)
    final=get_checkpoint(save,steps)
    if not final:
        probe = tier=='400m' or wsd or global_batch != 8
        if not (save/'latest_checkpointed_iteration.txt').exists() and probe:
            run(cmd+['exit-interval=120','save-interval=120'],log,env)
            if not get_checkpoint(save,120): raise ValueError('Missing throughput checkpoint')
        if probe:
            m=summarize(log,True,global_batch)
            if not m.get('valid'):raise ValueError('Invalid 20 + 100 timing receipt')
            dump(folder/'probe.json',m)
        if trial and probe:
            from r3_checkpoint import verify_probe
            verify_probe(save, folder, trial, results/"audit")
        run(cmd,log,env)
        final=get_checkpoint(save,steps)
    stats=summarize(log,True,global_batch)
    if not final or not stats.get('valid') or stats['completed_step']!=steps:
        raise ValueError(f'Invalid endpoint {name}')
    dump(folder/'timings.json',stats)
    env['SWE_DEV']=str(dev)
    evaluate(arm,final,view,env,folder,60502+index*2)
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
    if (root/"results/swe_pretrain/r3/owns_queue.json").exists():
        raise SystemExit("R3 owns the matched trials. Resume with r3_matrix.py instead.")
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
        view = training_view(job["kind"])
        if not ((here/"timings.json").is_file()
                and (here/view/"summary.json").is_file()):
            run_arm(**job)
        if job["arm"] != "inkling":
            continue
        kind, tier, seed = job["kind"], job["tier"], job["seed"]
        left = f"{kind}_d2_{tier}_s{seed}"
        out = results/f"{kind}_{tier}_s{seed}_{view}_paired.json"
        if queue["jobs"][left]["limit"] != job["limit"] or queue["jobs"][left]["steps"] != job["steps"]:
            print("Skipping unequal-budget architecture comparison", left, name, flush=True)
        elif not out.exists():
            subprocess.run([sys.executable,str(HERE/'compare_scores.py'),str(results/left/view),
                            str(here/view),str(out)],check=True)
