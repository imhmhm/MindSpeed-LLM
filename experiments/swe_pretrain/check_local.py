"""Re-run numerical gates on an idle local 8x910B before local_matrix.py."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent

def check(script,*args,**env):
    subprocess.run([sys.executable,str(HERE/script),*map(str,args)],
                   env={**os.environ,**env},check=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("published",type=Path)
    p.add_argument("--cache",type=Path,default=Path("/cache/swe22_r2"))
    a=p.parse_args()
    results=a.root.resolve()/"results/swe_pretrain/r2"
    results.mkdir(parents=True,exist_ok=True)
    if subprocess.check_output(["npu-smi","info"]).count(b"No running processes found in NPU")!=8:
        raise RuntimeError("Need idle local node")
    os.environ.update(SWE_ATTENTION="split",SWE_REV="r2",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
    for kind in ("copy","ailab"):
        check("parity.py",results/f"parity_{kind}.json",SWE_TOKENIZER=kind)
    check("verify_objective.py",a.cache/"hf_model/ailab_swe_r2",results/"aux_npu.json","--device","npu:0")
    out=results/"score_published"
    subprocess.run(["torchrun","--nnodes=1","--nproc-per-node=8","--master-port=60429",
                    str(HERE/"score_dev.py"),"published",str(a.published),
                    str(a.cache/"ml_data__copytiktok_swe_r2/swe_dev_original"),str(out)],check=True)
    d=json.loads((out/"summary.json").read_text())
    assert d["N"]==495 and d["argument_bytes"]==6968299 and abs(d["agentic_bpb"]-.13159803)<1e-5
    (results/"gates.ok").touch()
