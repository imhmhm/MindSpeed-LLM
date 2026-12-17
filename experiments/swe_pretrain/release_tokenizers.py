"""Freeze tokenizer copies for stream_v2. Leave the two source releases unchanged."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from stream_v2 import Adapter,TAGS,digest

def build(assets,native,copy):
    for kind,tag in TAGS.items():
        out=assets/'hf_model'/tag
        out.mkdir(parents=True,exist_ok=True)
        if kind=='ailab':
            for item in native.iterdir():
                if item.is_file():shutil.copyfile(item,out/item.name)
            path=out/'tokenizer_config.json'
            config=json.loads(path.read_text())
            # Literal "<s>" in source code must not become a document boundary.
            # Native SentencePiece already recognizes the turn and tool markers.
            config['split_special_tokens']=True
            path.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
        else:
            shutil.copyfile(copy/'tokenizer.json',out/'tokenizer.json')
        adapter=Adapter(out,kind)
        np.save(out/'conjugates.npy',adapter.phi)
        print(tag,adapter.sha,adapter.template_sha,digest(out/'conjugates.npy'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('assets','native','copy'):p.add_argument(k,type=Path)
    a=p.parse_args()
    build(a.assets,a.native,a.copy)
