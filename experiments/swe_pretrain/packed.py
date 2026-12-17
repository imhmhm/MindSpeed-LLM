"""Map contiguous training rows across verified files without changing the order or repeating the tail."""
import bisect
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

class Packed(torch.utils.data.Dataset):
    def __init__(self,folder,length,tokenizer,marker="ready.json",batch=1):
        self.folder=Path(folder)
        self.meta=meta=json.loads((self.folder/marker).read_text())
        self.length=length
        self.total=meta['tokens']
        self.batch=batch
        kind=meta.get("kind","ailab")
        expected=os.getenv("SWE_TOKENIZER","ailab")
        if kind!=expected or meta.get("rejected",0) or meta.get("view")=='original':
            raise ValueError("Incorrect training/validation stream")
        model="tokenizer.json" if kind=="copy" else "tokenizer.model"
        if sha(tokenizer/model)!=meta["tokenizer_sha256"]:
            raise ValueError("Tokenizer hash mismatch")
        if kind=="ailab" and sha(tokenizer/"chat_template.jinja")!=meta["template_sha256"]:
            raise ValueError("Template hash mismatch")
        if kind=="copy" and sha(Path(os.environ["SWE_UPSTREAM"])/'data/build_splits.py')!=meta['template_sha256']:
            raise ValueError("Original template hash mismatch")
        self.parts=meta.get("parts") or [dict(name="",tokens=self.total)]
        self.ends=np.cumsum([p["tokens"] for p in self.parts]).tolist()
        if self.ends[-1]!=self.total: raise ValueError("Incomplete packed dataset")

    def __len__(self):
        if 'parts' not in self.meta:
            return (self.total-1)//self.length
        return math.ceil(self.total/(self.length*self.batch))*self.batch

    @lru_cache(maxsize=8)
    def pair(self,k):
        part=self.parts[k]
        prefix=part['name']+'.' if part['name'] else ''
        ids=np.memmap(self.folder/(prefix+'ids.u16'),dtype='<u2',mode='r')
        cats=np.memmap(self.folder/(prefix+'cats.u8'),dtype='u1',mode='r')
        if len(ids)!=len(cats) or len(ids)!=part['tokens']:
            raise ValueError("Truncated file pair")
        return ids,cats

    def __getitem__(self,i):
        if not 0<=int(i)<len(self):raise IndexError(i)
        start=int(i)*self.length
        capacity=self.length+1
        ids=np.zeros(capacity,dtype=np.int64)
        cats=np.full(capacity,9,dtype=np.uint8)
        copied=0
        while copied<capacity and start<self.total:
            k=bisect.bisect_right(self.ends,start)
            offset=start-(self.ends[k-1] if k else 0)
            count=min(self.ends[k]-start,capacity-copied)
            x,y=self.pair(k)
            ids[copied:copied+count]=x[offset:offset+count]
            cats[copied:copied+count]=y[offset:offset+count]
            copied+=count
            start+=count
        return dict(ids=torch.from_numpy(ids[:-1]),targets=torch.from_numpy(ids[1:]),cats=torch.from_numpy(cats[1:]))
