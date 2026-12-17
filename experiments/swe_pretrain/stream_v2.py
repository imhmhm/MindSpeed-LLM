"""Two tokenizer adapters with independent training and official Dev supervision."""
import base64
import json
import hashlib
import os
from pathlib import Path
import re
import sys
import numpy as np
import data
from objective import surface_maps

RAW = re.compile(rb"<\|start_header_id\|>(user|system|assistant|tool)<\|end_header_id\|>(.*?)(<\|eot_id\|>)",re.S)
NATIVE = re.compile(rb"\[extra_id_254\](user|system|assistant|tool)(.*?)(\[extra_id_255\])",re.S)
SHELL = re.compile(rb"<tool_call>.*?</tool_call>",re.S)
OBJECT = re.compile(rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',re.S)
PREFIX = '<|begin_of_text|><|start_header_id|>system<|end_header_id|>'
TAGS={'ailab':'ailab_swe_r2','copy':'copytiktok_swe_r2'}
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

class Adapter:
    def __init__(self, folder, kind):
        self.kind=kind
        self.path=folder
        if kind=='ailab':
            data.setup(folder)
            self.tok=data.tok
            self.bos,self.eos,self.eot,self.vocab=1,2,340,self.tok.vocab_size()
            self.lengths=data.lengths
            pieces={}
            for i in range(self.vocab):
                if self.tok.is_byte(i):
                    pieces[bytes([int(self.tok.id_to_piece(i)[3:5],16)])]=i
            from sentencepiece import sentencepiece_model_pb2 as pb
            m=pb.ModelProto.FromString((folder/'tokenizer.model').read_bytes())
            pieces.update({p.piece.encode():i for i,p in enumerate(m.pieces) if p.type==1})
            self.sha=digest(folder/'tokenizer.model')
            self.template_sha=digest(folder/'chat_template.jinja')
            assert self.sha=='a4085208697881cd1464a2f8125cac617cfcf743fc32db1c17f65ad1bc68e7cb'
            assert self.template_sha=='81cfd3cf0199736d55df82b882ac1e83bf2bcef2e51a0f6d1549377ce1303230'
        else:
            import tiktoken
            self.sha=digest(folder/'tokenizer.json')
            assert self.sha=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
            self.template_sha=digest(Path(os.environ['SWE_UPSTREAM'])/'data/build_splits.py')
            d=json.loads((folder/'tokenizer.json').read_text())
            self.bos,self.eos,self.eot,self.vocab=d['bos_id'],d['eos_id'],d['special_tokens']['<|eot_id|>'],d['vocab_size']
            pieces={base64.b64decode(s):i for i,s in enumerate(d['tokens_b64']) if s is not None}
            self.tok=tiktoken.Encoding(name='copy_swe',pat_str=d['pat_str'],mergeable_ranks=pieces,special_tokens=d['special_tokens'])
            self.bodies=d.get('system_bodies') or {}
            self.header=self.tok.encode(PREFIX,allowed_special='all')
            self.lengths=np.zeros(self.vocab,dtype=np.int64)
            for s,i in pieces.items(): self.lengths[i]=len(s)
            for s,i in {**d['special_tokens'],**self.bodies}.items(): self.lengths[i]=len(s.encode())
        self.phi,self.canon=surface_maps(pieces,self.vocab)

    def encode(self,text):
        if self.kind=='ailab':
            return np.asarray(self.tok.encode(text),dtype='<u2')
        if self.bodies and text.startswith(PREFIX):
            k=text.find('<|eot_id|>',len(PREFIX),len(PREFIX)+32780)
            token=self.bodies.get(text[len(PREFIX):k]) if k>=0 else None
            if token is not None:
                return np.asarray(self.header+[token]+self.tok.encode(text[k:],allowed_special='all'),dtype='<u2')
        return np.asarray(self.tok.encode(text,allowed_special='all'),dtype='<u2')

    def training(self,row):
        fragment=None
        text=row['text']
        changed=False
        if self.kind=='ailab':
            text,fragment=data.render_record(row)
            # A wide reverse solidus can become an invalid JSON escape. Use the
            # template's ASCII JSON option only for calls affected by CJK folding.
            decoded=text if text.isascii() else self.tok.normalize(text)
            changed=decoded!=text
            if changed:
                def protect(match):
                    block=match[0].decode()
                    if self.tok.normalize(block)==block:
                        return match[0]
                    original=json.loads(block[len("<tool_call>\n"):-len("\n</tool_call>")])
                    encoded=json.dumps(original,ensure_ascii=True)
                    assert json.loads(encoded)==original
                    return b"<tool_call>\n"+encoded.encode()+b"\n</tool_call>"
                before=text.encode()
                text=data.CALL.sub(protect,before).decode()
                decoded=self.tok.normalize(text)
                if [m[1] for m in NATIVE.finditer(before)]!=[m[1] for m in NATIVE.finditer(decoded.encode())]:
                    raise ValueError("Normalization changed role boundaries")
                def arguments(buf):
                    return [json.loads(m[1]) for m in data.CALL.finditer(buf)]
                if arguments(before)!=arguments(decoded.encode()):
                    raise ValueError("Normalization changed tool arguments")
            raw=decoded.encode()
            ids=self.encode(text)
            if np.any((ids==self.bos)|(ids==self.eos)):
                raise ValueError('Unexpected document controls in payload')
            ids=np.concatenate((np.array([self.bos],dtype='<u2'),ids))
            ends=np.cumsum(self.lengths[ids])
            ends-=ends[0]
        else:
            ids=self.encode(text)
            if ids[0]!=self.bos or (ids[1:]==self.bos).any() or (ids==self.eos).any():
                raise ValueError('Unexpected document controls')
            raw=text.encode()
            ends=np.cumsum(self.lengths[ids])
        if ends[-1]!=len(raw): raise ValueError('Incorrect byte ledger')
        cats=np.zeros(len(ids),dtype='u1')
        def fill(lo,hi,value):
            cats[ends.searchsorted(lo,'right'):ends.searchsorted(hi,'right')]=value
        n=0
        for m in (NATIVE if self.kind=='ailab' else RAW).finditer(raw):
            role,body=m[1],m[2]
            a=m.start(2)
            if role==b'tool' or (role==b'user' and body.startswith(b'\n<tool_response>')):
                continue
            if role!=b'assistant':
                fill(a,m.end(),1 if role==b'system' else 2)
                continue
            fill(a,m.end(),4)
            pos=int(body.startswith(b'\n'))
            if body.startswith(b'<think>',pos):
                thought=data.THINK.match(body,pos)
                pos=thought.end() if thought else len(body)
            fill(a,a+pos,3)
            for call in SHELL.finditer(body,pos):
                fill(a+call.start(),a+call.end(),5)
            for arg in OBJECT.finditer(body,pos):
                fill(a+arg.start(1),a+arg.end(1),6)
                n+=len(arg[1])
        split_copy(ids,cats,self.canon)
        return np.append(ids,np.uint16(self.eos)),np.append(cats,np.uint8(0)),n,fragment,changed

def split_copy(ids,cats,canon):
    arg=np.flatnonzero(cats[1:]==6)
    if not len(arg): return
    ci=canon[ids]
    pairs=(ci[:-1]<<16)|ci[1:]
    keys,inv=np.unique(pairs[arg],return_inverse=True)
    u=np.searchsorted(keys,pairs)
    matches=np.flatnonzero((u<len(keys))&(keys[np.minimum(u,len(keys)-1)]==pairs))
    first=np.full(len(keys),len(ids))
    np.minimum.at(first,u[matches],matches)
    last=np.full(len(keys),-1)
    np.maximum.at(last,inv,arg)
    cats[1+arg[first[inv]<arg]]=7
    count=np.bincount(u[matches],minlength=len(keys))
    source=matches[(matches<last[u[matches]])&(count[u[matches]]<=24)]
    source=np.union1d(source,source+1)
    cats[source[np.isin(cats[source],[0,3])]]=8
