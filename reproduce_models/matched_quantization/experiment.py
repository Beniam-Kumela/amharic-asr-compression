"""Parity and benchmark with the same HF frontend/CTC scoring as the cluster."""
import argparse,json,time,resource,platform,os,sys
import psutil
from pathlib import Path
import numpy as np
import torch
from transformers import AutoProcessor
from data import Speech,score_clean
from model import load_dense
from jiwer import wer,cer

def features(proc,audio):
    b=proc(audio=audio,sampling_rate=16000,return_tensors='pt')
    x=b['input_features'][0].numpy().astype(np.float32);mask=b.get('attention_mask');v=len(x) if mask is None else int(mask.sum())
    if mask is not None:assert np.array_equal(mask[0].numpy().astype(bool),np.arange(len(x))<v)
    return np.ascontiguousarray(x),v

def decode(proc,x):return proc.batch_decode(np.argmax(x,axis=-1)[None])[0]

def torch_input(x,v,dev):return dict(input_features=torch.from_numpy(x)[None].to(dev),attention_mask=torch.from_numpy((np.arange(len(x))<v).astype(np.int64))[None].to(dev))

def rel(a,b):
    assert a.shape==b.shape,(a.shape,b.shape)
    a=a.astype(np.float64);b=b.astype(np.float64)
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12))

def parity(a,proc,ds):
    import mlx.core as mx
    from mlx_model import Bert
    from convert import sha
    mx.set_default_device(mx.gpu);m=Bert(a.models/'F32',a.attention)
    assert m.meta['source_sha256']==sha(a.checkpoint/'weights.pt')
    ref=load_dense(a.checkpoint).eval();cases=[];rng=np.random.default_rng(42)
    for t,v in [(17,17),(18,17),(31,31)]:cases.append((f'synthetic_{t}_{v}',rng.normal(size=(t,ref.config.feature_projection_input_dim)).astype(np.float32),v))
    for i in range(min(5,len(ds))):
        audio,_,key=ds[i];x,v=features(proc,audio);cases.append((str(key),x,v))
    rows=[]
    for name,x,v in cases:
        tr={};hooks=[]
        def hook(k,mask=False):
            def f(mod,inp,out):
                z=out[0] if isinstance(out,tuple) else out;z=z[0].detach().numpy().copy()
                if mask:z[v:]=0
                tr[k]=z
            return f
        core=ref.wav2vec2_bert;hooks.append(core.feature_projection.register_forward_hook(hook('projection',True)))
        for i,l in enumerate(core.encoder.layers):hooks.append(l.register_forward_hook(hook(f'layer_{i}')))
        if core.adapter is not None:
            for i,l in enumerate(core.adapter.layers):hooks.append(l.register_forward_hook(hook(f'adapter_{i}')))
        with torch.inference_mode():target=ref(**torch_input(x,v,'cpu')).logits[0].numpy()
        for h in hooks:h.remove()
        tr['logits']=target;trace={};y=m(mx.array(x),v,trace);mx.eval(y,*trace.values());got=np.array(y)
        errors={k:rel(tr[k],np.array(trace[k])) for k in tr};agreement=float(np.mean(target.argmax(-1)==got.argmax(-1)));same=decode(proc,target)==decode(proc,got)
        ok=bool(max(errors.values())<=.002 and agreement>=.999 and same)
        r=dict(id=name,frames=len(x),valid=v,errors=errors,agreement=agreement,same_transcript=same,passed=ok);rows.append(r);print('PARITY',name,'worst',max(errors.items(),key=lambda z:z[1]),'tokens',agreement,'passed',ok,flush=True)
    passed=all(r['passed'] for r in rows);a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(passed=passed,attention=a.attention,source_sha256=m.meta['source_sha256'],cases=rows),indent=2))
    if not passed:raise SystemExit('FP32 PARITY FAILED; do not benchmark quantized modes')
    print('FP32 PARITY PASS',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['parity']);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--split',choices=['validation','test'],default='validation');p.add_argument('--limit',type=int,default=0);p.add_argument('--threads',type=int,default=4);p.add_argument('--warmup',type=int,default=5);p.add_argument('--attention',choices=['fast','explicit'],default='fast');p.add_argument('--mode',choices=['torch_cpu','F32','F16','Q8_ALL_WEIGHT','Q4_ALL_WEIGHT'],default='F32');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    proc=AutoProcessor.from_pretrained(a.checkpoint);ds=Speech(a.data,a.split,limit=a.limit)
    parity(a,proc,ds)
if __name__=='__main__':main()
