"""Parity and benchmark with the same HF frontend/CTC scoring as the cluster."""
from final_common import compact_count
import argparse,json,time,resource,platform,os,sys
import psutil
from pathlib import Path
import numpy as np
import torch
from transformers import AutoProcessor
from data import Speech,score_clean
from model import load_dense, base_model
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

def benchmark(a,proc,ds):
    mode=a.mode;is_torch=mode.startswith('torch_');is_mlx=not is_torch
    mx=None;cache=None;peak=None;active=None;torch_mps_peak=0;torch_mps_driver_peak=0
    if is_mlx:
        import mlx.core as mx
        from mlx_model import Bert
        from convert import sha
        gate=json.loads((a.models/f'parity_{a.attention}.json').read_text());assert gate['passed'] and gate['source_sha256']==sha(a.checkpoint/'weights.pt')
        mx.set_default_device(mx.gpu);m=Bert(a.models/mode,a.attention);assert m.meta['source_sha256']==gate['source_sha256'];assert m.meta['architecture_sha256']==sha(a.checkpoint/'architecture.json');assert m.meta['model_sha256']==sha(a.models/mode/'weights.safetensors')
        n=m.meta['parameters'];prec=m.meta['precision_elements'];file_bytes=(a.models/mode/'weights.safetensors').stat().st_size+(a.models/mode/'meta.json').stat().st_size
        def infer(x,v):
            z=mx.array(x);mx.eval(z);mx.synchronize();t=time.perf_counter();y=m(z,v);mx.eval(y);mx.synchronize();dt=time.perf_counter()-t;return np.array(y.astype(mx.float32)),dt
        mx.clear_cache();mx.reset_peak_memory();active=mx.get_active_memory()
    else:
        dev='mps' if mode.startswith('torch_mps') else 'cpu';dtype=torch.float16 if mode=='torch_mps_f16' else torch.float32
        original=mode=='torch_cpu_606'
        m=(base_model(a.checkpoint) if original else load_dense(a.checkpoint)).eval().to(device=dev,dtype=dtype)
        n=sum(p.numel() for p in m.parameters());prec={'F16' if dtype==torch.float16 else 'F32':n}
        if original:
            assert n==606098651, f'Unexpected original parameter count {n}'
            from final_common import hf_weights
            file_bytes=sum(p.stat().st_size for p in hf_weights(a.checkpoint))
        else:
            assert n==compact_count(a.checkpoint), f'Unexpected compact parameter count {n}'
            file_bytes=(a.checkpoint/'weights.pt').stat().st_size
        def sync():
            if dev=='mps':torch.mps.synchronize()
        def infer(x,v):
            feed=torch_input(x,v,dev);feed['input_features']=feed['input_features'].to(dtype);sync();t=time.perf_counter()
            with torch.inference_mode():y=m(**feed).logits[0]
            sync();dt=time.perf_counter()-t;return y.detach().float().cpu().numpy(),dt
    for j in range(min(a.warmup,len(ds))):
        au,_,_=ds[j];x,v=features(proc,au);infer(x,v)
    if is_mlx:mx.reset_peak_memory();active=mx.get_active_memory()
    proc_mem=psutil.Process();rss_warm=proc_mem.memory_info().rss;rss_sampled=rss_warm
    a.out.parent.mkdir(parents=True,exist_ok=True);rows=[];partial=a.out.with_suffix('.jsonl.partial')
    with partial.open('w') as f:
        for j in range(len(ds)):
            start=time.perf_counter();audio,ref,key=ds[j];x,v=features(proc,audio);logits,dt=infer(x,v);assert np.isfinite(logits).all(),key
            hyp=decode(proc,logits);total=time.perf_counter()-start
            row=dict(id=str(key),reference=ref,hypothesis=hyp,audio_sec=len(audio)/16000,infer_sec=dt,end_to_end_sec=total)
            rows.append(row);f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
            rss_sampled=max(rss_sampled,proc_mem.memory_info().rss)
            if mode.startswith('torch_mps'):
                torch_mps_peak=max(torch_mps_peak,torch.mps.current_allocated_memory());torch_mps_driver_peak=max(torch_mps_driver_peak,torch.mps.driver_allocated_memory())
            if (j+1)%10==0:print(mode,j+1,len(ds),'RTF',sum(r['infer_sec'] for r in rows)/sum(r['audio_sec'] for r in rows),flush=True)
    if is_mlx:peak=mx.get_peak_memory();cache=mx.get_cache_memory()
    refs=[score_clean(r['reference']) for r in rows];hyps=[score_clean(r['hypothesis']) for r in rows];rn=[score_clean(s,True) for s in refs];hn=[score_clean(s,True) for s in hyps]
    dur=sum(r['audio_sec'] for r in rows);secs=[r['infer_sec'] for r in rows]
    result=dict(mode=mode,runtime='mlx' if is_mlx else 'torch',backend='metal' if is_mlx or mode.startswith('torch_mps') else 'cpu',attention=a.attention if is_mlx else None,split=a.split,threads=a.threads,parameters=n,precision_elements=prec,file_bytes=file_bytes,utterances=len(rows),hours=dur/3600,wer=100*wer(refs,hyps),cer=100*cer(refs,hyps),normalized_wer=100*wer(rn,hn),normalized_cer=100*cer(rn,hn),rtf=sum(secs)/dur,end_to_end_rtf=sum(r['end_to_end_sec'] for r in rows)/dur,p50_ms=1000*float(np.percentile(secs,50)),p95_ms=1000*float(np.percentile(secs,95)),process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=='Darwin' else 1024),process_rss_after_warmup_bytes=rss_warm,process_sampled_rss_max_bytes=rss_sampled,mlx_active_after_warmup_bytes=active,mlx_peak_active_bytes=peak,mlx_cache_end_bytes=cache,torch_mps_sampled_active_max_bytes=torch_mps_peak if mode.startswith('torch_mps') else None,torch_mps_sampled_driver_max_bytes=torch_mps_driver_peak if mode.startswith('torch_mps') else None,platform=platform.platform(),torch_version=torch.__version__)
    result['warmup_utterances']=min(a.warmup,len(ds))
    result['transformers_version']=__import__('transformers').__version__
    result['scoring']='waxal-local-v1'
    if is_mlx:
        import mlx
        from importlib.metadata import version
        result['mlx_version']=version('mlx')
    partial.replace(a.out.with_suffix('.jsonl'));tmp=a.out.with_suffix('.json.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(a.out);print(json.dumps(result,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['parity','bench']);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--split',choices=['validation','test'],default='validation');p.add_argument('--limit',type=int,default=0);p.add_argument('--threads',type=int,default=4);p.add_argument('--warmup',type=int,default=5);p.add_argument('--attention',choices=['fast','explicit'],default='fast');p.add_argument('--mode',choices=['torch_cpu_606','torch_cpu','F32','F16','Q8_ALL_WEIGHT','Q4_ALL_WEIGHT'],default='F32');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    proc=AutoProcessor.from_pretrained(a.checkpoint);ds=Speech(a.data,a.split,limit=a.limit)
    if a.action=='parity':parity(a,proc,ds)
    else:benchmark(a,proc,ds)
if __name__=='__main__':main()
