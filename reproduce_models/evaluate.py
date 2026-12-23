import argparse,json,time,platform,hashlib,socket
from pathlib import Path
import numpy as np
import torch
from transformers import AutoProcessor
from jiwer import wer,cer
from data import Speech,score_clean
from model import base_model,load_dense,count

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--data',required=True); p.add_argument('--split',choices=['validation','test'],default='validation'); p.add_argument('--limit',type=int,default=0); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--threads',type=int,default=4); p.add_argument('--out',required=True); a=p.parse_args()
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    device=torch.device(a.device); proc=AutoProcessor.from_pretrained(a.model)
    m=(load_dense(a.model) if (Path(a.model)/'architecture.json').exists() else base_model(a.model)).eval().to(device)
    n=count(m); ds=Speech(a.data,a.split,limit=a.limit)
    def sync():
        if a.device=='cuda': torch.cuda.synchronize()
    def prepare(j):
        audio,ref,key=ds[j]
        b=proc(audio=audio,sampling_rate=16000,return_tensors='pt')
        x={k:v.to(device) for k,v in b.items() if k in ('input_features','attention_mask')}
        return x,ref,key,len(audio)/16000
    rows=[]; secs=[]; durations=[]; refs=[]; hyps=[]; e2e=[]
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for j in range(5):
            x,*_=prepare(j%len(ds)); m(**x); sync()
        for j in range(len(ds)):
            start=time.perf_counter(); x,ref,key,dur=prepare(j); sync(); t=time.perf_counter(); pred=m(**x).logits.argmax(-1); sync(); dt=time.perf_counter()-t
            hyp=proc.batch_decode(pred.cpu())[0]; e2e.append(time.perf_counter()-start)
            refs.append(score_clean(ref)); hyps.append(score_clean(hyp)); secs.append(dt); durations.append(dur)
            rows.append(dict(id=key,reference=ref,hypothesis=hyp,audio_sec=dur,infer_sec=dt,end_to_end_sec=e2e[-1]))
            if (j+1)%100==0: print(j+1,len(ds),'RTF',sum(secs)/sum(durations),flush=True)
    rn=[score_clean(s,True) for s in refs]; hn=[score_clean(s,True) for s in hyps]
    metrics=dict(model=a.model,split=a.split,device=a.device,threads=a.threads,int8_linear=False,quantized_engine=None,parameters_before_quantization=n,utterances=len(rows),hours=sum(durations)/3600,wer=100*wer(refs,hyps),cer=100*cer(refs,hyps),normalized_wer=100*wer(rn,hn),normalized_cer=100*cer(rn,hn),rtf=sum(secs)/sum(durations),end_to_end_rtf=sum(e2e)/sum(durations),p50_ms=1000*float(np.percentile(secs,50)),p95_ms=1000*float(np.percentile(secs,95)),torch=torch.__version__,platform=platform.platform())
    metrics.update(manifest_sha256=hashlib.sha256((Path(a.data)/f'{a.split}.jsonl').read_bytes()).hexdigest(),hostname=socket.gethostname(),normalization='waxal-local-v1',full_split=len(rows)==sum(1 for _ in (Path(a.data)/f'{a.split}.jsonl').open()))
    pred=out.with_suffix('.jsonl'); tmp=pred.with_suffix('.jsonl.tmp'); tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)); tmp.replace(pred)
    tmp=out.with_suffix('.json.tmp'); tmp.write_text(json.dumps(metrics,indent=2)); tmp.replace(out); print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__': main()
