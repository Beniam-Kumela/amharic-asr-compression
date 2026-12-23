import argparse, hashlib, json, os, platform, resource, socket, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import transformers
from transformers import AutoModelForCTC, AutoModelForSpeechSeq2Seq, AutoFeatureExtractor, AutoTokenizer, AutoProcessor
from huggingface_hub import HfApi, snapshot_download
from scoring import score_row,rate,VERSION
from prepare import digest

def load_spec(spec,device):
    source=os.path.expandvars(spec['source']); path=Path(source); rev=None
    if not path.is_dir():
        if spec['source'].startswith('$'): raise FileNotFoundError(f'Local checkpoint missing: {source}')
        pins_file=Path(os.environ['W2V_WORK'])/'zoo_pins.json'
        if not pins_file.is_file(): raise RuntimeError('Run download.py zoo first to freeze model revisions')
        pin=json.loads(pins_file.read_text())[spec['id']]
        assert pin['repo']==source
        rev=pin['revision']
        path=Path(snapshot_download(source,revision=rev,allow_patterns=['*.json','*.txt','*.model','*.safetensors','*.bin','*.tiktoken','*.py','README.md'],ignore_patterns=['optimizer*','training_args*','*lm/*','language_model/*','*.onnx','*trainer*','*checkpoint*']))
    else: rev=path.name if path.parent.name=='snapshots' else None
    if spec['kind']=='compact':
        sys.path.insert(0,os.environ['PRUNING_PROJECT']); from model import load_dense
        m=load_dense(path)
    else:
        cls=AutoModelForCTC if spec['kind']=='ctc' else AutoModelForSpeechSeq2Seq
        m=cls.from_pretrained(path,torch_dtype=torch.float32)
    m=m.float().eval().to(device)
    n=sum(v.numel() for v in m.parameters()); assert not spec.get('expected') or n==spec['expected'],(spec['id'],n)
    if spec['kind']=='compact':
        plan=json.loads((path/'architecture.json').read_text()); assert n==plan['predicted_params'] and abs(n/plan['original_params']-.5)<=.01, 'Not a valid 50% compact model'
    if spec['kind']=='whisper':
        proc=AutoProcessor.from_pretrained(path); fe=proc.feature_extractor; tok=proc.tokenizer
    else:
        # Bypass Wav2Vec2ProcessorWithLM on Hohe/SaarAI: greedy neural-only decoding.
        fe=AutoFeatureExtractor.from_pretrained(path); tok=AutoTokenizer.from_pretrained(path)
    arch={'config':m.config.to_dict()}
    if spec['kind']=='compact': arch['pruning_plan']=json.loads((path/'architecture.json').read_text())
    # Exact compact checkpoint identity and hub revision. Hash local weight files, not arbitrary cache metadata.
    weight_files=sorted(p for p in path.iterdir() if p.is_file() and (p.suffix=='.safetensors' or p.name=='weights.pt' or p.name.startswith('pytorch_model') and p.suffix=='.bin'))
    identity={'source':source,'resolved_path':str(path),'revision':rev,'weight_sha256':{p.name:digest(p) for p in weight_files} if rev is None else {}}
    return m,fe,tok,n,arch,identity

def main():
    p=argparse.ArgumentParser(); p.add_argument('--id',required=True); p.add_argument('--data',required=True); p.add_argument('--out',required=True); p.add_argument('--device',choices=['cpu','cuda'],default='cuda'); p.add_argument('--threads',type=int,default=4); p.add_argument('--limit',type=int,default=0); p.add_argument('--registry',default='registry.json'); a=p.parse_args()
    spec=next(s for s in json.loads(Path(a.registry).read_text()) if s['id']==a.id)
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    if a.device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    device=torch.device(a.device); data=Path(a.data); meta=json.loads((data/'manifest.json').read_text()); assert digest(data/'test.jsonl')==meta['manifest_sha256']
    allrows=[json.loads(s) for s in (data/'test.jsonl').open()]; assert len(allrows)==meta['utterances']; rows=allrows[:a.limit] if a.limit else allrows
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); dest=out/(a.id+'.json'); pred=out/(a.id+'.jsonl'); tmp=pred.with_suffix('.jsonl.tmp')
    if dest.exists(): raise RuntimeError(f'{dest} exists; choose new output or explicitly remove old result')
    m,fe,tok,n,arch,identity=load_spec(spec,device); print('LOADED',a.id,n,identity,flush=True)
    def sync():
        if a.device=='cuda': torch.cuda.synchronize()
    def infer(r):
        start=time.perf_counter(); x,sr=sf.read(data/r['audio'],dtype='float32'); assert sr==16000 and x.ndim==1
        if spec['kind']=='whisper' and len(x)>int(getattr(fe,'n_samples',480000)):
            raise ValueError('Whisper long-form input needs explicit adapter; refusing silent truncation: '+r['id'])
        inputs=fe(x,sampling_rate=16000,return_tensors='pt'); inputs={k:v.to(device) for k,v in inputs.items() if k in ('input_features','input_values','attention_mask')}
        sync(); t=time.perf_counter()
        if spec['kind']=='whisper':
            # Preserve checkpoint language/prefix settings, no beam or sampling; do not impose an unsupported Amharic token.
            ids=m.generate(**inputs,do_sample=False,num_beams=1,return_timestamps=False,max_new_tokens=440)
            if ids.shape[-1]>=440: print('CHECK GENERATION LENGTH',r['id'],ids.shape[-1],flush=True)
        else: ids=m(**inputs).logits.argmax(-1)
        sync(); dt=time.perf_counter()-t
        text=tok.batch_decode(ids.cpu(),skip_special_tokens=(spec['kind']=='whisper'))[0]
        return score_row(dict(r,hypothesis=text,infer_sec=dt,end_to_end_sec=time.perf_counter()-start))
    result=[]
    with torch.inference_mode():
        for r in rows[:min(5,len(rows))]: infer(r)
        if a.device=='cuda': torch.cuda.reset_peak_memory_stats()
        with tmp.open('w') as f:
            for i,r in enumerate(rows,1):
                o=infer(r); result.append(o); f.write(json.dumps(o,ensure_ascii=False)+'\n'); f.flush()
                if i%25==0 or i==len(rows): print(a.id,i,len(rows),'RTF',sum(q['infer_sec'] for q in result)/sum(q['audio_sec'] for q in result),flush=True)
    dur=sum(r['audio_sec'] for r in result); sec=[r['infer_sec'] for r in result]
    info=dict(id=a.id,family=spec['family'],exposure=spec['exposure'],kind=spec['kind'],identity=identity,parameters=n,utterances=len(result),full_test=len(result)==len(allrows),dataset=meta,normalization=VERSION,wer=rate(result,'raw','word'),cer=rate(result,'raw','char'),normalized_wer=rate(result,'norm','word'),normalized_cer=rate(result,'norm','char'),rtf=sum(sec)/dur,end_to_end_rtf=sum(r['end_to_end_sec'] for r in result)/dur,p50_ms=float(np.percentile(sec,50)*1000),p95_ms=float(np.percentile(sec,95)*1000),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if a.device=='cuda' else None,cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved() if a.device=='cuda' else None,device=a.device,gpu=torch.cuda.get_device_name() if a.device=='cuda' else None,threads=a.threads,hostname=socket.gethostname(),platform=platform.platform(),torch=torch.__version__,transformers=transformers.__version__,dtype='float32',decoder='greedy',generation_config=m.generation_config.to_dict() if spec['kind']=='whisper' else None,architecture=arch)
    tmp.replace(pred); dtmp=dest.with_suffix('.json.tmp'); dtmp.write_text(json.dumps(info,indent=2,default=str)); dtmp.replace(dest); print('BENCHMARK PASS',a.id,{k:info[k] for k in ('parameters','utterances','normalized_wer','normalized_cer','rtf')},flush=True)
if __name__=='__main__': main()
