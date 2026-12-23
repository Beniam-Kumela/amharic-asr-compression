"""Run reproducible, isolated Mac inference comparisons using the working MLX project."""
from final_common import compact_count
import argparse, json, os, platform, random, subprocess, sys
from pathlib import Path
from final_common import sha, hf_weights, read_rows, atomic_json

MODES=['torch_cpu_606','torch_cpu','F32','F16','Q8_ALL_WEIGHT','Q4_ALL_WEIGHT']
ROOT=Path(__file__).resolve().parent

def file_ids(paths):return {p.name:sha(p) for p in paths}

def capture(cmd):
    try:return subprocess.check_output(cmd,text=True,stderr=subprocess.STDOUT).strip()
    except (OSError,subprocess.CalledProcessError):return None

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','test','repeat']);p.add_argument('--dataset',choices=['waxal','fleurs'],required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--models',type=Path,default=ROOT/'models');p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--attention',choices=['fast','explicit'],default='fast');p.add_argument('--repeats',type=int,default=3);p.add_argument('--modes',nargs='+',choices=MODES,default=MODES);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if platform.system()!='Darwin' or platform.machine()!='arm64':raise SystemExit('Run natively on Apple Silicon macOS')
    if a.threads<1 or a.repeats<1 or len(set(a.modes))!=len(a.modes):raise ValueError('Invalid threads, repeats or duplicate modes')
    a.data=a.data.resolve();a.checkpoint=a.checkpoint.resolve();a.original=a.original.resolve();a.models=a.models.resolve();a.out=a.out.resolve()
    split='validation' if a.action=='repeat' else 'test';limit=10 if a.action=='smoke' else 0
    rows=read_rows(a.data/f'{split}.jsonl');assert rows and len({str(r['id']) for r in rows})==len(rows)
    if a.action=='repeat':assert a.dataset=='waxal' and len(rows)==200,'Use the frozen WAXAL validation200 bundle for repeat runs'
    else:
        bm=json.loads((a.data/'bundle_manifest.json').read_text());assert bm['dataset']==a.dataset and bm['utterances']==len(rows) and bm['manifest_sha256']==sha(a.data/'test.jsonl')
        assert sha(a.data/'source_test.jsonl')==bm['source_manifest_sha256']
        if a.dataset=='fleurs':assert sha(a.data/'source_test.jsonl')==json.loads((a.data/'source_manifest.json').read_text())['manifest_sha256']
        if a.dataset=='waxal':assert len(rows)==3420
    # Verify all audio once, outside the measured child processes.
    import hashlib
    h=hashlib.sha256()
    for r in rows:
        actual=sha(a.data/r['audio']);assert actual==r.get('audio_sha256',actual),r['id'];h.update((str(r['id'])+'\0'+actual+'\n').encode())
    audio_hash=h.hexdigest()
    selected=random.Random(42).sample(rows,limit) if 0<limit<len(rows) else rows
    expected=[(str(r['id']),r['text']) for r in selected]
    original_weights=hf_weights(a.original);orig_hash=file_ids(original_weights)
    compact_hash=file_ids([a.checkpoint/'weights.pt',a.checkpoint/'architecture.json'])
    # Include processor/config files in identities (not unrelated checkpoint files).
    def configs(root):return file_ids(sorted(p for p in root.iterdir() if p.is_file() and p.suffix in ('.json','.txt','.model') and not p.name.endswith('.index.json')))
    model_hash={};mlx_modes=[m for m in a.modes if not m.startswith('torch_')]
    if mlx_modes:
        gate=json.loads((a.models/f'parity_{a.attention}.json').read_text());assert gate['passed'] and gate['source_sha256']==compact_hash['weights.pt']
        for mode in mlx_modes:
            folder=a.models/mode;meta=json.loads((folder/'meta.json').read_text());assert meta['mode']==mode and meta['parameters']==compact_count(a.checkpoint)
            assert meta['source_sha256']==compact_hash['weights.pt'] and meta['architecture_sha256']==compact_hash['architecture.json']
            assert meta['model_sha256']==sha(folder/'weights.safetensors');model_hash[mode]={'weights.safetensors':meta['model_sha256'],'meta.json':sha(folder/'meta.json')}
    if any(m in mlx_modes for m in ('Q8_ALL_WEIGHT','Q4_ALL_WEIGHT')):
        from audit_coverage import audit
        audit(a.models)
    config=dict(action=a.action,dataset=a.dataset,split=split,limit=limit,threads=a.threads,warmup=5,attention=a.attention,modes=a.modes,repeats=a.repeats if a.action=='repeat' else 1,manifest_sha256=sha(a.data/f'{split}.jsonl'),audio_sha256=audio_hash,original_weights=orig_hash,original_config=configs(a.original),compact_weights=compact_hash,compact_config=configs(a.checkpoint),mlx_models=model_hash,code=file_ids([ROOT/x for x in ('final_suite.py','final_bench.py','final_common.py','model.py','data.py','mlx_model.py','convert.py','quant_policy.py','audit_coverage.py')]),hardware=dict(machine=platform.machine(),platform=platform.platform(),chip=capture(['sysctl','-n','machdep.cpu.brand_string']),ram_bytes=capture(['sysctl','-n','hw.memsize']),cpu_count=capture(['sysctl','-n','hw.ncpu']),gpu_report=capture(['system_profiler','SPDisplaysDataType']),power=capture(['pmset','-g','custom'])),versions=capture([sys.executable,'-m','pip','freeze']))
    a.out.mkdir(parents=True,exist_ok=True);record=a.out/'protocol.json'
    if record.exists():
        if not a.resume:raise SystemExit(f'{record} exists. Use --resume to continue identical protocol or new --out')
        old=json.loads(record.read_text());assert old==config,'Protocol changed; use a fresh output directory'
    else:atomic_json(record,config)
    env=os.environ.copy();env.update(MLX_ENABLE_TF32='0',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',OMP_NUM_THREADS=str(a.threads),VECLIB_MAXIMUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads))
    def verify(dest):
        d=json.loads(dest.read_text());r=read_rows(dest.with_suffix('.jsonl'));assert [(x['id'],x['reference']) for x in r]==expected,f'Input mismatch {dest}'
        assert d['utterances']==len(expected) and d['threads']==a.threads and d['split']==split and d['parameters']==(606098651 if dest.stem=='torch_cpu_606' else compact_count(a.checkpoint)) and d['mode']==dest.stem
        return d
    failures=[]
    for i in range(config['repeats']):
        folder=a.out/f'run{i+1:02d}';folder.mkdir(exist_ok=True)
        # Rotate order so the same configuration does not always run first/last.
        offset=(i*2)%len(a.modes);order=a.modes[offset:]+a.modes[:offset]
        atomic_json(folder/'order.json',order)
        for mode in order:
            dest=folder/(mode+'.json');log=folder/(mode+'.log')
            if dest.exists():verify(dest);print('REUSE',dest,flush=True);continue
            ckpt=a.original if mode=='torch_cpu_606' else a.checkpoint
            cmd=[sys.executable,str(ROOT/'final_bench.py'),'bench','--checkpoint',str(ckpt),'--models',str(a.models),'--data',str(a.data),'--split',split,'--limit',str(limit),'--threads',str(a.threads),'--warmup','5','--attention',a.attention,'--mode',mode,'--out',str(dest)]
            print('RUN',i+1,mode,'log',log,flush=True)
            with log.open('w') as f:
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                for line in proc.stdout:
                    f.write(line);f.flush();print(line,end='',flush=True)
                rc=proc.wait()
            if rc!=0 or not dest.exists():failures.append((i+1,mode,rc));continue
            verify(dest)
    if failures:raise SystemExit(f'Incomplete suite: {failures}. Inspect logs; resume identical protocol.')
    subprocess.run([sys.executable,str(ROOT/'final_report.py'),str(a.out),'--data',str(a.data)],check=True)
if __name__=='__main__':main()
