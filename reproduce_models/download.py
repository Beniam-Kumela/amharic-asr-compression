"""Freeze source revisions and download the historical teacher or the comparison zoo."""
import argparse, json, os, re, hashlib
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

ROOT=Path(__file__).resolve().parent
API=HfApi()
PATTERNS=['*.json','*.txt','*.model','*.safetensors','*.bin','*.tiktoken','*.py','README.md']
IGNORE=['optimizer*','training_args*','*lm/*','language_model/*','*.onnx','*trainer*','*checkpoint*']
TEACHER='badrex/Ethio-ASR-amharic'
REV='edda1ab0af0d3cca4f4a6fd0b17ef3726bcce12a'
DATA='badrex/waxalNLP-ethiopic-final'

def atomic_json(path, data):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2)+'\n'); tmp.replace(path)

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def teacher():
    expected=Path(os.environ['W2VBERT_PATH'])
    p=expected if (expected/'model.safetensors').exists() else Path(snapshot_download(TEACHER,revision=REV,allow_patterns=PATTERNS,ignore_patterns=IGNORE))
    if p.resolve()!=expected.resolve(): raise SystemExit(f'Snapshot downloaded to {p}; export W2VBERT_PATH={p} before continuing')
    expected_hash=json.loads((ROOT/'reference/provenance.json').read_text())['weights']['teacher_weights']['sha256']
    if digest(p/'model.safetensors')!=expected_hash: raise RuntimeError('Teacher weight hash differs from historical run')
    print('Teacher verified:',p)

def waxal_pin(work,allow_new):
    dest=work/'waxal_source.json'
    if dest.exists():
        old=json.loads(dest.read_text()); assert old['repo']==DATA
        if os.environ.get('DATA_REVISION') and old['revision']!=os.environ['DATA_REVISION']: raise RuntimeError('Conflicting WAXAL revision; use separate W2V_WORK and AMH_DATA')
        print('Retained WAXAL pin:',old); return
    rev=os.environ.get('DATA_REVISION')
    if rev:
        if not re.fullmatch('[0-9a-f]{40}',rev): raise ValueError('DATA_REVISION must be the immutable 40-character commit SHA')
        status='user_or_original_sources_json'
    else:
        if not allow_new: raise SystemExit('Historical WAXAL SHA not in archive. Set DATA_REVISION from original sources.json, or explicitly use --allow-new-data-revision for a fresh reproduction.')
        rev=API.dataset_info(DATA).sha; status='newly_resolved_not_historical'
    atomic_json(dest,{'repo':DATA,'revision':rev,'provenance':status}); print(dest.read_text())

def zoo(work,ids):
    specs=json.loads(Path(os.environ.get('FLEURS_REGISTRY', str(ROOT/'fleurs/registry.json'))).read_text())
    known={s['id'] for s in specs if not s['source'].startswith('$')}
    if ids and not set(ids)<=known: raise ValueError(f'Unknown external model: {set(ids)-known}')
    dest=work/'zoo_pins.json'; pins=json.loads(dest.read_text()) if dest.exists() else {}
    # Recover recorded model revisions from prior completed FLEURS runs when available.
    for metric in sorted((work/'fleurs_benchmark').glob('*/*.json')):
        r=json.loads(metric.read_text())
        if not isinstance(r,dict): continue
        ident=r.get('identity',{}); mid=r.get('id'); rev=ident.get('revision')
        if mid in known and rev and not mid in pins:
            s=next(s for s in specs if s['id']==mid)
            if ident.get('source')==s['source']: pins[mid]={'repo':s['source'],'revision':rev,'provenance':'existing_evaluation'}
    for s in specs:
        if s['id'] not in known or (ids and s['id'] not in ids): continue
        mid=s['id']; repo=s['source']
        if mid not in pins:
            pins[mid]={'repo':repo,'revision':API.model_info(repo).sha,'provenance':'newly_resolved_not_historical'}
        pin=pins[mid]; assert pin['repo']==repo
        atomic_json(dest,pins) # Persist before transfer, so retries use same commit.
        path=snapshot_download(repo,revision=pin['revision'],allow_patterns=PATTERNS,ignore_patterns=IGNORE)
        print(mid,pin['revision'],path,flush=True)
    atomic_json(dest,pins)

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['teacher','waxal-pin','zoo']); p.add_argument('--allow-new-data-revision',action='store_true'); p.add_argument('--ids',nargs='+'); a=p.parse_args()
    work=Path(os.environ['W2V_WORK']); work.mkdir(parents=True,exist_ok=True)
    if a.mode=='teacher': teacher()
    elif a.mode=='waxal-pin': waxal_pin(work,a.allow_new_data_revision)
    else: zoo(work,a.ids)
if __name__=='__main__': main()
