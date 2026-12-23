import argparse, hashlib, io, json, re, os
from pathlib import Path
from math import gcd
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly
from huggingface_hub import HfApi, hf_hub_download

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--revision',default='refs/convert/parquet'); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():
        m=json.loads((out/'manifest.json').read_text()); assert digest(out/'test.jsonl')==m['manifest_sha256']
        rows=[json.loads(l) for l in (out/'test.jsonl').open()]; assert len(rows)==m['utterances']==516 and len({r['sentence_id'] for r in rows})==296
        for r in rows: assert digest(out/r['audio'])==r['audio_sha256'],r['id']
        print('Existing frozen dataset:',m); return
    api=HfApi(); repo='google/fleurs'; rev=api.dataset_info(repo,revision=a.revision).sha
    files=api.list_repo_files(repo,repo_type='dataset',revision=rev)
    files=sorted(f for f in files if f.endswith('.parquet') and 'am_et' in f.split('/') and re.search(r'(^|/)test(?:/|[-_.])',f))
    if not files: raise RuntimeError('No Amharic test parquet files; inspect dataset revision')
    (out/'audio').mkdir(exist_ok=True); rows=[]; shards=[]
    for name in files:
        local=hf_hub_download(repo,name,repo_type='dataset',revision=rev)
        shards.append({'file':name,'sha256':digest(local)})
        for batch in pq.ParquetFile(local).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                audio=row['audio']; blob=audio.get('bytes'); assert blob is not None,'Parquet audio bytes missing'
                x,sr=sf.read(io.BytesIO(blob),dtype='float32',always_2d=True); x=x.mean(axis=1)
                if sr!=16000:
                    g=gcd(sr,16000); x=resample_poly(x,16000//g,sr//g).astype('float32')
                ref=row.get('raw_transcription') or row.get('transcription'); assert ref and len(x)>0 and np.isfinite(x).all()
                i=len(rows); rel=f'audio/{i:06d}.wav'; sf.write(out/rel,x,16000,subtype='FLOAT')
                # FLEURS sentence IDs need not be unique across speakers/recordings.
                rows.append(dict(id=f'am_et-test-{i:06d}',sentence_id=str(row.get('id')),source_path=str(audio.get('path') or row.get('path')),reference=ref,dataset_transcription=row.get('transcription'),gender=row.get('gender'),audio=rel,audio_sec=len(x)/16000,audio_sha256=digest(out/rel)))
        print(name,len(rows),flush=True)
    assert len(rows)==516, f"Expected full 516-recording test set, got {len(rows)}"
    assert len({r["sentence_id"] for r in rows})==296, "Unexpected number of FLEURS sentence clusters"
    f=out/'test.jsonl'; f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    m=dict(repo=repo,config='am_et',split='test',revision=rev,shards=shards,utterances=len(rows),hours=sum(r['audio_sec'] for r in rows)/3600,manifest_sha256=digest(f))
    (out/'manifest.json').write_text(json.dumps(m,indent=2)); print(json.dumps(m,indent=2))
if __name__=='__main__': main()
