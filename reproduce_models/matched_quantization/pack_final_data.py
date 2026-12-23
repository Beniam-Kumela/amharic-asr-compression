"""Run on the training cluster: bundle the exact existing test WAVs for Mac MLX; no re-encoding."""
import argparse,json,zipfile,hashlib
from pathlib import Path
from final_common import sha,read_rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['waxal','fleurs'],required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    src=a.data/'test.jsonl';rows=read_rows(src);source_sha=sha(src);meta=None
    if a.kind=='fleurs':
        meta=json.loads((a.data/'manifest.json').read_text());assert meta['manifest_sha256']==source_sha and meta['utterances']==len(rows)
    else:assert len(rows)==3420, f'Expected 3420 WAXAL test rows, got {len(rows)}; check split/version'
    assert rows and len({str(r['id']) for r in rows})==len(rows)
    a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix('.zip.partial');out=[]
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for i,r in enumerate(rows):
            audio=a.data/r['audio'];assert audio.is_file(),audio
            digest=sha(audio)
            if a.kind=='fleurs':assert digest==r['audio_sha256'],audio
            rel=f'test/{i:07d}.wav';z.write(audio,rel)
            rr=dict(r);rr.update(audio=rel,id=str(r['id']),text=r['reference'] if a.kind=='fleurs' else r['text'],duration=float(r['audio_sec'] if a.kind=='fleurs' else r['duration']),audio_sha256=digest)
            assert rr['text'] and rr['duration']>0;out.append(rr)
            if (i+1)%250==0:print(a.kind,i+1,len(rows),flush=True)
        manifest=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out).encode('utf-8');z.writestr('test.jsonl',manifest)
        z.write(src,'source_test.jsonl')
        if meta:z.write(a.data/'manifest.json','source_manifest.json')
        z.writestr('bundle_manifest.json',json.dumps(dict(dataset=a.kind,split='test',utterances=len(out),hours=sum(r['duration'] for r in out)/3600,source_manifest_sha256=source_sha,manifest_sha256=hashlib.sha256(manifest).hexdigest(),source_metadata=meta),indent=2))
    tmp.replace(a.out);print('BUNDLE PASS',a.out,len(out),flush=True)
if __name__=='__main__':main()
