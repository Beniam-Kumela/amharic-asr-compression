"""Verify split sizes, speaker disjointness, WAV metadata and historical manifest identity."""
import argparse, hashlib, json, math
from pathlib import Path
import soundfile as sf
from data import audit

p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--strict-historical',action='store_true'); p.add_argument('--check-audio',action='store_true'); a=p.parse_args()
ref=json.loads((Path(__file__).parent/'reference/provenance.json').read_text())['data_stats']
audit(a.root)
for split,expected in ref.items():
    f=a.root/f'{split}.jsonl'; raw=f.read_bytes(); rows=[json.loads(l) for l in raw.splitlines()]
    hours=sum(r['duration'] for r in rows)/3600
    assert len(rows)==expected['rows'] and len({r['speaker_id'] for r in rows})==expected['speakers'], (split,len(rows))
    assert math.isclose(hours,expected['hours'],abs_tol=.001), (split,hours)
    sha=hashlib.sha256(raw).hexdigest(); match=sha==expected['manifest_sha256']
    if a.check_audio:
        for r in rows:
            info=sf.info(a.root/r['audio']); assert info.samplerate==16000 and info.channels==1 and abs(info.frames/16000-r['duration'])<1e-5, r['id']
    print(split,sha,'HISTORICAL MATCH' if match else 'DIFFERENT MANIFEST: not byte-identical to paper run',flush=True)
    if a.strict_historical and not match: raise SystemExit('Historical manifest mismatch. Use original manifests for exact dataset order/validation sampling.')
