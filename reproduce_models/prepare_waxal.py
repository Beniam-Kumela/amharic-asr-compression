"""Resumable filtered preparation of the pinned Amharic WAXAL dataset."""
import argparse, io, json, re
from pathlib import Path
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from data import DATA, text_clean, audit

def prepare(root, splits, revision):
    source=DATA
    from datasets import load_dataset, Audio
    import hashlib, shutil, time
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if revision == 'main':
        raise ValueError('Use the pinned DATA_REVISION from sources.env')
    for split in splits:
        print(f'{split}: scanning pinned source metadata only (no audio column)', flush=True)
        metadata = load_dataset(source, split=split, revision=revision,
            streaming=True, columns=['id','speaker_id','transcription','language','audio_duration'],
            filters=[('language','==','amh')])
        expected = {}
        for row in metadata:
            key = str(row['id'])
            if row['language'] != 'amh' or key in expected:
                raise ValueError(f'{split}: unexpected language or duplicate ID {key}')
            expected[key] = (str(row['speaker_id']), text_clean(row['transcription']), float(row['audio_duration']))
            if len(expected) % 2000 == 0:
                print(f'{split}: metadata {len(expected)} Amharic IDs', flush=True)
        if not expected:
            raise ValueError(f'{split}: no Amharic metadata found')
        print(f'{split}: expected {len(expected)} IDs, {sum(v[2] for v in expected.values())/3600:.3f} h from source', flush=True)
        folder = root / split
        folder.mkdir(exist_ok=True)
        final = root / f'{split}.jsonl'
        tmp = root / f'{split}.jsonl.tmp'
        saved = tmp if tmp.exists() else final
        valid = {}
        invalid = 0
        if saved.exists():
            print(f'{split}: validating existing manifest {saved}', flush=True)
            lines = saved.read_text().splitlines()
            seen = set()
            for j, line in enumerate(lines):
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    if j == len(lines)-1 and saved == tmp:
                        print(f'{split}: ignoring incomplete final manifest line', flush=True)
                        break
                    raise
                key = str(rec['id'])
                if key not in expected or key in seen:
                    raise ValueError(f'{split}: unexpected or duplicate saved ID {key}; investigate before continuing')
                seen.add(key)
                speaker, text, _ = expected[key]
                if str(rec['speaker_id']) != speaker or rec['text'] != text:
                    raise ValueError(f'{split}: saved metadata differs from pinned source for {key}')
                path = root / rec['audio']
                try:
                    info = sf.info(path)
                    ok = (info.samplerate == 16000 and info.channels == 1 and
                          info.frames >= 400 and abs(info.frames/16000-float(rec['duration'])) < 1e-5)
                except (OSError, RuntimeError, ValueError):
                    ok = False
                if ok:
                    valid[key] = rec
                else:
                    invalid += 1
                if (j+1) % 5000 == 0:
                    print(f'{split}: checked {j+1} existing manifest rows', flush=True)
        missing = set(expected) - set(valid)
        print(f'{split}: {len(valid)} reusable, {invalid} invalid, {len(missing)} missing', flush=True)
        if not missing and saved == final:
            print(f'{split}: already complete; skipping audio download', flush=True)
            continue
        # Keep an untouched copy of the old manifest; never delete old WAVs.
        if saved.exists():
            backup = root / f'{saved.name}.backup.{time.time_ns()}'
            shutil.copy2(saved, backup)
            print(f'{split}: manifest backup {backup}', flush=True)
        rewrite = root / f'{split}.jsonl.rewrite'
        with rewrite.open('w', encoding='utf-8') as f:
            for rec in valid.values():
                f.write(json.dumps(rec, ensure_ascii=False)+'\n')
        rewrite.replace(tmp)
        if missing:
            print(f'{split}: streaming only missing Amharic IDs', flush=True)
            ds = load_dataset(source, split=split, revision=revision, streaming=True,
                filters=[('language','==','amh'), ('id','in',sorted(missing))]).cast_column('audio', Audio(decode=False))
            with tmp.open('a', encoding='utf-8') as f:
                for row in ds:
                    key = str(row['id'])
                    if key not in missing or row['language'] != 'amh':
                        raise ValueError(f'{split}: unexpected recovered ID {key}')
                    speaker, text, _ = expected[key]
                    if str(row['speaker_id']) != speaker or text_clean(row['transcription']) != text:
                        raise ValueError(f'{split}: recovered metadata mismatch for {key}')
                    audio = row['audio']
                    x, sr = sf.read(io.BytesIO(audio['bytes']) if audio.get('bytes') is not None else audio['path'], dtype='float32', always_2d=True)
                    x = x.mean(1)
                    if sr != 16000:
                        g = gcd(sr,16000)
                        x = resample_poly(x,16000//g,sr//g).astype('float32')
                    if not text or len(x)<400 or not np.isfinite(x).all():
                        raise ValueError(f'{split}: invalid recovered recording {key}')
                    path = folder / ('resume-' + hashlib.sha256(key.encode()).hexdigest() + '.wav')
                    audio_tmp = path.with_suffix('.partial.wav')
                    sf.write(audio_tmp,x,16000,subtype='FLOAT')
                    audio_tmp.replace(path)
                    rec = dict(audio=str(path.relative_to(root)),text=text,id=key,speaker_id=speaker,duration=len(x)/16000)
                    f.write(json.dumps(rec,ensure_ascii=False)+'\n')
                    f.flush()
                    valid[key] = rec
                    missing.remove(key)
                    if len(valid)%100==0 or not missing:
                        print(f'{split}: {len(valid)}/{len(expected)} audio files ready', flush=True)
                    if not missing:
                        break
        if set(valid) != set(expected):
            raise RuntimeError(f'{split}: {len(missing)} IDs still missing; manifest not finalized; rerun to resume')
        tmp.replace(final)
        print(f'{split}: COMPLETE {len(valid)} recordings, {sum(r["duration"] for r in valid.values())/3600:.3f} h', flush=True)
    audit(root)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--revision',required=True); p.add_argument('--splits',nargs='+',choices=['train','validation','test'],default=['train','validation','test']); a=p.parse_args()
    if not re.fullmatch(r'[0-9a-f]{40}',a.revision): p.error('Provide pinned commit SHA, not main')
    prepare(a.root,a.splits,a.revision)
