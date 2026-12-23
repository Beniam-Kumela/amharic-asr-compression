import argparse, io, json, os, unicodedata, re, random
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
import torch
from torch.utils.data import Dataset

DATA='badrex/waxalNLP-ethiopic-final'; CONFIG='amh_asr_v2'
# Explicit, approximate Ge'ez homophone families (not verified against authors' script).
HOMOPHONES=str.maketrans({chr(ord(src)+i):chr(ord(dst)+i) for src,dst in [('ሐ','ሀ'),('ኀ','ሀ'),('ሠ','ሰ'),('ዐ','አ'),('ፀ','ጸ')] for i in range(7)})

def text_clean(s):
    return ' '.join(unicodedata.normalize('NFC',s).split())

def score_clean(s, normalized=False):
    s=re.sub(r'\[(?:AMH|TIR|ORM|SID|WAL|PAD)\]|</?s>', '', s)
    if normalized: s=s.translate(HOMOPHONES)
    if normalized: s=''.join(' ' if c=='፡' else '' if unicodedata.category(c).startswith('P') else c for c in s)
    return text_clean(s)

def waveform(path):
    x,sr=sf.read(path,dtype='float32',always_2d=True); x=x.mean(1)
    if sr!=16000:
        g=gcd(sr,16000); x=resample_poly(x,16000//g,sr//g).astype('float32')
    return x

def audit(root):
    root=Path(root); split_ids={}; split_speakers={}
    for split in ('train','validation','test'):
        p=root/f'{split}.jsonl'
        if not p.exists(): continue
        rows=[json.loads(l) for l in p.open()]; assert rows
        ids={r['id'] for r in rows}; assert len(ids)==len(rows)
        sp={r['speaker_id'] for r in rows}; assert '' not in sp and 'None' not in sp
        for other in split_ids:
            assert not ids & split_ids[other], f'ID leakage {split} {other}'
            assert not sp & split_speakers[other], f'speaker leakage {split} {other}'
        split_ids[split]=ids; split_speakers[split]=sp
        print(f'{split}: {len(rows)} rows, {sum(r["duration"] for r in rows)/3600:.2f} h, {len(sp)} speakers')

class Speech(Dataset):
    def __init__(self, root, split, max_sec=0, limit=0, seed=42):
        self.root=Path(root); allrows=[json.loads(l) for l in (self.root/f'{split}.jsonl').open()]
        self.rows=[r for r in allrows if not max_sec or r['duration']<=max_sec]
        print(f'{split}: using {len(self.rows)}/{len(allrows)} after duration filter',flush=True)
        if limit and limit<len(self.rows): self.rows=random.Random(seed).sample(self.rows,limit)
        assert self.rows
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; return waveform(self.root/r['audio']),r['text'],r['id']

