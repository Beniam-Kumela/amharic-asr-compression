"""Summarize matched, complete original/compact WAXAL evaluation pairs."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('--metrics',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
rows=[]
for split,n in [('validation',2912),('test',3420)]:
    paths=[a.metrics/f'{m}_{split}.json' for m in ('original','pruned')]
    if not all(p.exists() for p in paths): print('Skipping incomplete pair:',split); continue
    ms=[json.loads(p.read_text()) for p in paths]
    pred=[[json.loads(l) for l in p.with_suffix('.jsonl').open()] for p in paths]
    for m,rr in zip(ms,pred): assert m['utterances']==len(rr)==n, 'Partial set; do not plot as full test'
    assert [(r['id'],r['reference'],r['audio_sec']) for r in pred[0]]==[(r['id'],r['reference'],r['audio_sec']) for r in pred[1]],'Inputs differ'
    if all('manifest_sha256' in m for m in ms): assert ms[0]['manifest_sha256']==ms[1]['manifest_sha256']
    for label,m in zip(('Original','Pruned'),ms): rows.append(dict(label=label,**m))
if not rows: raise SystemExit('No complete WAXAL pairs')
cols=['label','split','parameters_before_quantization','utterances','wer','cer','normalized_wer','normalized_cer','rtf','end_to_end_rtf','device','threads']
with (a.out/'waxal_comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
splits=list(dict.fromkeys(r['split'] for r in rows)); keys=[(s,k) for s in splits for k in ['normalized_wer','normalized_cer']]; x=np.arange(len(keys)); width=.35
for j,label in enumerate(['Original','Pruned']):
    y=[next(r[k] for r in rows if r['label']==label and r['split']==s) for s,k in keys]; ax.bar(x+(j-.5)*width,y,width,label=label)
ax.set_xticks(x,[s.title()+' '+k.split('_')[-1].upper() for s,k in keys]); ax.set_ylabel('Error (%)'); ax.legend(); ax.grid(axis='y',alpha=.2)
for ext in ['png','pdf','svg']: fig.savefig(a.out/f'waxal_accuracy.{ext}',dpi=220)
plt.close(fig)
# Only plot speed ratios when the saved host/device/thread information agrees.
for split in splits:
    pair=[r for r in rows if r['split']==split]
    if all(pair[0].get(k)==pair[1].get(k) and pair[0].get(k) is not None for k in ('hostname','device','threads')):
        print(split,'matched-host acoustic speedup',pair[0]['rtf']/pair[1]['rtf'])
    else: print(split,'RTFs recorded in CSV; not interpreted as controlled speedup')
