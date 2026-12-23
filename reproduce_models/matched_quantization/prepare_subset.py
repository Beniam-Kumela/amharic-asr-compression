"""Copy exactly the seeded benchmark subset from the existing the training cluster manifest."""
import argparse,json,random,zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--split',default='validation',choices=['validation','test']);p.add_argument('--limit',type=int,default=200);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
rows=[json.loads(l) for l in (a.data/f'{a.split}.jsonl').open()];rows=random.Random(42).sample(rows,a.limit) if 0<a.limit<len(rows) else rows
with zipfile.ZipFile(a.out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for i,row in enumerate(rows):
        orig=a.data/row['audio'];row['audio']=f'{a.split}/{i:07d}.wav';z.write(orig,row['audio'])
    z.writestr(f'{a.split}.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
print(a.out,len(rows),'recordings')
