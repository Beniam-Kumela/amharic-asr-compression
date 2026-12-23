import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('checkpoint'); a=p.parse_args()
s=json.loads((Path(a.checkpoint)/'architecture.json').read_text()); print('original:',s['original_params'],'dense:',s['predicted_params'],'sparsity:',1-s['predicted_params']/s['original_params'])
print('layer  ffn1  heads  conv  ffn2')
for i,l in enumerate(s['layers'],1): print(f"{i:5d} {len(l['ffn1']):5d} {len(l['heads']):6d} {int(l['conv']):5d} {len(l['ffn2']):5d}")
