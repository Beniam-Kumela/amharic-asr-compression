"""Verify actual model parameter counts and per-layer retained dimensions."""
import argparse,csv,gc,json,re,hashlib
from collections import defaultdict
from pathlib import Path
from architecture_plot_helpers import make_plots

PREFIX = 'wav2vec2_bert.'
GROUPS = ['feature_projection','ffn1','ffn2','attention','convolution','encoder_other','intermediate_ffn','adapter','ctc_head','other']

def category(name):
    if name.startswith('lm_head.') or name == 'lm_head': return 'ctc_head', 0
    name = name.removeprefix(PREFIX)
    m = re.match(r'encoder\.layers\.(\d+)\.(.+)', name)
    if m:
        i, part = int(m[1])+1, m[2].split('.')[0]
        return {'ffn1':'ffn1','ffn2':'ffn2','self_attn':'attention','conv_module':'convolution'}.get(part,'encoder_other'), i
    for key in ('feature_projection','intermediate_ffn','adapter'):
        if name == key or name.startswith(key+'.'): return key, 0
    return 'other', 0

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def inventory(model):
    rows=[]; totals=defaultdict(int)
    for name,p in model.named_parameters():
        comp,layer=category(name); n=p.numel(); totals[comp,layer]+=n
        rows.append(dict(name=name,component=comp,layer=layer,shape='x'.join(map(str,p.shape)),parameters=n,dtype=str(p.dtype)))
    return rows,totals

def architecture(model,totals):
    out=[]
    for i,l in enumerate(model.wav2vec2_bert.encoder.layers,1):
        a=l.self_attn
        row=dict(layer=i,ffn1_width=l.ffn1.intermediate_dense.out_features,ffn2_width=l.ffn2.intermediate_dense.out_features,heads=a.num_heads,head_size=a.head_size,attention_width=a.num_heads*a.head_size,conv_retained=int(any(True for _ in l.conv_module.parameters())))
        row.update({g+'_params':totals[g,i] for g in ('ffn1','ffn2','attention','convolution','encoder_other')})
        row['total_params']=sum(totals[g,i] for g in GROUPS)
        out.append(row)
    return out

def write_csv(path,rows):
    if not rows: raise ValueError(f'No rows for {path}')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--pruned',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    import torch
    from model import base_model,load_dense
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    plan=json.loads((a.pruned/'architecture.json').read_text());a.out.mkdir(parents=True,exist_ok=True)
    inventories=[];layers=[];totals={}
    for label,path,loader,expected in [('606M',a.original,base_model,plan['original_params']),('303M',a.pruned,load_dense,plan['predicted_params'])]:
        m=loader(str(path)).cpu().eval();assert sum(p.numel() for p in m.parameters())==expected
        inv,t=inventory(m);totals[label]=t;inventories.extend(dict(model=label,**r) for r in inv);layers.extend(dict(model=label,**r) for r in architecture(m,t));del m;gc.collect()
    comp=[];removed=plan['original_params']-plan['predicted_params']
    for g in GROUPS:
        o,q=[sum(n for (c,l),n in totals[label].items() if c==g) for label in ('606M','303M')]
        comp.append(dict(component=g,original_params=o,pruned_params=q,removed_params=o-q,retained_pct=100*q/o if o else None,share_of_removed_pct=100*(o-q)/removed))
    assert sum(r['removed_params'] for r in comp)==removed
    for name,rows in [('parameter_inventory',inventories),('architecture_layers',layers),('parameter_components',comp)]:write_csv(a.out/(name+'.csv'),rows)
    make_plots(a.out,layers,comp)
if __name__=='__main__':main()
