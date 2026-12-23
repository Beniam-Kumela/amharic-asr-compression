"""Render measured summaries, without rerunning inference."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();out=a.out or a.root;out.mkdir(parents=True,exist_ok=True)
colors={'ffn1':'#2ca02c','ffn2':'#d62728','attention':'#1f77b4','convolution':'#ff7f0e','final_layer_norm':'#9467bd','adapter':'#7f7f7f','feature_projection':'#17becf','position_indices':'#bcbd22','intermediate_ffn':'#e377c2','adapter_projection':'#8c564b','ctc_head':'#aec7e8','instrumentation_other':'#c7c7c7','frontend':'#ff7f0e','input_prepare':'#9467bd','acoustic_model':'#1f77b4','logit_materialize':'#8c564b','ctc_decode':'#2ca02c','pipeline_other':'#7f7f7f'}
def order(g):
    import re
    n=re.search(r'\d+(?:\.\d+)?',g);return float(n.group()) if n else -1
for kind,col in [('pipeline','share_service_pct'),('architecture','share_instrumented_pct')]:
    rows=list(csv.DictReader((a.root/(kind+'_summary.csv')).open()))
    groups=sorted(set(r['group'] for r in rows),key=order); names=list(dict.fromkeys(r['component'] for r in rows if r[col]))
    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained');bottom=[0.]*len(groups)
    for name in names:
        vals=[sum(float(r[col]) for r in rows if r['group']==g and r['component']==name and r[col]) for g in groups]
        ax.bar(groups,vals,bottom=bottom,label=name.replace('_',' '),color=colors.get(name));bottom=[x+y for x,y in zip(bottom,vals)]
    ax.set(ylabel='Share of measured time (%)',ylim=(0,100),title='Native pipeline (audio in memory)' if kind=='pipeline' else 'Synchronized architecture (instrumented forward)');ax.tick_params(axis='x',rotation=20);ax.legend(loc='upper left',bbox_to_anchor=(1,1),fontsize=8)
    for ext in ('png','svg'):fig.savefig(out/(kind+'_shares.'+ext),dpi=220)
    plt.close(fig)
rows=[r for r in csv.DictReader((a.root/'layer_summary.csv').open()) if r['group']=='all_natural' and int(r['layer'])>0]
if rows:
    layers=sorted({int(r['layer']) for r in rows});names=list(dict.fromkeys(r['component'] for r in rows));bottom=[0.]*len(layers)
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
    for name in names:
        vals=[sum(float(r['mean_ms_per_utterance']) for r in rows if int(r['layer'])==l and r['component']==name) for l in layers]
        ax.bar(layers,vals,bottom=bottom,label=name.replace('_',' '),color=colors.get(name));bottom=[x+y for x,y in zip(bottom,vals)]
    ax.set(xlabel='Encoder layer',ylabel='Mean instrumented time (ms)',xticks=layers);ax.legend(fontsize=8)
    for ext in ('png','svg'):fig.savefig(out/('encoder_layers.'+ext),dpi=220)
    plt.close(fig)
