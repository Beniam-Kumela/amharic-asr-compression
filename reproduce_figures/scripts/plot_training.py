import argparse, re, json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('log',type=Path,nargs='+',help='One or more Slurm logs, in chronological order')
p.add_argument('--validation',type=Path)
p.add_argument('--args',type=Path)
p.add_argument('--out',type=Path,default=Path('training_plots'))
a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
config=json.loads(a.args.read_text()) if a.args else {}
feat_weight=config.get('feat_weight',1.)
kd_weight=config.get('kd_weight',0.)
ramp=config.get('ramp',10000)
num=r'[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?'
pat=re.compile(r'prune step=(\d+)/\d+\s+loss=('+num+r')\s+ctc=('+num+r')\s+kd=('+num+r')\s+feat=('+num+r')\s+expected_keep=('+num+r')\s+target_keep=('+num+r')\s+dual=\[\s*('+num+r'),\s*('+num+r')\s*\]')
rows=[]
for m in pat.finditer('\n'.join(f.read_text(errors='replace') for f in a.log)):
    rows.append([int(m[1]),*[float(x) for x in m.groups()[1:]]])
if not rows: raise SystemExit('No matching pruning log rows')
df=pd.DataFrame(rows,columns=['step','loss','ctc','kd','feat','expected_keep','target_keep','lambda1','lambda2']).drop_duplicates('step',keep='last').sort_values('step')
df['constraint_loss_approx']=df.loss-df.ctc-feat_weight*df.feat-kd_weight*df.kd
df.to_csv(a.out/'training.csv',index=False)
selected=None
if a.validation:
    eligible=[json.loads(l) for l in a.validation.read_text().splitlines() if l.strip()]
    eligible=[r for r in eligible if r.get('eligible')]
    if eligible:selected=min(eligible,key=lambda r:r['hard']['selection_score'])['step']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':200})
def mark(ax):
    ax.axvline(ramp,ls='--',lw=1,color='0.45'); ax.grid(alpha=.18); ax.set_xlabel('Optimization step')
def save(fig,name):
    fig.tight_layout(); fig.savefig(a.out/(name+'.png'),bbox_inches='tight'); fig.savefig(a.out/(name+'.svg'),bbox_inches='tight'); plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(11,6.8))
for ax,key,title in zip(axs.flat,['loss','ctc','feat','constraint_loss_approx'],['Total objective','CTC loss','Layerwise feature MSE','Constraint contribution (approx.)']):
    raw,=ax.plot(df.step,df[key],alpha=.18,lw=.6,label='Logged sample'); ax.plot(df.step,df[key].rolling(20,min_periods=1).mean(),color=raw.get_color(),lw=1.7,label='20-point trailing mean'); ax.set_title(title); ax.set_ylabel('Loss'); mark(ax)
if selected is not None:
    for ax,key in zip(axs.flat,['loss','ctc','feat','constraint_loss_approx']):
        i=(df.step-selected).abs().argmin()
        ax.scatter(df.step.iloc[i],df[key].rolling(20,min_periods=1).mean().iloc[i],marker='*',s=90,zorder=6,color='#d97706')
axs[0,0].legend(frameon=False,fontsize=9); fig.suptitle('50% structured pruning: training losses',fontweight='bold'); save(fig,'loss_curves')
fig,axs=plt.subplots(1,3,figsize=(12,3.9))
axs[0].plot(df.step,100*(1-df.expected_keep),label='Expected sparsity'); axs[0].plot(df.step,100*(1-df.target_keep),ls='--',label='Target sparsity'); axs[0].set_ylabel('Sparsity (%)'); axs[0].legend(frameon=False,fontsize=9); axs[0].set_title('Budget tracking')
axs[1].plot(df.step,df.lambda1); axs[1].set_ylabel(r'$\lambda_1$'); axs[1].set_title('Linear multiplier')
axs[2].plot(df.step,df.lambda2); axs[2].set_ylabel(r'$\lambda_2$'); axs[2].set_title('Quadratic coefficient')
for ax in axs: mark(ax)
fig.suptitle('Constraint dynamics',fontweight='bold'); save(fig,'constraint_curves')
if a.validation:
    val=pd.DataFrame(json.loads(l) for l in a.validation.read_text().splitlines() if l.strip()).drop_duplicates('step',keep='last').sort_values('step')
    fig,axs=plt.subplots(1,2,figsize=(10,3.9))
    for ax,key,title in zip(axs,['normalized_wer','normalized_cer'],['Validation WER','Validation CER']):
        for mode in ['soft','hard']: ax.plot(val.step,val[mode].map(lambda x:x[key]),marker='.',ms=4,label=mode.capitalize()+' mask')
        ax.set_title(title); ax.set_ylabel('Error (%)'); mark(ax)
        if 'eligible' in val and val.eligible.any():
            eligible=val[val.eligible]; best=eligible.loc[eligible.hard.map(lambda x:x['selection_score']).idxmin()]; ax.scatter([best.step],[best.hard[key]],marker='*',s=100,zorder=5,label='Selected checkpoint')
    axs[0].legend(frameon=False,fontsize=9); fig.suptitle('Validation accuracy during pruning',fontweight='bold'); save(fig,'validation_curves')
    print('Selected checkpoint:',best.step if 'best' in locals() else 'not determined')
print('Rows:',len(df),'steps:',df.step.min(),df.step.max())
print(df.iloc[[0,-1]].to_string(index=False))
print('At ramp:',df.iloc[(df.step-ramp).abs().argmin()].to_dict())
