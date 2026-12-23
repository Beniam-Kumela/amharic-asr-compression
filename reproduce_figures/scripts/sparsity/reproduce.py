#!/usr/bin/env python3
"""Reproduce the paper's sparsity figure and Appendix C table from archived results.
Run from any directory. Requires matplotlib; no model weights or GPU.
"""
import argparse,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ARTIFACTS=ROOT.parent.parent/'data'

def read(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ARTIFACTS/'sparsity/data');p.add_argument('--out',type=Path,default=ARTIFACTS/'generated/sparsity');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    summary=read(a.data/'summary.csv');regions=read(a.data/'architecture_by_region.csv')
    baseline,=[r for r in summary if r['kind']=='original_reference']
    runs=[r for r in summary if r['kind'] in ('sweep','historical_50') and r['horizon']=='50000' and r['status']=='eligible' and float(r['target_sparsity_pct'])<=80]
    runs.sort(key=lambda r:float(r['target_sparsity_pct']));assert [int(float(r['target_sparsity_pct'])) for r in runs]==list(range(10,81,10))
    data=[]
    for r in [baseline]+runs:
        row={k:float(r[k]) for k in ('target_sparsity_pct','parameters','nwer','ncer','j')};row.update(best_step=int(float(r['best_step'])) if r['best_step'] else None,kind=r['kind'])
        row['delta_nwer']=row['nwer']-float(baseline['nwer']);row['delta_ncer']=row['ncer']-float(baseline['ncer'])
        for reg in ('early','middle','late'):
            if r is baseline:row[reg]=100.0
            else:
                q,=[v for v in regions if v['run']==r['run'] and v['region']==reg];row[reg]=100*float(q['layer_retention'])
        data.append(row)
    with (a.out/'sparsity_sweep_data.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Match the manuscript's existing training-loss figure: sans serif,
    # left-aligned panel titles, light grid, open top/right spines, shared
    # normalized horizontal geometry, and a gray dashed reference line.
    # Both figures are inserted at .94\textwidth in LaTeX.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,
        'axes.titlesize':13,'axes.labelsize':13,'xtick.labelsize':12,
        'ytick.labelsize':12,'legend.fontsize':11,'axes.spines.top':False,
        'axes.spines.right':False,'axes.linewidth':0.9,'figure.dpi':150,
        'savefig.facecolor':'white','figure.facecolor':'white',
        'axes.facecolor':'white','grid.color':'#dddddd','grid.alpha':0.48,
        'grid.linewidth':0.7,'axes.axisbelow':True,'svg.fonttype':'none'})
    fig,axs=plt.subplots(1,2,figsize=(10.4,3.65))
    fig.subplots_adjust(left=.088,right=.962,bottom=.18,top=.87,wspace=.31)
    x=[r['target_sparsity_pct'] for r in data];i=x.index(50.0)
    blue='#2166ac'; orange='#d07935'; green='#31866b'
    def curve(ax,k,label,color,marker,ls='-'):
        y=[r[k] for r in data]
        ax.plot(x,y,label=label,c=color,marker=marker,ls=ls,lw=1.8,ms=4.5)
        ax.plot(x[i],y[i],marker=marker,mfc='white',mec=color,mew=1.4,ms=7,ls='none',zorder=5)
    ax=axs[0];ax.set_title('(a) Recognition accuracy',loc='left',pad=10)
    ax.axhspan(-1.1,.5,color='#e2e2e2',alpha=.55,label=r'Increase $\leq$ 0.5 pp',zorder=0)
    ax.axhline(0,c='0.60',lw=.8)
    curve(ax,'delta_nwer','nWER',blue,'o');curve(ax,'delta_ncer','nCER',orange,'s','--')
    ax.set_ylabel('Change in error rate (pp)');ax.set_ylim(-1.1,6.45)
    h,l=ax.get_legend_handles_labels();ax.legend([h[1],h[2],h[0]],[l[1],l[2],l[0]],loc='upper left',frameon=False)
    ax=axs[1];ax.set_title('(b) Retention by encoder region',loc='left',pad=10)
    curve(ax,'early','Layers 1–8',blue,'o');curve(ax,'middle','Layers 9–16',green,'s');curve(ax,'late','Layers 17–24',orange,'^')
    ax.set_ylabel('Encoder parameter retention (%)');ax.set_ylim(0,104);ax.legend(loc='upper right',frameon=False)
    for ax in axs:
        ax.axvline(50,c='0.45',ls='--',lw=1.0,zorder=1)
        ax.set(xlabel='Target sparsity (%)',xlim=(-2,82),xticks=[0,20,40,60,80])
        ax.grid(True);ax.tick_params(length=4,width=.9)
    fig.savefig(a.out/'sparsity_sweep.png',dpi=400)
    fig.savefig(a.out/'sparsity_sweep.svg');plt.close(fig)
    print('Wrote',a.out/'sparsity_sweep.png',a.out/'sparsity_sweep_data.csv')
if __name__=='__main__':main()
