"""CER-only Pareto plot. All measured points retained; labels prioritized by frontier."""
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from pathlib import Path

NAMES={'w2vb606':'W2v-BERT 606M','w2vb303':'Ours (303M)','afri94':'AfriHuBERT 94M','mms300':'MMS 300M','mms1b':'MMS 1B','w2vb_multi':'W2v-BERT multilingual','xlsr53':'XLSR-53','whisper_waxal_tiny':'WAXAL Whisper tiny','whisper_waxal_small':'WAXAL Whisper small','hohe':'Hohe','saar_v3':'SaarAI v3','shook_tiny':'Shook tiny','shook_medium':'Shook medium'}
def plot_cer(rows,out):
    rows=[dict(r,parameters=float(r['parameters']),normalized_cer=float(r['normalized_cer'])) for r in rows]
    if not rows or any(not math.isfinite(r['normalized_cer']) or r['parameters']<=0 or r['normalized_cer']<0 for r in rows):raise ValueError('Invalid CER comparison')
    key='normalized_cer'; ids={r['id']:r for r in rows}; assert len(ids)==len(rows),'Duplicate model IDs'
    front=sorted([r for r in rows if not any(b['parameters']<=r['parameters'] and b[key]<=r[key] and (b['parameters']<r['parameters'] or b[key]<r[key]) for b in rows)],key=lambda r:r['parameters'])
    fids={r['id'] for r in front}; own={'w2vb303','w2vb606'}
    fig,ax=plt.subplots(figsize=(10.5,6.8));fig.subplots_adjust(left=.12,right=.96,bottom=.13,top=.90)
    ax.set_xscale('log');ax.set_xlabel('Model parameters (millions)',fontsize=15);ax.set_ylabel('Normalized CER (%)',fontsize=15);ax.tick_params(labelsize=12);ax.grid(alpha=.2);ax.set_title('FLEURS Amharic test',fontsize=17,pad=15)
    ax.plot([v['parameters']/1e6 for v in front],[v[key] for v in front],'--',color='.48',lw=1.6,label='Observed Pareto frontier',zorder=1)
    families=sorted({v.get('family','Other') for v in rows});colors={v:plt.cm.tab10(i%10) for i,v in enumerate(families)}
    for v in rows:
        i=v['id'];ax.scatter(v['parameters']/1e6,v[key],marker='*' if i=='w2vb303' else 'D' if i=='w2vb606' else 'o',s=290 if i=='w2vb303' else 125 if i=='w2vb606' else 90,color='#007f78' if i in own else colors[v.get('family','Other')],edgecolor='black' if i in own or i in fids else 'white',linewidth=1,zorder=5 if i in own else 3)
    if own<=ids.keys():
        x,y=ids['w2vb606'],ids['w2vb303'];ax.annotate('',xy=(y['parameters']/1e6,y[key]),xytext=(x['parameters']/1e6,x[key]),arrowprops=dict(arrowstyle='-|>',color='#007f78',lw=2.1,shrinkA=9,shrinkB=13),zorder=4)
    ax.margins(x=.20,y=.22);ax.legend(loc='upper right',fontsize=10,frameon=False);fig.canvas.draw();renderer=fig.canvas.get_renderer()
    blocked=[];bounds=ax.get_window_extent(renderer);legend=ax.get_legend();blocked.append(legend.get_window_extent(renderer).expanded(1.05,1.1))
    # Labels of the paper pair and Pareto points take precedence. Other nearby labels are suppressed, not their data.
    ordered=sorted(rows,key=lambda v:(0 if v['id']=='w2vb303' else 1 if v['id']=='w2vb606' else 2 if v['id'] in fids else 3,v['parameters']))
    pts={v['id']:ax.transData.transform((v['parameters']/1e6,v[key])) for v in rows}
    hidden=[]
    for v in ordered:
        i=v['id'];priority=i in own or i in fids;x,y=v['parameters']/1e6,v[key]
        if not priority and any(math.dist(pts[i],pts[j])<38 for j in fids|own if j in pts and j!=i):hidden.append(i);continue
        offsets=[(10,10),(10,-12),(-10,10),(-10,-12),(0,20),(0,-22),(18,25),(-18,25),(18,-27),(-18,-27)]
        if priority:offsets += [(0,38),(0,-38),(30,35),(-30,35),(30,-35),(-30,-35)]
        placed=False
        for dx,dy in offsets:
            t=ax.annotate(NAMES.get(i,i),(x,y),xytext=(dx,dy),textcoords='offset points',ha='left' if dx>0 else 'right' if dx<0 else 'center',va='bottom' if dy>0 else 'top',fontsize=12 if i in own else 11,fontweight='bold' if priority else 'normal',color='#00665f' if i in own else '#202020',zorder=7)
            bb=t.get_window_extent(renderer).expanded(1.04,1.12)
            markers=[Bbox.from_bounds(px-8,py-8,16,16) for j,(px,py) in pts.items() if j!=i]
            if bounds.contains(bb.x0,bb.y0) and bounds.contains(bb.x1,bb.y1) and not any(bb.overlaps(b) for b in blocked+markers):blocked.append(bb);placed=True;break
            t.remove()
        if not placed:hidden.append(i)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf','svg'):fig.savefig(out/f'pareto_cer.{ext}',dpi=240)
    plt.close(fig);print('Labels omitted to avoid overlap:',', '.join(hidden) or 'none')
