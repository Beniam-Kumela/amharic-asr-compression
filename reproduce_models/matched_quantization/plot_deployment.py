"""Storage, process peak RSS and real-time factor only; no inference required."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('csv',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
labels={'torch_cpu_606':'606M CPU FP32','torch_cpu':'303M CPU FP32','F32':'303M MLX FP32','F16':'303M MLX FP16','Q8_ALL_WEIGHT':'303M MLX Q8 weights','Q4_ALL_WEIGHT':'303M MLX Q4 weights','606M CPU':'606M CPU FP32','303M CPU':'303M CPU FP32','303M FP32':'303M MLX FP32','303M FP16':'303M MLX FP16','Q4 weight':'303M MLX Q4 weights'}
with a.csv.open() as f: rows=[r for r in csv.DictReader(f) if r['mode'] in labels]
if not rows:raise SystemExit('No selected configurations')
def get(r,k,new,scale=1):
    if r.get(k): return float(r[k])
    if k=='peak_rss_mb' and r.get('peak_rss_MB'): return float(r['peak_rss_MB'])
    return float(r[new])/scale
names=[labels[r['mode']] for r in rows];a.out.mkdir(parents=True,exist_ok=True)
fig,axes=plt.subplots(1,3,figsize=(12.5,5),layout='constrained')
for ax,k,new,scale,title in zip(axes,['size_mb','peak_rss_mb','rtf'],['file_MB','process_peak_rss_bytes_mean','rtf_mean'],[1,1e6,1],['Storage (MB)','Peak process RSS (MB)','Real-time factor']):
    vals=[get(r,k,new,scale) for r in rows]; bars=ax.barh(names,vals,color=['#007f78' if 'Q4' in n else '#718096' for n in names]);ax.invert_yaxis();ax.set_xlabel(title);ax.bar_label(bars,fmt='%.4f' if k=='rtf' else '%.1f',padding=3,fontsize=9);ax.set_xlim(0,max(vals)*1.27);ax.grid(axis='x',alpha=.2)
for ext in ('png','pdf','svg'):fig.savefig(a.out/f'deployment.{ext}',dpi=240)
plt.close(fig)
