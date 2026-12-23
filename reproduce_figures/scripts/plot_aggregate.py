"""Plot already-computed, reviewed aggregate metrics without raw transcripts."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['waxal','fleurs']);p.add_argument('csv',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with a.csv.open() as f:rows=list(csv.DictReader(f))
    if not rows:raise SystemExit('Empty CSV')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.kind=='fleurs':
        from fleurs.plot_cer import plot_cer
        plot_cer(rows,a.out);return
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,key in zip(axes,['normalized_wer','normalized_cer']):
        labels=[r['label']+' '+r['split'] for r in rows];ax.bar(labels,[float(r[key]) for r in rows]);ax.tick_params(axis='x',rotation=20)
        ax.set_ylabel(key.replace('normalized_','').upper()+' (%)');ax.grid(alpha=.2)
    for ext in ['png','svg']:fig.savefig(a.out/(a.kind+'_aggregate.'+ext),dpi=220)
    plt.close(fig)
if __name__=='__main__':main()
