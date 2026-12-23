import argparse,csv,json
from pathlib import Path
import numpy as np

def frontier(rows,key):
    return {a['id'] for a in rows if not any(b['parameters']<=a['parameters'] and b[key]<=a[key] and (b['parameters']<a['parameters'] or b[key]<a[key]) for b in rows)}
def bootstrap(a,b,key,n=10000):
    # Sentence clusters account for repeated recordings of the same FLEURS sentence.
    ids=sorted(set(str(r['sentence_id']) for r in a)); idx={v:i for i,v in enumerate(ids)}
    def agg(rows):
        z=np.zeros((len(ids),2))
        for r in rows:
            c=r['norm_'+key]; z[idx[str(r['sentence_id'])]] += [c['s']+c['d']+c['i'],c['n']]
        return z
    x,y=agg(a),agg(b); rng=np.random.default_rng(42); delta=[]
    for i in range(0,n,100):
        j=rng.integers(0,len(ids),(min(100,n-i),len(ids))); xx=x[j].sum(1); yy=y[j].sum(1)
        delta.extend(100*(yy[:,0]/yy[:,1]-xx[:,0]/xx[:,1]))
    return {'difference_pp':100*(y[:,0].sum()/y[:,1].sum()-x[:,0].sum()/x[:,1].sum()),'ci95_pp':np.percentile(delta,[2.5,97.5]).tolist(),'one_sided_upper95_pp':float(np.percentile(delta,95)),'clusters':len(ids),'resamples':n}
def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--margin',type=float,default=1.0); a=p.parse_args(); root=Path(a.out)
    rows=[]; preds={}; signature=None
    for f in sorted(root.glob('*.json')):
        if f.name in ('paired_bootstrap.json','summary.json'): continue
        r=json.loads(f.read_text());
        if 'parameters' not in r: continue
        if not r['full_test']: print('Excluded partial test',r['id']); continue
        pr=[json.loads(l) for l in f.with_suffix('.jsonl').open()]; sig=(r['dataset']['manifest_sha256'],r['normalization'],[(v['id'],v['reference'],v['audio_sha256']) for v in pr]);
        if signature is None: signature=sig
        assert sig==signature,'Inconsistent inputs or normalization'
        assert len(pr)==r['utterances']==r['dataset']['utterances']
        preds[r['id']]=pr; rows.append(r)
    if not rows: raise SystemExit('No completed full-test results')
    for k in ('normalized_wer','normalized_cer'):
        front=frontier(rows,k)
        for r in rows: r['pareto_'+k]=r['id'] in front
    cols=['id','family','exposure','parameters','wer','cer','normalized_wer','normalized_cer','pareto_normalized_wer','pareto_normalized_cer','rtf','end_to_end_rtf','p50_ms','p95_ms','peak_rss_bytes','cuda_peak_allocated_bytes','cuda_peak_reserved_bytes','device','gpu','threads']
    with (root/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore'); w.writeheader(); w.writerows(sorted(rows,key=lambda r:r['parameters']))
    if {'w2vb606','w2vb303'}<=preds.keys():
        res={k:bootstrap(preds['w2vb606'],preds['w2vb303'],k) for k in ('word','char')}; res['wer_noninferiority_margin_pp']=a.margin; res['wer_noninferior']=res['word']['one_sided_upper95_pp']<a.margin
        (root/'paired_bootstrap.json').write_text(json.dumps(res,indent=2)); print(json.dumps(res,indent=2))
    from plot_cer import plot_cer
    plot_cer(rows,root)
    print('Wrote comparison.csv and CER-only Pareto plot')
if __name__=='__main__': main()
