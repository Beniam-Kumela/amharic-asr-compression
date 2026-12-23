"""Aggregate exact matched runs; paired accuracy intervals on held-out test suites."""
import argparse,csv,json,statistics
from pathlib import Path
from final_common import read_rows,sha,atomic_json

METRICS=['wer','cer','normalized_wer','normalized_cer','rtf','end_to_end_rtf','process_peak_rss_bytes']

def summarize(root,data):
    cfg=json.loads((root/'protocol.json').read_text());assert sha(data/f"{cfg['split']}.jsonl")==cfg['manifest_sha256']
    rows=read_rows(data/f"{cfg['split']}.jsonl");groups={str(r['id']):str(r.get('sentence_id',r.get('speaker_id',r['id']))) for r in rows}
    records={};preds={};keys=None;flat=[]
    for mode in (m for m in cfg['modes'] if m in ('torch_cpu_606','torch_cpu','F32','F16','Q8_ALL_WEIGHT','Q4_ALL_WEIGHT')):
        records[mode]=[];preds[mode]=[]
        for i in range(cfg['repeats']):
            f=root/f'run{i+1:02d}'/(mode+'.json');d=json.loads(f.read_text());r=read_rows(f.with_suffix('.jsonl'))
            k=[(x['id'],x['reference'],x['audio_sec']) for x in r];assert len(r)==d['utterances'] and (keys is None or keys==k),f;keys=k
            records[mode].append(d);preds[mode].append(r);flat.append(dict(run=i+1,**d))
    # Raw runs remain JSON; CSV excludes nested data and reports all repeat metrics.
    columns=['run','mode','parameters','file_bytes','utterances','hours']+METRICS
    with (root/'runs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(flat)
    summary=[]
    def avg(m,k):return statistics.mean(d[k] for d in records[m] if d.get(k) is not None)
    for mode,ds in records.items():
        assert len({d['file_bytes'] for d in ds})==1
        out=dict(mode=mode,runs=len(ds),parameters=ds[0]['parameters'],utterances=ds[0]['utterances'],file_bytes=ds[0]['file_bytes'],file_MB=ds[0]['file_bytes']/1e6,effective_bits_per_parameter=8*ds[0]['file_bytes']/ds[0]['parameters'],identical_transcripts_across_runs=all([x['hypothesis'] for x in r]==[x['hypothesis'] for x in preds[mode][0]] for r in preds[mode]))
        for k in METRICS:
            v=[d[k] for d in ds if d.get(k) is not None];out[k+'_mean']=statistics.mean(v) if v else None;out[k+'_sd']=statistics.stdev(v) if len(v)>1 else None;out[k+'_min']=min(v) if v else None;out[k+'_max']=max(v) if v else None
        for base,label in [('torch_cpu_606','606_fp32'),('torch_cpu','303_fp32'),('F16','mlx_f16')]:
            if base not in records:continue
            out['speedup_vs_'+label]=avg(base,'rtf')/out['rtf_mean'];out['e2e_speedup_vs_'+label]=avg(base,'end_to_end_rtf')/out['end_to_end_rtf_mean'];out['compression_vs_'+label]=records[base][0]['file_bytes']/out['file_bytes'];out['delta_wer_pp_vs_'+label]=out['normalized_wer_mean']-avg(base,'normalized_wer');out['peak_rss_reduction_vs_'+label]=1-out['process_peak_rss_bytes_mean']/avg(base,'process_peak_rss_bytes')
        summary.append(out)
    cols=list(dict.fromkeys(k for r in summary for k in r))
    with (root/'summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(summary)
    atomic_json(root/'summary.json',summary)
    for s in summary:print(f"{s['mode']:16s} WER {s['normalized_wer_mean']:.3f}% CER {s['normalized_cer_mean']:.3f}% RTF {s['rtf_mean']:.5f} (SD {s['rtf_sd'] if s['rtf_sd'] is not None else 'n/a'}) size {s['file_MB']:.1f} MB peak RSS {s['process_peak_rss_bytes_mean']/1e6:.1f} MB")
    if cfg['action']=='test':bootstrap(root,groups,preds)

def cluster_ci(diff,n):
    import numpy as np
    diff=np.asarray(diff);n=np.asarray(n);assert len(diff)==len(n) and len(n)>0 and (n>0).all()
    rng=np.random.default_rng(42);samples=[]
    for start in range(0,10000,128):
        idx=rng.integers(0,len(n),size=(min(128,10000-start),len(n)));samples.extend(100*diff[idx].sum(1)/n[idx].sum(1))
    lower,upper=np.percentile(samples,[2.5,97.5]);return float(100*diff.sum()/n.sum()),float(lower),float(upper)

def bootstrap(root,groups,preds):
    import numpy as np
    from jiwer import process_words,process_characters
    from data import score_clean
    modes=[('torch_cpu_606','torch_cpu',1.0),('torch_cpu','F32',None),('F32','F16',None),('F16','Q8_ALL_WEIGHT',None),('F16','Q4_ALL_WEIGHT',None),('Q8_ALL_WEIGHT','Q4_ALL_WEIGHT',None),('torch_cpu','Q4_ALL_WEIGHT',0.5),('torch_cpu_606','Q4_ALL_WEIGHT',None)]
    def counts(ref,hyp,unit):
        if not ref:raise ValueError('Empty normalized reference')
        n=len(ref.split()) if unit=='word' else len(ref)
        if not hyp:return n,n
        o=(process_words if unit=='word' else process_characters)(ref,hyp)
        return o.substitutions+o.deletions+o.insertions,o.hits+o.substitutions+o.deletions
    # Match jiwer.cer defaults, which include interior spaces. Empty-hypothesis counts include them too.
    def arr(rows,unit):
        out={}
        for r in rows:
            ref=score_clean(score_clean(r['reference']),True);hyp=score_clean(score_clean(r['hypothesis']),True)
            e,n=counts(ref,hyp,unit)
            g=groups[r['id']];v=out.setdefault(g,[0,0]);v[0]+=e;v[1]+=n
        return out
    result=[]
    for base,target,margin in modes:
        if base not in preds or target not in preds:continue
        for unit in ('word','char'):
            x,y=arr(preds[base][0],unit),arr(preds[target][0],unit);assert x.keys()==y.keys();ids=sorted(x);a=np.array([x[k] for k in ids]);b=np.array([y[k] for k in ids]);assert np.array_equal(a[:,1],b[:,1])
            delta,lower,upper=cluster_ci(b[:,0]-a[:,0],a[:,1]);m=margin if unit=='word' else None
            result.append(dict(baseline=base,target=target,metric='normalized_wer' if unit=='word' else 'normalized_cer',delta_pp=delta,ci95=[lower,upper],clusters=len(ids),resamples=10000,margin_pp=m,within_margin_ci=bool(upper<m) if m is not None else None))
    atomic_json(root/'paired_bootstrap.json',result)

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--data',type=Path,required=True);a=p.parse_args();summarize(a.root,a.data)
if __name__=='__main__':main()
