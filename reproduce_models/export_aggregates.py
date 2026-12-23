"""Export reviewed summary tables only, not logs, protocol, paths or predictions."""
import argparse,csv,json,re
from pathlib import Path

NAMES={'comparison.csv','waxal_comparison.csv','summary.csv','runs.csv','pipeline_summary.csv','architecture_summary.csv','layer_summary.csv','summary.json','paired_bootstrap.json','prefix_availability.csv'}
MODES={'torch_cpu_606','torch_cpu','F32','F16','Q8_ALL_WEIGHT','Q4_ALL_WEIGHT'}
# Exact aggregate labels from the benchmark; all other cells must be finite numbers, blank, or booleans.
LABEL_FIELDS={'mode','label','split','kind','duration_group','group','component','id','family','exposure','device'}
LABEL=re.compile(r'^[A-Za-z0-9_. +()\-]{1,100}$')
DROP={'hostname','host','model','path','source','checkpoint','data','platform','start_epoch','end_epoch','gpu','username','user','account','partition'}
JSON_LABELS={'baseline','target','metric','mode'}

def number(s):
    if s in ('','None','True','False','true','false','nan','NaN'):return True
    try:return __import__('math').isfinite(float(s))
    except ValueError:return False

def export_csv(src,dst):
    with src.open(newline='') as f:
        reader=csv.DictReader(f);fields=[k for k in (reader.fieldnames or []) if k not in DROP and not k.startswith(('p50_ms','p95_ms','mlx_','process_sampled_','process_rss_after_','cuda_peak_'))];rows=[r for r in reader if not r.get('mode') or r['mode'] in MODES]
    if not rows:raise ValueError(f'Empty table: {src.name}')
    for r in rows:
        for k in fields:
            v=r[k] or ''
            if not number(v) and not (k in LABEL_FIELDS and LABEL.fullmatch(v)):
                raise ValueError(f'Unreviewed nonnumeric column {k!r} in {src.name}; review manually')
    with dst.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def clean_json(v,k=''):
    if isinstance(v,dict):return {x:clean_json(y,x) for x,y in v.items() if x not in DROP and not x.startswith(('p50_ms','p95_ms','mlx_','process_sampled_','process_rss_after_','cuda_peak_'))}
    if isinstance(v,list):return [clean_json(x,k) for x in v if not isinstance(x,dict) or all(not x.get(f) or x[f] in MODES for f in ('mode','baseline','target'))]
    if v is None or isinstance(v,(bool,int,float)):return v
    if k in JSON_LABELS and LABEL.fullmatch(v):return v
    raise ValueError(f'Unreviewed JSON string at {k!r}; review manually')

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if not a.source.is_dir():p.error('Source directory does not exist')
    if a.out.resolve()==a.source.resolve():p.error('Use a separate export directory')
    a.out.mkdir(parents=True,exist_ok=True);n=0
    for src in sorted(a.source.iterdir()):
        if not src.is_file() or src.name not in NAMES:continue
        dst=a.out/src.name
        if dst.exists():raise FileExistsError(dst)
        if src.suffix=='.csv':export_csv(src,dst)
        else:dst.write_text(json.dumps(clean_json(json.loads(src.read_text())),indent=2)+'\n')
        n+=1;print('Exported',src.name)
    if not n:raise SystemExit('No recognized completed summaries. Run the original postprocessing first.')
    print('Review label values manually before publishing; this is not a privacy guarantee.')
if __name__=='__main__':main()
