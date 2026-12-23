"""Regenerate summaries from existing private raw records; no inference."""
import argparse,csv
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['profile','final']);p.add_argument('root',type=Path);p.add_argument('--data',type=Path);a=p.parse_args()
    if a.kind=='final':
        if a.data is None:p.error('--data required for final')
        from final_report import summarize
        summarize(a.root,a.data)
    else:
        from profile_q4 import summarize
        def read(name):
            with (a.root/name).open() as f:
                return [{k:(v if k in ('id','group','component') else int(v) if k=='layer' else v.lower() in ('true','1') if k=='transcript_match' else float(v)) for k,v in r.items()} for r in csv.DictReader(f)]
        summarize(a.root,read('pipeline_raw.csv'),read('architecture_raw.csv'))
if __name__=='__main__':main()
