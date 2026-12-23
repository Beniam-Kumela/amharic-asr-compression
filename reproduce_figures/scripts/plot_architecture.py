"""Plot previously calculated architecture CSVs without downloading checkpoints."""
import argparse,csv
from pathlib import Path
from architecture_plot_helpers import make_plots
p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
def rows(name):
    with (a.data/name).open() as f:
        return [{k:float(v) if k not in ('model','component') and v else v for k,v in r.items()} for r in csv.DictReader(f)]
a.out.mkdir(parents=True,exist_ok=True)
make_plots(a.out,rows('architecture_layers.csv'),rows('parameter_components.csv'))
