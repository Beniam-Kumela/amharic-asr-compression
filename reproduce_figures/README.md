# Reproduce all numerical figures

From this directory:

```bash
python3.11 -m venv .venv-plot
.venv-plot/bin/python -m pip install -r scripts/requirements-plot.txt
bash reproduce.sh
```

Use `PLOT_PYTHON=/path/to/existing/venv/bin/python bash reproduce.sh` to reuse an existing environment. The script checks every original aggregate; it never substitutes rounded values. It generates the five numerical plots in `generated_figures/` and CSV data for the training and sparsity plots. `reference_figures/` contains the exact historical PNGs including the framework illustration. Reconstructed plot styling can differ; original reference images are never overwritten. No manuscript files are required or written to the repository.

| Plot | Source |
|---|---|
| Training losses | `data/evidence/original_run/training.log`, validation.jsonl, args.json |
| Sparsity sweep | `data/sparsity/data/summary.csv`, architecture_by_region.csv |
| FLEURS Pareto frontier | `data/evidence/reviewed/fleurs/comparison.csv` |
| Learned architecture | `data/evidence/architecture/architecture_layers.csv` |
| Profiling | `data/evidence/reviewed/profile_q4/` |

The full-precision WAXAL and FLEURS aggregates and the matched quantization `runs.csv`, `summary.csv`, protocol and coverage audit support the numerical tables. Only the original reported 13 FLEURS checkpoints are included. The historical 50% training log is preserved, and all eight reported budgets have validation histories and exported architecture plans. Raw utterance-level transcripts, raw audio and extra cluster logs remain in private storage. The graphical abstract and manuscript are excluded.
