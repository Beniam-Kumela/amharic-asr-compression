# Consolidate a new sparsity sweep

Run `consolidate_sparsity.py --work "$W2V_WORK" --baseline-json /path/to/original_validation400_summary.json` in the training environment. The baseline must be from the same original teacher and frozen validation subset (400 utterances, seed 42). The script requires provenance containing `split`, `n`, `seed`, `data`, and `original.path`, and `baseline_nwer`, `baseline_ncer` at the top level. Use the reported run names `sweep_prune10` through `sweep_prune80` excluding 50, with `prune50` for the historical operating point. Historical numeric inputs in `../../reproduce_figures/data/sparsity/` are separate from any rerun. No 90% or feature-weight control is included.

For a new matched original baseline (not the historical value), source `env.sh` from `reproduce_models/` and run:

```bash
mkdir -p "$W2V_WORK/original_validation400"
"$AMH_ENV/bin/python" evaluate.py --model "$W2VBERT_PATH" --data "$AMH_DATA" --split validation --limit 400 --device cpu --out "$W2V_WORK/original_validation400/metrics.json"
"$AMH_ENV/bin/python" - "$W2V_WORK/original_validation400/metrics.json" "$AMH_DATA" "$W2VBERT_PATH" <<'PY'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1]);d=json.loads(p.read_text());assert d['split']=='validation' and d['utterances']==400
b={'baseline_nwer':d['normalized_wer'],'baseline_ncer':d['normalized_cer'],'provenance':{'split':'validation','n':400,'seed':42,'data':sys.argv[2],'original':{'path':sys.argv[3]},'manifest_sha256':d['manifest_sha256']}}
(p.parent/'summary.json').write_text(json.dumps(b,indent=2)+'\n')
PY
"$AMH_ENV/bin/python" sparsity/consolidate_sparsity.py --work "$W2V_WORK" --baseline-json "$W2V_WORK/original_validation400/summary.json"
```
