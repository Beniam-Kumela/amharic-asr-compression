# Amharic ASR: 50% structured pruning

Reproducibility code for the pre-recovery 303M-parameter W2v-BERT model and its 606M teacher. The workflow covers WAXAL preparation, structured pruning, Slurm training, full WAXAL and FLEURS evaluation, architecture analysis and plotting. The training wrapper defaults to the paper's 50% recipe and also supports the sparsity sweep. No model weights, recordings, credentials, original job IDs, or personal cluster paths are distributed. Recovery training is out of scope for the paper. The Apple Silicon workflow is in [`matched_quantization/README.md`](../matched_quantization/README.md). Historical numerical evidence is in `reproduce_figures/data/` at repository root; see [post-processing](postprocessing.md).

## 1. Installation and cluster configuration

### Requirements

- Linux x86-64, Bash, Slurm (for job submission), Python 3.10, and either Conda/Miniforge or Python `venv`.
- An NVIDIA GPU installation with a driver supporting the PyTorch CUDA 12.1 wheel. The original training used four H200 GPUs with BF16 support on one node; select equivalent resources for the reference recipe. One GPU suffices for the small smoke test. CPU nodes suffice for WAXAL evaluation, architecture analysis and plotting.
- Network access to Hugging Face for downloading public checkpoints and data; follow local policies for login, transfer and compute nodes. Allow at least 150 GB of free storage for WAVs, caches, and training states; the model zoo may require additional space. The extracted WAXAL audio alone is about 51 GB.

Extract the release archive (or clone the repository) into a shared filesystem accessible from compute nodes:

```bash
unzip amharic-asr-prune50.zip
cd amharic-asr-prune50
cp config.example.sh config.local.sh
# Edit the local configuration with your preferred text editor.
```

`config.local.sh` is ignored by Git and read by `env.sh`, including on compute nodes. Use paths resolved on your machine and actual scheduler names from your cluster; leave optional values commented out if not needed. For example, set `SCRATCH_ROOT` to a large writable filesystem, and set `CPU_PARTITION`, `GPU_PARTITION`, and `GPU_TYPE` to the values provided by your administrator. Use `sinfo` to inspect available partitions and GRES names; consult your site's documentation for allocation accounts, modules and limits. No partition, GPU GRES type, account, QoS or node is hard-coded. If no partition is specified Slurm uses its default; if no GPU type is specified, the wrapper requests `--gres=gpu:N`. A cluster whose GPU submission syntax differs can adapt `slurm_options.sh` without changing the training code.

| Setting | Purpose / default |
|---|---|
| `SCRATCH_ROOT` | Writable storage root; defaults to `$HOME/asr-prune50` |
| `AMH_ENV` | Python environment; `$SCRATCH_ROOT/env` |
| `AMH_DATA` | Prepared WAXAL; `$SCRATCH_ROOT/waxal_amh` |
| `W2V_WORK` | Runs, metrics and provenance; `$SCRATCH_ROOT/work` |
| `HF_HOME` | Hugging Face cache; `$SCRATCH_ROOT/huggingface` |
| `W2VBERT_PATH` | Teacher snapshot path; derived from the pinned revision and cache |
| `FLEURS_DATA` | Prepared FLEURS; `$W2V_WORK/fleurs_benchmark/data` |
| `CPU_PARTITION`, `GPU_PARTITION` | Optional scheduler partitions |
| `GPU_TYPE` | Optional GPU GRES type (e.g. `h200`, if that is the local resource name) |
| `SLURM_ACCOUNT`, `SLURM_QOS`, `SLURM_CONSTRAINT` | Optional allocation settings |
| `NODE` | Optional node selection; normally leave unset |
| `MEM`, `WALLTIME`, `THREADS` | Per-submission resource overrides |
| `ENV_MANAGER`, `PYTHON_BIN` | `conda` by default; or `venv` with Python 3.10 |
| `FLEURS_REGISTRY` | Optional locally resolved path to a local comparison registry |

Initialize Conda/Miniforge in your shell or set `ENV_MANAGER=venv` in your local configuration. Load site modules if necessary (including inside batch jobs via `config.local.sh`). Then run:

```bash
source env.sh
bash setup.sh
source env.sh
PY="$AMH_ENV/bin/python"
```

Setup installs the historical core versions (Python 3.10.14 via Conda, PyTorch 2.4.1+cu121, Transformers 4.51.3) and pinned preparation/plotting dependencies. It verifies the installed versions, `pip check`, and synthetic tests. An existing compatible environment is reused, not silently upgraded. If using `venv`, supply a Python 3.10 interpreter; the patch version may differ from the historical run. Other CUDA/PyTorch combinations require adapting `setup.sh` and revalidating all tests; they are not the pinned reference environment. No GPU is required for the CPU synthetic tests. Check `nvidia-smi` on an allocated GPU node before training. Authentication, if needed, should use your own Hugging Face CLI login or securely provided token; never commit tokens or local config files.

All commands below assume the repository root and a sourced `env.sh`. Variables such as `RUN`, `WALLTIME`, `MEM`, `DEPENDS` can be set for individual submissions. Re-source `env.sh` after changing local settings; start a fresh shell if previously exported values would override your new defaults.

## 2. Download original teacher and prepare WAXAL

```bash
source env.sh
PY="$AMH_ENV/bin/python"
"$PY" download.py teacher
```

Teacher: `badrex/Ethio-ASR-amharic`, immutable revision `edda1ab0af0d3cca4f4a6fd0b17ef3726bcce12a`. The downloaded `model.safetensors` is checked against the archived SHA-256. If you already have the original teacher, it is reused and verified.

**If you already possess the historical WAXAL manifests and WAVs:** verify them against the archived hashes:

```bash
"$PY" audit_data.py --root "$AMH_DATA" --check-audio --strict-historical
```

This checks speaker/recording disjointness, expected split counts and durations, WAV metadata, and archived manifest SHA-256 values. Historical split counts: train 38,022 / 189.708 h / 566 speakers; validation 2,912 / 13.966 h / 28 speakers; test 3,420 / 16.241 h / 24 speakers. The original manifest order matters for the seeded training shuffle and 400-utterance validation sample.

**Fresh download:** if you know the original immutable WAXAL revision, set `DATA_REVISION` in `config.local.sh` or provide it in the environment. Otherwise explicitly resolve a new revision (the historical SHA is not in the archive):

```bash
"$PY" download.py waxal-pin --allow-new-data-revision
PREP_JOB=$(bash run.sh prepare)
echo "$PREP_JOB"
```

If a historical `DATA_REVISION` is provided, omit `--allow-new-data-revision`. The optional `$AMH_WORK/sources.json` can also supply the revision if you possess an original source record. Wait for the preparation job to complete before training. Check `logs/` and run the audit command below.

```bash
"$PY" audit_data.py --root "$AMH_DATA" --check-audio
```

The archived evidence contains WAXAL manifest hashes, but does NOT contain the original WAXAL Hub revision. If it cannot be recovered, explicitly allow a new immutable revision with `"$PY" download.py waxal-pin --allow-new-data-revision`. This is a fresh reproduction, not an exact source match. Use a separate `AMH_DATA` path when preparing a newly resolved dataset. The pinned repo is `badrex/waxalNLP-ethiopic-final`, language `amh`. The final resumable metadata-first loader filters out other languages, reuses valid recordings, recovers missing IDs, writes mono 16 kHz float32 WAVs and atomically publishes complete manifests. Rerun `bash run.sh prepare` if interrupted, or `bash run.sh prepare train` (similarly validation/test) for one split. Do not run concurrent preparations of the same directory. Newly generated manifests can differ in file names/order even when their source recordings match; the hash audit makes this explicit. Full preparation verifies split sizes; training refuses incorrect split counts. A fresh run may differ from the reported result.

## 3. Training — only the paper's 50% pruning method

The collected model/gate and training implementation is retained verbatim (`model.py`, `train.py`, `bert_data.py`). The wrapper defaults to 50% pruning; the sweep launcher sets explicit sparsity, GPU count, and accumulation. The training file retains its historical recovery branch for source fidelity; it is NOT invoked by this workflow and is not part of the reported experiment. There is no post-pruning recovery step.

```bash
# Small GPU smoke test: verify training/export/reload, not quality.
RUN=smoke50_repro WALLTIME=01:00:00 bash run.sh smoke
# Optional four-GPU DDP smoke test after the one-GPU test succeeds.
RUN=smoke50_ddp_repro GPUS=4 WALLTIME=01:00:00 bash run.sh smoke
# Full run after smoke succeeds; choose a fresh name to avoid touching the original.
RUN=prune50_repro bash run.sh prune
```

With default overrides unset, the full run fixes the historical hyperparameters; see `reference/training_recipe.json`:

| Setting | Value |
|---|---|
| Model | Ethio-ASR Amharic W2v-BERT, 606,098,651 parameters |
| Train GPUs | 4 H200, BF16 autocast, batch 1/GPU, accumulation 4 (effective 16) |
| Steps / sparsity ramp | 50,000 / 10,000 |
| Target sparsity / FFN groups | 0.5 / 64 neurons |
| Learning rates | model 2e-5; gates 0.01; dual 0.01 |
| Objective | CTC + 1 x feature MSE + size constraint; logit KD coefficient 0 |
| Dual initialization | lambda1=0; lambda2=10 |
| Validation | 400 seeded samples, every 1,000 steps |
| Seed / training duration cap | 42 / 40 seconds |
| Slurm | 4 H200, 16 CPU, 128 GB RAM, 2-day request |

Training uses the original tokenizer and feature extractor, preserves encoder depth/residual width and adapter/head, disables student LayerDrop and SpecAugment, detects the CTC language prefix, checks true post-adapter CTC lengths and excludes infeasible CTC examples without dropping their distillation loss. Hard-concrete gates cover FFN groups, attention heads and full convolution branches; anchor units guarantee at least one group/head per branch. Export uses deterministic probability-ranked masks and actual removable parameter costs, validates hard-mask versus compact logits and validates reload parity. The best eligible checkpoint minimizes mean normalized WER and CER; eligibility requires ramp completion, expected keep within 0.03 of 0.5, actual keep within 0.01, hard WER <= 70%. Smoke bypasses the quality gate. The hard-mask validation at each checkpoint uses the final target budget even before the ramp completes.

Monitor jobs:

```bash
squeue -u "$USER"
tail -f "$(ls -t logs/w2vb-prune50_repro-*.out | head -n 1)"
# After completion:
"$PY" inspect_plan.py "$W2V_WORK/runs/prune50_repro/dense"
```

The historical training run completed in 18h11m38s (four H200), selected step 28,000, exported 303,053,467 parameters, and passed export/reload checks. A new run is not guaranteed bitwise identical (GPU kernels, dataset order, RNG and package dependencies). A new model should satisfy the budget and parity checks, not be forced to the historical exact count.

If an interrupted run has `last.pt`, resume only with unchanged arguments and the same GPU count:

```bash
RUN=prune50_repro RESUME=1 bash run.sh prune
```

Historical resume implementation restores training state and sample offset, but not all RNG state; it is not exact trajectory continuation. Do not remove an existing run to retry. If no eligible checkpoint is found, the training raises an error and does not export an unchecked dense model.

## 4. Full WAXAL evaluation

Use a new export with `RUN=prune50_repro`, or select an existing local run if you have one. The release does not include the compact weight tensors. Both full validation and test sets are evaluated, not the 400-utterance model-selection subset. Greedy CTC, batch 1, four CPU threads by default, no LM. Use the same CPU node and thread count for a controlled timing comparison. Set `NODE` to an appropriate node if your scheduler permits it, or leave it unset and check the recorded host before interpreting speedups. CPU partition is configurable with `CPU_PARTITION`.

```bash
# Newly trained model (or change RUN to an existing local export):
export RUN=prune50_repro
# Use a fresh output location, distinct from previous results.
export EVAL_OUT="$W2V_WORK/metrics/${RUN}_paper_repro"
for SPLIT in validation test; do
    bash run.sh eval original "$SPLIT"
    bash run.sh eval pruned "$SPLIT"
done
```

For strictly sequential timings, submit the second job with `DEPENDS=<first job ID>`; don't run the models concurrently on the same CPUs. `run.sh` returns a parsable job ID. Example for test-only, separate output directory:

```bash
export EVAL_OUT="$W2V_WORK/metrics/${RUN}_matched_test"
J=$(bash run.sh eval original test)
DEPENDS="${J%%;*}" bash run.sh eval pruned test
```

`evaluate.py` uses the original WAXAL inference and scoring, with added atomic output, hostname and manifest provenance. Acoustic RTF includes greedy argmax but not feature extraction/decoding; end-to-end RTF includes preparation and decoding. Warm-up: five utterances. Metrics and per-recording references/hypotheses are stored separately. Existing results are not overwritten by submission wrapper. `LIMIT=10` is a smoke; use a separate `EVAL_OUT`, never mix partial and full results. For GPU evaluation use the FLEURS benchmark below; the historical WAXAL efficiency measurement is CPU.

Scoring: `data.py` and `fleurs/scoring.py` implement the same `waxal-local-v1` policy: strip known language and sequence tokens, Unicode NFC and whitespace collapse; normalized metrics also fold five Ethiopic homophone families across seven orders, convert Ethiopic word separator to space, and remove Unicode punctuation. CER includes spaces. Corpus-level micro-averaging. This local normalization is not verified identical to the Ethio-ASR authors' scorer. Training targets are not homophone-folded.

## 5. FLEURS test and public model comparison

Freeze the complete `google/fleurs` Amharic `am_et` test set (516 recordings, 296 sentence clusters). If the old FLEURS data directory is present, `prepare.py` reuses it and verifies its manifest and audio hashes; otherwise it resolves the parquet branch to an immutable revision and records it. The exact historical FLEURS parquet SHA was not included in the collected archive. If known, supply `FLEURS_REVISION=<commit>`; otherwise a fresh freeze is not asserted historical-identical. No FLEURS training or validation tuning.

```bash
# From package root:
FLEURS_PREP=$(bash fleurs/run.sh prepare)
# Wait for preparation to complete OR pass its job ID as a dependency.
export OUT="$W2V_WORK/fleurs_benchmark/paper_repro_cuda"
RUN=prune50_repro DEPENDS="${FLEURS_PREP%%;*}" bash fleurs/run.sh pair
```

Use the run name matching your trained compact model. The paired GPU job requests a single GPU (historically H200), greedy decoding, FP32, disabled TF32, same frozen recordings. For controlled CPU comparison submit `DEVICE=cpu WALLTIME=12:00:00` and a different `OUT`. A newly trained compact checkpoint is checked against its own exact plan and 50% budget, not forced to 303,053,467.

The external-model registry is `fleurs/registry.json`: AfriHuBERT-94M, MMS-300M/1B, multilingual W2v-BERT, XLSR-53, WAXAL Whisper tiny/small, Hohe, SaarAI v3. All are evaluated as published neural checkpoints, without external LMs. The local 606M and 303M pair is included separately. The two Shook checkpoints cited in the paper are included in the default registry. All thirteen reported models are represented. Download and pin the configured external models:

```bash
"$PY" download.py zoo
# Or download selected models only:
"$PY" download.py zoo --ids afri94 hohe saar_v3
# After download and FLEURS preparation:
bash fleurs/run.sh zoo
# Or submit one model only:
bash fleurs/run.sh one afri94
```

The downloader tries to recover recorded model revisions from existing completed FLEURS metrics under `$W2V_WORK/fleurs_benchmark`. Missing revisions are resolved once and stored in `$W2V_WORK/zoo_pins.json`, with provenance marked as newly resolved rather than historical. This file should be retained. If one remote model is unavailable, run the individual `--ids` commands for the remaining models; never substitute a different checkpoint silently. Public repository availability and model generation settings need checking before publication. The original comparison code bypasses external-LM processors for CTC models and preserves Whisper checkpoint generation settings, rejecting unsupported overlong inputs rather than silently truncating. Review generation length warnings, exposure classifications, and any failed jobs. Do not interpret mixed-hardware zoo RTF as a controlled latency ranking. The package retains conservative historical exposure labels, not a new audit of external datasets.

```bash
# Once full evaluations finish:
"$PY" fleurs/summarize.py --out "$OUT"
```

Generates a CER-only Pareto plot (all points retained; overlapping labels suppressed; 303M starred and arrow from 606M), comparison CSV and paired sentence-cluster bootstrap (10,000 draws; 1 pp WER noninferiority margin). Only completed full-test evaluations with consistent inputs and normalization are included. Missing models are not evidence of inferiority. The paper's reported original/compact normalized FLEURS WERs were 19.02/21.50; new results should be compared rather than overwritten.

## 6. Plotting and architecture analysis

Historical training logs, validation history and architecture outputs are included in the `reproduce_figures/data/evidence/` at repository root. To regenerate those figures, see [post-processing](postprocessing.md). No weight files are included. The fixed hashes in `reference/provenance.json` are used to verify the teacher and dataset.

For a new run:

```bash
LOG=$(ls -t logs/w2vb-prune50_repro-*.out | head -n 1)
"$PY" plot_training.py "$LOG" \
  --validation "$W2V_WORK/runs/prune50_repro/validation.jsonl" \
  --args "$W2V_WORK/runs/prune50_repro/args.json" --out results/training_repro
# For resumed runs pass all chronological logs before the flags.
RUN=prune50_repro bash run.sh architecture
"$PY" plot_waxal.py --metrics "$EVAL_OUT" --out results/waxal_accuracy
```

Training plots show raw logged samples and a 20-point trailing mean, the ramp-end marker, expected/target sparsity, both multipliers, validation WER/CER and selected step. All loss axes use linear scaling. Logs are sampled microbatch values, not global training-set averages. The reconstructed constraint loss is approximate because the printed terms are rounded.

`analyze_arch.py` loads the two checkpoints, verifies parameter counts, and generates per-layer/component parameter inventories. CPU only. `plot_architecture.py` regenerates architecture figures from CSVs. For Apple Silicon FP32, FP16, INT8 and INT4 weight-only benchmarking and profiling see [`matched_quantization/README.md`](../matched_quantization/README.md).

## 7. Provenance and validation

- `reference/`: fixed historical recipe and identity checks only (no measured time series or model tensors).
- `matched_quantization/`: standalone Mac environment and inference scripts. Shared by training and postprocessing workflows.
- [repository README](../../README.md): performed checks and outstanding target-hardware checks.

Keep the original runs/data intact; use new output locations to reproduce. Do not publish new raw logs, local configs, checkpoint paths, per-utterance outputs, or authentication material without reviewing them for sensitive information. Public repository identifiers, immutable revisions, numerical results and cryptographic hashes are retained for scientific provenance. Cluster resource availability, remote source availability, and exact historical pins not present in the evidence are external dependencies. This package does not claim a new full GPU run or newly measured benchmark results.

## 8. Publication and licensing

This release is prepared for public sharing but does not select a software license on the authors' behalf. Before publishing, add an appropriate `LICENSE` after confirming rights to redistribute the code and provide the paper citation. The external model and dataset licenses remain their respective providers' terms; check them before redistribution or use. The repository includes code, dependency specifications, reference identity checks and curated historical evidence.

## 9. Export the trained model and benchmark inputs

After training or to preserve the existing paper checkpoint, follow [`matched_quantization/README.md`](../matched_quantization/README.md) and [repository README](../../README.md). Do not commit raw WAV files, local logs, model weights, manifests containing recording identifiers, or authentication material to the code repository. Review licenses and metadata first.

For local inference, obtain the compact export and frozen input bundles as described above; the pinned original teacher can also be downloaded with `matched_quantization/download_teacher.py`. To export completed result summaries without raw predictions, use `python export_aggregates.py --source <completed-results-directory> --out <new-reviewed-output-directory>`. Review labels manually; the script rejects unrecognized nonnumeric text and removes identifying columns. [repository README](../../README.md) explains the complete archival workflow.
