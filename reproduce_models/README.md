# Reproduce the models and evaluations

Original training code and portable Slurm launcher, with the eight reported sparsity budgets, pinned original teacher, and the paper's thirteen-model FLEURS registry. No exploratory experiments are included as training targets.

```bash
cp config.example.sh config.local.sh
# Edit local cluster, storage, dataset revision and resource settings.
bash setup.sh
source env.sh
```

Follow [the training guide](docs/training.md) to download the teacher, prepare WAXAL, freeze FLEURS, audit the data, and train/evaluate the reported models. After setup, use a fresh output location:

```bash
RUN=prune50_repro GPUS=4 ACCUM=4 SPARSITY=.5 bash run.sh prune
# Separate one-GPU sweep jobs, not a job array:
bash submit_sweep.sh
bash submit_sweep.sh --submit
```

Set the dataset revisions and confirm source hashes before training. All runs use a 50,000-step horizon and 10,000-step budget ramp. Use the [matched quantization guide](matched_quantization/README.md) on Apple Silicon to reproduce FP32, FP16, INT8, INT4, CPU comparisons and profiling. Set ARTIFACT_ROOT to external local storage; no model weights or audio are tracked here. See the [publication links](../README.md#publication-links) for the planned Hugging Face release.

Historical evidence lives in `../reproduce_figures/data/`. Recreate the numerical figures using `../reproduce_figures/reproduce.sh` without running inference. Never overwrite the original archival runs when reproducing.

See [licensing and upstream notices](../NOTICE.md) before redistributing code or trained outputs.
