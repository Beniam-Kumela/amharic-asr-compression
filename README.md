# Efficient on-device Amharic ASR

A single research repository for the reported structured-pruning, evaluation and matched-coverage quantization experiments.

- [reproduce_models/](reproduce_models/README.md): training, sparsity sweep (10–80%), WAXAL/FLEURS evaluation, Apple Silicon inference and profiling, environment setup and scheduler scripts.
- [reproduce_figures/](reproduce_figures/README.md): original numerical aggregates, training log, validation histories, architecture plans, plotting scripts, regenerated plots and exact reference renders.

No manuscript, graphical abstract, model weight binaries, audio, raw per-utterance predictions or exploratory experiments are included. Models and datasets remain external; future Hugging Face release links can be added after publication. The pinned teacher and training procedure are documented in the model component. To reproduce figures no GPU, audio, model download or inference is needed.

```bash
cd reproduce_figures
python3.11 -m venv .venv-plot
.venv-plot/bin/python -m pip install -r scripts/requirements-plot.txt
bash reproduce.sh
```

The matched deployment protocol records six modes, three repetitions per mode and an Apple M4 with 16 GB unified memory. Model hashes and dependency versions are preserved. The 50% checkpoint is step 28,000. Original numerical results are not replaced by rounded paper values. The archived training log and sweep validation history are sufficient for plotting; additional raw cluster stdout and private recordings/predictions should be kept in a separate archive. Exact reference plot renders are retained because reconstructed styling can differ. The framework illustration is a static asset, not a numerical plot.

Review external model and dataset licenses and add a code license before public release. This repository does not claim that a new training run or new benchmark has been executed. No license is selected on your behalf.
