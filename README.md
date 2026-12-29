# Towards Efficient On-Device Amharic ASR

**Beniam Kumela · 2026**

## Research Resources

- [Research paper (Preprints.org)](https://doi.org/10.20944/preprints202612.3002.v1)
- [Pretrained models on Hugging Face](https://huggingface.co/beniam1/amharic-asr-303m)

![Graphical abstract from the manuscript](assets/amharic_asr_toc.png)

*The speed and accuracy change in the graphical abstract refer to the matched WAXAL validation benchmark below, not the held-out FLEURS test set.*

This repository provides the reproducibility code and numerical evidence for structured pruning, layer-wise knowledge distillation and post-training quantization of a monolingual Amharic W2v-BERT ASR model. The model is reduced from 606.10M to 303.05M parameters while retaining the encoder depth and residual width. This work evaluates complete-utterance CTC recognition, not streaming ASR.

## Main results

Held-out test-set normalized word error rate (nWER):

| Model | Parameters | WAXAL nWER | FLEURS nWER |
| --- | ---: | ---: | ---: |
| Original | 606.10M | 25.35% | 19.02% |
| Compact | 303.05M | 25.79% | 21.50% |

Deployment benchmark on a fixed 200-utterance WAXAL **validation** subset:

| Configuration | nWER (%) | nCER (%) | RTF (mean ± SD) | Speedup | Size (MB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 606M CPU FP32 | 19.765 | 6.896 | 0.08818 ± 0.00056 | 1.00× | 2424.5 | 5417.6 |
| 303M CPU FP32 | 20.315 | 7.456 | 0.05373 ± 0.00015 | 1.64× | 1212.5 | 4816.7 |
| 303M MLX FP32 | 20.315 | 7.456 | 0.01630 ± 0.00030 | 5.41× | 1213.7 | 1556.0 |
| 303M MLX FP16 | 20.315 | 7.460 | 0.01270 ± 0.00030 | 6.94× | 608.2 | 963.6 |
| 303M MLX INT8 | 20.391 | 7.479 | 0.01335 ± 0.00007 | 6.61× | 325.2 | 669.7 |
| 303M MLX INT4 | 20.694 | 7.605 | 0.01332 ± 0.00007 | 6.62× | 173.7 | 524.5 |

Hardware: MacBook Pro with Apple M4 (10-core CPU, 10-core GPU, 16 GB unified memory). Three independent runs per configuration; CPU baselines use four threads. RTF measures forward-pass inference time divided by audio duration; speedup is relative to the original CPU FP32 model. Storage and peak process RSS are decimal MB. INT8 and INT4 use matched weight coverage; they are not integer-only inference. These results are not mobile-device or streaming benchmarks.

The INT4 configuration reduces storage by 92.8% and peak RSS by 90.3%, with a 0.93 percentage-point increase in nWER on the validation subset. FP16 gives the lowest measured RTF. The 50% pruning point is an observed deployment trade-off, not a universal optimum.

## Repository structure

- [reproduce_models/](reproduce_models/README.md): training, 10–80% sparsity sweep, WAXAL/FLEURS evaluation, MLX conversion, matched quantization, profiling and portable Slurm scripts.
- [reproduce_figures/](reproduce_figures/README.md): historical numerical data, training logs, architecture plans, plotting code, regenerated figures and exact reference renders.

Model binaries, raw recordings, raw per-utterance predictions, manuscript sources and exploratory experiments are not included. The graphical abstract above is included as a standalone illustration. Models and datasets are external. The historical selected 50% checkpoint is step 28,000.

## Reproduce the figures

No GPU, audio, model downloads or inference are required.

```bash
cd reproduce_figures
python3.11 -m venv .venv-plot
.venv-plot/bin/python -m pip install -r scripts/requirements-plot.txt
bash reproduce.sh
```

See the [figure guide](reproduce_figures/README.md) for inputs and reference renders.

## Reproduce the models

```bash
cd reproduce_models
cp config.example.sh config.local.sh
# Set your own storage, dataset revisions and cluster resource settings.
bash setup.sh
source env.sh
```

Follow the [training guide](reproduce_models/docs/training.md), the [FLEURS evaluation guide](reproduce_models/fleurs/README.md) and the [matched MLX quantization guide](reproduce_models/matched_quantization/README.md). Use new output locations and do not overwrite historical evidence. Refer to the archived run-specific settings for exact experimental reproduction.

## Pretrained models

The companion [Hugging Face model repository](https://huggingface.co/beniam1/amharic-asr-303m)
contains the structurally pruned 303.05M-parameter PyTorch
FP32 checkpoint and four matched MLX variants: FP32, FP16,
INT8 and INT4.

Model binaries are not distributed in this GitHub repository.

## Citation

If you use this repository in your research, please cite:

```bibtex
@misc{kumela2026efficientamharicasr,
  author    = {Kumela, Beniam},
  title     = {Towards Efficient On-Device Amharic ASR},
  year      = {2026},
  publisher = {Preprints.org},
  doi       = {10.20944/preprints202612.3002.v1},
  url       = {https://doi.org/10.20944/preprints202612.3002.v1},
  note      = {Preprint}
}
```

## Licensing

All original contributions by Beniam Kumela,
including training, pruning, inference and evaluation code,
plotting scripts, model-weight contributions, numerical
results, figures and documentation, are licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Third-party materials retain their respective upstream
licenses. See [NOTICE.md](NOTICE.md) for attribution.
