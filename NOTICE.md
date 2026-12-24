# License scope and upstream acknowledgments

Copyright (c) 2026 Beniam Kumela, for original contributions only.

| Material | Terms |
| --- | --- |
| Original research code in `reproduce_models/`, including training, pruning, evaluation and inference | [PolyForm Noncommercial 1.0.0](LICENSE) |
| Original standalone figure tooling in `reproduce_figures/scripts/` and `reproduce_figures/reproduce.sh` | [MIT](LICENSES/MIT.txt) |
| Original aggregate numerical results in `reproduce_figures/data/`, original generated/reference figures and `assets/amharic_asr_toc.png` | [CC BY 4.0](LICENSES/CC-BY-4.0.txt), only to the extent of rights held by the author |
| Other original documentation | PolyForm for software documentation; CC BY 4.0 for original research illustrations and aggregate results |
| Third-party material and dependencies | Their respective original licenses; excluded from the grants above |
| Future model weights | [Release plan](LICENSES/MODEL-WEIGHTS.md); not distributed here |

The original figure tooling is independently available under MIT even where copies of that same original code appear within the model workflow. The MIT grant does not extend to the research training or inference implementation. PolyForm Noncommercial is source-available rather than OSI open source. Its official terms govern permitted use, including its provisions for noncommercial organizations.

## Upstream sources

- Meta: [W2v-BERT 2.0](https://huggingface.co/facebook/w2v-bert-2.0), model card identifies MIT. Retain the upstream copyright and license notices when redistributing covered material.
- Ethio-ASR Team: [Ethio-ASR-amharic](https://huggingface.co/badrex/Ethio-ASR-amharic), CC BY 4.0. Starting checkpoint for the student/teacher; this work applies structural pruning, distillation and quantization. Cite the original project and retain attribution.
- WAXAL: [google/WaxalNLP](https://huggingface.co/datasets/google/WaxalNLP), Amharic ASR contributed by Digital Umuganda, CC BY-SA 4.0. Dataset contents retain their own license; audio is not redistributed here.
- FLEURS: [google/fleurs](https://huggingface.co/datasets/google/fleurs), external held-out Amharic evaluation corpus; consult its dataset card and license for the exact downloaded revision.
- Other comparison checkpoints: consult the source identifiers and pinned revisions in `reproduce_models/fleurs/registry.json` and the provenance records. No third-party checkpoint weights are bundled.

The code depends on separately installed libraries. Their licenses and required notices remain applicable. Any third-party code, configuration metadata, figures or other material retained in this repository must keep its original notices and terms; this file does not relicense it. The final release should include any additional notices required by actual incorporated third-party files and verify the author's rights (including institutional obligations). No raw audio or per-utterance predictions are intended for public distribution.
