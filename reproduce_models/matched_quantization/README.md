# Matched-coverage MLX quantization experiment

Standalone revision of the archived Apple inference code. Uses the exact same compact checkpoint, original teacher baseline, WAXAL validation200, and existing full test bundles. No retraining. Keep the original experiments unchanged. INT8 and INT4 now share the historical Q4_ALL_WEIGHT eligibility rules, padding and groups. Layer norm weights/bias and arithmetic remain FP32 in all modes. Other unquantized weights and biases are FP16 in F16/Q8/Q4. Both integer formats use FP16 activations and scales/offsets, packed affine matmuls, and unpack storage-only convolution weights to FP16 at load. These are not integer-only inference configurations.

## Setup on Apple Silicon

From this directory, set ARTIFACT_ROOT to an external private model/data directory. Run `bash install.sh` in it to use the pinned MLX 0.32.5 environment, or link an existing compatible `.venv` from the original Apple project. `cp config.example.sh config.local.sh` and edit paths to the actual compact checkpoint, teacher, validation200, and test bundles. Use a **new** MODELS path (default `models/mlx_matched`). Do not reuse the original packed model directory. All four models must be freshly converted from the same FP32 source. Converter refuses overwriting completed models. After partial failure, manually inspect and remove only the incomplete model folder or choose another fresh MODELS directory.

```bash
bash install.sh
cp config.example.sh config.local.sh
# edit config.local.sh as needed, then use a Bash shell:
source env.sh
"$PYTHON" test_quant_policy.py
"$PYTHON" test_matched_mlx.py
bash bench.sh parity
bash bench.sh quantize
"$PYTHON" audit_coverage.py "$MODELS"
bash bench.sh final repeat --dataset waxal --data "$VAL_DATA" --out results/matched_repeat200 --repeats 3
"$PYTHON" plot_deployment.py results/matched_repeat200/summary.csv --out results/matched_repeat200/figures
```

`coverage_audit.json` records exactly how many original parameter elements are packed, storage-only, and floating point. The audit compares source/architecture hashes, tensor names, original shapes, group sizes, storage-only flags and precision inventory for all four formats. Benchmark suite verifies model files against their recorded hashes, runs each mode in a fresh process and rotates ordering. Keep machine plugged in, avoid other workloads, use four CPU threads and fast attention. `--resume` only resumes the same benchmark protocol, not conversion. Summary files include all six modes, including original and compact CPU FP32. Per-tensor metadata increases file size slightly; report measured sizes under the new format rather than copying the old values. Historical measured results are preserved in `../../reproduce_figures/data/evidence/reviewed/matched_repeat200/`; these commands generate new measurements.

Once validation results are satisfactory, optional held-out test runs (all modes):

```bash
bash bench.sh final test --dataset fleurs --data "$TEST_ROOT/fleurs_test" --out results/matched_fleurs
bash bench.sh final test --dataset waxal --data "$TEST_ROOT/waxal_test" --out results/matched_waxal
```

If only the precision comparison is needed, append `--modes F32 F16 Q8_ALL_WEIGHT Q4_ALL_WEIGHT`. Use all six modes for a fresh manuscript deployment table including the original CPU comparison.

## Validation

The archived deployment benchmark used a MacBook Pro with Apple M4 (10-core CPU, 10-core GPU, 16 GB unified memory). Refer to the preserved benchmark protocol, summaries and coverage audit for historical results. A fresh reproduction requires target-hardware parity, conversion and coverage checks; timing may vary.

## Computational profiling

Use the exact original protocol settings in `../../reproduce_figures/data/evidence/reviewed/profile_q4/protocol.json` if available. The archived standard command is:

```bash
bash bench.sh profile --natural-n 40 --prefix-n 5 --repeats 3 --out results/profile_q4
```

Use a fresh output directory and compare with the preserved numeric results; measured timings can vary.
