# Part 3 Direction B: Global Metric Scale Calibration

Upload `nyu_scale_calibration.py` beside the existing `nyu_data_eval.py` and
`nyu_infer.py`. No changes to model inference or original predictions are needed.
Dependencies: existing NumPy, h5py and SciPy; no PyTorch, CUDA or model weights.

## Fit and validate, then refit all development images

Run from `.` (adjust `--data-dir` if necessary):

```bash
python nyu_scale_calibration.py fit \
  --data-dir ./data/nyu \
  --run-dir ./outputs/nyu_train795_r3_v1 \
  --output ./outputs/nyu_scale_calibration_v1
```

The source directory must contain the completed `nyu_infer.py` `run.json` and
`{zero_based_image_id:04d}/pred_depth_m.npy` for all official 795 development IDs.
The data directory must contain `splits.mat` and `nyu_depth_v2_labeled.mat`.
Choose a new/empty output directory outside the source run and data directories.

The prespecified method minimizes **mean per-image AbsRel** over 61 scales
`0.5, 0.525, ..., 2.0`. Ties prefer the scale nearest 1. This is a grid optimum,
not an exact continuous optimum. The grid includes the baseline `s=1`.
It is fixed before looking at validation results; validation may improve or worsen.
A boundary flag records when the selected scale reaches the grid limits; the script
does not silently expand the range or tune against validation/test results.

1. Sort development IDs, shuffle with NumPy default_rng seed 42, hold out 20%:
   636 fit images and 159 validation images. Optional `--seed` and
   `--validation-fraction` must be decided before viewing results.
2. Select `s_fit` using fitting GT only. Save before/after AbsRel, RMSE in metres,
   and delta1 on the fitting and validation subsets.
3. With the method fixed, refit `s_final` on all 795 development images. Combining
   the fit/validation objective sums is mathematically the same full-set grid fit;
   it avoids recomputing the fitting-image grid. Only one image is loaded at a time.

Outputs:

- `validation_summary.json`, `holdout_per_image.csv`: fit-only scale and honest
  internal development holdout comparison.
- `scale_calibration.json`: **final** `scale`, holdout scale/results, exact split IDs,
  search definition, inference configuration and protocol.
- `scale_search.csv`: fit-subset and full-development objective values.
- `development_refit_per_image.csv`: final-scale development scores (in-sample).
- `analysis_run.json`: source, status and source manifest hash.

All objectives and reported metrics call the existing `evaluate_depth` directly:
multiply the raw prediction by the single global scale, then clip to `[0.001,10]`;
crop `[45:471,41:601]`; use finite GT with `0.001 < z < 10`. Compute metrics per
image and average images equally, including RMSE (not square root of pooled MSE).
No per-image alignment, pixel-count weighting, GT resizing, or prediction-based
pixel exclusion is introduced. NaN/Inf predictions cause failure. No `.npy` is written.

## Later: fixed-scale evaluation on all 654 official test predictions

After a completed test inference run exists, execute:

```bash
python nyu_scale_calibration.py evaluate-test \
  --data-dir ./data/nyu \
  --run-dir ./outputs/nyu_test654_r3_v1 \
  --calibration ./outputs/nyu_scale_calibration_v1/scale_calibration.json \
  --output ./outputs/nyu_test654_scaled_v1
```

This command does not infer or fit. It checks all 654 official test IDs and checks
the model identifier/path, model commit, resolution level and precision against
the calibration run. Keep the same checkpoint and inference settings when producing
test predictions. It reads `s_final` before opening GT and saves `test_summary.json`,
`test_per_image.csv`, and `analysis_run.json`. Test GT is used only for final metrics;
never use test results to choose scales, checkpoints, or other settings.

## Small local checks (no real dataset or model required)

```bash
python -m unittest discover -s tests -p 'test_nyu*.py'
python nyu_scale_calibration.py --help
```

The synthetic workflow test mocks official split loading and GT access with seven
small samples; real CLI runs always require the full official splits.
