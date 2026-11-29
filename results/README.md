# Saved experiment evidence

These are measured baseline results, not final project completion claims.

- `middlebury/`: original per-scene CSV files and per-scene parameter/environment records from existing parameter experiments. Preview images are included for three scenes of two saved runs (`stereoSGBM_C`, `stereo_bm_f1`). They are illustrative scenes, not a completed failure taxonomy. Configurations are not all identical to current source constants; use each run's `parameters` to reproduce historical settings. The current SGBM code uses P1=200, P2=800 and uniquenessRatio=15, matching the saved `stereoSGBM_B` parameters, even though its default output directory is named `stereoSGBM_C`. No setting is declared the final best method.
- `nyu/`: complete metadata and per-image metrics for 1, 20, 100 and 795 development images. The first three saved previews from the 795-image run illustrate outputs; they are not selected as best or worst cases.
- Local machine/server prefixes in JSON metadata were replaced with `.`. Numeric metrics and parameters are unchanged. Original full predictions are retained separately and are not bundled here.
- Metrics are averaged equally per scene/image. Stereo MAE must be considered alongside valid fraction, since configurations can evaluate different prediction-valid pixels. Different NYU sample sets cannot establish a model improvement.
- No full development calibration or 654-image test result is included. Small synthetic/postprocessing checks are not published as experimental evidence.

Re-run inference to regenerate floating-point predictions before running calibration. Metrics-only files in this directory are not inference run directories for calibration.
