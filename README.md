# AIAA3201_project

The [Verification research data](verification/README.md) directory contains the
frozen high-quality 6×6 path-verification development and exploratory training
sets, their construction code, and the best completed local evaluation record.

# Monocular Metric Depth Estimation and Video Consistency

AIAA 3201 course project: stereo geometry on Middlebury and RGB-only metric depth on NYU Depth V2. This repository currently contains member A's static-depth implementation and measured development baselines. Team video code and application outputs have not yet been integrated.

## Current status

- StereoBM and StereoSGBM: single-scene and 15-scene runs, disparity-to-metre conversion, MAE and valid fraction, parameter experiments and visualizations completed.
- UniDepthV2 ViT-S: smoke test and 20/100/795-image development evaluations completed.
- Global scale calibration: implementation and small tests available; full experiment results are pending.
- Official 654-image test evaluation, final failure analysis, team video/application and final report are pending.

The 795-image development run measured AbsRel **0.120863**, mean per-image RMSE **0.436392 m**, delta1 **0.882587** and mean inference time **28.46 ms/image**. These are **not final test scores**. See [saved evidence](results/README.md).

## Files

- `stereo_baseline.py`, `stereo_bm.py`: stereo inference and evaluation.
- `nyu_loader_check.py`, `nyu_data_eval.py`: dataset loading, course evaluator and previews.
- `nyu_infer.py`: RGB-only UniDepthV2 inference, raw metric predictions, metadata and metrics.
- `nyu_postprocess.py`: failure ranking/preview generation and earlier subset calibration utility.
- `nyu_scale_calibration.py`: full 795-image calibration workflow and fixed-scale official test evaluation. Use this script for the main calibration experiment.
- `tests/`: small correctness and workflow tests; no GPU inference is required.

## Environment

For stereo, NYU data handling, evaluation and small tests:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Model inference additionally needs a compatible GPU PyTorch environment and the official UniDepth package. The recorded server used Python 3.10.12, PyTorch 2.5.1+cu124, torchvision 0.20.1+cu124, xformers 0.0.28.post3 and an RTX 3080. See [server setup](docs/SERVER_NYU.md), [constraints](constraints_nyu.txt), [full environment snapshot](docs/environment-server.txt) and [model source commit](docs/unidepth_commit.txt). The full snapshot includes host packages; it is provenance, not a portable pip requirements file. No model training is required.

## Data and weights (download separately)

- [Middlebury Stereo v3](https://vision.middlebury.edu/stereo/submit3/): quarter-resolution training inputs and left ground truth. Put the 15 scene folders under `MiddEval3/trainingQ/`, each with `im0.png`, `im1.png`, `calib.txt`, `disp0GT.pfm` and `mask0nocc.png`.
- [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html): put `nyu_depth_v2_labeled.mat` and `splits.mat` under `data/nyu/`. Use filled `depths`, not `rawDepths`; MATLAB split IDs are converted to zero-based Python indices.
- [UniDepthV2 ViT-S weights](https://huggingface.co/lpiccinelli/unidepth-v2-vits14): download the complete checkpoint directory to `weights/unidepth-v2-vits14/`.

Dataset and weight licenses remain with their providers. This repository does not bundle datasets, weights, virtual environments, or the upstream model source.

## Stereo experiments

```bash
python stereo_baseline.py --check-data
python stereo_baseline.py --scene Adirondack --output outputs/stereo_single
python stereo_baseline.py --all --output outputs/stereo_sgbm_current
python stereo_bm.py --all
```

The BM script currently writes to `outputs/stereo_bm_f1` (see `OUTPUT_ROOT` and `BM_PARAMETERS`); historical settings are saved in result JSONs. Current SGBM parameters match saved `stereoSGBM_B`, not the run named by the script's default output directory (`stereoSGBM_C`); the command above explicitly uses a fresh directory. Stereo reruns can overwrite their target output, so use a new output directory or change the BM output constant before rerunning.

OpenCV fixed-point disparity is divided by 16. Metric conversion is `Z_m = focal * baseline_mm / (1000 * (disparity_px + doffs))`. Invalid predictions and nonpositive denominators are excluded. Stereo MAE uses finite positive GT intersected with finite predictions >= 0; valid fraction uses all finite positive GT as its denominator. Legal zero disparity is retained; invalid sentinel values are excluded. Each result saves float arrays, invalid masks, error maps, previews and `run.json`.

## NYU inference and evaluation

Run commands from the repository root. All recorded development runs use **resolution level 3**; the script default is 9, so specify 3 explicitly.

```bash
python nyu_infer.py --check-data
python nyu_infer.py --split train --limit 1 --model weights/unidepth-v2-vits14 --device cuda --resolution-level 3 --output outputs/nyu_smoke_r3_v1
python nyu_infer.py --split train --limit 20 --model weights/unidepth-v2-vits14 --device cuda --resolution-level 3 --output outputs/nyu_train20_r3_v1
python nyu_infer.py --split train --limit 100 --model weights/unidepth-v2-vits14 --device cuda --resolution-level 3 --visualize 10 --output outputs/nyu_train100_r3_v1
python nyu_infer.py --split train --limit 0 --model weights/unidepth-v2-vits14 --device cuda --resolution-level 3 --visualize 10 --output outputs/nyu_train795_r3_v1
```

`--limit 0` means all images in the selected official split. Nonempty NYU output directories are rejected. Raw float32 metre predictions are saved under `{image_id:04d}/pred_depth_m.npy`. GT and GT intrinsics are not passed to the model.

Course protocol: predictions at 480x640, crop `[45:471,41:601]`, finite GT with `0.001 < z < 10` metres, predictions clipped to `[0.001,10]`, no per-image scale alignment. Compute AbsRel, RMSE and delta1 per image and average images equally. Formal evaluation uses all 654 official test images.

Timing includes `infer()` preprocessing/postprocessing with CUDA synchronization and one warmup, but excludes disk I/O and input transfer. Recorded encoder input was 490x658; output was 480x640. Peak GPU memory is PyTorch allocated memory (493.46 MB in the development runs), not total process memory. See each run's precision and environment metadata.

## Improvement and final evaluation (pending experiments)

```bash
python nyu_scale_calibration.py fit --data-dir data/nyu --run-dir outputs/nyu_train795_r3_v1 --output outputs/nyu_scale_calibration_v1
```

This uses existing raw predictions: default 636 fit / 159 internal validation images, seed 42, and a fixed scale grid. It then refits the single final scale on all 795 development images. See [calibration details](docs/NYU_SCALE_CALIBRATION.md). Validation is internal development validation, not independent final testing.

After freezing model settings and the calibration method:

```bash
python nyu_infer.py --split test --limit 0 --model weights/unidepth-v2-vits14 --device cuda --resolution-level 3 --visualize 10 --output outputs/nyu_test654_r3_v1
python nyu_scale_calibration.py evaluate-test --data-dir data/nyu --run-dir outputs/nyu_test654_r3_v1 --calibration outputs/nyu_scale_calibration_v1/scale_calibration.json --output outputs/nyu_test654_scaled_v1
```

Use identical test images and evaluation rules. Never use test GT to select the scale, model or settings. Original predictions are preserved. These commands describe the remaining workflow, not completed results.

Failure analysis of saved development predictions:

```bash
python nyu_postprocess.py failures --run-dir outputs/nyu_train100_r3_v1 --data-dir data/nyu --priority 96 114 91 --top 5 --output outputs/nyu_failure_analysis_v1
```

## References and attribution

- Hirschmueller, *Stereo Processing by Semiglobal Matching and Mutual Information*, TPAMI 2008; [OpenCV StereoSGBM](https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html).
- [Middlebury calibration and data](https://vision.middlebury.edu/stereo/data/scenes2014/).
- Silberman et al., *Indoor Segmentation and Support Inference from RGBD Images*, ECCV 2012; NYU Depth V2.
- Piccinelli et al., *UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler*, 2025; [official source](https://github.com/lpiccinelli-eth/UniDepth).
- [IGEV++ PFM implementation reference](https://github.com/gangweix/IGEV-plusplus/blob/main/core_rt/utils/frame_utils.py).

The final report must also include the course reading-list references and attribution for the team's video models and borrowed components. Team video outputs and a simple depth application will be integrated separately.

## Static report draft

The [report source](docs/static_report/main.tex) and [PDF draft](docs/static_report/AIAA3201_Static_Report_Draft.pdf) contain the completed static experiments and failure analysis. Author details are placeholders; the official NYU test evaluation remains pending.
