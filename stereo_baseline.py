"""Middlebury Q-resolution SGBM exercise; run from the project directory."""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np


def read_pfm(path):
    """Read Middlebury grayscale disparity in pixels, retaining inf for unknowns.

    Header scale sign selects endianness; magnitude does NOT rescale disparity.
    This follows stereo readers such as RAFT-Stereo/IGEV, not an RGB image loader.
    """
    with Path(path).open("rb") as stream:
        def header_line():
            while True:
                line = stream.readline()
                if not line:
                    raise ValueError(f"Incomplete PFM header: {path}")
                line = line.split(b"#", 1)[0].strip()
                if line:
                    return line

        if header_line() != b"Pf":
            raise ValueError(f"Expected single-channel PFM: {path}")
        width, height = map(int, header_line().split())
        scale = float(header_line())
        if width <= 0 or height <= 0 or not np.isfinite(scale) or scale == 0:
            raise ValueError(f"Invalid PFM header: {path}")
        data = np.frombuffer(stream.read(), dtype="<f4" if scale < 0 else ">f4")
        if data.size != width * height:
            raise ValueError(f"PFM payload size mismatch: {path}")
        return np.flipud(data.reshape(height, width)).astype(np.float32, copy=True)


def read_calibration(path):
    fields = dict(line.split("=", 1) for line in Path(path).read_text().splitlines()
                  if "=" in line)
    cam0 = np.fromstring(fields["cam0"].strip("[]").replace(";", " "), sep=" ")
    if cam0.size != 9:
        raise ValueError(f"Invalid camera matrix: {path}")
    return dict(focal=float(cam0[0]), baseline_mm=float(fields["baseline"]),
                doffs=float(fields["doffs"]), width=int(fields["width"]),
                height=int(fields["height"]), ndisp=int(fields["ndisp"]))


def valid_prediction(disparity):
    # For our fixed minDisparity=0, -1 is OpenCV's invalid value. Zero is valid.
    return np.isfinite(disparity) & (disparity >= 0)


def disparity_to_depth(disparity, focal, baseline_mm, doffs):
    denominator = disparity + doffs
    valid = valid_prediction(disparity) & (denominator > 0)
    depth = np.full(disparity.shape, np.nan, dtype=np.float32)
    depth[valid] = focal * baseline_mm / (1000.0 * denominator[valid])
    return depth


def evaluate_disparity(prediction, gt):
    if prediction.shape != gt.shape:
        raise ValueError("Prediction and GT shapes must match")
    gt_valid = np.isfinite(gt) & (gt > 0)
    common = gt_valid & valid_prediction(prediction)
    count_gt = int(gt_valid.sum())
    count_common = int(common.sum())
    mae = float(np.abs(prediction[common] - gt[common]).mean(dtype=np.float64)) \
        if count_common else None
    return dict(mae_px=mae, valid_ratio=count_common / count_gt if count_gt else None,
                gt_valid_pixels=count_gt, evaluated_pixels=count_common)


def load_scene(folder):
    required = ("im0.png", "im1.png", "calib.txt", "disp0GT.pfm", "mask0nocc.png")
    for name in required:
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    calib = read_calibration(folder / "calib.txt")
    left = cv2.imread(str(folder / "im0.png"))
    right = cv2.imread(str(folder / "im1.png"))
    gt = read_pfm(folder / "disp0GT.pfm")
    mask = cv2.imread(str(folder / "mask0nocc.png"), cv2.IMREAD_GRAYSCALE)
    shape = (calib["height"], calib["width"])
    if any(im is None or im.shape[:2] != shape for im in (left, right, gt, mask)):
        raise ValueError(f"Image/GT/calibration dimensions disagree: {folder}")
    if not (np.isfinite(gt) & (gt > 0)).any():
        raise ValueError(f"No valid positive ground truth: {folder}")
    return left, right, gt, calib


def colorize(values, valid, lower, upper, palette=cv2.COLORMAP_TURBO):
    scaled = np.zeros(values.shape, dtype=np.uint8)
    scaled[valid] = np.round(np.clip((values[valid] - lower) / max(upper - lower, 1e-6),
                                   0, 1) * 255).astype(np.uint8)
    image = cv2.applyColorMap(scaled, palette)
    image[~valid] = 0
    return image


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to write {path}")


def save_visuals(output, left, prediction, gt, depth, metrics, disparity_title="SGBM disparity"):
    valid = valid_prediction(prediction)
    gt_valid = np.isfinite(gt) & (gt > 0)
    common = valid & gt_valid
    # Shared GT/prediction display scale only; NEVER change numerical predictions.
    disp_lo, disp_hi = float(gt[gt_valid].min()), float(gt[gt_valid].max())
    pred_color = colorize(prediction, valid, disp_lo, disp_hi)
    gt_color = colorize(gt, gt_valid, disp_lo, disp_hi)
    depth_valid = np.isfinite(depth)
    depth_hi = float(np.percentile(depth[depth_valid], 99)) if depth_valid.any() else 1.0
    depth_color = colorize(depth, depth_valid, 0, depth_hi)
    error = np.full(gt.shape, np.nan, dtype=np.float32)
    error[common] = np.abs(prediction[common] - gt[common])
    error_color = colorize(error, common, 0, 5, cv2.COLORMAP_INFERNO)
    invalid_image = (~valid).astype(np.uint8) * 255
    for name, im in [("disparity.png", pred_color), ("gt_disparity.png", gt_color),
                     ("depth_m.png", depth_color), ("invalid_mask.png", invalid_image),
                     ("error_px.png", error_color)]:
        save_image(output / name, im)

    def panel(im, title, caption):
        width = 540
        height = round(im.shape[0] * width / im.shape[1])
        canvas = np.full((height + 64, width, 3), 245, dtype=np.uint8)
        canvas[64:] = cv2.resize(im, (width, height), interpolation=cv2.INTER_NEAREST)
        cv2.putText(canvas, title, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(canvas, caption, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (50, 50, 50), 1, cv2.LINE_AA)
        return canvas

    scale = f"Shared scale: {disp_lo:.1f} to {disp_hi:.1f} px; black = invalid"
    panels = [panel(left, "Left RGB", "Source: Middlebury trainingQ / " + output.name),
              panel(gt_color, "Ground-truth disparity", scale),
              panel(pred_color, disparity_title, scale),
              panel(cv2.cvtColor(invalid_image, cv2.COLOR_GRAY2BGR), "Invalid predictions",
                    f"White = invalid; GT-region coverage: {metrics['valid_ratio']:.2%}"),
              panel(depth_color, "Metric depth", f"Display: 0 to {depth_hi:.2f} m (p99); black = invalid"),
              panel(error_color, "Absolute disparity error", "Display: 0 to 5 px (clipped); black = not evaluated")]
    preview = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
    save_image(output / "preview.png", preview)
    return dict(disparity_px=[disp_lo, disp_hi], depth_m=[0, depth_hi], error_px=[0, 5])


def run_scene(folder, output_root):
    left, right, gt, calib = load_scene(folder)
    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    parameters = dict(minDisparity=0, numDisparities=((calib["ndisp"] + 15) // 16) * 16,
                      blockSize=5, P1=200, P2=800, disp12MaxDiff=1,
                      preFilterCap=31, uniquenessRatio=15, speckleWindowSize=50,
                      speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    matcher = cv2.StereoSGBM_create(**parameters)
    matcher.compute(left_gray, right_gray)  # One untimed warm-up.
    start = time.perf_counter()
    raw = matcher.compute(left_gray, right_gray)
    inference_ms = (time.perf_counter() - start) * 1000
    prediction = raw.astype(np.float32) / 16.0
    prediction[~valid_prediction(prediction)] = np.nan
    depth = disparity_to_depth(prediction, calib["focal"], calib["baseline_mm"], calib["doffs"])
    metrics = dict(scene=folder.name, **evaluate_disparity(prediction, gt),
                   inference_ms=inference_ms)
    output = output_root / folder.name
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "disparity_px.npy", prediction)
    np.save(output / "depth_m.npy", depth)
    display_ranges = save_visuals(output, left, prediction, gt, depth, metrics)
    metadata = dict(metrics=metrics, parameters=parameters, calibration=calib,
                    data_dir=str(folder.resolve()), input_size_hw=list(gt.shape),
                    display_ranges=display_ranges,
                    evaluation="MAE on finite positive GT intersected with finite prediction >= 0; "
                               "coverage denominator is all finite positive GT. No nonocc mask.",
                    timing="One CPU matcher.compute call after one warm-up; excludes I/O/preprocessing. "
                           "Single-run timing, not a statistically robust benchmark.",
                    device="CPU", peak_gpu_memory_mb=None, opencv_threads=cv2.getNumThreads(),
                    precision="OpenCV fixed-point disparity / 16; saved float32",
                    python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__,
                    platform=platform.platform(), processor=platform.processor())
    (output / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("MiddEval3/trainingQ"))
    parser.add_argument("--output", type=Path, default=Path("outputs/stereoSGBM_C"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scene", default="Adirondack")
    group.add_argument("--all", action="store_true", help="Run all 15 trainingQ scenes")
    group.add_argument("--check-data", action="store_true", help="Validate all scenes without inference")
    args = parser.parse_args()
    if not args.data_root.is_dir():
        parser.error(f"Missing data root: {args.data_root}")
    folders = sorted(p for p in args.data_root.iterdir() if p.is_dir())
    if args.check_data or args.all:
        if len(folders) != 15:
            parser.error(f"Expected 15 training scenes, found {len(folders)}")
    if args.check_data:
        for folder in folders:
            _, _, gt, _ = load_scene(folder)
            print(f"OK {folder.name}: {gt.shape[1]} x {gt.shape[0]}")
        print("All 15 training scenes validated.")
        return
    selected = folders if args.all else [args.data_root / args.scene]
    results = []
    for folder in selected:
        result = run_scene(folder, args.output)
        results.append(result)
        print(json.dumps(result, allow_nan=False))
    # Different filenames keep single-scene reruns from overwriting batch metrics.
    filename = "metrics_all.csv" if args.all else f"metrics_{args.scene}.csv"
    with (args.output / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved results to {args.output.resolve()}")


if __name__ == "__main__":
    main()
