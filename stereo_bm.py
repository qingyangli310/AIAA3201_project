"""Middlebury trainingQ 的 StereoBM 基线，在项目根目录运行。

单场景：python stereo_bm.py --scene Adirondack
全部场景：python stereo_bm.py --all
输出固定保存到 outputs/stereo_bm/，与 SGBM 的 outputs/stereo/ 分开。
"""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from stereo_baseline import (
    disparity_to_depth,
    evaluate_disparity,
    load_scene,
    save_visuals,
    valid_prediction,
)


# 调参只需修改这里。所有场景共用同一套参数，不根据 GT 调参。
# numDisparities 单独由各场景的 calib.txt 决定，与 SGBM 完全一致。
BM_PARAMETERS = {
    "blockSize": 15,                 # 匹配窗口，必须是 5～255 之间的奇数。
    "minDisparity": 0,              # 保持为 0，以复用原来的有效像素定义。
    "preFilterType": cv2.STEREO_BM_PREFILTER_XSOBEL,
    "preFilterSize": 9,             # 仅 NORMALIZED_RESPONSE 预滤波使用该窗口。
    "preFilterCap": 31,
    "textureThreshold": 10,         # 过滤纹理不足的匹配。
    "uniquenessRatio": 5,
    "speckleWindowSize": 50,
    "speckleRange": 2,
    "disp12MaxDiff": 1,
}
OUTPUT_ROOT = Path("outputs/stereo_bm_f1")


def create_bm_matcher(ndisp):
    """根据 Q 分辨率标定设置搜索范围，并返回实际使用的参数。"""
    parameters = dict(BM_PARAMETERS)
    parameters["numDisparities"] = ((ndisp + 15) // 16) * 16
    if parameters["minDisparity"] != 0:
        raise ValueError("Keep minDisparity=0 to use the shared evaluation rules")
    block_size = parameters["blockSize"]
    if not 5 <= block_size <= 255 or block_size % 2 == 0:
        raise ValueError("BM blockSize must be an odd number between 5 and 255")

    matcher = cv2.StereoBM_create(
        numDisparities=parameters["numDisparities"], blockSize=block_size)
    matcher.setMinDisparity(parameters["minDisparity"])
    matcher.setPreFilterType(parameters["preFilterType"])
    matcher.setPreFilterSize(parameters["preFilterSize"])
    matcher.setPreFilterCap(parameters["preFilterCap"])
    matcher.setTextureThreshold(parameters["textureThreshold"])
    matcher.setUniquenessRatio(parameters["uniquenessRatio"])
    matcher.setSpeckleWindowSize(parameters["speckleWindowSize"])
    matcher.setSpeckleRange(parameters["speckleRange"])
    matcher.setDisp12MaxDiff(parameters["disp12MaxDiff"])
    return matcher, parameters


def run_scene(folder):
    # load_scene 内部复用原有 PFM 读取、calibration 解析与尺寸检查。
    left, right, gt, calib = load_scene(folder)
    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    matcher, parameters = create_bm_matcher(calib["ndisp"])

    # 与 SGBM 相同：预热一次，只计时第二次 compute，不含读取和可视化。
    matcher.compute(left_gray, right_gray)
    start = time.perf_counter()
    raw = matcher.compute(left_gray, right_gray)
    inference_ms = (time.perf_counter() - start) * 1000

    # BM 同样输出放大 16 倍的固定点视差；-1 无效，合法的 0 视差保留。
    prediction = raw.astype(np.float32) / 16.0
    prediction[~valid_prediction(prediction)] = np.nan
    depth = disparity_to_depth(prediction, calib["focal"], calib["baseline_mm"], calib["doffs"])
    metrics = dict(scene=folder.name, **evaluate_disparity(prediction, gt),
                   inference_ms=inference_ms)

    output = OUTPUT_ROOT / folder.name
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "disparity_px.npy", prediction)
    np.save(output / "depth_m.npy", depth)
    display_ranges = save_visuals(output, left, prediction, gt, depth, metrics,
                                  disparity_title="BM disparity")
    metadata = dict(
        method="StereoBM", metrics=metrics, parameters=parameters, calibration=calib,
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
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scene", default="Adirondack")
    group.add_argument("--all", action="store_true", help="Run all 15 trainingQ scenes")
    args = parser.parse_args()
    if not args.data_root.is_dir():
        parser.error(f"Missing data root: {args.data_root}")
    folders = sorted(p for p in args.data_root.iterdir() if p.is_dir())
    if args.all:
        if len(folders) != 15:
            parser.error(f"Expected 15 training scenes, found {len(folders)}")
        selected = folders
    else:
        # 只接受当前数据目录下的场景名，也防止输出路径意外跳出 BM 目录。
        selected = [p for p in folders if p.name == args.scene]
        if not selected:
            parser.error(f"Unknown scene: {args.scene}")

    results = []
    for folder in selected:
        result = run_scene(folder)
        results.append(result)
        print(json.dumps(result, allow_nan=False))

    # 与 SGBM 完全相同的列名与列顺序；单场景重跑不会覆盖全量 CSV。
    filename = "metrics_all.csv" if args.all else f"metrics_{args.scene}.csv"
    with (OUTPUT_ROOT / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved results to {OUTPUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()
