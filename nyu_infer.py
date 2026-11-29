"""UniDepthV2 RGB-only 推理与课程 NYU 评估。默认不使用测试集调参。"""
import argparse
import csv
import importlib.metadata
import json
import platform
import subprocess
import time
from pathlib import Path

from nyu_data_eval import (check_data, evaluate_depth, load_splits, read_sample,
                           save_preview, summarize)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/nyu"))
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--limit", type=int, default=1, help="0 = entire split")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", default="lpiccinelli/unidepth-v2-vits14",
                        help="Hugging Face model ID or downloaded checkpoint folder")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--resolution-level", type=int, default=9, choices=range(10))
    parser.add_argument("--visualize", type=int, default=3, help="Preview first N images")
    args = parser.parse_args()
    if args.check_data:
        print(check_data(args.data_dir))
        return
    if args.limit < 0 or args.visualize < 0:
        parser.error("limit and visualize must be nonnegative")
    ids = load_splits(args.data_dir)[args.split]
    if args.limit > len(ids):
        parser.error("limit exceeds split size")
    ids = ids[:args.limit] if args.limit else ids
    if args.output is None:
        parser.error("Specify a NEW --output folder for each experiment")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output folder is not empty; choose a new folder to preserve results")

    # 延迟导入：--check-data 及纯指标单测无需安装模型或 PyTorch。
    import h5py
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from unidepth.models import UniDepthV2

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check your GPU session and PyTorch installation.")
    model = UniDepthV2.from_pretrained(args.model).to(args.device).eval()
    # 固定输入分辨率策略，所有初评批次和后续比较保持一致。
    model.resolution_level = args.resolution_level
    actual_input = {}

    def capture_input(module, inputs):
        actual_input["shape"] = list(inputs[0].shape)
        actual_input["dtype"] = str(inputs[0].dtype)

    hook = model.pixel_encoder.register_forward_pre_hook(capture_input)
    args.output.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in ("torch", "torchvision", "numpy", "h5py", "huggingface-hub", "xformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    import inspect
    source = Path(inspect.getfile(UniDepthV2)).resolve()
    try:
        commit = subprocess.check_output(["git", "-C", str(source.parent), "rev-parse", "HEAD"],
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    config = dict(status="running", split=args.split, image_ids=ids.tolist(),
                  selection="Prefix of official split order; no random sampling",
                  model=args.model, model_source=str(source), model_commit=commit,
                  resolution_level=args.resolution_level, versions=versions,
                  python=platform.python_version(), device=args.device,
                  gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                  cuda_build=torch.version.cuda, input_rgb_hw=[480, 640],
                  precision="Official infer() normalization and autocast defaults; saved float32",
                  protocol="Resize to 480x640, crop [45:471,41:601], finite GT 0.001<z<10; "
                           "clip prediction to [0.001,10]; no scale alignment; equal image means",
                  timing="infer() including official preprocessing/postprocessing, excluding disk I/O "
                         "and input transfer; CUDA synchronized; one warmup",
                  weights_note="Archive downloaded checkpoint and environment.txt with results")
    write_json(args.output / "run.json", config)
    rows = []
    try:
        with h5py.File(args.data_dir / "nyu_depth_v2_labeled.mat", "r") as dataset, \
                (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = None
            for position, image_id in enumerate(ids):
                rgb, gt = read_sample(dataset, int(image_id))
                tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(args.device)
                # 输入保持 uint8 0..255。只传 RGB，GT 不进入模型。
                with torch.inference_mode():
                    if position == 0:
                        warmup = model.infer(tensor)
                        del warmup
                    if args.device == "cuda":
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    result = model.infer(tensor)
                    if args.device == "cuda":
                        torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - start) * 1000
                    peak = (torch.cuda.max_memory_allocated() / 1024 ** 2
                            if args.device == "cuda" else None)
                    depth = result["depth"].float()
                    raw_depth_shape = list(depth.shape)
                    if depth.shape != (1, 1, 480, 640):
                        if depth.ndim != 4 or depth.shape[:2] != (1, 1):
                            raise ValueError(f"Unexpected model depth shape: {depth.shape}")
                        depth = F.interpolate(depth, size=(480, 640), mode="bilinear",
                                              align_corners=False)
                    pred = depth[0, 0].cpu().numpy().copy()
                    del result, depth
                sample_dir = args.output / f"{int(image_id):04d}"
                sample_dir.mkdir()
                # 在评估前保存诊断，即使预测包含 NaN/Inf 也能定位问题。
                np.save(sample_dir / "pred_depth_m.npy", pred)
                finite = np.isfinite(pred)
                finite_values = pred[finite]
                stats = dict(raw_depth_shape=raw_depth_shape, saved_shape=list(pred.shape),
                             dtype=str(pred.dtype), units="m",
                             nan_count=int(np.isnan(pred).sum()),
                             inf_count=int(np.isinf(pred).sum()),
                             nonpositive_count=int((finite & (pred <= 0)).sum()),
                             min_m=float(finite_values.min()) if finite_values.size else None,
                             max_m=float(finite_values.max()) if finite_values.size else None,
                             mean_m=float(finite_values.mean()) if finite_values.size else None)
                write_json(sample_dir / "depth_stats.json", stats)
                print(f"Depth diagnostics: {json.dumps(stats)}", flush=True)
                row = dict(image_id=int(image_id), **evaluate_depth(pred, gt),
                           inference_ms=elapsed, peak_gpu_allocated_mb=peak,
                           model_input_h=actual_input["shape"][-2],
                           model_input_w=actual_input["shape"][-1])
                if position < args.visualize:
                    Image.fromarray(rgb).save(sample_dir / "rgb.png")
                    np.save(sample_dir / "gt_depth_m.npy", gt)
                    save_preview(sample_dir / "preview.png", rgb, gt, pred)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                print(f"[{position+1}/{len(ids)}] id={image_id} AbsRel={row['abs_rel']:.4f} "
                      f"RMSE={row['rmse_m']:.4f} delta1={row['delta1']:.4f}", flush=True)
        summary = dict(count=len(rows), split=args.split, **summarize(rows),
                       peak_gpu_allocated_mb=max(r["peak_gpu_allocated_mb"] for r in rows)
                       if args.device == "cuda" else None,
                       final_test_result=args.split == "test" and len(rows) == 654)
        write_json(args.output / "summary.json", summary)
        config["status"] = "complete"
        print(json.dumps(summary, indent=2))
    except BaseException as error:
        config["status"] = "failed"
        config["error"] = str(error)
        raise
    finally:
        hook.remove()
        config["completed_images"] = len(rows)
        config["encoder_input"] = actual_input
        write_json(args.output / "run.json", config)


if __name__ == "__main__":
    main()
