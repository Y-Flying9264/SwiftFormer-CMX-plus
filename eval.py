# -*- coding: utf-8 -*-
r"""
Directory convention (ROOT = the directory containing this script):
  ROOT                         = <directory containing this script>
  weights                      = ROOT/weights
  source code (config/models/engine/utils/...) is also under ROOT
  outputs (logs/images/metrics)= ROOT/eval_logs/<dataset_name>__<ckpt_stem>/
"""

import os
import os.path as osp
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ====== Only change this line: which checkpoint to evaluate (must be under ROOT/weights) ======
CKPT_FILE = "XXXXXX.pth"
# ============================================================================================

# ROOT = the directory containing this script
ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"
CKPT_PATH = WEIGHTS_DIR / CKPT_FILE

# Basic checks
if not CKPT_PATH.is_file():
    raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")

# Ensure project code under ROOT is importable, then chdir to ROOT (many relative paths rely on this).
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

import torch
import torch.nn as nn
from PIL import Image

from config import config
from dataloader.RGBXDataset import RGBXDataset
from dataloader.dataloader import ValPre
from engine.evaluator import Evaluator
from engine.logger import get_logger
from models.builder import EncoderDecoder as segmodel
from utils.metric import compute_score, hist_info
from utils.pyt_utils import ensure_dir, parse_devices
from utils.visualize import print_iou

logger = get_logger()

# Optional FLOPs profiling
try:
    from thop import profile
except Exception:
    profile = None


def _seg_boundary_map(seg, ignore=255):
    seg = np.asarray(seg)
    valid = (seg != ignore)
    segv = seg.copy()
    segv[~valid] = 0

    h, w = segv.shape
    b = np.zeros((h, w), dtype=bool)
    b[:, :-1] |= (segv[:, :-1] != segv[:, 1:]) & valid[:, :-1] & valid[:, 1:]
    b[:-1, :] |= (segv[:-1, :] != segv[1:, :]) & valid[:-1, :] & valid[1:, :]
    return b


def compute_bfscore(pred, gt, ignore=255, tolerance=2):
    pb = _seg_boundary_map(pred, ignore)
    gb = _seg_boundary_map(gt, ignore)

    if tolerance > 0:
        k = 2 * tolerance + 1
        kernel = np.ones((k, k), np.uint8)
        pb_d = cv2.dilate(pb.astype(np.uint8), kernel, 1).astype(bool)
        gb_d = cv2.dilate(gb.astype(np.uint8), kernel, 1).astype(bool)
    else:
        pb_d, gb_d = pb, gb

    n_p, n_g = pb.sum(), gb.sum()
    if n_p == 0 and n_g == 0:
        return 1.0

    tp_p = np.logical_and(pb, gb_d).sum()
    tp_g = np.logical_and(gb, pb_d).sum()
    precision = tp_p / n_p if n_p > 0 else 0.0
    recall = tp_g / n_g if n_g > 0 else 0.0
    return (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


class SegEvaluator(Evaluator):
    def func_per_iteration(self, data, device):
        if not hasattr(self, "total_infer_time"):
            self.total_infer_time = 0.0
            self.num_images = 0
            self.bf_scores = []

        img = data["data"]
        label = data["label"]
        modal_x = data["modal_x"]
        name = data["fn"]

        # Forward-only timing (the parent class also accumulates CUDA event timing)
        self._begin_image()
        t0 = time.time()
        pred = self.sliding_eval_rgbX(
            img,
            modal_x,
            config.eval_crop_size,
            config.eval_stride_rate,
            device,
        )
        t1 = time.time()
        self.total_infer_time += (t1 - t0)
        self.num_images += 1
        self._end_image()

        # BF-score
        try:
            bf = compute_bfscore(pred, label, ignore=config.background, tolerance=2)
        except Exception:
            bf = 0.0
        self.bf_scores.append(bf)

        # Confusion matrix stats
        hist_tmp, labeled_tmp, correct_tmp = hist_info(config.num_classes, pred, label)
        results_dict = {"hist": hist_tmp, "labeled": labeled_tmp, "correct": correct_tmp}

        # Save predictions
        if self.save_path is not None:
            ensure_dir(self.save_path)
            ensure_dir(self.save_path + "_color")
            fn = name + ".png"

            # Colour mask
            result_img = Image.fromarray(pred.astype(np.uint8), mode="P")
            class_colors = RGBXDataset.get_class_colors()
            palette_list = list(np.array(class_colors).flat)
            if len(palette_list) < 768:
                palette_list += [0] * (768 - len(palette_list))
            result_img.putpalette(palette_list)
            result_img.save(osp.join(self.save_path + "_color", fn))

            # Raw mask
            cv2.imwrite(osp.join(self.save_path, fn), pred)

        return results_dict

    def compute_metric(self, results):
        hist = np.zeros((config.num_classes, config.num_classes))
        correct = 0
        labeled = 0
        for d in results:
            hist += d["hist"]
            correct += d["correct"]
            labeled += d["labeled"]

        iou, mean_IoU, _, freq_IoU, mean_pixel_acc, pixel_acc = compute_score(hist, correct, labeled)
        result_line = print_iou(
            iou,
            freq_IoU,
            mean_pixel_acc,
            pixel_acc,
            self.dataset.class_names,
            show_no_back=False,
        )

        bf_score = float(np.mean(getattr(self, "bf_scores", [0.0])))

        # Wall-clock timing across the whole evaluation loop
        total_time = float(getattr(self, "total_infer_time", 0.0))
        num_images = int(getattr(self, "num_images", 0))
        fps_eval = (num_images / total_time) if (total_time > 0 and num_images > 0) else 0.0
        lat_eval_ms = (total_time / num_images * 1000.0) if (total_time > 0 and num_images > 0) else 0.0

        # Forward-only timing accumulated by the parent class (CUDA events)
        lat_fwd_ms_sum = float(getattr(self, "lat_fwd_ms_sum", 0.0))
        fwd_img_count = int(getattr(self, "fwd_img_count", 0))
        lat_fwd_ms = (lat_fwd_ms_sum / fwd_img_count) if (lat_fwd_ms_sum > 0 and fwd_img_count > 0) else 0.0
        fps_fwd = (fwd_img_count / (lat_fwd_ms_sum / 1000.0)) if (lat_fwd_ms_sum > 0 and fwd_img_count > 0) else 0.0

        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                peak_mem_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            else:
                peak_mem_mb = 0.0
        except Exception:
            peak_mem_mb = 0.0

        # Params
        net = getattr(self, "net", None) or getattr(self, "network", None)
        try:
            params_m = sum(p.numel() for p in net.parameters()) / 1e6 if net is not None else 0.0
        except Exception:
            params_m = 0.0

        # FLOPs (more stable: estimate on CPU to avoid CUDA/AMP/single-channel branch differences)
        try:
            h, w = int(config.image_height), int(config.image_width)
            x_ch = 1 if bool(getattr(config, "x_is_single_channel", False)) else 3
            flops_g = self.profile_flops(self.net, h, w, x_ch)
        except Exception:
            flops_g = -1.0

        lines = [
            "==== Evaluation Summary ====",
            f"Dataset: {config.dataset_name}",
            f"Checkpoint file: {CKPT_PATH.name}",
            f"Images evaluated: {num_images}",
            "",
            f"Mean IoU: {mean_IoU:.4f}",
            f"Pixel Acc: {pixel_acc:.4f}  (Mean Pixel Acc: {mean_pixel_acc:.4f})",
            f"BF-Score: {bf_score:.4f}  (tolerance=2px)",
            f"FPS_fwd: {fps_fwd:.2f}",
            f"LAT_fwd(ms): {lat_fwd_ms:.2f}",
            f"(ref) FPS_eval: {fps_eval:.2f}",
            f"(ref) LAT_eval(ms): {lat_eval_ms:.2f}",
            f"PeakMem(MB): {peak_mem_mb:.2f}",
            f"Params(M): {params_m:.3f}",
            f"FLOPs(G): {flops_g:.3f}",
            "============================",
        ]

        try:
            ensure_dir(config.log_dir)
            metrics_txt = osp.join(config.log_dir, "eval_metrics.txt")
            with open(metrics_txt, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            logger.info(f"Saved eval metrics to: {metrics_txt}")
        except Exception as e:
            logger.warning(f"Failed to write eval metrics: {e}")

        return result_line


if __name__ == "__main__":
    # Fixed device selection (no CLI required)
    class _Args:
        pass

    args = _Args()
    args.devices = "0"
    args.verbose = False
    args.show_image = False

    # Evaluation protocol: single-scale, no flip (one forward per image)
    try:
        config.eval_scale_array = [1]
        config.eval_flip = False
    except Exception:
        pass

    all_dev = parse_devices(args.devices)

    # Output folder is bucketed by dataset + checkpoint stem to avoid overwriting
    run_tag = f"{getattr(config, 'dataset_name', 'dataset')}__{Path(CKPT_FILE).stem}"
    run_dir = ROOT / "eval_logs" / run_tag
    ensure_dir(str(run_dir))

    # Redirect project log paths (no need for checkpoint_dir, and no checkpoint copying here)
    config.log_dir = str(run_dir)
    config.val_log_file = osp.join(config.log_dir, "eval.log")
    config.link_val_log_file = osp.join(config.log_dir, "eval_last")

    logger = get_logger()
    logger.info(f"[Paths]\n  ROOT={ROOT}\n  CKPT={CKPT_PATH}\n  RUN_DIR={run_dir}")

    # Build model and dataset (dataset paths are resolved via config; we have already chdir(ROOT))
    network = segmodel(cfg=config, criterion=None, norm_layer=nn.BatchNorm2d)
    data_setting = {
        "rgb_root": config.rgb_root_folder,
        "rgb_format": config.rgb_format,
        "gt_root": config.gt_root_folder,
        "gt_format": config.gt_format,
        "transform_gt": config.gt_transform,
        "x_root": config.x_root_folder,
        "x_format": config.x_format,
        "x_single_channel": config.x_is_single_channel,
        "class_names": config.class_names,
        "train_source": config.train_source,
        "eval_source": config.eval_source,
        "class_names": config.class_names,
    }
    val_pre = ValPre()
    dataset = RGBXDataset(data_setting, "val", val_pre)

    with torch.no_grad():
        evaluator = SegEvaluator(
            dataset,
            config.num_classes,
            config.norm_mean,
            config.norm_std,
            network,
            config.eval_scale_array,
            config.eval_flip,
            all_dev,
            args.verbose,
            osp.join(str(run_dir), "vis"),  # Save images under run_dir/vis*
            args.show_image,
        )

        # Use the explicit ckpt_path, never relying on last/epoch-last.
        evaluator.run(
            ckpt_path=str(CKPT_PATH),
            log_file=config.val_log_file,
            log_file_link=config.link_val_log_file,
        )
