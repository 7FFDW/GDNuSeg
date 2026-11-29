# -*- coding: utf-8 -*-
"""
Standardized Multi-Class Nuclei Segmentation Evaluation Script (CoNIC / CoNSeP)
Computes:
  1. Pixel-level metrics: IoU and Dice (foreground classes 1..C-1)
  2. Standard Instance-level metrics: DQ, SQ, PQ (both per-image mean±std and dataset-level mPQ+)
      - PQ == DQ * SQ for each image and class before averaging
  3. Instance counting metrics: Class-wise total count diff, per-image MAE, RMSE
  4. Saves per-image CSV for exact paired t-test (scipy.stats.ttest_rel) across models
  5. F1 reproduces the old column-wise macro F1 (requires scikit-learn).

Usage:
  # Single model evaluation from folders of predicted & GT class-id masks:
  python eval_multiclass_metrics.py \
      --pred_dir "path/to/pred_masks" \
      --gt_dir   "path/to/gt_masks" \
      --num_classes 7 \
      --gt_instance_dir "path/to/gt_instance_ids" \
      --save_csv "results_gdnuseg.csv"

  # Paired t-test between two saved model CSVs:
  python eval_multiclass_metrics.py --paired_test results_baseline.csv results_gdnuseg.csv
"""

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import cv2
except ImportError:
    cv2 = None

import numpy as np
from PIL import Image
from scipy import ndimage, stats


IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".npy"}
PER_IMAGE_METRICS = ("IoU", "Dice", "DQ", "SQ", "PQ", "F1")


def read_mask(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    else:
        arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.int32)


def binary_to_instances(binary_mask: np.ndarray, min_area: int = 5) -> np.ndarray:
    """Convert a binary foreground mask into contiguous instance IDs (0=bg, 1..K=instances)."""
    fg = (binary_mask > 0).astype(np.uint8)
    if cv2 is not None:
        num_labels, labels, stats_cc, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        inst_map = np.zeros_like(labels, dtype=np.int32)
        new_id = 0
        for lab in range(1, num_labels):
            if stats_cc[lab, cv2.CC_STAT_AREA] >= min_area:
                new_id += 1
                inst_map[labels == lab] = new_id
        return inst_map

    structure = np.ones((3, 3), dtype=np.int32)  # 8-connectivity
    labels, num_features = ndimage.label(fg, structure=structure)
    inst_map = np.zeros_like(labels, dtype=np.int32)
    new_id = 0
    for lab in range(1, num_features + 1):
        mask = labels == lab
        if int(mask.sum()) >= min_area:
            new_id += 1
            inst_map[mask] = new_id
    return inst_map


def get_fast_pq_instances(
    gt_inst: np.ndarray,
    pred_inst: np.ndarray,
    match_iou: float = 0.5,
) -> Optional[Tuple[float, float, float, int, int, int, float]]:
    """
    Standard HoVer-Net / CoNIC instance-level DQ, SQ, PQ for a single class.
    Returns None if both gt_inst and pred_inst have zero instances (empty class).
    Otherwise returns (dq, sq, pq, tp, fp, fn, iou_sum), strictly satisfying pq == dq * sq.
    """
    gt_ids = [int(i) for i in np.unique(gt_inst) if i != 0]
    pred_ids = [int(i) for i in np.unique(pred_inst) if i != 0]
    n_gt, n_pred = len(gt_ids), len(pred_ids)

    if n_gt == 0 and n_pred == 0:
        return None
    if n_gt == 0:
        return 0.0, 0.0, 0.0, 0, n_pred, 0, 0.0
    if n_pred == 0:
        return 0.0, 0.0, 0.0, 0, 0, n_gt, 0.0

    gt_areas = {g: int(np.sum(gt_inst == g)) for g in gt_ids}
    pred_areas = {p: int(np.sum(pred_inst == p)) for p in pred_ids}

    matched_ious: List[float] = []
    matched_preds = set()

    for g in gt_ids:
        g_mask = gt_inst == g
        overlap_preds = np.unique(pred_inst[g_mask])
        for p in overlap_preds:
            p = int(p)
            if p == 0 or p in matched_preds:
                continue
            inter = int(np.sum(g_mask & (pred_inst == p)))
            union = gt_areas[g] + pred_areas[p] - inter
            iou = inter / union if union > 0 else 0.0
            if iou > match_iou:
                matched_ious.append(float(iou))
                matched_preds.add(p)
                break  # IoU > 0.5 guarantees unique 1-to-1 matching

    tp = len(matched_ious)
    fp = n_pred - tp
    fn = n_gt - tp
    iou_sum = float(np.sum(matched_ious))

    denom = tp + 0.5 * fp + 0.5 * fn
    dq = tp / denom if denom > 0 else 0.0
    sq = iou_sum / tp if tp > 0 else 0.0
    pq = dq * sq
    return dq, sq, pq, tp, fp, fn, iou_sum


def compute_legacy_column_f1(
    pred_cls_map: np.ndarray, gt_cls_map: np.ndarray, num_classes: int
) -> float:
    """Reproduce the F1 from the old metrics.py for one image pair."""
    from sklearn.metrics import f1_score

    class_scores = []
    for class_id in range(num_classes):
        gt_mask = gt_cls_map == class_id
        pred_mask = pred_cls_map == class_id
        if gt_mask.any():
            # Keep the masks 2D: the old sklearn call averages over image columns.
            score = f1_score(gt_mask, pred_mask, average="macro", zero_division=0)
        else:
            score = float(not pred_mask.any())
        class_scores.append(score)
    return float(np.mean(class_scores))


def evaluate_single_image(
    pred_cls_map: np.ndarray,
    gt_cls_map: np.ndarray,
    num_classes: int,
    min_area: int = 1,
    gt_inst_map: Optional[np.ndarray] = None,
    pred_inst_map: Optional[np.ndarray] = None,
) -> Dict:
    """
    Evaluate one multi-class image (0 = background, 1..num_classes-1 = foreground nucleus types).
    """
    c_ious, c_dices = [], []
    c_dqs, c_sqs, c_pqs = [], [], []
    per_class_stats = {}
    f1 = compute_legacy_column_f1(pred_cls_map, gt_cls_map, num_classes)

    for c in range(1, num_classes):
        gt_bin = (gt_cls_map == c)
        pred_bin = (pred_cls_map == c)

        inter = np.count_nonzero(gt_bin & pred_bin)
        pixel_count = np.count_nonzero(gt_bin) + np.count_nonzero(pred_bin)
        iou_px = inter / (pixel_count - inter) if pixel_count else 0.0
        dice_px = 2.0 * inter / pixel_count if pixel_count else 0.0
        if pixel_count:
            c_ious.append(iou_px)
            c_dices.append(dice_px)

        # Keep source instance IDs on the reference side when available.
        if gt_inst_map is not None:
            gt_inst = np.where(gt_bin, gt_inst_map, 0).astype(np.int32)
        else:
            gt_inst = binary_to_instances(gt_bin, min_area=1)

        if pred_inst_map is not None:
            pred_inst = np.where(pred_bin, pred_inst_map, 0).astype(np.int32)
        else:
            pred_inst = binary_to_instances(pred_bin, min_area=min_area)

        n_gt = len([i for i in np.unique(gt_inst) if i != 0])
        n_pred = len([i for i in np.unique(pred_inst) if i != 0])

        res = get_fast_pq_instances(gt_inst, pred_inst, match_iou=0.5)
        if res is None:
            per_class_stats[c] = {
                "active": False, "n_gt": 0, "n_pred": 0,
                "tp": 0, "fp": 0, "fn": 0, "iou_sum": 0.0,
            }
            continue

        dq, sq, pq, tp, fp, fn, iou_sum = res
        c_dqs.append(dq)
        c_sqs.append(sq)
        c_pqs.append(pq)

        per_class_stats[c] = {
            "active": True, "n_gt": n_gt, "n_pred": n_pred,
            "tp": tp, "fp": fp, "fn": fn, "iou_sum": iou_sum,
            "dq": dq, "sq": sq, "pq": pq, "iou": iou_px, "dice": dice_px,
        }

    result = {"valid": bool(c_pqs), "F1": f1, "per_class": per_class_stats}
    if c_ious:
        result.update(IoU=float(np.mean(c_ious)), Dice=float(np.mean(c_dices)))
    if c_pqs:
        result.update(DQ=float(np.mean(c_dqs)), SQ=float(np.mean(c_sqs)), PQ=float(np.mean(c_pqs)))
    return result


def compute_mutil_metrics_fixed(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    num_classes: int,
    min_area: int = 1,
    gt_instance_maps: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], Dict[int, Dict[str, float]]]:
    """
    Drop-in replacement for metrics.py's compute_mutil_metrics(y_pred, y_true, num_classes).
    Args:
        y_pred: [N, H, W] or [H, W] integer class-id prediction array (0=bg, 1..C-1=classes)
        y_true: [N, H, W] or [N, 1, H, W] or [H, W] integer class-id GT array
        num_classes: total classes including background (e.g., 7 for CoNIC, 5 for CoNSeP)
    """
    if y_true.ndim == 4 and y_true.shape[1] == 1:
        y_true = y_true.squeeze(1)
    if y_true.ndim == 2:
        y_true = y_true[None, ...]
    if y_pred.ndim == 2:
        y_pred = y_pred[None, ...]
    if y_pred.ndim == 4:
        y_pred = np.argmax(y_pred, axis=1)

    if y_pred.shape != y_true.shape:
        raise ValueError(f"Prediction and reference mask shapes differ: {y_pred.shape} vs {y_true.shape}")
    if gt_instance_maps is not None:
        if gt_instance_maps.ndim == 2:
            gt_instance_maps = gt_instance_maps[None, ...]
        if gt_instance_maps.shape != y_true.shape:
            raise ValueError("Reference instance maps must match the reference class masks.")

    per_img_records = []
    cls_pool = {c: [0, 0, 0, 0.0] for c in range(1, num_classes)}  # tp, fp, fn, iou_sum

    for index, (p_map, g_map) in enumerate(zip(y_pred, y_true)):
        instances = gt_instance_maps[index] if gt_instance_maps is not None else None
        res = evaluate_single_image(p_map, g_map, num_classes, min_area, gt_inst_map=instances)
        per_img_records.append(res)
        for c in range(1, num_classes):
            st = res["per_class"][c]
            cls_pool[c][0] += st["tp"]
            cls_pool[c][1] += st["fp"]
            cls_pool[c][2] += st["fn"]
            cls_pool[c][3] += st["iou_sum"]

    # Dataset-level mPQ+ per class
    cls_metrics = {}
    d_dqs, d_sqs, d_pqs = [], [], []
    for c in range(1, num_classes):
        tp, fp, fn, iou_sum = cls_pool[c]
        denom = tp + 0.5 * fp + 0.5 * fn
        if denom == 0:
            continue
        dq_c = tp / denom
        sq_c = iou_sum / tp if tp > 0 else 0.0
        pq_c = dq_c * sq_c
        cls_metrics[c] = {"DQ": dq_c, "SQ": sq_c, "PQ": pq_c}
        d_dqs.append(dq_c)
        d_sqs.append(sq_c)
        d_pqs.append(pq_c)

    global_metrics = {
        "mDQ_dataset": float(np.mean(d_dqs)) if d_dqs else 0.0,
        "mSQ_dataset": float(np.mean(d_sqs)) if d_sqs else 0.0,
        "mPQ_dataset": float(np.mean(d_pqs)) if d_pqs else 0.0,
    }
    for key in PER_IMAGE_METRICS:
        values = [record[key] for record in per_img_records if key in record]
        global_metrics[key] = float(np.mean(values)) if values else 0.0
    return global_metrics, cls_metrics


def pair_files(pred_dir: Path, gt_dir: Path) -> List[Tuple[str, Path, Path]]:
    pred_files = sorted([p for p in pred_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    gt_map = {p.stem: p for p in gt_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    pairs = []
    for p in pred_files:
        stem = p.stem
        if stem in gt_map:
            pairs.append((stem, p, gt_map[stem]))
        elif stem.endswith("_pred") and stem[:-5] in gt_map:
            pairs.append((stem[:-5], p, gt_map[stem[:-5]]))
    if not pairs:
        raise RuntimeError(f"No matching pred/gt masks found between {pred_dir} and {gt_dir}")
    return pairs


def run_folder_eval(
    pred_dir: str,
    gt_dir: str,
    num_classes: int,
    min_area: int = 1,
    save_csv: Optional[str] = None,
    gt_instance_dir: Optional[str] = None,
) -> None:
    pairs = pair_files(Path(pred_dir), Path(gt_dir))
    instance_paths = None
    if gt_instance_dir is not None:
        instance_paths = {
            path.stem: path
            for path in Path(gt_instance_dir).iterdir()
            if path.is_file() and path.suffix.lower() in IMG_EXTS
        }
        missing = [g_path.stem for _, _, g_path in pairs if g_path.stem not in instance_paths]
        if missing:
            raise FileNotFoundError(f"Missing reference instance maps for: {', '.join(missing[:5])}")
    print(f"[INFO] Evaluating {len(pairs)} images (num_classes={num_classes}, min_area={min_area})...")

    rows = []
    cls_pool = {c: [0, 0, 0, 0.0] for c in range(1, num_classes)}
    cls_gt_counts = {c: [] for c in range(1, num_classes)}
    cls_pred_counts = {c: [] for c in range(1, num_classes)}

    for stem, p_path, g_path in pairs:
        p_map = read_mask(p_path)
        g_map = read_mask(g_path)
        if p_map.shape != g_map.shape:
            p_map = np.asarray(
                Image.fromarray(p_map.astype(np.int32)).resize(
                    (g_map.shape[1], g_map.shape[0]), resample=Image.NEAREST
                ),
                dtype=np.int32,
            )

        if num_classes == 2:
            p_map, g_map = (p_map != 0).astype(np.uint8), (g_map != 0).astype(np.uint8)
        gt_instances = None
        if instance_paths is not None:
            gt_instances = read_mask(instance_paths[g_path.stem])
            if gt_instances.shape != g_map.shape:
                raise ValueError(f"Reference instance and class masks have different sizes for {stem}.")
        res = evaluate_single_image(p_map, g_map, num_classes, min_area, gt_inst_map=gt_instances)
        for c in range(1, num_classes):
            st = res["per_class"][c]
            cls_pool[c][0] += st["tp"]
            cls_pool[c][1] += st["fp"]
            cls_pool[c][2] += st["fn"]
            cls_pool[c][3] += st["iou_sum"]
            cls_gt_counts[c].append(st["n_gt"])
            if num_classes == 2:
                # Section 4.4 excludes predicted components smaller than five pixels.
                cls_pred_counts[c].append(int(binary_to_instances(p_map == c, min_area=5).max()))
            else:
                cls_pred_counts[c].append(st["n_pred"])

        rows.append({"name": stem, **{key: res[key] for key in PER_IMAGE_METRICS if key in res}})

    # Per-image summary
    print("\n=== Per-Image Metrics (mean ± std, %) ===")
    for k in PER_IMAGE_METRICS:
        vals = np.array([r[k] for r in rows if k in r], dtype=np.float64) * 100.0
        mean = vals.mean() if vals.size else np.nan
        std = vals.std(ddof=1) if vals.size > 1 else np.nan
        print(f"  {k:5s}: {mean:.2f} ± {std:.2f}")

    # Dataset-level mPQ+
    d_dqs, d_sqs, d_pqs = [], [], []
    print("\n=== Dataset-Level Per-Class Instance Metrics (CoNIC mPQ+ protocol, %) ===")
    for c in range(1, num_classes):
        tp, fp, fn, iou_sum = cls_pool[c]
        denom = tp + 0.5 * fp + 0.5 * fn
        if denom == 0:
            continue
        dq_c = tp / denom
        sq_c = iou_sum / tp if tp > 0 else 0.0
        pq_c = dq_c * sq_c
        d_dqs.append(dq_c); d_sqs.append(sq_c); d_pqs.append(pq_c)
        print(f"  Class {c}: DQ={dq_c*100:.2f}, SQ={sq_c*100:.2f}, PQ={pq_c*100:.2f} (TP={tp}, FP={fp}, FN={fn})")
    if d_pqs:
        print(f"  Macro  : mDQ={np.mean(d_dqs)*100:.2f}, mSQ={np.mean(d_sqs)*100:.2f}, mPQ={np.mean(d_pqs)*100:.2f}")

    # Counting metrics (Total diff + per-image MAE & RMSE)
    print("\n=== Class-Wise Nucleus Counting ===")
    for c in range(1, num_classes):
        gt_arr = np.array(cls_gt_counts[c], dtype=np.float64)
        pr_arr = np.array(cls_pred_counts[c], dtype=np.float64)
        diff = int(pr_arr.sum() - gt_arr.sum())
        mae = float(np.mean(np.abs(pr_arr - gt_arr)))
        rmse = float(np.sqrt(np.mean((pr_arr - gt_arr) ** 2)))
        print(f"  Class {c}: Pred={int(pr_arr.sum())} (GT={int(gt_arr.sum())}, Diff={diff:+d}) | MAE={mae:.3f}, RMSE={rmse:.3f}")

    if save_csv:
        with open(save_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["name", *PER_IMAGE_METRICS])
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n[INFO] Saved per-image metrics to {save_csv}")


def run_paired_ttest(csv_baseline: str, csv_ours: str) -> None:
    def load_csv(path: str) -> Dict[str, Dict[str, float]]:
        out = {}
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                # The binary inference script writes lowercase IoU and Dice headers.
                fields = {key.lower(): value for key, value in row.items() if key is not None}
                values = {key: float(fields[key.lower()]) for key in PER_IMAGE_METRICS if fields.get(key.lower())}
                # Prefer the legacy column in CSVs exported by the opt-in release.
                if row.get("LegacyColumnF1"):
                    values["F1"] = float(row["LegacyColumnF1"])
                out[row["name"]] = values
        return out

    b = load_csv(csv_baseline)
    o = load_csv(csv_ours)
    common = sorted(set(b.keys()) & set(o.keys()))
    print(f"[INFO] Paired t-test (scipy.stats.ttest_rel) over N={len(common)} matched test images:")
    for k in PER_IMAGE_METRICS:
        paired_names = [name for name in common if k in b[name] and k in o[name]]
        if len(paired_names) < 2:
            print(f"  {k:5s}: skipped (N={len(paired_names)} paired values)")
            continue
        vb = np.array([b[n][k] for n in paired_names])
        vo = np.array([o[n][k] for n in paired_names])
        t_stat, p_val = stats.ttest_rel(vo, vb)
        sig = "** (P<0.01)" if p_val < 0.01 else ("* (P<0.05)" if p_val < 0.05 else "ns")
        sample_count = f" | N={len(paired_names)}" if len(paired_names) < len(common) else ""
        print(f"  {k:5s}: baseline={vb.mean()*100:.2f}% vs ours={vo.mean()*100:.2f}% | t={t_stat:+.3f}, p={p_val:.4e} {sig}{sample_count}")


def _self_test() -> None:
    rng = np.random.default_rng(0)
    gt = np.zeros((2, 64, 64), dtype=np.int32)
    pred = np.zeros((2, 64, 64), dtype=np.int32)
    gt[0, 5:15, 5:15] = 1
    gt[0, 30:40, 30:40] = 2
    pred[0, 6:15, 6:15] = 1
    pred[0, 30:40, 30:40] = 2
    gt[1, 10:20, 10:20] = 1
    pred[1, 10:14, 10:14] = 1  # IoU < 0.5 -> TP=0, FP=1, FN=1

    g, c = compute_mutil_metrics_fixed(pred, gt, num_classes=3, min_area=5)
    assert g["PQ"] <= min(g["DQ"], g["SQ"]) + 1e-9
    assert g["mPQ_dataset"] <= min(g["mDQ_dataset"], g["mSQ_dataset"]) + 1e-9
    for cid, m in c.items():
        assert abs(m["PQ"] - m["DQ"] * m["SQ"]) < 1e-9
    print("[SELF-TEST PASSED]", {k: round(v * 100, 2) for k, v in g.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", type=str, default="")
    parser.add_argument("--gt_dir", type=str, default="")
    parser.add_argument("--gt_instance_dir", help="Reference instance-ID masks with the same stems as the class masks.")
    parser.add_argument("--num_classes", type=int, default=7, help="Total classes including background (CoNIC=7, CoNSeP=5)")
    parser.add_argument("--min_area", type=int, default=1, help="Minimum predicted component area for instance metrics.")
    parser.add_argument("--save_csv", type=str, default="")
    parser.add_argument("--paired_test", nargs=2, default=None, metavar=("BASELINE_CSV", "OURS_CSV"))
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
    elif args.paired_test:
        run_paired_ttest(args.paired_test[0], args.paired_test[1])
    elif args.pred_dir and args.gt_dir:
        if args.num_classes < 2 or args.min_area < 1:
            parser.error("--num_classes must be at least 2 and --min_area must be positive.")
        run_folder_eval(
            args.pred_dir, args.gt_dir, args.num_classes, args.min_area, args.save_csv or None, args.gt_instance_dir
        )
    else:
        parser.print_help()
