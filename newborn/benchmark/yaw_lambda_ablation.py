"""Train and evaluate a short validation-only yaw-loss weight ablation.

Default sweep: lambda_cls = 0, 0.01, 0.1, 0.5, 1.0; 100 epochs each,
with patience 40. All other loss weights are fixed at 1.0. The remaining
settings match the supplied lambda_obb_8 configuration, including a hard
negative ratio of 5. The 1.0 run is a same-budget control. Only the validation
split is evaluated; no test split is read by this script.
The Figure 5-style plot uses the original final-detection evaluation protocol;
the face-only NMS diagnostics are also retained in the per-run JSON/CSV.

Example:
    python benchmark/yaw_lambda_ablation.py \
        --root_dir /path/to/obbabyface_v2 \
        --run_prefix yaw_lambda_profile_100ep --retry-incomplete

Unknown arguments are forwarded to main.py, except profile-controlled flags.
Use --dry-run to inspect every command without training.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VALUES = (0.0, 0.01, 0.1, 0.5, 1.0)
FIXED_TRAIN_ARGS = (
    "--alpha", "1.6", "1.2", "1.0", "1.2", "1.6",
    "--baby_thres", "0.5", "--backbone", "densenet121",
    "--backbone_mode", "train_all", "--batch_size", "16",
    "--bin_deg", "10.0", "--class_thres", "0.6",
    "--clip_value", "1.0", "--cls_loss_type", "ls",
    "--equalize_angle_bins", "--equalize_strategy", "uniform",
    "--face_pos_weight", "2.0", "--face_thres", "0.5",
    "--gamma", "2.0", "--grad_clip_mode", "Norm",
    "--grid_cols", "3", "--grid_rows", "3", "--img_size", "640", "640",
    "--iou_thres", "0.3", "--lambda_child", "1.0",
    "--lambda_face", "1.0", "--lambda_obb", "1.0",
    "--lambda_rect", "1.0", "--lambda_rot", "1.0",
    "--lr", "0.0003", "--max_rotate", "180.0",
    "--neg_iou_thr_1", "0.4", "--neg_iou_thr_2", "0.4",
    "--neg_samples_ratio", "5", "--obb_loss_type", "l1",
    "--optimizer", "ADAMW", "--out_channel", "128",
    "--pos_iou_thr_1", "0.6", "--pos_iou_thr_2", "0.5",
    "--project", "RetinaBabyFace", "--record_metrics",
    "--rot_loss_type", "vector", "--sampler", "weighted",
    "--scheduler", "Cosine", "--use_augmentation",
    "--use_pretrained", "--weight_decay", "0.0001",
)
CONTROLLED = {
    "--root_dir", "--run_name", "--lambda_cls", "--epochs", "--patience",
    "--seed", "--skip_compile", "--skip_inference", "--skip_val_map",
    "--show_every_epoch", "--split", "--no_augmentation",
    *(token for token in FIXED_TRAIN_ARGS if token.startswith("--")),
}


def slug(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def counts_to_prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1}


def summarize_matches(counters: dict) -> dict:
    yaw_rows = [counts_to_prf(*counters["yaw_counts"][c]) for c in range(5)]
    cond = counters["conditional_yaw"]
    cond_rows = []
    for c in range(5):
        tp = cond[c][c]
        fp = sum(cond[r][c] for r in range(5) if r != c)
        fn = sum(cond[c][r] for r in range(5) if r != c)
        cond_rows.append(counts_to_prf(tp, fp, fn))
    matched_infants = sum(sum(row) for row in cond)
    return {
        "face_localization": counts_to_prf(*counters["face_counts"]),
        "infant_detection": counts_to_prf(*counters["infant_counts"]),
        "baby_head_on_matched_faces": counts_to_prf(*counters["baby_counts"]),
        "yaw_end_to_end_macro_f1": sum(r["f1"] for r in yaw_rows) / 5,
        "yaw_end_to_end_per_class": yaw_rows,
        "yaw_conditional_accuracy": sum(cond[c][c] for c in range(5)) / matched_infants
        if matched_infants else 0.0,
        "yaw_conditional_macro_f1": sum(r["f1"] for r in cond_rows) / 5,
        "yaw_conditional_confusion": cond,
        "matched_infant_faces": matched_infants,
        "mean_prob_iou_matched_infants": sum(counters["ious"]) / len(counters["ious"])
        if counters["ious"] else None,
        "angle_mae_deg_matched_infants": sum(counters["angle_errors"]) / len(counters["angle_errors"])
        if counters["angle_errors"] else None,
    }


def figure5_metrics(results: dict) -> dict:
    """Four head measures from the manuscript's final-detection evaluator."""
    yaw_f1 = [counts_to_prf(**results["stats"][c])["f1"] for c in range(5)]
    child_f1 = counts_to_prf(**results["child_stats"])["f1"]
    errors = [error for values in results["angle_errs"].values() for error in values]
    return {
        "face_f1": float(results["loc_f1"]),
        "baby_f1": child_f1,
        "yaw_macro_f1": sum(yaw_f1) / len(yaw_f1),
        "angular_mae_deg": sum(errors) / len(errors) if errors else None,
        "matched_angles": len(errors),
    }


def plot_figure5_left(rows: list[dict], output_stem: Path) -> None:
    """Plot validation head F1 and angular MAE against lambda_yaw."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped = defaultdict(list)
    for row in rows:
        grouped[float(row["lambda_cls"])].append(row)
    xs = sorted(grouped)
    positions = list(range(len(xs)))
    def mean_at(value, key):
        values = [float(r[key]) for r in grouped[value] if r[key] is not None]
        return sum(values) / len(values) if values else float("nan")

    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    series = (
        ("Face F1", "figure5_face_f1", "#1f5f85"),
        ("Baby F1", "figure5_baby_f1", "#ed6a2c"),
        ("Yaw F1", "figure5_yaw_macro_f1", "#1b6e2b"),
    )
    for label, key, color in series:
        ax.plot(positions, [mean_at(x, key) for x in xs], marker="o", linewidth=2,
                color=color, label=label)
    ax.set_xlabel(r"$\lambda_{\mathrm{yaw}}$")
    ax.set_ylabel("F1-score")
    ax.set_xticks(positions, [f"{x:g}" for x in xs])
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(positions, [mean_at(x, "figure5_angular_mae_deg") for x in xs],
             marker="s", linestyle="--", linewidth=2, color="#149de2",
             label="Angular Error (MAE)")
    ax2.set_ylabel("Angular Error (MAE, degrees)")
    if 1.0 in xs:
        ax.axvline(xs.index(1.0), linestyle="--", linewidth=1.5, color="#d62728")
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, loc="best", frameon=False)
    ax.set_title(r"Heads F1 score vs $\lambda_{\mathrm{yaw}}$")
    fig.tight_layout()
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def match_one_image(pred_boxes, pred_scores, gt_boxes, match_iou):
    """One-to-one, score-ordered matching; yaw and baby scores do not participate."""
    from loss.utils import batch_probiou

    if not len(pred_boxes) or not len(gt_boxes):
        return {}
    ious = batch_probiou(pred_boxes.float(), gt_boxes.float())
    used = set()
    pairs = {}
    for pi in pred_scores.argsort(descending=True).tolist():
        row = ious[pi].clone()
        for gi in used:
            row[gi] = -1
        value, gi = row.max(dim=0)
        if float(value) >= match_iou:
            gi = int(gi)
            pairs[pi] = (gi, float(value))
            used.add(gi)
    return pairs


def evaluate_checkpoint(run_dir: Path, face_threshold: float, baby_threshold: float,
                        nms_iou: float, match_iou: float, batch_size: int | None) -> dict:
    # Import heavy training dependencies only after CLI parsing, so --help and
    # --dry-run work on machines without the GPU environment.
    import torch
    from torch.utils.data import DataLoader
    import config
    from data_setup.collate import custom_collate
    from data_setup.dataset import BabyFacesDataset
    from engine.inference import prepare_anchors, run_evaluation
    from engine.train import build_multitask_targets, infer_with_rotated_nms, val_step
    from loss.losses import MultiTaskLoss
    from loss.utils import xyxyxyxy2xywhr
    from models.newborn import NewBORN
    from utils.helpers import get_default_device

    cfg = yaml.safe_load((run_dir / f"{run_dir.name}.yaml").read_text())
    device = get_default_device()
    model = NewBORN(cfg["backbone"], cfg["out_channel"], pretrained=False).to(device)
    weights = torch.load(run_dir / "checkpoint.pt", map_location=device)
    state = weights.get("model_state_dict", weights)
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    mean, std = ((config.MEAN, config.STD) if cfg["backbone_mode"] == "train_all"
                 else (config.IMAGENET_MEAN, config.IMAGENET_STD))
    transform = config.get_val_transform(tuple(cfg["img_size"]), mean=mean, std=std)
    dataset = BabyFacesDataset(cfg["root_dir"], split="val", transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size or cfg["batch_size"],
                        shuffle=False, collate_fn=custom_collate, num_workers=4,
                        pin_memory=device.type == "cuda")
    resize_size, anchors_xy, anchors_xywhr = prepare_anchors(
        model, loader, device, config.SCALE_FACTORS, config.RATIO_FACTORS,
        config.ANCHORS_CACHE_PATH,
    )
    criterion = MultiTaskLoss(
        cfg["obb_loss_type"], cfg["rot_loss_type"], cfg["cls_loss_type"],
        cfg["lambda_cls"], cfg["lambda_obb"], cfg["lambda_rot"],
        cfg["lambda_face"], cfg["lambda_rect"], cfg["lambda_child"],
        cfg["pos_iou_thr_1"], cfg["neg_iou_thr_1"], cfg["pos_iou_thr_2"],
        cfg["neg_iou_thr_2"], cfg["alpha"], cfg["gamma"],
        cfg["neg_samples_ratio"], cfg["face_pos_weight"], cfg["sigma_l2_cls"],
    ).to(device)
    losses = val_step(model, loader, criterion, device, (anchors_xy, anchors_xywhr),
                      compute_map=False)
    loss_names = ("total", "yaw", "face", "obb", "angle", "rectangle", "baby")
    raw_losses = dict(zip(loss_names, map(float, losses[:7])))

    counters = {
        "face_counts": [0, 0, 0], "infant_counts": [0, 0, 0],
        "baby_counts": [0, 0, 0], "yaw_counts": [[0, 0, 0] for _ in range(5)],
        "conditional_yaw": [[0]*5 for _ in range(5)],
        "ious": [], "angle_errors": [],
    }
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            targets = build_multitask_targets(batch["target"], device)
            preds = model(images)
            outputs = infer_with_rotated_nms(
                preds, images, anchors_xy, image_size=resize_size,
                face_thres=face_threshold, baby_thres=0.0,
                class_thres=0.0, iou_thres=nms_iou,
                ranking_mode="face_only",
            )
            for b, out in enumerate(outputs):
                valid = targets["valid_mask"][b]
                gt_polys = targets["boxes"][b][valid]
                gt_angle = targets["angle"][b][valid].squeeze(-1)
                gt_class = targets["class_idx"][b][valid]
                gt_baby = targets["child_prob"][b][valid].squeeze(-1) >= 0.5
                gt_boxes = (xyxyxyxy2xywhr(gt_polys, gt_angle.unsqueeze(-1),
                                            resize_size) if len(gt_polys)
                            else torch.empty((0, 5), device=device))
                boxes = out["boxes"]
                matches = match_one_image(boxes, out["face_score"], gt_boxes,
                                          match_iou)
                matched_gt = {gi for gi, _ in matches.values()}
                n_pred, n_gt = len(boxes), len(gt_boxes)
                face = counters["face_counts"]
                face[0] += len(matches); face[1] += n_pred-len(matches)
                face[2] += n_gt-len(matches)

                infant_gt = [gi for gi in range(n_gt) if bool(gt_baby[gi])]
                infant_matched_positive = set()
                for pi, (gi, iou) in matches.items():
                    baby_pred = bool(out["child_score"][pi] >= baby_threshold)
                    is_baby = bool(gt_baby[gi])
                    baby = counters["baby_counts"]
                    if baby_pred and is_baby: baby[0] += 1
                    elif baby_pred and not is_baby: baby[1] += 1
                    elif not baby_pred and is_baby: baby[2] += 1
                    if not is_baby:
                        continue
                    true_c = int(gt_class[gi])
                    pred_c = int(out["labels"][pi])
                    if not (0 <= true_c < 5 and 0 <= pred_c < 5):
                        raise ValueError(f"Invalid infant yaw class: {true_c}, {pred_c}")
                    counters["conditional_yaw"][true_c][pred_c] += 1
                    counters["ious"].append(iou)
                    delta = float(boxes[pi, 4] - gt_angle[gi])
                    counters["angle_errors"].append(
                        abs((delta + math.pi) % (2*math.pi) - math.pi) * 180/math.pi)
                    if baby_pred:
                        infant_matched_positive.add(gi)
                        if true_c == pred_c:
                            counters["yaw_counts"][true_c][0] += 1
                        else:
                            counters["yaw_counts"][pred_c][1] += 1
                            counters["yaw_counts"][true_c][2] += 1

                # End-to-end infant detections include adult and background FPs.
                positive_preds = {pi for pi in range(n_pred)
                                  if bool(out["child_score"][pi] >= baby_threshold)}
                infant_tp = len(infant_matched_positive)
                infant = counters["infant_counts"]
                infant[0] += infant_tp
                infant[1] += len(positive_preds) - infant_tp
                infant[2] += len(infant_gt) - infant_tp
                for gi in infant_gt:
                    if gi not in infant_matched_positive:
                        c = int(gt_class[gi])
                        counters["yaw_counts"][c][2] += 1
                for pi in positive_preds:
                    if pi not in matches or not bool(gt_baby[matches[pi][0]]):
                        c = int(out["labels"][pi])
                        counters["yaw_counts"][c][1] += 1

    labels_map = {0: "Leftside", 1: "3/4 Leftside", 2: "Frontal",
                  3: "3/4 Rightside", 4: "Rightside"}
    manuscript = run_evaluation(
        model, loader, anchors_xy, resize_size,
        face_thres=cfg["face_thres"], iou_thres=cfg["iou_thres"],
        class_thres=cfg["class_thres"], baby_thres=cfg["baby_thres"],
        device=device, labels_map=labels_map,
    )
    return {"split": "val", "lambda_cls": cfg["lambda_cls"],
            "epochs_budget": cfg["epochs"], "raw_val_losses": raw_losses,
            "evaluation": summarize_matches(counters),
            "figure5_metrics": figure5_metrics(manuscript),
            "protocol": {"box_match": "ProbIoU one-to-one", "match_iou": match_iou,
                         "nms_ranking": "face_score_only", "nms_iou": nms_iou,
                         "face_threshold": face_threshold,
                         "baby_threshold": baby_threshold,
                         "yaw_threshold": None},
            "figure5_protocol": {
                "evaluator": "engine.inference.run_evaluation",
                "split": "val", "face_threshold": cfg["face_thres"],
                "baby_threshold": cfg["baby_thres"],
                "yaw_threshold": cfg["class_thres"],
                "nms_and_match_iou": cfg["iou_thres"],
                "yaw_f1_aggregation": "unweighted mean over five yaw classes",
                "angular_mae": "mean over matched infant faces",
            }}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root_dir", required=True, type=Path)
    parser.add_argument("--run_prefix", default="yaw_lambda_profile_100ep")
    parser.add_argument("--values", nargs="+", type=float, default=list(VALUES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--face_threshold", type=float, default=0.01)
    parser.add_argument("--baby_threshold", type=float, default=0.5)
    parser.add_argument("--nms_iou", type=float, default=0.3)
    parser.add_argument("--match_iou", type=float, default=0.5)
    parser.add_argument("--eval_batch_size", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--retry-incomplete", action="store_true",
                        help="Archive an unfinished run directory, then retrain it.")
    args, extra = parser.parse_known_args()
    for token in extra:
        if token.split("=")[0] in CONTROLLED:
            parser.error(f"{token} is controlled by this ablation script")
    if not args.root_dir.is_dir() and not args.dry_run:
        parser.error(f"Dataset directory does not exist: {args.root_dir}")
    if args.epochs < 1 or args.patience < 1 or any(v < 0 for v in args.values):
        parser.error("Epochs/patience must be positive and weights non-negative")
    if len(set(args.values)) != len(args.values):
        parser.error("Duplicate lambda values")
    if args.eval_only and args.retry_incomplete:
        parser.error("--eval-only and --retry-incomplete cannot be combined")
    if not args.run_prefix.replace("_", "").replace("-", "").isalnum():
        parser.error("run_prefix may contain letters, numbers, underscores, and hyphens")
    return args, extra


def main():
    args, extra = parse_args()
    runs_dir = ROOT / "runs"
    summary = []
    for value in args.values:
        for seed in args.seeds:
            name = f"{args.run_prefix}_cls{slug(value)}_seed{seed}"
            run_dir = runs_dir / name
            marker = run_dir / "ablation_training_complete.json"
            command = [sys.executable, str(ROOT / "main.py"),
                       "--root_dir", str(args.root_dir.resolve()),
                       "--run_name", name, "--epochs", str(args.epochs),
                       "--patience", str(args.patience), "--seed", str(seed),
                       "--lambda_cls", str(value), "--skip_inference",
                       "--split", "val", *FIXED_TRAIN_ARGS, *extra]
            print(" ".join(command), flush=True)
            if args.dry_run:
                continue
            if marker.exists() and not args.eval_only:
                previous = json.loads(marker.read_text()).get("command")
                if previous != command:
                    raise RuntimeError(f"Run {name} has different saved training arguments; use a new --run_prefix")
            if not args.eval_only and not marker.exists():
                if run_dir.exists():
                    if not args.retry_incomplete:
                        raise RuntimeError(
                            f"Existing incomplete run: {run_dir}; pass --retry-incomplete "
                            "to archive it and retrain")
                    suffix = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    archive = runs_dir / f"{name}_incomplete_{suffix}"
                    run_dir.rename(archive)
                    print(f"Archived incomplete run: {archive}", flush=True)
                subprocess.run(command, cwd=ROOT, check=True)
                marker.write_text(json.dumps({"command": command}, indent=2))
            if not (run_dir / "checkpoint.pt").is_file():
                raise FileNotFoundError(run_dir / "checkpoint.pt")
            result_path = run_dir / "yaw_lambda_validation.json"
            result = evaluate_checkpoint(run_dir, args.face_threshold,
                                         args.baby_threshold, args.nms_iou,
                                         args.match_iou, args.eval_batch_size)
            result_path.write_text(json.dumps(result, indent=2))
            ev = result["evaluation"]
            fig5 = result["figure5_metrics"]
            row = {"lambda_cls": value, "seed": seed, "run_name": name,
                   "figure5_face_f1": fig5["face_f1"],
                   "figure5_baby_f1": fig5["baby_f1"],
                   "figure5_yaw_macro_f1": fig5["yaw_macro_f1"],
                   "figure5_angular_mae_deg": fig5["angular_mae_deg"],
                   "figure5_matched_angles": fig5["matched_angles"],
                   "face_f1": ev["face_localization"]["f1"],
                   "infant_f1": ev["infant_detection"]["f1"],
                   "yaw_conditional_accuracy": ev["yaw_conditional_accuracy"],
                   "yaw_conditional_macro_f1": ev["yaw_conditional_macro_f1"],
                   "yaw_end_to_end_macro_f1": ev["yaw_end_to_end_macro_f1"],
                   "angle_mae_deg": ev["angle_mae_deg_matched_infants"],
                   "mean_prob_iou": ev["mean_prob_iou_matched_infants"],
                   **{f"val_{k}_loss": v for k, v in result["raw_val_losses"].items()}}
            summary.append(row)
            print(json.dumps(row, indent=2), flush=True)
            runs_dir.mkdir(exist_ok=True)
            with (runs_dir / f"{args.run_prefix}_summary.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary[0]))
                writer.writeheader(); writer.writerows(summary)
    if not args.dry_run:
        print(f"Summary: {runs_dir / f'{args.run_prefix}_summary.csv'}")
        if summary:
            figure_rows = [
                {"lambda_yaw": row["lambda_cls"], "seed": row["seed"],
                 "Face F1": row["figure5_face_f1"],
                 "Baby F1": row["figure5_baby_f1"],
                 "Yaw F1": row["figure5_yaw_macro_f1"],
                 "Angular Error (MAE, deg)": row["figure5_angular_mae_deg"]}
                for row in summary
            ]
            figure_csv = runs_dir / f"{args.run_prefix}_figure5_metrics.csv"
            with figure_csv.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(figure_rows[0]))
                writer.writeheader()
                writer.writerows(figure_rows)
            stem = runs_dir / f"{args.run_prefix}_figure5_left"
            plot_figure5_left(summary, stem)
            print(f"Figure 5 metrics: {figure_csv}")
            print(f"Figure: {stem}.pdf and {stem}.png")


if __name__ == "__main__":
    main()
