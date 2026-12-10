"""Run pretrained NICUface-Y5F after its published coarse orientation step.

Requires a local clone of https://github.com/deepcam-cn/yolov5-face and the
separate FaceOrientation and NICUface-Y5F checkpoints linked from
https://github.com/GreenCUBIC/NICUface. No training or ground-truth labels are
used. Output TXT files contain ``score x1 y1 x2 y2`` in original-image pixels,
which is the ``aabb-first`` format consumed by evaluate_sota.py. Annotated
images are saved separately in ``images/``; their display confidence threshold
does not filter the scored TXT predictions.

The upstream orientation procedure tests 0, 90, 180 and 270 degrees, then
selects the highest-confidence face whose nose-to-eye-line angle indicates an
approximately upright face. It assumes one dominant face per image. This
script implements that selection without the upstream hard-coded paths and
records fallback cases in orientations.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ROTATIONS = (0, 90, 180, 270)  # counterclockwise, as in NICUface
PAPER_NICU_YELLOW_BGR = (0, 255, 255)


def rotated_image(image: np.ndarray, rotation: int) -> np.ndarray:
    if rotation == 0:
        return image
    code = {
        90: cv2.ROTATE_90_COUNTERCLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_CLOCKWISE,
    }[rotation]
    return cv2.rotate(image, code)


def original_box(box: np.ndarray, rotation: int, width: int, height: int) -> np.ndarray:
    """Invert a right-angle image rotation for a continuous-edge xyxy box."""
    x1, y1, x2, y2 = map(float, box)
    if rotation == 0:
        result = (x1, y1, x2, y2)
    elif rotation == 90:
        result = (width - y2, x1, width - y1, x2)
    elif rotation == 180:
        result = (width - x2, height - y2, width - x1, height - y1)
    elif rotation == 270:
        result = (y1, height - x2, y2, height - x1)
    else:
        raise ValueError(f"Unsupported rotation: {rotation}")
    a = np.asarray(result, dtype=float)
    a[[0, 2]] = np.clip(a[[0, 2]], 0, width)
    a[[1, 3]] = np.clip(a[[1, 3]], 0, height)
    return a


def draw_box(image: np.ndarray, box: np.ndarray, thickness: int) -> None:
    """Draw a paper-yellow AABB on the original image, in place."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = np.rint(box).astype(int)
    cv2.rectangle(
        image,
        (int(np.clip(x1, 0, width - 1)), int(np.clip(y1, 0, height - 1))),
        (int(np.clip(x2, 0, width - 1)), int(np.clip(y2, 0, height - 1))),
        PAPER_NICU_YELLOW_BGR,
        thickness=thickness,
    )


def nela_degrees(landmarks: np.ndarray) -> float | None:
    """NICUface's nose-to-eye-line angle, measured against image-right."""
    pts = np.asarray(landmarks, dtype=float).reshape(5, 2)
    left_eye, right_eye, nose = pts[:3]
    eye_line = right_eye - left_eye
    length_squared = float(np.dot(eye_line, eye_line))
    if length_squared < 1e-8:
        return None
    projection = left_eye + np.dot(nose - left_eye, eye_line) / length_squared * eye_line
    nose_to_eye_line = projection - nose
    if float(np.dot(nose_to_eye_line, nose_to_eye_line)) < 1e-8:
        return None
    return float(np.degrees(np.arctan2(-nose_to_eye_line[1], nose_to_eye_line[0])) % 360)


def load_upstream(yolo_repo: Path):
    if not (yolo_repo / "models" / "experimental.py").is_file() or not (
        yolo_repo / "utils" / "datasets.py"
    ).is_file():
        raise FileNotFoundError(
            f"{yolo_repo} is not a compatible deepcam-cn/yolov5-face checkout"
        )
    sys.path.insert(0, str(yolo_repo.resolve()))
    from models.experimental import attempt_load
    from utils.datasets import letterbox
    from utils.general import check_img_size, non_max_suppression_face, scale_coords

    return attempt_load, letterbox, check_img_size, non_max_suppression_face, scale_coords


def infer(
    model,
    image: np.ndarray,
    device: torch.device,
    size: int,
    confidence: float,
    nms_iou: float,
    upstream,
    orientation_model: bool,
) -> np.ndarray:
    _, letterbox, check_img_size, non_max_suppression_face, scale_coords = upstream
    working = image
    if orientation_model:
        # Match the author's face_orientation_estimation.py preprocessing.
        ratio = size / max(image.shape[:2])
        interpolation = cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
        working = cv2.resize(
            image,
            (max(1, round(image.shape[1] * ratio)), max(1, round(image.shape[0] * ratio))),
            interpolation=interpolation,
        )
    input_size = check_img_size(size, s=int(model.stride.max()))
    array = letterbox(working, new_shape=input_size)[0]
    array = np.ascontiguousarray(array[:, :, ::-1].transpose(2, 0, 1))
    tensor = torch.from_numpy(array).to(device).float().div_(255.0).unsqueeze(0)
    with torch.inference_mode():
        raw = model(tensor)[0]
        detections = non_max_suppression_face(raw, confidence, nms_iou)[0]
    if detections is None or len(detections) == 0:
        return np.empty((0, 16), dtype=float)
    if detections.shape[1] < 15:
        raise ValueError("YOLO5Face NMS did not return five facial landmarks")
    if not orientation_model:
        # Upstream scale_coords updates the box tensor in place. NMS ran under
        # inference_mode, so clone outside that context to obtain a normal tensor.
        detections = detections.clone()
        detections[:, :4] = scale_coords(tensor.shape[2:], detections[:, :4], image.shape)
    return detections.detach().cpu().numpy()


def choose_orientation(model, image: np.ndarray, device: torch.device, args, upstream):
    candidates = []
    for rotation in ROTATIONS:
        detections = infer(
            model, rotated_image(image, rotation), device,
            args.orientation_size, args.orientation_conf, args.orientation_nms_iou,
            upstream, orientation_model=True,
        )
        if len(detections):
            best = detections[int(np.argmax(detections[:, 4]))]
            confidence = float(best[4])
            angle = nela_degrees(best[5:15])
        else:
            confidence, angle = 0.0, None
        candidates.append((rotation, confidence, angle))
    # Match the authors' NELA gate: 45 < angle <= 135 degrees.
    upright = [c for c in candidates if c[2] is not None and 45 < c[2] <= 135]
    selected = max(upright, key=lambda c: c[1]) if upright else candidates[0]
    return selected[0], selected[1], selected[2], not bool(upright), candidates


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--yolo-repo", type=Path, required=True,
                        help="Local deepcam-cn/yolov5-face checkout")
    parser.add_argument("--orientation-weights", type=Path, required=True,
                        help="FaceOrientation checkpoint (face.pt), separate from NICUface")
    parser.add_argument("--detector-weights", type=Path, required=True,
                        help="Pretrained NICUface-Y5F checkpoint")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--orientation-size", type=int, default=800)
    parser.add_argument("--orientation-conf", type=float, default=0.02)
    parser.add_argument("--orientation-nms-iou", type=float, default=0.5)
    parser.add_argument("--detector-size", type=int, default=640)
    parser.add_argument("--detector-conf", type=float, default=0.01,
                        help="Low export floor for PR/AP; same as your other SOTA predictions")
    parser.add_argument("--detector-nms-iou", type=float, default=0.5)
    parser.add_argument("--visualization-conf", type=float, default=0.5,
                        help="Only boxes at or above this score are drawn; TXT keeps all")
    parser.add_argument("--box-thickness", type=int, default=2)
    parser.add_argument("--save-oriented-images", action="store_true")
    parser.add_argument("--limit", type=int, help="Process only the first N images for a smoke test")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not 0 <= args.visualization_conf <= 1:
        raise ValueError("--visualization-conf must be between 0 and 1")
    if args.box_thickness < 1:
        raise ValueError("--box-thickness must be positive")
    for path in (args.images_dir, args.yolo_repo):
        if not path.is_dir():
            raise FileNotFoundError(path)
    for path in (args.orientation_weights, args.detector_weights):
        if not path.is_file():
            raise FileNotFoundError(path)
    images = sorted(p for p in args.images_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        images = images[:args.limit]
    if not images:
        raise ValueError(f"No supported images in {args.images_dir}")
    if len({p.stem for p in images}) != len(images):
        raise ValueError("Images with different extensions share a stem; TXT names would collide")

    labels_dir = args.output_dir / "labels"
    if labels_dir.is_dir() and any(labels_dir.glob("*.txt")):
        raise FileExistsError(
            f"{labels_dir} already contains predictions; choose a fresh --output-dir "
            "to avoid mixing runs"
        )
    labels_dir.mkdir(parents=True, exist_ok=True)
    images_dir = args.output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    upstream = load_upstream(args.yolo_repo)
    attempt_load = upstream[0]
    orientation_model = attempt_load(str(args.orientation_weights), map_location=device).eval()
    detector_model = attempt_load(str(args.detector_weights), map_location=device).eval()
    oriented_dir = args.output_dir / "oriented_images"
    if args.save_oriented_images:
        oriented_dir.mkdir(parents=True, exist_ok=True)

    log_path = args.output_dir / "orientations.csv"
    fields = ["image", "rotation_ccw_deg", "orientation_score", "nela_deg", "fallback_to_zero",
              "detections", "visualized_boxes"] + [f"score_{r}" for r in ROTATIONS] + [f"nela_{r}" for r in ROTATIONS]
    with log_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, image_path in enumerate(images, start=1):
            original = cv2.imread(str(image_path))
            if original is None:
                raise ValueError(f"Could not decode image: {image_path}")
            height, width = original.shape[:2]
            rotation, orientation_score, nela, fallback, candidates = choose_orientation(
                orientation_model, original, device, args, upstream
            )
            oriented = rotated_image(original, rotation)
            if args.save_oriented_images:
                if not cv2.imwrite(str(oriented_dir / image_path.name), oriented):
                    raise OSError(f"Failed to save oriented image: {image_path.name}")
            detections = infer(
                detector_model, oriented, device, args.detector_size,
                args.detector_conf, args.detector_nms_iou, upstream,
                orientation_model=False,
            )
            rows = []
            annotated = original.copy()
            visualized_boxes = 0
            for detection in detections:
                score = float(detection[4])
                if not np.isfinite(score) or score < 0 or score > 1:
                    raise ValueError(f"Invalid detection score for {image_path.name}: {score}")
                box = original_box(detection[:4], rotation, width, height)
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                rows.append(f"{score:.8f} " + " ".join(f"{v:.3f}" for v in box))
                if score >= args.visualization_conf:
                    draw_box(annotated, box, args.box_thickness)
                    visualized_boxes += 1
            (labels_dir / f"{image_path.stem}.txt").write_text(
                "\n".join(rows) + ("\n" if rows else "")
            )
            if not cv2.imwrite(str(images_dir / image_path.name), annotated):
                raise OSError(f"Failed to save annotated image: {image_path.name}")
            record = {
                "image": image_path.name,
                "rotation_ccw_deg": rotation,
                "orientation_score": f"{orientation_score:.8f}",
                "nela_deg": "" if nela is None else f"{nela:.3f}",
                "fallback_to_zero": int(fallback),
                "detections": len(rows),
                "visualized_boxes": visualized_boxes,
            }
            for candidate_rotation, confidence, candidate_angle in candidates:
                record[f"score_{candidate_rotation}"] = f"{confidence:.8f}"
                record[f"nela_{candidate_rotation}"] = (
                    "" if candidate_angle is None else f"{candidate_angle:.3f}"
                )
            writer.writerow(record)
            handle.flush()
            print(f"[{index}/{len(images)}] {image_path.name}: {rotation} deg, "
                  f"{len(rows)} predictions, {visualized_boxes} drawn", flush=True)
    print(f"Predictions: {labels_dir}\nAnnotated images: {images_dir}\nOrientation audit: {log_path}")


if __name__ == "__main__":
    main()
