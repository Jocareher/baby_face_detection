"""Measure batch-1 inference of face detectors on a shared image set.

Run this file with the Python environment that already runs each detector.
It loads the detector once, warms it up, and times its normal image-to-detections
path without rendering or writing predictions. Input image decoding is included.
The external inference script is imported, so its ``if __name__ == '__main__'``
block (including MogFace's optional ONNX export) is not executed.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

NEWBORN_ROOT = Path(__file__).resolve().parents[1]
if str(NEWBORN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEWBORN_ROOT))


def load_script(path: Path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("external_detector_inference", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sync(torch):
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def count_params(model):
    if hasattr(model, "parameters"):
        return sum(p.numel() for p in model.parameters())
    if isinstance(model, dict):
        return sum(count_params(item) or 0 for item in model.values())
    if isinstance(model, (list, tuple)):
        return sum(count_params(item) or 0 for item in model)
    return None


def model_devices(model):
    if hasattr(model, "parameters"):
        return {str(p.device) for p in model.parameters()}
    if isinstance(model, dict):
        return set().union(*(model_devices(item) for item in model.values()))
    if isinstance(model, (list, tuple)):
        return set().union(*(model_devices(item) for item in model))
    return set()


def pcn_adapter(m, requested_device, score):
    import cv2
    import torch
    nets = m.load_model()
    device = torch.device(requested_device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for PCN but PyTorch cannot access it")
        nets = tuple(net.to(device).eval() for net in nets)
        # Upstream set_input() always creates a CPU FloatTensor. It is looked
        # up from pcn_detect's module at call time, so replace it for this run.
        pcn_module = importlib.import_module(m.pcn_detect.__module__)
        cpu_set_input = pcn_module.set_input
        pcn_module.set_input = lambda image: cpu_set_input(image).to(device)

    def run(path):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        detections = m.pcn_detect(image, nets)
        return [d for d in detections if float(d.score) >= score]

    devices = model_devices(nets)
    return run, count_params(nets), ", ".join(sorted(devices)) or "unknown"


def mogface_adapter(m, config, weights, score):
    import numpy as np
    import torch
    from types import SimpleNamespace

    if not config or not weights:
        raise ValueError("MogFace requires --config and --weights")
    cfg = m.load_config(str(config))
    priors = cfg["GeneartePriorBoxes"]
    anchors = m.GeneartePriorBoxes(
        scale_list=priors["scale_list"],
        aspect_ratio_list=priors["aspect_ratio_list"],
        stride_list=priors["stride_list"],
        anchor_size_list=priors["anchor_size_list"],
    )
    base = cfg["BasePreprocess"]
    norm = m.DataSetting()
    norm.use_rgb = base["use_rgb"]
    norm.img_mean = (np.array(base["img_mean"], dtype="float32") * 255)[::-1]
    norm.img_std = (np.array(base["img_std"], dtype="float32") * 255)[::-1]
    norm.normalize_pixel = base["normalize_pixel"]
    net = m.create(cfg["architecture"])
    net.load_state_dict(torch.load(str(weights), map_location="cpu"))
    net.cuda().eval()
    # detect_face() reads these settings from the external module's global args.
    m.args = SimpleNamespace(test_idx=None, pre_nms_top_k=5000,
                             score_th=score, nms_th=0.3,
                             max_bbox_per_img=750)

    def run(path):
        image = m.cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        return m.process_img(image, net, anchors, norm)

    return run, count_params(net), "cuda"


def tinaface_adapter(m, config):
    if not config:
        raise ValueError("TinaFace requires --config (including weights path)")
    cfg = m.Config.fromfile(str(config))
    engine, pipeline, device = m.prepare(cfg)

    def run(path):
        image, metas = m.run_pipeline_on_image(pipeline, path, device)
        return engine.infer(image, metas)[0]

    return run, count_params(engine.model), str(device)


def yoloface_adapter(m, weights, score):
    import cv2
    import numpy as np
    import torch

    if not weights:
        raise ValueError("YOLOFace requires --weights")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = m.load_model([str(weights)], device)
    model.eval()
    image_size = 640
    checked_size = m.check_img_size(image_size, s=model.stride.max())

    def run(path):
        original = cv2.imread(str(path))
        if original is None:
            raise ValueError(f"Cannot read {path}")
        rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        ratio = image_size / max(height, width)
        if ratio != 1:
            interp = cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
            rgb = cv2.resize(rgb, (int(width * ratio), int(height * ratio)),
                             interpolation=interp)
        image = m.letterbox(rgb, new_shape=checked_size)[0]
        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        tensor = torch.from_numpy(image).to(device).float().div_(255.0).unsqueeze(0)
        detections = m.non_max_suppression_face(model(tensor)[0], score, 0.5)
        for det in detections:
            if len(det):
                # The supplied script also rescales boxes/landmarks after NMS.
                det = det.clone()  # scale_coords performs in-place updates.
                det[:, :4] = m.scale_coords(tensor.shape[2:], det[:, :4], original.shape).round()
                det[:, 5:15] = m.scale_coords_landmarks(
                    tensor.shape[2:], det[:, 5:15], original.shape).round()
        return detections

    return run, count_params(model), str(device)


def retinaface_adapter(score):
    from retinaface import RetinaFace

    # Loading is excluded from timed runs. RetinaFace caches this model.
    model = RetinaFace.build_model()
    params = model.count_params() if hasattr(model, "count_params") else None

    def run(path):
        return RetinaFace.detect_faces(str(path), threshold=score)

    return run, params, "RetinaFace framework backend"


def scrfd_adapter(weights, score):
    from PIL import Image
    from scrfd import SCRFD, Threshold

    if not weights:
        raise ValueError("SCRFD requires --weights (ONNX file)")
    detector = SCRFD.from_path(str(weights))
    threshold = Threshold(probability=score)

    def run(path):
        with Image.open(path) as image:
            return detector.detect(image.convert("RGB"), threshold=threshold)

    provider = "ONNX provider not exposed by scrfd wrapper"
    for attr in ("session", "_session", "model", "_model"):
        session = getattr(detector, attr, None)
        if hasattr(session, "get_providers"):
            provider = ", ".join(session.get_providers())
            break
    return run, None, provider


def obbabyface_adapter(weights, score):
    from ultralytics import YOLO

    if not weights:
        raise ValueError("OBBabyFace requires --weights")
    model = YOLO(str(weights))

    def run(path):
        return model.predict(source=str(path), imgsz=640, conf=score,
                             verbose=False, save=False)

    return run, count_params(model.model), "ultralytics backend"


def nicuface_adapter(weights, orientation_weights, yolo_repo, score):
    from types import SimpleNamespace
    import cv2
    import torch
    from benchmark import nicuface_oriented_inference as nicu

    if not weights or not orientation_weights or not yolo_repo:
        raise ValueError("NICUFace requires --weights, --orientation-weights and --yolo-repo")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    upstream = nicu.load_upstream(yolo_repo)
    attempt_load = upstream[0]
    orientation_model = attempt_load(str(orientation_weights), map_location=device).eval()
    detector_model = attempt_load(str(weights), map_location=device).eval()
    cfg = SimpleNamespace(orientation_size=800, orientation_conf=0.02,
                          orientation_nms_iou=0.5)

    def run(path):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        rotation, *_ = nicu.choose_orientation(orientation_model, image, device,
                                               cfg, upstream)
        oriented = nicu.rotated_image(image, rotation)
        return nicu.infer(detector_model, oriented, device, 640, score, 0.5,
                          upstream, orientation_model=False)

    return run, (count_params(orientation_model) or 0) + (count_params(detector_model) or 0), str(device)


def newborn_adapter(checkpoint, backbone, out_channel, score,
                    baby_threshold, class_threshold):
    import torch
    from PIL import Image
    import torchvision.transforms as T
    import config
    from models.newborn import NewBORN
    from engine.inference import infer_with_rotated_nms

    if not checkpoint:
        raise ValueError("NewBORN requires --checkpoint")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NewBORN(backbone_name=backbone, out_channel=out_channel,
                    pretrained=False).to(device)
    raw = torch.load(str(checkpoint), map_location=device)
    state = raw.get("model_state_dict", raw)
    state = {(k[10:] if k.startswith("_orig_mod.") else k): v
             for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    anchors = torch.load(config.ANCHORS_CACHE_PATH, map_location="cpu")["anchors_xy"].to(device)
    size = list(config.PRECOMPUTED_OBB_STATS.keys())[0]
    transform = T.Compose([T.Resize(size), T.ToTensor(),
                           T.Normalize(mean=config.MEAN, std=config.STD)])

    def run(path):
        with Image.open(path) as handle:
            image = transform(handle.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            return infer_with_rotated_nms(
                model_or_preds=model, images=image, anchors_xy=anchors,
                image_size=(size[1], size[0]), face_thres=score,
                baby_thres=baby_threshold, class_thres=class_threshold,
                iou_thres=0.3,
            )

    return run, count_params(model), str(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("pcn", "mogface", "tinaface", "yoloface",
                                            "retinaface", "scrfd", "obbabyface", "nicuface", "newborn"),
                        required=True)
    parser.add_argument("--script", type=Path, help="External inference script for the first four models")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--orientation-weights", type=Path)
    parser.add_argument("--yolo-repo", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--backbone", default="densenet121")
    parser.add_argument("--out-channel", type=int, default=128)
    parser.add_argument("--score", type=float, default=0.5)
    parser.add_argument("--pcn-device", choices=("cpu", "cuda"), default="cpu",
                        help="PCN only; CUDA is an experimental port of the CPU-oriented upstream pipeline")
    parser.add_argument("--baby-thres", type=float, default=0.5,
                        help="NewBORN baby gate")
    parser.add_argument("--class-thres", type=float, default=0.6,
                        help="NewBORN yaw gate")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--max-images", type=int, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        torch = None
    paths = sorted(p for p in args.images.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    if not paths:
        raise ValueError(f"No images found in {args.images}")
    paths = paths[:args.max_images]
    external = {"pcn", "mogface", "tinaface", "yoloface"}
    if args.model in external and args.script is None:
        parser.error("--script is required for this model")
    module = load_script(args.script.resolve()) if args.model in external else None
    adapters = {
        "pcn": lambda: pcn_adapter(module, args.pcn_device, args.score),
        "mogface": lambda: mogface_adapter(module, args.config, args.weights, args.score),
        "tinaface": lambda: tinaface_adapter(module, args.config),
        "yoloface": lambda: yoloface_adapter(module, args.weights, args.score),
        "retinaface": lambda: retinaface_adapter(args.score),
        "scrfd": lambda: scrfd_adapter(args.weights, args.score),
        "obbabyface": lambda: obbabyface_adapter(args.weights, args.score),
        "nicuface": lambda: nicuface_adapter(args.weights, args.orientation_weights,
                                             args.yolo_repo, args.score),
        "newborn": lambda: newborn_adapter(args.checkpoint, args.backbone,
                                           args.out_channel, args.score,
                                           args.baby_thres, args.class_thres),
    }
    run, params, device = adapters[args.model]()
    print(f"Loaded {args.model}; device={device}; parameters={params}", flush=True)
    for i in range(args.warmup):
        run(paths[i % len(paths)])
    sync(torch)
    times = []
    total_start = time.perf_counter()
    for i, path in enumerate(paths):
        sync(torch)
        start = time.perf_counter()
        run(path)
        sync(torch)
        times.append((time.perf_counter() - start) * 1000)
        if (i + 1) % 50 == 0:
            print(f"Measured {i + 1}/{len(paths)}", flush=True)
    total_seconds = time.perf_counter() - total_start

    ordered = sorted(times)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    result = {
        "model": args.model,
        "external_script": str(args.script.resolve()) if args.script else None,
        "device": device,
        "torch_cuda_available": torch.cuda.is_available() if torch is not None else None,
        "gpu": torch.cuda.get_device_name(0) if torch is not None and torch.cuda.is_available() else None,
        "images": len(paths),
        "batch_size": 1,
        "warmup_images": args.warmup,
        "score_threshold": args.score,
        "newborn_baby_threshold": args.baby_thres if args.model == "newborn" else None,
        "newborn_class_threshold": args.class_thres if args.model == "newborn" else None,
        "parameters": params,
        "latency_median_ms": statistics.median(times),
        "latency_p95_ms": p95,
        "throughput_images_per_second": len(paths) / total_seconds,
        "timing_scope": "image decode, preprocessing, model, decoding, NMS; excludes loading and file output",
    }
    output = json.dumps(result, indent=2)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")


if __name__ == "__main__":
    main()
