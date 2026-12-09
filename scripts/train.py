"""Fine-tune YOLO on a custom dataset (or generated sample YOLO dataset) and export to ONNX."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for _p in (str(ROOT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sentinel_vision.config import PROJECT_ROOT  # noqa: E402


def create_sample_yolo_dataset(dataset_dir: Path, num_train: int = 16, num_val: int = 6) -> Path:
    """Create a lightweight synthetic YOLO-format dataset (car, truck, person) for smoke training."""
    classes = {0: "person", 1: "car", 2: "truck"}
    colors = {
        0: (60, 220, 90),   # person (green)
        1: (220, 130, 40),  # car (blue)
        2: (30, 130, 245),  # truck (orange)
    }
    rng = np.random.default_rng(123)
    img_w, img_h = 320, 320

    for split, count in (("train", num_train), ("val", num_val)):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            img = np.full((img_h, img_w, 3), (42, 46, 54), dtype=np.uint8)
            labels: list[str] = []
            for _ in range(int(rng.integers(2, 5))):
                cid = int(rng.integers(0, 3))
                bw = int(rng.integers(32, 84)) if cid != 0 else int(rng.integers(18, 34))
                bh = int(rng.integers(28, 60)) if cid != 0 else int(rng.integers(40, 72))
                x1 = int(rng.integers(8, img_w - bw - 8))
                y1 = int(rng.integers(8, img_h - bh - 8))
                cv2.rectangle(img, (x1, y1), (x1 + bw, y1 + bh), colors[cid], -1)

                cx = (x1 + bw / 2.0) / img_w
                cy = (y1 + bh / 2.0) / img_h
                nw = bw / img_w
                nh = bh / img_h
                labels.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            stem = f"sample_{split}_{idx:03d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)
            (lbl_dir / f"{stem}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")

    data_yaml = dataset_dir / "data.yaml"
    payload = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": classes,
    }
    data_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return data_yaml


def train_model(
    data_yaml: Path,
    base_weights: str = "yolo11n.pt",
    epochs: int = 15,
    imgsz: int = 640,
    batch: int = 8,
    device: str = "cpu",
    project_dir: Path = PROJECT_ROOT / "runs" / "detect",
    name: str = "sentinel_finetune",
    export_onnx: bool = True,
) -> dict[str, object]:
    from ultralytics import YOLO

    pt_local = PROJECT_ROOT / "models" / Path(base_weights).name
    model_ref = str(pt_local) if pt_local.exists() else base_weights
    model = YOLO(model_ref)

    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(project_dir),
        name=name,
        exist_ok=True,
        verbose=True,
    )

    val_metrics = model.val(data=str(data_yaml), imgsz=imgsz, device=device, verbose=False)
    box_metrics = getattr(val_metrics, "box", None)
    summary: dict[str, object] = {
        "base_weights": model_ref,
        "data_yaml": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "precision": round(float(getattr(box_metrics, "mp", 0.0)), 4),
        "recall": round(float(getattr(box_metrics, "mr", 0.0)), 4),
        "map50": round(float(getattr(box_metrics, "map50", 0.0)), 4),
        "map50_95": round(float(getattr(box_metrics, "map", 0.0)), 4),
    }

    best_pt = project_dir / name / "weights" / "best.pt"
    summary["best_weights"] = str(best_pt) if best_pt.exists() else ""

    if export_onnx and best_pt.exists():
        from scripts.export_onnx import export_models

        _, fp32_path, int8_path = export_models(
            pt_model=str(best_pt),
            output_dir=PROJECT_ROOT / "models" / name,
            imgsz=imgsz,
        )
        summary["onnx_fp32"] = str(fp32_path)
        summary["onnx_int8"] = str(int8_path)

    metrics_out = PROJECT_ROOT / "models" / "training_metrics.json"
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Training Summary:", json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO and export ONNX artifacts.")
    parser.add_argument("--data", type=Path, default=None, help="Path to YOLO data.yaml")
    parser.add_argument(
        "--create-sample-dataset",
        action="store_true",
        help="Generate a tiny synthetic YOLO dataset in data/sample_yolo_dataset for testing",
    )
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()

    data_yaml = args.data
    if args.create_sample_dataset or data_yaml is None:
        sample_dir = PROJECT_ROOT / "data" / "sample_yolo_dataset"
        data_yaml = create_sample_yolo_dataset(sample_dir)
        print(f"Created sample YOLO dataset at {data_yaml}")

    train_model(
        data_yaml=data_yaml,
        base_weights=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        export_onnx=not args.no_export,
    )


if __name__ == "__main__":
    main()
