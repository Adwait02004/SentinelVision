"""Export YOLO PyTorch weights to FP32 ONNX and Dynamic INT8 ONNX."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import onnx  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from sentinel_vision.config import PROJECT_ROOT  # noqa: E402


def export_models(
    pt_model: str = "yolo11n.pt",
    output_dir: Path = PROJECT_ROOT / "models",
    imgsz: int = 640,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = Path(pt_model)
    pt_target = output_dir / source_path.name
    model_arg = str(pt_target) if pt_target.exists() else pt_model

    model = YOLO(model_arg)

    # Relocate downloaded weights into models/ if Ultralytics saved them to cwd
    for candidate in (source_path, PROJECT_ROOT / source_path.name):
        if candidate.exists() and candidate.resolve() != pt_target.resolve():
            if not pt_target.exists():
                shutil.copy2(candidate, pt_target)
            if candidate.parent.resolve() == PROJECT_ROOT.resolve():
                candidate.unlink()

    try:
        raw_export = model.export(
            format="onnx",
            imgsz=imgsz,
            simplify=True,
            opset=17,
            dynamic=False,
        )
    except Exception:
        raw_export = model.export(
            format="onnx",
            imgsz=imgsz,
            simplify=False,
            opset=17,
            dynamic=False,
        )

    exported_path = Path(str(raw_export))
    fp32_dest = output_dir / f"{source_path.stem}.onnx"
    if exported_path.resolve() != fp32_dest.resolve():
        shutil.copy2(exported_path, fp32_dest)
        if exported_path.parent.resolve() in {PROJECT_ROOT.resolve(), Path.cwd().resolve()} and exported_path.exists():
            exported_path.unlink()

    onnx_model = onnx.load(str(fp32_dest))
    onnx.checker.check_model(onnx_model)

    int8_dest = output_dir / f"{source_path.stem}_int8.onnx"
    quantize_dynamic(
        model_input=str(fp32_dest),
        model_output=str(int8_dest),
        weight_type=QuantType.QUInt8,
    )
    print(f"Exported PyTorch : {pt_target}")
    print(f"Exported FP32    : {fp32_dest} ({fp32_dest.stat().st_size / 1e6:.2f} MB)")
    print(f"Exported INT8    : {int8_dest} ({int8_dest.stat().st_size / 1e6:.2f} MB)")
    return pt_target, fp32_dest, int8_dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO model to FP32 and INT8 ONNX.")
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics model name or .pt path")
    parser.add_argument("--imgsz", type=int, default=640, help="Square input resolution")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "models")
    args = parser.parse_args()
    export_models(pt_model=args.model, output_dir=args.out_dir, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
