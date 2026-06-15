"""Thin wrappers around Ultralytics YOLO training and inference."""

from __future__ import annotations

from pathlib import Path


def _yolo_class():
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "Install YOLO support with: pip install -e '.[yolo]'"
        ) from exc
    return YOLO


def train_model(
    data_yaml: str | Path,
    output_project: str | Path,
    *,
    model: str | Path = "yolo11s.pt",
    run_name: str = "ship_yolo11s",
    epochs: int = 50,
    image_size: int = 640,
    batch_size: int = 8,
    workers: int = 4,
):
    """Train and validate YOLOv11s using the thesis image size and epochs."""
    YOLO = _yolo_class()
    detector = YOLO(str(model))
    detector.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        workers=workers,
        project=str(output_project),
        name=run_name,
    )
    return detector.val(data=str(data_yaml))


def run_inference(
    model_weights: str | Path,
    source: str | Path,
    output_project: str | Path,
    *,
    run_name: str = "ships",
    image_size: int = 640,
    confidence: float = 0.15,
    iou: float = 0.50,
):
    """Run tiled YOLO inference and save TXT labels with confidence scores."""
    YOLO = _yolo_class()
    detector = YOLO(str(model_weights))
    return detector.predict(
        source=str(source),
        imgsz=image_size,
        conf=confidence,
        iou=iou,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(output_project),
        name=run_name,
        exist_ok=True,
    )
