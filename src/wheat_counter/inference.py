"""Model loading, image preparation and portable exports."""
from __future__ import annotations

import csv
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
MODEL_REPO = "dronefreak/gwhd-yolov8s"
MODEL_PATH = ROOT / "models" / "gwhd-yolov8s.pt"


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


@dataclass
class Report:
    detections: list[Detection]
    seconds: float
    threshold: float


def read_image(path: str | Path) -> Image.Image:
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def ensure_model(status=lambda message: None) -> Path:
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 1_000_000:
        return MODEL_PATH
    status("首次运行：正在下载麦穗模型（约 22.5 MB）…")
    from huggingface_hub import hf_hub_download
    import shutil
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(repo_id=MODEL_REPO, filename="best.pt")
    temporary = MODEL_PATH.with_suffix(".download")
    shutil.copyfile(downloaded, temporary)
    temporary.replace(MODEL_PATH)
    return MODEL_PATH


class Detector:
    def __init__(self):
        self.model = None
        self.lock = threading.Lock()

    def predict(self, image: Image.Image, threshold: float, status=lambda message: None) -> Report:
        with self.lock:
            if self.model is None:
                path = ensure_model(status)
                status("正在加载麦穗检测模型…")
                import torch
                from ultralytics import YOLO
                torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
                self.model = YOLO(str(path))
            status("正在寻找麦穗，密集图片可能需要稍等片刻…")
            started = time.perf_counter()
            result = self.model.predict(
                source=image, conf=threshold, imgsz=1024,
                max_det=1500, device="cpu", verbose=False,
            )[0]
            detections = [Detection(*map(float, box), float(conf))
                          for box, conf in zip(result.boxes.xyxy.cpu().tolist(),
                                               result.boxes.conf.cpu().tolist())]
            return Report(detections, time.perf_counter() - started, threshold)


def annotated_image(image: Image.Image, report: Report) -> Image.Image:
    output = image.copy()
    draw = ImageDraw.Draw(output)
    line = max(2, round(min(image.size) / 400))
    font_size = max(13, round(min(image.size) / 65))
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default(size=font_size)
    for index, box in enumerate(report.detections, 1):
        draw.rectangle((box.x1, box.y1, box.x2, box.y2), outline="#20b987", width=line)
        label = f"{index}  {box.confidence:.0%}"
        bounds = draw.textbbox((0, 0), label, font=font)
        width, height = bounds[2] + 8, bounds[3] - bounds[1] + 6
        x = max(0, min(box.x1, image.width - width))
        y = max(0, box.y1 - height)
        draw.rectangle((x, y, x + width, y + height), fill="#17634e")
        draw.text((x + 4, y + 2 - bounds[1]), label, fill="white", font=font)
    return output


def export_csv(path: str | Path, source: str, image: Image.Image, report: Report):
    # Include a summary row so images with zero detections still have a record.
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record_type", "image", "width", "height", "count", "threshold",
                         "seconds", "id", "x1", "y1", "x2", "y2", "confidence"])
        name = Path(source).name
        # Spreadsheet programs must treat filenames as text, never as formulas.
        if name.startswith(("=", "+", "-", "@")):
            name = "'" + name
        writer.writerow(["summary", name, *image.size, len(report.detections),
                         report.threshold, round(report.seconds, 3), "", "", "", "", "", ""])
        for index, box in enumerate(report.detections, 1):
            writer.writerow(["detection", name, *image.size, len(report.detections),
                             report.threshold, round(report.seconds, 3), index,
                             *[round(value, 2) for value in (box.x1, box.y1, box.x2, box.y2)],
                             round(box.confidence, 5)])
