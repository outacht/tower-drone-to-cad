from dataclasses import dataclass
from io import BytesIO
from math import isfinite
import os
from pathlib import Path
from threading import Lock

from PIL import Image, ImageDraw, ImageFont, ImageOps

from structure import trace_structure


os.environ["YOLO_AUTOINSTALL"] = "false"  # Ultralytics must never install packages by itself, for example on a broken photo

MAX_PIXELS = 40_000_000
PREVIEW_SIZE = 1600
TILED_WIDTH = 2000  # photos at least this wide are tiled in the automatic mode
TILE_EDGE = 0.006  # boxes this close to a tile edge are cut by it
TILE_IOU = 0.5
COLORS = ("#5CE0B5", "#7DAEFF", "#F9BA75", "#DA98F5", "#F98396", "#FFFF91")
LETTERS = {"antenna": "A", "mw": "M", "rru": "R"}
LABEL_NAMES = {"antenna": "Antenna", "mw": "Microwave dish", "rru": "Remote radio unit"}


def display_label(label: str) -> str:
    return LABEL_NAMES.get(label.casefold(), label)


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class PhotoResult:
    width: int
    height: int
    boxes: tuple[Detection, ...]
    preview: bytes
    closeup: bytes
    timing_ms: tuple[tuple[str, float], ...] = ()
    tiled: bool = False
    structure: tuple[tuple[float, float, float, float], ...] = ()  # lines of the tower, in pixels


def overlap(a, b) -> float:
    shared = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / total if total > 0 else 0.0


def read_photo(data: bytes) -> Image.Image:
    with Image.open(BytesIO(data)) as image:
        if image.format not in {"JPEG", "MPO", "PNG", "WEBP"}:  # MPO: JPEG with a preview inside, from some DJI drones
            raise ValueError("Use a JPEG, PNG, or WebP image.")
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Image exceeds the 40-megapixel limit.")
        return ImageOps.exif_transpose(image).convert("RGB")


def piece_ids(boxes) -> list[str]:
    """One ID per box: A antenna, M microwave dish, R remote radio unit, numbered from left to right in the photo."""
    ids = [""] * len(boxes)
    counts = {}
    for index in sorted(range(len(boxes)), key=lambda item: boxes[item].xyxy[0] + boxes[item].xyxy[2]):
        letter = LETTERS.get(boxes[index].label.casefold(), "E")
        counts[letter] = counts.get(letter, 0) + 1
        ids[index] = f"{letter}{counts[letter]}"
    return ids


def png(image: Image.Image) -> bytes:
    with BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return buffer.getvalue()


def image_bytes(image: Image.Image) -> bytes:
    preview = image.copy()
    preview.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE))
    return png(preview)


def hidden_part(spot, width: float, height: float, area) -> float:
    """Part of the area (0 to 1) hidden by a label placed at the spot."""
    left, top, right, bottom = area
    across = min(spot[0] + width, right) - max(spot[0], left)
    down = min(spot[1] + height, bottom) - max(spot[1], top)
    return across * down / ((right - left) * (bottom - top)) if across > 0 and down > 0 else 0.0


def annotated(image: Image.Image, boxes: tuple[Detection, ...], close: bool) -> bytes:
    """Photo with numbered boxes: the whole photo, or only the part with the equipment."""
    frame = (0, 0, image.width, image.height)
    if close and boxes:
        left, top = min(box.xyxy[0] for box in boxes), min(box.xyxy[1] for box in boxes)
        right, bottom = max(box.xyxy[2] for box in boxes), max(box.xyxy[3] for box in boxes)
        margin = 0.08 * max(right - left, bottom - top) + 20
        width = max(right - left, 0.75 * (bottom - top)) / 2 + margin  # not narrower than 3:4
        middle = (left + right) / 2
        frame = (max(0, int(middle - width)), max(0, int(top - margin)),
                 min(image.width, int(middle + width)), min(image.height, int(bottom + margin)))
    preview = image.crop(frame)
    preview.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE))
    scale = preview.width / (frame[2] - frame[0])
    painter = ImageDraw.Draw(preview)
    size = max(12, round(max(preview.size) / (38 if close else 55)))
    font = ImageFont.load_default(size=size)
    placed = []
    labels = []
    for name, box in zip(piece_ids(boxes), boxes):
        x1, y1, x2, y2 = ((value - frame[index % 2]) * scale for index, value in enumerate(box.xyxy))
        color = COLORS[box.class_id % len(COLORS)]
        painter.rectangle((x1, y1, x2, y2), outline=color, width=max(2, size // 8))
        text = f"{name} {box.confidence:.0%}"
        width, height = painter.textlength(text, font=font) + size * .5, size * 1.25
        labels.append((x1, y1, x2, y2, text, color, width, height))
    for x1, y1, x2, y2, text, color, width, height in sorted(labels, key=lambda item: item[1]):
        # the label touches its box, never hides another label when possible, and hides the other boxes least
        others = [item[:4] for item in labels if item[:4] != (x1, y1, x2, y2)]
        spots = [(x1, y1 - height), (x2 - width, y1 - height), (x2, y1), (x1 - width, y1), (x1 - width, y1 - height),
                 (x2, y1 - height), (x1, y2), (x2 - width, y2), (x2, y2 - height), (x1 - width, y2 - height)]
        spots = [(max(0, min(x, preview.width - width)), max(0, min(y, preview.height - height))) for x, y in spots]
        x, y = min(spots, key=lambda spot: (
            sum(hidden_part(spot, width, height, area) for area in placed),
            sum(hidden_part(spot, width, height, area) for area in others) + 0.02 * spots.index(spot),
        ))
        placed.append((x, y, x + width, y + height))
        painter.rectangle(placed[-1], fill=color)
        painter.text((x + size * .25, y + size * .05), text, font=font, fill="#0B1420")
    return png(preview)


class Detector:
    def __init__(self, weights: Path, device: str, image_size: int = 640):
        from ultralytics import YOLO
        from ultralytics.utils import checks

        checks.AUTOINSTALL = False  # also when Ultralytics was imported before the setting above

        self.model = YOLO(str(weights), task="detect")
        self.device = device
        self.image_size = image_size
        self.lock = Lock()

    def details(self) -> dict[str, list[tuple[str, str]]]:
        checkpoint = self.model.ckpt
        training = checkpoint.get("train_args") or {}
        validation = checkpoint.get("train_metrics") or {}
        network = self.model.model
        architecture = Path(network.yaml.get("yaml_file") or "YOLO").stem
        if architecture.startswith("yolo"):
            architecture = "YOLO" + architecture[4:]
        device = "CPU" if self.device.lower() == "cpu" else self.device
        model_rows = [
            ("Architecture", architecture),
            ("Parameters", f"{sum(param.numel() for param in network.parameters()):,}"),
            ("Equipment classes", ", ".join(display_label(label) for label in self.model.names.values())),
            ("Inference input", f"{self.image_size} px"),
            ("Device setting", device),
        ]
        training_rows = [
            (label, str(training[key]))
            for label, key in (
                ("Epochs configured", "epochs"),
                ("Training image size (px)", "imgsz"),
                ("Batch size", "batch"),
                ("Optimizer", "optimizer"),
                ("Initial learning rate", "lr0"),
                ("Seed", "seed"),
                ("Run", "name"),
            )
            if isinstance(training.get(key), (int, float, str))
        ]
        version = checkpoint.get("version")
        if isinstance(version, str):
            training_rows.append(("Ultralytics", version))
        validation_rows = []
        for label, key in (
            ("mAP@50", "metrics/mAP50(B)"),
            ("mAP@50–95", "metrics/mAP50-95(B)"),
        ):
            value = validation.get(key)
            if isinstance(value, (int, float)) and isfinite(value):
                validation_rows.append((label, f"{value:.1%}"))
        return {"Model": model_rows, "Training settings": training_rows, "Checkpoint validation": validation_rows}

    def predict(self, images, confidence: float):
        """Run the model and return, per image, its boxes as (x1, y1, x2, y2) fractions and the stage times."""
        with self.lock:
            predictions = self.model.predict(
                source=images,
                conf=confidence,
                imgsz=self.image_size,
                device=self.device,
                verbose=False,
                save=False,
            )
            found = []
            for prediction in predictions:
                boxes = prediction.boxes
                rows = [] if boxes is None else list(zip(
                    boxes.xyxyn.cpu().tolist(), boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist(), strict=True,
                ))
                found.append((rows, dict(prediction.names), getattr(prediction, "speed", None) or {}))
        return found

    def detect(self, image: Image.Image, confidence: float, tiled: bool = False) -> PhotoResult:
        """Whole photo, or nine overlapping tiles of half its width and height, as in training and in the 3D run."""
        width, height = image.size
        if tiled:
            origins = [(column * width / 4, row * height / 4) for row in range(3) for column in range(3)]
            span = (width / 2, height / 2)
            inputs = [
                image.crop((round(x), round(y), round(x + span[0]), round(y + span[1])))
                .resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
                for x, y in origins
            ]
        else:
            origins, span, inputs = [(0.0, 0.0)], (width, height), [image]

        detections = []
        timing = {}
        for (left, top), (rows, names, speed) in zip(origins, self.predict(inputs, confidence), strict=True):
            for stage in ("preprocess", "inference", "postprocess"):
                value = speed.get(stage)
                if isinstance(value, (int, float)) and isfinite(value) and value >= 0:
                    timing[stage] = timing.get(stage, 0.0) + float(value)
            for box, class_id, score in rows:
                if not all(isfinite(value) for value in (*box, class_id, score)):
                    continue
                if tiled and (min(box[:2]) < TILE_EDGE or max(box[2:]) > 1 - TILE_EDGE):
                    continue
                x1, y1 = max(0.0, left + box[0] * span[0]), max(0.0, top + box[1] * span[1])
                x2, y2 = min(float(width), left + box[2] * span[0]), min(float(height), top + box[3] * span[1])
                if x2 > x1 and y2 > y1:
                    index = int(class_id)
                    detections.append(Detection(index, names.get(index, str(index)), score, (x1, y1, x2, y2)))
        detections.sort(key=lambda item: item.confidence, reverse=True)
        if tiled:
            kept = []
            for item in detections:
                if all(overlap(item.xyxy, other.xyxy) < TILE_IOU for other in kept):
                    kept.append(item)
            detections = kept
        result = tuple(detections)
        return PhotoResult(
            width, height, result, annotated(image, result, False), annotated(image, result, True),
            tuple(timing.items()), tiled, trace_structure(image, result),
        )
