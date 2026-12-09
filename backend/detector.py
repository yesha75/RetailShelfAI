
from pathlib import Path
from functools import lru_cache

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best.pt"


@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


def detect(image, confidence=0.15, **kwargs):

    model = load_model()

    if isinstance(image, Path):
        image = str(image)

    result = model.predict(
        source=image,
        imgsz=960,
        conf=0.15,
        iou=0.5,
        max_det=1000,
        verbose=False
    )[0]

    detections = []

    class_mapping = {
        "stocked": "stocked",
        "product": "stocked",
        "facing_full": "stocked",
        "empty": "empty",
        "missing": "empty",
        "empty_slot": "empty",
        "occlusion": "occlusion"
    }

    for box in result.boxes:

        class_id = int(box.cls.item())
        score = float(box.conf.item())

        class_name = str(
            result.names[class_id]
        ).lower()

        label = class_mapping.get(class_name)

        if label is None:
            continue

        coordinates = (
            box.xyxy[0].cpu().tolist()
        )

        detections.append({
            "label": label,
            "confidence": round(score, 4),
            "box": [
                float(v) for v in coordinates
            ]
        })

    return detections
