
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from pathlib import Path
from functools import lru_cache
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best.pt"

inference_lock = Lock()


@lru_cache(maxsize=1)
def load_model():

    import torch

    torch.set_num_threads(1)

    from ultralytics import YOLO

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    print("Loading trained YOLO model", flush=True)

    model = YOLO(str(MODEL_PATH))

    print("YOLO model loaded successfully", flush=True)

    return model


def detect(image, confidence=0.15, **kwargs):

    import gc

    if isinstance(image, Path):
        image = str(image)

    with inference_lock:

        model = load_model()

        print("Starting shelf inference", flush=True)

        result = model.predict(
            source=image,
            imgsz=640,
            conf=0.15,
            iou=0.5,
            max_det=1000,
            device="cpu",
            batch=1,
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

            detections.append({
                "label": label,
                "confidence": round(score, 4),
                "box": [
                    float(v)
                    for v in box.xyxy[0].cpu().tolist()
                ]
            })

        del result
        gc.collect()

        print(
            f"Inference complete: {len(detections)} detections",
            flush=True
        )

        return detections
