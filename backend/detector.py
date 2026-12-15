
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from pathlib import Path
from functools import lru_cache
from threading import Lock

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best.onnx"

IMG_SIZE = 640
CLASS_NAMES = ["stocked", "empty"]

inference_lock = Lock()


@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False

    print("Loading ONNX model", flush=True)

    session = ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    print("ONNX model loaded", flush=True)

    return session


def detect(image, confidence=0.15, **kwargs):

    if isinstance(image, (str, Path)):
        image = cv2.imread(str(image))

    if image is None:
        raise ValueError("Invalid image")

    h, w = image.shape[:2]

    scale = min(IMG_SIZE / w, IMG_SIZE / h)

    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))

    resized = cv2.resize(image, (nw, nh))

    px = (IMG_SIZE - nw) // 2
    py = (IMG_SIZE - nh) // 2

    canvas = np.full(
        (IMG_SIZE, IMG_SIZE, 3),
        114,
        dtype=np.uint8
    )

    canvas[py:py+nh, px:px+nw] = resized

    tensor = cv2.cvtColor(
        canvas, cv2.COLOR_BGR2RGB
    )

    tensor = tensor.astype(np.float32) / 255.0

    tensor = np.ascontiguousarray(
        tensor.transpose(2, 0, 1)[None]
    )

    with inference_lock:

        session = load_model()

        print("Starting ONNX inference", flush=True)

        outputs = session.run(
            None,
            {
                session.get_inputs()[0].name: tensor
            }
        )

    predictions = np.squeeze(outputs[0], axis=0)

    if predictions.shape[0] == 6:
        predictions = predictions.T

    if predictions.ndim != 2 or predictions.shape[1] != 6:
        raise ValueError(
            f"Unexpected output shape: {predictions.shape}"
        )

    boxes = []
    scores = []
    classes = []

    for row in predictions:

        class_id = int(np.argmax(row[4:]))
        score = float(row[4 + class_id])

        if score < confidence:
            continue

        cx, cy, bw, bh = map(float, row[:4])

        x1 = float(np.clip(
            (cx - bw / 2 - px) / scale, 0, w
        ))

        y1 = float(np.clip(
            (cy - bh / 2 - py) / scale, 0, h
        ))

        x2 = float(np.clip(
            (cx + bw / 2 - px) / scale, 0, w
        ))

        y2 = float(np.clip(
            (cy + bh / 2 - py) / scale, 0, h
        ))

        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append([
            x1, y1, x2-x1, y2-y1
        ])

        scores.append(score)
        classes.append(class_id)

    detections = []

    for class_id in range(len(CLASS_NAMES)):

        selected = [
            i for i, c in enumerate(classes)
            if c == class_id
        ]

        if not selected:
            continue

        indices = cv2.dnn.NMSBoxes(
            [boxes[i] for i in selected],
            [scores[i] for i in selected],
            confidence,
            0.5
        )

        for j in np.asarray(indices).reshape(-1):

            i = selected[int(j)]
            x, y, bw, bh = boxes[i]

            detections.append({
                "label": CLASS_NAMES[class_id],
                "confidence": round(scores[i], 4),
                "box": [x, y, x+bw, y+bh]
            })

    detections.sort(
        key=lambda d: d["confidence"],
        reverse=True
    )

    detections = detections[:1000]

    print(
        f"Inference complete: {len(detections)} detections",
        flush=True
    )

    return detections
