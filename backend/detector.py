from pathlib import Path
from threading import Lock
ROOT=Path(__file__).resolve().parents[1]
_lock=Lock(); _model=None

def detect(image):
    global _model
    weights=ROOT/'models/best.pt'
    if not weights.exists(): raise FileNotFoundError('Train a custom model and place best.pt in models/.')
    with _lock:
        if _model is None:
            from ultralytics import YOLO
            _model=YOLO(str(weights))
        result=_model.predict(image,conf=.15,verbose=False)[0]
        output=[]
        for b in result.boxes:
            name=result.names[int(b.cls.item())].lower()
            if name not in ('stocked','empty','occlusion'): raise ValueError('Model classes must be stocked, empty, optionally occlusion.')
            output.append(dict(label=name,confidence=float(b.conf.item()),box=b.xyxy[0].tolist()))
        return output

def demo_detections(width,height):
    # Synthetic boxes, not computer vision predictions.
    def d(label,box,confidence=.95):
        return dict(label=label,box=[v*s for v,s in zip(box,[width,height,width,height])],confidence=confidence)
    return [d('stocked',[.05,.08,.95,.32]),d('stocked',[.05,.38,.59,.62]),d('empty',[.59,.38,.95,.62]),d('stocked',[.05,.68,.77,.92]),d('empty',[.77,.68,.95,.92])]
