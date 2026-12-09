"""Whole-shelf alert benchmark against held-out annotation gap presence."""
import argparse,json,sys,time,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import cv2
from backend.rules import evaluate
from training.validate_data import validate

def ratio(a,b): return a/b if b else None

def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cpu'); p.add_argument('--imgsz',type=int,default=960); a=p.parse_args(); validate()
    from ultralytics import YOLO
    model=YOLO(str(ROOT/'models/best.pt')); data=ROOT/'dataset_v2'; records=[]
    for path in sorted((data/'images/test').iterdir()):
        if path.suffix.lower() not in ('.jpg','.jpeg','.png','.webp'): continue
        im=cv2.imread(str(path)); h,w=im.shape[:2]
        labels=(data/'labels/test'/f'{path.stem}.txt').read_text().splitlines()
        truth=any(int(line.split()[0])==1 for line in labels if line.strip())
        start=time.perf_counter(); pred=model.predict(im,conf=.15,imgsz=a.imgsz,max_det=1000,device=a.device,verbose=False)[0]
        ds=[dict(label=pred.names[int(b.cls.item())].lower(),confidence=float(b.conf.item()),box=b.xyxy[0].tolist()) for b in pred.boxes]
        r=evaluate(ds,w,h); records.append(dict(image=path.name,actual_gap=truth,processing_ms=(time.perf_counter()-start)*1000,**r))
    tp=sum(r['actual_gap'] and r['restock_alert'] for r in records); fp=sum(not r['actual_gap'] and r['restock_alert'] for r in records); fn=sum(r['actual_gap'] and not r['restock_alert'] for r in records); tn=sum(not r['actual_gap'] and not r['restock_alert'] for r in records)
    report=dict(images=len(records),tp=tp,fp=fp,fn=fn,tn=tn,alert_accuracy=ratio(tp+tn,len(records)),alert_precision=ratio(tp,tp+fp),alert_recall=ratio(tp,tp+fn),false_alert_rate=ratio(fp,fp+tn),manual_review_rate=ratio(sum(r['manual_review'] for r in records),len(records)),mean_processing_ms=statistics.mean(r['processing_ms'] for r in records),protocol='Annotation-derived gap presence, not independent human occupancy or severity ground truth. Review without alert counts as a miss on positive images. Timing includes inference and rules, excludes upload and image writing.')
    (ROOT/'training/shelf_evaluation.json').write_text(json.dumps(report,indent=2)); (ROOT/'training/shelf_evaluation_details.json').write_text(json.dumps(records,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
