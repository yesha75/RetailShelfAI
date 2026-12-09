"""Train on real annotated shelves; never use the test split for training."""
import argparse, shutil, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.validate_data import validate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--weights',default='yolo11n.pt'); p.add_argument('--epochs',type=int,default=50); p.add_argument('--imgsz',type=int,default=960); p.add_argument('--device',default='cpu'); p.add_argument('--batch',type=int,default=8); a=p.parse_args()
    cfg=validate()
    from ultralytics import YOLO
    model=YOLO(a.weights)
    model.train(flipud=0,fliplr=0,mosaic=0, max_det=1000, patience=15, data=str(cfg),epochs=a.epochs,imgsz=a.imgsz,device=a.device,batch=a.batch,seed=42,workers=0,project=str(ROOT/'training/runs'),name='shelf',exist_ok=False)
    shutil.copy2(model.trainer.best,ROOT/'models/best.pt')
    print('Saved',ROOT/'models/best.pt')
if __name__=='__main__': main()
