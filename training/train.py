from pathlib import Path
import shutil
import yaml
from ultralytics import YOLO
root=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    cfg=yaml.safe_load((root/'dataset/data.yaml').read_text()); cfg['path']=str(root/'dataset'); config=root/'dataset/resolved.yaml'; config.write_text(yaml.safe_dump(cfg))
    model=YOLO('yolo11n.pt'); model.train(data=str(config),epochs=50,imgsz=640,project=str(root/'training/runs'),name='shelf')
    shutil.copy2(model.trainer.best,root/'models/best.pt')
    print(model.val(data=str(config),split='test'))
