import hashlib, json
from pathlib import Path
import cv2, yaml
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'dataset_v2'
def validate():
    if not (DATA/"images/train").exists(): raise FileNotFoundError("Copy prepared dataset_v2 images and labels from Colab first; see README.md.")
    cfg=yaml.safe_load((DATA/'data.yaml').read_text()); names=cfg['names']; names=list(names.values()) if isinstance(names,dict) else names
    if names not in (['stocked','empty'],['stocked','empty','occlusion']): raise ValueError('Use stocked=0, empty=1, optionally occlusion=2')
    seen={}; report={}; groups={}
    manifest=json.loads((DATA/"split_manifest.json").read_text()) if (DATA/"split_manifest.json").exists() else []
    for row in manifest:
        group=row["source_group"]; split=row["split"]
        if group in groups and groups[group]!=split: raise ValueError(f"Source group crosses splits: {group}")
        groups[group]=split
    for split in ('train','val','test'):
        folder=DATA/'images'/split; images=sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png','.webp'))
        if not images: raise ValueError(f'No real images in {folder}')
        counts=[0]*len(names)
        for p in images:
            if cv2.imread(str(p)) is None: raise ValueError(f'Invalid image {p}')
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            if digest in seen: raise ValueError(f'Duplicate image: {p}, {seen[digest]}')
            seen[digest]=str(p)
            label=DATA/'labels'/split/(p.stem+'.txt')
            if not label.exists(): raise ValueError(f'Missing annotation {label}; empty files explicitly mark no objects')
            for line in label.read_text().splitlines():
                if not line.strip(): continue
                c,x,y,w,h=map(float,line.split()); k=int(c)
                if c!=k or not 0<=k<len(names) or not (w>0 and h>0 and 0<=x-w/2<=x+w/2<=1.000001 and 0<=y-h/2<=y+h/2<=1.000001): raise ValueError(f'Invalid annotation {label}: {line}')
                counts[k]+=1
        if not all(counts[:2]): raise ValueError(f'{split} must include both stocked and empty annotations')
        report[split]={'images':len(images),'boxes_by_class':dict(zip(names,counts))}
    cfg.update(path=str(DATA),train='images/train',val='images/val',test='images/test'); out=DATA/'resolved.yaml'; out.write_text(yaml.safe_dump(cfg)); print(json.dumps(report,indent=2)); return out
if __name__=='__main__': validate()
