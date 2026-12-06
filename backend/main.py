import csv, io, json, time, uuid
from pathlib import Path
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from backend.detector import detect,demo_detections,ROOT
from backend.rules import evaluate
app=FastAPI(title='Retail Shelf Gap Detection API',version='1.0.0')
OUT=ROOT/'outputs'; OUT.mkdir(exist_ok=True)
CFG=json.loads((ROOT/'config/shelf_zones.json').read_text())
@app.get('/')
def home(): return {'project':'RetailShelfAI','status':'active'}
@app.get('/health')
def health(): return {'status':'healthy','model_available':(ROOT/'models/best.pt').exists()}
@app.get('/zones')
def zones(): return CFG

def process(file,mode):
    start=time.perf_counter(); raw=file.file.read(10*1024*1024+1)
    if len(raw)>10*1024*1024: raise HTTPException(413,'Maximum image size is 10 MB')
    img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if img is None: raise HTTPException(400,'Invalid image')
    h,w=img.shape[:2]
    if h*w>25000000: raise HTTPException(400,'Image too large')
    try: ds=demo_detections(w,h) if mode=='demo' else detect(img)
    except FileNotFoundError as e: raise HTTPException(503,str(e))
    result=evaluate(CFG['zones'],ds,w,h,CFG['confidence'])
    colors={'Stocked':(0,170,0),'Manual Review':(0,220,255),'Priority Restock':(0,0,255),'Needs Restocking - Gap Detected':(0,0,255)}
    for d in ds:
        a,b,c,e=map(int,d['box']); color=(0,220,255) if d['confidence']<CFG['confidence'] or d['label']=='occlusion' else ((0,0,255) if d['label']=='empty' else (0,170,0)); cv2.rectangle(img,(a,b),(c,e),color,2)
    for z in result['zones']:
        a,b,c,e=z['box']; color=colors[z['status']]; cv2.rectangle(img,(a,b),(c,e),color,3); cv2.putText(img,f"{z['zone']} {z['status']}",(a,max(18,b-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
    if mode=='demo': cv2.putText(img,'SIMULATED DETECTIONS',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,220,255),2)
    rid=uuid.uuid4().hex
    if not cv2.imwrite(str(OUT/f'{rid}.jpg'),img): raise HTTPException(500,'Image output failed')
    result.update(id=rid,filename=file.filename,mode=mode,detections=ds,processing_ms=round((time.perf_counter()-start)*1000,2),annotated_url=f'/annotated/{rid}')
    (OUT/f'{rid}.json').write_text(json.dumps(result,indent=2)); return result
@app.post('/analyze')
def analyze(file:UploadFile=File(...),mode:str=Query('model',pattern='^(model|demo)$')): return process(file,mode)
@app.post('/analyze-batch')
def batch(files:list[UploadFile]=File(...),mode:str=Query('model',pattern='^(model|demo)$')):
    if len(files)>20: raise HTTPException(400,'Maximum 20 images')
    results=[]
    for f in files:
        try: results.append(process(f,mode))
        except HTTPException as e: results.append({'filename':f.filename,'error':e.detail})
    return {'results':results}
def get_path(rid,ext):
    if len(rid)!=32 or any(c not in '0123456789abcdef' for c in rid): raise HTTPException(404,'Not found')
    p=OUT/f'{rid}.{ext}'
    if not p.exists(): raise HTTPException(404,'Not found')
    return p
@app.get('/results/{rid}')
def results(rid:str): return json.loads(get_path(rid,'json').read_text())
@app.get('/annotated/{rid}')
def annotated(rid:str): return FileResponse(get_path(rid,'jpg'),media_type='image/jpeg')
def all_results(): return [json.loads(p.read_text()) for p in OUT.glob('*.json')]
@app.get('/alerts')
def alerts(): return sorted([dict(result_id=r['id'],mode=r['mode'],**z) for r in all_results() for z in r['alerts']],key=lambda z:z['vacancy_pct'],reverse=True)
@app.get('/export/csv')
def export():
    stream=io.StringIO(); fields=['id','filename','mode','zone','vacancy_pct','occupancy_pct','status','manual_review','bay_warning','processing_ms']; writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore'); writer.writeheader()
    for r in all_results():
        for z in r['zones']:
            row={**r,**z}; name=row['filename'] or ''; row['filename']="'"+name if name.startswith(('=','+','-','@','\t','\r')) else name; writer.writerow(row)
    return StreamingResponse(iter([stream.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=shelf_results.csv'})
