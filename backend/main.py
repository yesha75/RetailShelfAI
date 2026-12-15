import csv, io, json, time, uuid
from pathlib import Path
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from backend.detector import detect, ROOT
from backend.rules import evaluate, STOCKED_CONF, EMPTY_CONF
app=FastAPI(title='RetailShelfAI â€” Whole Shelf API',version='3.0.0')
OUT=ROOT/'outputs_shelf'; OUT.mkdir(exist_ok=True)
FIELDS=['id','filename','mode','stocked_count','empty_count','vacancy_pct','occupancy_pct','detected_coverage_pct','status','manual_review','review_reason','critical_warning','processing_ms']
@app.get('/')
def home(): return {'project':'RetailShelfAI','status':'active','analysis':'whole shelf'}
@app.get('/health')
def health(): return {'status':'healthy','model_available':(ROOT/'models/best.onnx').exists(),'analysis':'whole shelf'}

def process(file):
    start=time.perf_counter(); raw=file.file.read(10*1024*1024+1)
    if len(raw)>10*1024*1024: raise HTTPException(413,'Maximum image size is 10 MB')
    img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR) if raw else None
    if img is None: raise HTTPException(400,'Invalid image')
    h,w=img.shape[:2]
    if h*w>25000000: raise HTTPException(400,'Image too large')
    try: ds=detect(img)
    except FileNotFoundError as e: raise HTTPException(503,str(e))
    except Exception as e: raise HTTPException(500,f'Model inference failed: {e}')
    result=evaluate(ds,w,h)
    for d in ds:
        a,b,c,e=map(int,d['box']); label=d['label']; threshold=STOCKED_CONF if label=='stocked' else EMPTY_CONF
        color=(0,220,255) if d['confidence']<threshold or label=='occlusion' else ((0,0,255) if label=='empty' else (0,170,0))
        cv2.rectangle(img,(a,b),(c,e),color,2)
    rid=uuid.uuid4().hex
    if not cv2.imwrite(str(OUT/f'{rid}.jpg'),img): raise HTTPException(500,'Image output failed')
    result.update(id=rid,filename=file.filename,mode='model',detections=ds,processing_ms=round((time.perf_counter()-start)*1000,2),annotated_url=f'/annotated/{rid}')
    (OUT/f'{rid}.json').write_text(json.dumps(result,indent=2)); return result
@app.post('/analyze')
def analyze(file:UploadFile=File(...),mode:str=Query('model',pattern='^model$')): return process(file)
@app.post('/analyze-batch')
def batch(files:list[UploadFile]=File(...),mode:str=Query('model',pattern='^model$')):
    if len(files)>20: raise HTTPException(400,'Maximum 20 images')
    results=[]
    for f in files:
        try: results.append(process(f))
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
def alerts(): return sorted([r for r in all_results() if r['restock_alert']],key=lambda r:(r['vacancy_pct'] is not None,r['vacancy_pct'] or 0),reverse=True)
@app.get('/export/csv')
def export():
    stream=io.StringIO(); writer=csv.DictWriter(stream,fieldnames=FIELDS,extrasaction='ignore'); writer.writeheader()
    for r in all_results():
        row={k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v) for k,v in r.items()}; writer.writerow(row)
    return StreamingResponse(iter([stream.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=shelf_results.csv'})

