import cv2,numpy as np
from backend.rules import evaluate
from backend import main
from fastapi.testclient import TestClient

def d(label,box,confidence=.9): return dict(label=label,box=box,confidence=confidence)
def shelf(gap): return [d('stocked',[gap,0,100,100]),d('empty',[0,0,gap,100])] if gap else [d('stocked',[0,0,100,100])]
def test_stocked(): assert evaluate(shelf(0),100,100)['status']=='Stocked'
def test_small(): assert evaluate(shelf(20),100,100)['vacancy_pct']==20
def test_boundaries():
    for gap,status in [(30,'Needs Restocking - Gap Detected'),(31,'Priority Restock'),(50,'Priority Restock'),(51,'Critical Stockout Warning')]: assert evaluate(shelf(gap),100,100)['status']==status

def test_union(): assert evaluate(shelf(20)+[d('empty',[0,0,20,100])],100,100)['vacancy_pct']==20

def test_unknown(): assert evaluate([],100,100)['occupancy_pct'] is None

def test_low_confidence(): assert evaluate([d('stocked',[0,0,100,100],.2)],100,100)['manual_review']
def test_conflict(): assert evaluate(shelf(0)+[d('empty',[0,0,50,100])],100,100)['manual_review']
def test_gap_with_review():
    r=evaluate([d('empty',[0,0,10,10])],100,100); assert r['restock_alert'] and r['manual_review'] and r['vacancy_pct'] is None

def test_api(tmp_path,monkeypatch):
    monkeypatch.setattr(main,'OUT',tmp_path); monkeypatch.setattr(main,'detect',lambda im:shelf(40)); c=TestClient(main.app)
    raw=cv2.imencode('.png',np.zeros((100,100,3),np.uint8))[1].tobytes(); f=('shelf.png',raw,'image/png')
    r=c.post('/analyze',files={'file':f}); assert r.status_code==200; r=r.json(); assert r['status']=='Priority Restock' and 'zones' not in r
    assert c.get(r['annotated_url']).status_code==200; assert c.get('/results/'+r['id']).json()==r
    assert len(c.get('/alerts').json())==1; assert 'Priority Restock' in c.get('/export/csv').text
    assert len(c.post('/analyze-batch',files=[('files',f),('files',f)]).json()['results'])==2
    assert c.post('/analyze',files={'file':('bad.png',b'bad','image/png')}).status_code==400
