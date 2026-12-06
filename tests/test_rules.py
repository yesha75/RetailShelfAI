from backend.rules import evaluate,union_width
from backend.detector import demo_detections
Z=[{'id':'a','box':[0,0,1,1]}]
def gap(x,c=.9): return {'label':'empty','confidence':c,'box':[0,0,x,100]}
def test_union(): assert union_width([(0,30),(20,50)])==50
def test_threshold():
    assert evaluate(Z,[gap(30)],100,100)['zones'][0]['status']=='Needs Restocking - Gap Detected'
    assert evaluate(Z,[gap(31)],100,100)['zones'][0]['status']=='Priority Restock'
def test_uncertainty(): assert evaluate(Z,[gap(50,.2)],100,100)['zones'][0]['manual_review']
def test_no_detections(): assert evaluate(Z,[],100,100)['zones'][0]['occupancy_pct'] is None
def test_bay(): assert evaluate(Z,[gap(50)],100,100)['bay_warning']
