def union_width(intervals):
    total=0; end=None
    for a,b in sorted(intervals):
        if end is None or a>end: total+=b-a; end=b
        elif b>end: total+=b-end; end=b
    return total

def evaluate(zones, detections, width, height, confidence=.5):
    results=[]
    for z in zones:
        x1,y1,x2,y2=[v*s for v,s in zip(z['box'],[width,height,width,height])]
        gaps=[]; products=[]; uncertain=False
        for d in detections:
            a,b,c,e=d['box']; left=max(a,x1); right=min(c,x2)
            if right<=left or min(e,y2)<=max(b,y1): continue
            if d['label']=='occlusion' or d['confidence']<confidence: uncertain=True
            elif d['label']=='empty': gaps.append((left,right))
            elif d['label']=='stocked': products.append((left,right))
        vacancy=100*union_width(gaps)/(x2-x1)
        coverage=100*union_width(products)/(x2-x1)
        if vacancy>30: status='Priority Restock'
        elif vacancy>0: status='Needs Restocking - Gap Detected'
        elif uncertain or coverage<70: status='Manual Review'
        else: status='Stocked'
        review=uncertain or (not gaps and coverage<70)
        results.append(dict(zone=z['id'],box=[round(v) for v in (x1,y1,x2,y2)],vacancy_pct=round(vacancy,2) if gaps or not review else None,occupancy_pct=round(100-vacancy,2) if not review else None,status=status,manual_review=review,product_coverage_pct=round(coverage,2)))
    alerts=sorted([r for r in results if r['status'] in ('Priority Restock','Needs Restocking - Gap Detected')],key=lambda r:r['vacancy_pct'],reverse=True)
    return dict(zones=results,alerts=alerts,review_queue=[r for r in results if r['manual_review']],bay_warning=len(alerts)>len(zones)/2,flagged_zones=len(alerts),total_zones=len(zones))
