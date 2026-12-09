"""Whole-image decisions from detected slot footprints, not inventory counts."""
import numpy as np
import cv2

STOCKED_CONF = .35
EMPTY_CONF = .50
MIN_COVERAGE = .20
UNCERTAINTY_LIMIT = .10


def evaluate(detections, width, height):
    # Rasterized union prevents overlapping boxes from being counted twice.
    # Scale to at most 1200 pixels per side for bounded memory usage.
    scale = min(1., 1200 / max(width, height))
    w, h = max(1, round(width*scale)), max(1, round(height*scale))
    masks = {k: np.zeros((h,w), np.uint8) for k in ('stocked','empty','uncertain','occlusion')}
    counts = {'stocked':0,'empty':0}
    for d in detections:
        label, score = d['label'], d['confidence']
        if label not in ('stocked','empty','occlusion'): continue
        a,b,c,e = d['box']
        x1,y1 = max(0,min(w,round(a*scale))), max(0,min(h,round(b*scale)))
        x2,y2 = max(0,min(w,round(c*scale))), max(0,min(h,round(e*scale)))
        if x2<=x1 or y2<=y1: continue
        if label=='occlusion': key='occlusion'
        elif score >= (STOCKED_CONF if label=='stocked' else EMPTY_CONF):
            key=label; counts[label]+=1
        else: key='uncertain'
        masks[key][y1:y2,x1:x2]=1
    p,g = masks['stocked'].astype(bool), masks['empty'].astype(bool)
    known=p|g; conflict=p&g
    observed=int(known.sum()); area=w*h
    unique_gap=int((g&~p).sum()); unique_stock=int((p&~g).sum())
    assessed=unique_gap+unique_stock
    coverage=observed/area
    unknown=int((masks['uncertain'].astype(bool)&~known).sum())
    reasons=[]
    if coverage < MIN_COVERAGE: reasons.append('Low detected coverage; crop to the shelf or inspect manually')
    if observed and conflict.sum()/observed > UNCERTAINTY_LIMIT: reasons.append('Conflicting product and gap detections')
    if unknown/max(1,observed+unknown) > UNCERTAINTY_LIMIT: reasons.append('Significant low-confidence regions')
    if masks['occlusion'].any(): reasons.append('Possible occlusion')
    if not assessed: reasons.append('No unambiguous shelf evidence')
    review=bool(reasons)
    estimate=100*unique_gap/assessed if assessed else None
    # Confirmed gaps still generate alerts, but unreliable ratios do not escalate severity.
    has_gap=unique_gap>0
    if not review and estimate>50: status='Critical Stockout Warning'
    elif not review and estimate>30: status='Priority Restock'
    elif has_gap: status='Needs Restocking - Gap Detected'
    elif review: status='Manual Review'
    else: status='Stocked'
    return dict(status=status, stocked_count=counts['stocked'], empty_count=counts['empty'],
                vacancy_pct=round(estimate,2) if not review else None,
                occupancy_pct=round(100-estimate,2) if not review else None,
                detected_coverage_pct=round(100*coverage,2), manual_review=review,
                review_reason='; '.join(reasons), restock_alert=has_gap,
                critical_warning=status=='Critical Stockout Warning',
                metric_basis='Non-overlapping detected stocked and empty footprint; not physical inventory or total shelf area')
