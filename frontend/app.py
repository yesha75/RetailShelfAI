import csv, io, json
from pathlib import Path
import requests
import streamlit as st

st.set_page_config(page_title='RetailShelfAI | Shelf Monitor',page_icon='🛒',layout='wide')
st.title('RetailShelfAI | Shelf Monitor')
st.caption('Whole-shelf computer vision analysis and restocking alerts')
with st.sidebar:
    url = st.text_input(
    'Backend URL',
    'https://retailshelfai.onrender.com'
    ).rstrip('/')
    st.write('Detection mode: trained YOLO11n')
    try:
        res=requests.get(url+'/health',timeout=5); res.raise_for_status(); health=res.json()
        connected=health.get('analysis')=='whole shelf'; ready=health.get('model_available',False)
        if connected: st.success('Backend connected')
        else: st.error('Start the updated whole-shelf backend.')
        st.caption('Model weights found' if ready else 'Model weights missing')
    except (requests.RequestException,ValueError):
        connected=ready=False; st.error('Backend unavailable')
    st.markdown('**Decision rules**\n\nGap detected → restock\n\nEstimated vacancy > 30% → priority\n\nEstimated vacancy > 50% → critical\n\nInsufficient evidence → review')
    if st.button('Clear current session'):
        st.session_state.pop('shelf_analysis',None); st.rerun()

upload,results,evaluation,guide=st.tabs(['Upload & analyze','Results & alerts','Evaluation','Project guide'])
with upload:
    st.subheader('Upload shelf photographs')
    st.info('Crop to one frontal shelf bay for best results. Percentages describe detected product and gap footprints, not physical inventory.')
    batch=st.radio('Input option',['Single image','Batch images'],horizontal=True)=='Batch images'
    chosen=st.file_uploader('Shelf images',type=['jpg','jpeg','png','webp'],accept_multiple_files=batch,key='batch' if batch else 'single')
    files=chosen if batch else ([chosen] if chosen else [])
    valid=bool(files) and len(files)<=20 and all(f.size<=10*1024*1024 for f in files)
    if files and not valid: st.error('Maximum 20 images, 10 MB each.')
    if files: st.image(files[0].getvalue(),width=480,caption=files[0].name)
    if st.button('Analyze shelf images',type='primary',disabled=not(valid and connected and ready)):
        st.session_state.pop('shelf_analysis',None)
        try:
            with st.spinner('Running YOLO detection…'):
                payload=[(f.name,f.getvalue(),f.type or 'application/octet-stream') for f in files]
                response=requests.post(url+('/analyze-batch' if batch else '/analyze'),files=[('files',p) for p in payload] if batch else {'file':payload[0]},timeout=600)
                response.raise_for_status(); data=response.json(); rows=data['results'] if batch else [data]
                st.session_state['shelf_analysis']={'rows':rows,'url':url,'originals':{r['id']:p[1] for r,p in zip(rows,payload) if 'id' in r}}
            st.success('Analysis complete. Open Results & alerts.')
        except (requests.RequestException,ValueError,KeyError) as e: st.error(f'Analysis failed: {e}')

session=st.session_state.get('shelf_analysis',{}); rows=session.get('rows',[]); good=[r for r in rows if 'id' in r]
fields=['filename','stocked_count','empty_count','vacancy_pct','occupancy_pct','detected_coverage_pct','status','manual_review','review_reason','processing_ms']
def table(rs): return [{k:r.get(k) for k in fields} for r in rs]
def csv_bytes(rs):
    s=io.StringIO(); w=csv.DictWriter(s,fieldnames=fields,extrasaction='ignore'); w.writeheader()
    for r in rs: w.writerow({k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v) for k,v in r.items()})
    return s.getvalue().encode('utf-8-sig')
with results:
    if not rows: st.info('Upload and analyze an image first.')
    for r in rows:
        if 'error' in r: st.error(f"{r.get('filename')}: {r['error']}")
    if good:
        alerts=sorted([r for r in good if r['restock_alert']],key=lambda r:(r['vacancy_pct'] is not None,r['vacancy_pct'] or 0),reverse=True)
        review=[r for r in good if r['manual_review']]
        for c,label,value in zip(st.columns(4),['Shelves analyzed','Restock alerts','Manual reviews','Critical warnings'],[len(good),len(alerts),len(review),sum(r['critical_warning'] for r in good)]): c.metric(label,value)
        idx=st.selectbox('Select shelf',range(len(good)),format_func=lambda i:good[i]['filename']); r=good[idx]
        a,b=st.columns(2); a.image(session['originals'][r['id']],caption='Original image',use_container_width=True)
        try:
            response=requests.get(session['url']+r['annotated_url'],timeout=20); response.raise_for_status(); b.image(response.content,caption='Green: products · red: gaps · yellow: uncertain',use_container_width=True); b.download_button('Download annotated image',response.content,file_name=r['id']+'.jpg',mime='image/jpeg')
        except requests.RequestException as e: b.error(str(e))
        st.subheader('Overall shelf result')
        for c,label,value in zip(st.columns(4),['Products detected','Gaps detected','Estimated occupancy','Estimated vacancy'],[r['stocked_count'],r['empty_count'],'Unknown' if r['occupancy_pct'] is None else f"{r['occupancy_pct']:.2f}%",'Unknown' if r['vacancy_pct'] is None else f"{r['vacancy_pct']:.2f}%"]): c.metric(label,value)
        if r['occupancy_pct'] is not None: st.progress(r['occupancy_pct']/100,text='Estimated stocked share of detected footprint')
        if r['status']=='Stocked': st.success('Stocked — no confident gap detected')
        elif r['status']=='Manual Review': st.warning(r['status'])
        else: st.error(r['status'])
        if r['manual_review']: st.warning(r['review_reason']+'; exact occupancy cannot be established.')
        st.caption(f"Detected image coverage: {r['detected_coverage_pct']:.2f}% · Processing time: {r['processing_ms']:.2f} ms. {r['metric_basis']}")
        with st.expander('Detection details and confidence scores'): st.dataframe(r['detections'],use_container_width=True)
        st.subheader('Restocking priority queue')
        if alerts: st.dataframe(table(alerts),hide_index=True,use_container_width=True)
        else: st.info('No confident restocking alerts.')
        st.subheader('Manual review queue')
        if review: st.dataframe(table(review),hide_index=True,use_container_width=True)
        else: st.success('No manual reviews in this session.')
        st.download_button('Export session CSV',csv_bytes(good),file_name='shelf_results.csv',mime='text/csv')
with evaluation:
    root=Path(__file__).resolve().parents[1]/'training'
    st.subheader('Measured held-out detection results')
    p=root/'detection_evaluation.json'
    if p.exists():
        d=json.loads(p.read_text()); st.caption(f"{d['test_images']} held-out images; existing V2 detection benchmark, not decision accuracy.")
        for c,k in zip(st.columns(4),['precision','recall','mAP50','mAP50-95']): c.metric(k,f'{d[k]:.2%}')
        st.dataframe([{'class':k,**v} for k,v in d['class_metrics'].items()],hide_index=True)
    p=root/'shelf_evaluation.json'
    if p.exists(): st.json(json.loads(p.read_text()))
    else: st.info('Revised whole-shelf decision benchmark has not been executed.')
    st.subheader('Manual decision verification')
    pairs=[]
    for r in good:
        truth=st.selectbox(f"{r['filename']} — actual visible gap",['Not labeled','Gap','No gap'],key='truth_'+r['id'])
        if truth!='Not labeled': pairs.append((r,truth=='Gap'))
    if pairs:
        tp=sum(r['restock_alert'] and t for r,t in pairs); fp=sum(r['restock_alert'] and not t for r,t in pairs); fn=sum(not r['restock_alert'] and t for r,t in pairs); tn=sum(not r['restock_alert'] and not t for r,t in pairs)
        def ratio(a,b): return f'{a/b:.1%}' if b else 'N/A'
        for c,k,v in zip(st.columns(4),['Alert accuracy','Alert precision','Alert recall','False-alert rate'],[ratio(tp+tn,len(pairs)),ratio(tp,tp+fp),ratio(tp,tp+fn),ratio(fp,fp+tn)]): c.metric(k,v)
        st.caption(f'{len(pairs)} labeled images; {sum(r["manual_review"] for r,t in pairs)} also require review. No-alert review cases count as missed alerts when a gap is present.')
with guide:
    st.write('For retail managers and stock associates. Upload frontal still images, run trained YOLO, estimate the share of detected area that is empty, and generate shelf-level alerts and CSV reports.')
    st.write('Scope revision: no row mapping. Priority above 30% and critical above 50% of assessed detected footprint. These replace the original width/zone-based rules. Missing or conflicting evidence triggers review. Occlusion is not a trained class in V2.')
    st.write('Limitations: class imbalance, missed gaps, glare, occlusion, small objects, camera angle, and incomplete annotations. Detection confidence thresholds are provisional. Existing held-out detection metrics are unchanged; revised decision evaluation is separate.')
