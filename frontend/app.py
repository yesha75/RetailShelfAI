import streamlit as st
import requests
st.title('Retail Shelf Gap Detection')
url=st.sidebar.text_input('Backend URL','http://127.0.0.1:8000').rstrip('/')
mode=st.sidebar.selectbox('Mode',['demo','model'])
if mode=='demo': st.warning('Demo uses simulated boxes, not AI predictions.')
files=st.file_uploader('Shelf images',type=['jpg','jpeg','png'],accept_multiple_files=True)
if st.button('Analyze') and files:
    try:
        response=requests.post(url+'/analyze-batch',params={'mode':mode},files=[('files',(f.name,f.getvalue(),f.type)) for f in files],timeout=300); response.raise_for_status()
        st.session_state['results']=response.json()['results']
    except requests.RequestException as e: st.error(str(e))
for r in st.session_state.get('results',[]):
    st.subheader(r['filename'])
    if 'error' in r: st.error(r['error']); continue
    st.image(url+r['annotated_url']); st.write('Processing time (ms):',r['processing_ms'])
    if r['bay_warning']: st.error('Bay-Level Stockout Warning')
    for z in r['zones']:
        st.write(z['zone'],z['status'])
        if z['occupancy_pct'] is not None: st.progress(z['occupancy_pct']/100,text=f"Estimated occupancy: {z['occupancy_pct']}%")
        if z['manual_review']: st.warning('Manual review required')
    st.write('Priority queue',r['alerts'])
st.markdown(f'[Export CSV]({url}/export/csv)')
