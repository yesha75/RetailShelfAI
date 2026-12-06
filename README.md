# RetailShelfAI
Backend MVP and optional Streamlit client. Python 3.11 recommended. Local prototype only; no authentication or inventory integration.

## Windows setup (PowerShell, in extracted project folder)
```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload
```
Open http://127.0.0.1:8000/docs. Expand POST /analyze, choose Try it out, select mode=demo and upload an image. Demo boxes are fixed synthetic data, not predictions. The default model mode requires trained weights and returns 503 when absent.
In a second activated terminal: `python -m streamlit run frontend/app.py`.

## Model training
Collect permitted frontal shelf photos; annotate individual visible products as stocked (0), genuinely empty shelf regions as empty (1). YOLO labels: class x_center y_center width height, normalized to image dimensions. Keep matching image/label filenames and separate train/val/test by shelf or capture session. Add files under dataset/images and dataset/labels. Use `python training/train.py` to download pretrained base weights, train, copy best.pt and evaluate on test. No training images or learned weights are included. Use held-out images to measure precision, recall, mAP, zone classification accuracy, false alert rate and latency. No measured accuracy is claimed. For explicit occlusion detection, add class 2 named occlusion to dataset YAML and annotate examples before training. Without it, low confidence and insufficient product evidence trigger review but cannot reliably detect all occlusions.

## Configuration and decisions
Edit config/shelf_zones.json for the actual fixed camera view, normalized [left,top,right,bottom] per shelf row; restart server after editing. Default is illustrative. Confidence threshold 0.5, priority strictly above 30% union gap width, bay warning strictly above 50% flagged zones. Occupancy is estimated visible horizontal coverage complement, not physical inventory. Unknown occupancy is null. Stocked requires at least 70% product-width evidence and no uncertainty (additional conservative assumption). Confidence and geometry need calibration. Confirmed gaps can generate alerts even when review is also required. Results stored locally in outputs; demo and real results are labeled separately. CSV includes both modes. Clear demo outputs before real demonstration if desired.

## Tests
`python -m pytest -q`. API endpoints: /health, /zones, /analyze, /analyze-batch, /results/{id}, /annotated/{id}, /alerts, /export/csv. Batch limit 20; file limit 10 MB. Intended for trusted local use only.
