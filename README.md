RetailShelfAI

Computer vision decision support for retail managers and stock associates.

One frontal shelf photograph per analysis; single or batch upload (20 images, 10 MB each). Uses the included V2 YOLO11n weights, not simulation. Crop to the shelf bay.

Live Deployment

RetailShelfAI is deployed using Streamlit Community Cloud for the frontend and Render for the FastAPI backend.

Streamlit Application: Open RetailShelfAI Dashboard
FastAPI Backend: https://retailshelfai.onrender.com
API Documentation: https://retailshelfai.onrender.com/docs
Deployment Architecture
Component	Technology	Hosting
Frontend	Streamlit	Streamlit Community Cloud
Backend	FastAPI	Render
Object Detection	YOLO11n V2	Render
Image Processing	OpenCV	Render
Model Weights	best.pt	Project model directory

The Streamlit frontend communicates with the deployed FastAPI backend through HTTP API requests.

Production Backend URL:

text
https://retailshelfai.onrender.com


The deployed frontend must use this URL instead of the local development address http://127.0.0.1:8000.

Windows Setup

From the folder containing this README:

powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn backend.main:app --reload


In a second activated terminal:

powershell
python -m streamlit run frontend/app.py


Open:

Streamlit: http://localhost:8501
API documentation: http://127.0.0.1:8000/docs
Decisions

Stocked confidence >= .35, empty confidence >= .50 (provisional).

Rasterized union of confident bounding boxes avoids double counting; overlapping conflicting classes are excluded from the denominator.

Vacancy is the empty-only footprint divided by the combined unambiguous detected footprint; occupancy is its complement. This is not true total shelf area or inventory.

Less than 20% image coverage, substantial unmatched low-confidence or conflicting regions, or explicit occlusion trigger review and suppress percentages and severity escalation.

V2 has no trained occlusion class. A confident non-conflicting gap still triggers an alert alongside review.

Above 30% vacancy = priority; above 50% = critical, replacing original flagged-zone rule.

No rows or zones. No confident gap with adequate evidence = Stocked (not proof of absence). No simulated mode.

Evaluation

Existing V2 detection results
