RetailShelfAI
AI-Powered Retail Shelf Monitoring and Inventory Decision Support

RetailShelfAI is a computer vision application designed to help retail managers and stock associates monitor shelf conditions, identify product gaps, and support restocking decisions using deep learning.

The application uses a fine-tuned YOLO11n model to analyze shelf photographs, detect stocked and empty regions, estimate vacancy, and generate actionable alerts.

Live Application
Component	Link
Streamlit Dashboard	Launch RetailShelfAI
FastAPI Backend	Open Backend
API Documentation	Explore API Docs
GitHub Repository	View Source Code

The frontend is hosted on Streamlit Community Cloud, while the backend API is deployed on Render.

Key Features
AI-Powered Shelf Detection: Uses fine-tuned YOLO11n V2 weights to identify stocked products and empty shelf regions.
Single Image Analysis: Upload a frontal shelf photograph for automated analysis.
Batch Processing: Analyze up to 20 shelf images in one batch, with a maximum image size of 10 MB per image.
Vacancy Estimation: Calculates estimated shelf vacancy using detected, unambiguous bounding-box regions.
Intelligent Alerts: Generates priority and critical alerts based on detected vacancy.
Manual Review: Flags uncertain results and supports additional verification.
CSV Export: Download analysis results for reporting and operational review.
Evidence-Based Decisions: Suppresses vacancy percentages and severity escalation when image evidence is insufficient.
Technology Stack
Layer	Technology
Frontend	Streamlit
Backend	FastAPI
Object Detection	YOLO11n
Computer Vision	OpenCV
Deep Learning	PyTorch
Data Processing	NumPy, Pandas
API Communication	REST API
Frontend Hosting	Streamlit Community Cloud
Backend Hosting	Render
System Architecture

RetailShelfAI follows a frontend-backend architecture that integrates computer vision and deep learning for automated shelf analysis.

Application Workflow
Users upload shelf photographs through the Streamlit dashboard.
The frontend sends images to the FastAPI backend.
The YOLO11n V2 model detects stocked products and empty shelf regions.
OpenCV and image-processing logic calculate detected footprints and estimated vacancy.
Decision-support logic determines whether results require review or qualify for priority or critical alerts.
Results are returned to Streamlit for visualization, reporting, and CSV export.
Deployment Architecture
Component	Platform	Responsibility
Frontend	Streamlit Community Cloud	User interface and dashboard
Backend	Render	API requests and processing
AI Model	YOLO11n V2	Shelf object detection
Image Processing	OpenCV	Bounding-box and image analysis
Detection and Decision Logic

The application uses the following provisional confidence thresholds:

Stocked detection: 0.35
Empty detection: 0.50
Vacancy Calculation

Vacancy is estimated using the empty-only footprint divided by the combined unambiguous detected footprint.

Occupancy is calculated as its complement.

Rasterized bounding-box unions avoid double counting. Overlapping conflicting classes are excluded from the denominator.

These measurements represent detected shelf-region estimates, not true total shelf area or verified inventory quantities.

Alert Classification
Estimated Vacancy	Alert Level
Above 50%	Critical
Above 30%	Priority
Otherwise	No priority or critical escalation
Manual Review Conditions

Results are flagged for review when:

Image coverage is below 20%.
Substantial unmatched low-confidence or conflicting regions exist.
Explicit occlusion is detected.

V2 does not have a trained occlusion class.

A confident, non-conflicting gap can still trigger an alert alongside a review flag.

A Stocked result means no confident gap was detected with adequate evidence; it does not prove the absence of missing products.

Model Evaluation

The existing V2 YOLO11n model was evaluated on 206 held-out test images.

Detection Evaluation Results
Metric	Result
Precision	76.90%
Recall	67.34%
mAP@50	73.47%
mAP@50-95	40.58%
Empty-Class Recall	50.67%

These are object-detection metrics, not shelf-level decision accuracy.

See training/detection_evaluation.json for existing evaluation results.

Proposed Evaluation Targets
Metric	Proposed Target
Detection mAP@50	>=70%
Alert Recall	>=80%
False Alert Rate	<=15%
Processing Time	<=5 seconds

These are proposed targets, not measured achievements.

Independent physical occupancy and alert severity have not yet been established.

Dataset and Training

The model was trained using the prepared Empty Shelf Detection V2 dataset.

Dataset Distribution
Dataset Split	Images
Training	966
Validation	205
Testing	206
Total	1,377
Class Mapping
Product → Stocked (0)
Missing → Empty (1)
Training Configuration
Model: YOLO11n
Input resolution: 960 × 960
Initialization: Official pretrained YOLO11n weights
Duplicate removal and source grouping applied during dataset preparation.
Training Files
training/train.py
training/validate_data.py
training/evaluate.py
training/results/
training/detection_evaluation.json

No retraining is required to launch the application.

The full dataset is not included in this repository. The original dataset ZIP remains in Google Drive.

Installation and Local Setup
1. Clone the Repository
bash
git clone https://github.com/yesha75/RetailShelfAI.git
cd RetailShelfAI

2. Create a Virtual Environment

For Windows PowerShell:

powershell
python -m venv venv
.\venv\Scripts\Activate.ps1

3. Install Dependencies
bash
python -m pip install -r requirements.txt

4. Run Tests
bash
python -m pytest -q

5. Start the FastAPI Backend
bash
python -m uvicorn backend.main:app --reload


API documentation:

http://127.0.0.1:8000/docs

6. Start the Streamlit Frontend

Open a second activated terminal:

bash
python -m streamlit run frontend/app.py


Open the dashboard:

http://localhost:8501

Deployment Configuration

RetailShelfAI is deployed using separate frontend and backend hosting services.

Frontend – Streamlit Community Cloud

The Streamlit application provides the interactive dashboard, image uploads, analysis results, alerts, and CSV exports.

The deployed frontend must communicate with the production backend URL:

text
https://retailshelfai.onrender.com

Backend – Render

The FastAPI backend is hosted on Render.

Production Backend URL:

https://retailshelfai.onrender.com

API Documentation:

https://retailshelfai.onrender.com/docs

Start Command:

bash
uvicorn backend.main:app --host 0.0.0.0 --port $PORT


Ensure that the V2 model weights are available at the expected model path in the deployed environment.

Limitations
Model performance is affected by class imbalance and missed detections.
Glare, occlusion, camera angle, and small objects can affect predictions.
Incomplete annotations may affect evaluation.
Vacancy estimates are based on detected regions rather than actual shelf dimensions.
A Stocked result does not prove the absence of missing products.
The model does not currently classify occlusion as a separate trained class.
Detection metrics should not be interpreted as inventory or decision accuracy.
Future Improvements
Improve empty-shelf detection recall.
Expand evaluation using independently verified shelf occupancy labels.
Improve robustness under varying lighting and camera angles.
Enhance batch analytics and historical shelf monitoring.
Validate processing performance under real deployment workloads.
Improve alert reliability through additional annotated shelf images.
Project Objective

RetailShelfAI aims to demonstrate how computer vision and deep learning can support retail shelf monitoring by transforming shelf photographs into interpretable detection results and operational restocking alerts.

The project combines object detection, image processing, backend API development, and interactive dashboard visualization into a practical retail decision-support application.

Built with Python, YOLO11n, FastAPI, OpenCV, PyTorch, and Streamlit.
