# RetailShelfAI
### AI-Powered Retail Shelf Monitoring and Inventory Decision Support System

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Launch%20App-brightgreen?style=for-the-badge)](https://retailshelfai-pcksvqweb6njv7wjk3vlnz.streamlit.app/)
[![Backend API](https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi)](https://retailshelfai.onrender.com/docs)
[![Python](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![YOLO11](https://img.shields.io/badge/Model-YOLO11n-purple?style=for-the-badge)](https://docs.ultralytics.com/)

**RetailShelfAI** is a computer vision-based decision-support application that automates retail shelf monitoring by detecting stocked products, identifying empty shelf regions, estimating detected-region vacancy, and generating replenishment alerts.

Built using a fine-tuned **YOLO11n object detection model**, OpenCV, FastAPI, and Streamlit, the system transforms ordinary shelf photographs into visual insights that help retail managers and stock associates identify potential inventory gaps.

The application supports individual and batch image analysis, evidence validation, manual review, automated alert classification, and CSV reporting.

---

## Live Application

**[Launch RetailShelfAI →](https://retailshelfai-pcksvqweb6njv7wjk3vlnz.streamlit.app/)**

| Component | Technology | Access |
|---|---|---|
| Frontend | Streamlit Community Cloud | [Launch Application](https://retailshelfai-pcksvqweb6njv7wjk3vlnz.streamlit.app/) |
| Backend | FastAPI on Render | [Backend Service](https://retailshelfai.onrender.com) |
| API Documentation | FastAPI Swagger UI | [Explore API](https://retailshelfai.onrender.com/docs) |
| Source Code | GitHub | [View Repository](https://github.com/yesha75/RetailShelfAI) |

The application uses a distributed frontend-backend architecture. Streamlit handles the user interface, while the FastAPI service performs image processing, model inference, and decision-support calculations.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Object Detection Classes](#object-detection-classes)
- [Vacancy Estimation](#vacancy-estimation)
- [Automated Alert System](#automated-alert-system)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Dataset and Model Training](#dataset-and-model-training)
- [Model Evaluation](#model-evaluation)
- [Installation and Local Execution](#installation-and-local-execution)
- [Production Deployment](#production-deployment)
- [Project Structure](#project-structure)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Conclusion](#conclusion)

---

## Project Overview

Retail shelf availability is an important aspect of inventory management. Manual shelf inspections can be time-consuming and inconsistent, particularly in stores with multiple shelves and frequent product movement.

RetailShelfAI addresses this challenge through automated image-based shelf analysis.

Users upload frontal photographs of retail shelves, and the application:

1. Detects stocked products and empty shelf regions.
2. Generates annotated images with detection bounding boxes.
3. Estimates vacancy using detected image footprints.
4. Classifies potential inventory gaps based on configurable thresholds.
5. Identifies uncertain predictions that require manual verification.
6. Supports batch processing and CSV export.

The system is intended as a **decision-support tool**, not a replacement for physical inventory verification.

---

## Key Features

| Feature | Description |
|---|---|
| AI Object Detection | Fine-tuned YOLO11n model detects stocked and empty regions. |
| Shelf Image Analysis | Processes frontal shelf photographs. |
| Batch Processing | Supports up to 20 images per batch. |
| Vacancy Estimation | Calculates detected-region vacancy using rasterized bounding-box unions. |
| Automated Alerts | Identifies priority and critical shelf conditions. |
| Evidence Validation | Flags uncertain, conflicting, or insufficient visual evidence. |
| Manual Review | Allows users to verify predictions and record corrections. |
| Visual Results | Displays annotated images and detection results. |
| CSV Export | Exports analysis results for further examination. |

**Upload limits:** Maximum 20 images per batch, with a maximum file size of 10 MB per image.

For best results, crop images to the relevant shelf bay and use clear, frontal photographs.

---

## How It Works

The application follows a computer vision pipeline that converts shelf photographs into structured monitoring results.

```text
       Retail Shelf Photograph
                 |
                 v
        Image Upload & Validation
                 |
                 v
          Image Processing
                 |
                 v
       Fine-Tuned YOLO11n Model
                 |
                 v
        Object Detection Results
          /              \
         v                v
      Stocked            Empty
      Regions            Regions
          \              /
           v            v
        Bounding Box Processing
                 |
                 v
        Rasterized Footprint
            Calculation
                 |
                 v
        Evidence Validation
                 |
                 v
        Vacancy Estimation
                 |
                 v
       Automated Alert Logic
                 |
                 v
        Results & Visualization
                 |
                 v
          CSV Reporting
```

### Detection Model

The application uses a fine-tuned YOLO11n model initialized with official pretrained weights.

The model was trained to identify two categories:

| Class ID | Class | Interpretation |
|---|---|---|
| 0 | Stocked | Detected product regions |
| 1 | Empty | Detected empty or missing-product regions |

### Vacancy Estimation

Vacancy is calculated using the empty-only detected footprint divided by the combined unambiguous detected footprint.

The implementation uses rasterized unions of confident bounding boxes to avoid double counting overlapping detections.

Overlapping regions with conflicting class predictions are excluded from the denominator.

**Occupancy = 100% − Estimated Vacancy**

These percentages describe detected image footprints, not the physical dimensions of the entire shelf or verified inventory quantities.

### Automated Alert Classification

The application uses provisional vacancy thresholds:

| Estimated Vacancy | Alert |
|---|---|
| Above 50% | Critical |
| Above 30% and up to 50% | Priority |
| 30% or below | No priority or critical escalation |

A confident, non-conflicting empty-region detection can trigger an alert even when other evidence requires manual review.

### Evidence Validation and Manual Review

The application identifies potentially unreliable analysis conditions, including:

- Image coverage below 20%.
- Substantial unmatched low-confidence detections.
- Conflicting class predictions.
- Explicitly detected occlusion conditions.

When evidence is insufficient, vacancy percentages and severity escalation are suppressed.

A confident, non-conflicting gap can still generate an alert alongside a manual-review requirement.

The V2 model does not include a separately trained occlusion class.

A **Stocked** result means that no confident gap was detected with adequate evidence. It does not prove that every product is physically present.

---

## System Architecture

RetailShelfAI uses a frontend-backend architecture with independent deployment environments.

### Frontend — Streamlit

The Streamlit interface provides:

- Individual and batch image uploads.
- Shelf detection visualization.
- Vacancy and alert summaries.
- Manual verification workflows.
- CSV export.

### Backend — FastAPI

The FastAPI service handles:

- Image upload requests.
- Input validation.
- YOLO11n model inference.
- OpenCV-based image processing.
- Bounding-box footprint calculations.
- Evidence validation and alert classification.
- Structured API responses.

### Deployment Architecture

```text
             USER
              |
              v
     STREAMLIT FRONTEND
   Streamlit Community Cloud
              |
              | HTTPS API Requests
              v
       FASTAPI BACKEND
             Render
              |
              v
       YOLO11n V2 MODEL
              |
              v
      OPENCV PROCESSING
              |
              v
     DECISION-SUPPORT LOGIC
              |
              v
      STRUCTURED RESULTS
              |
              v
     STREAMLIT DASHBOARD
```

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLO11n | Object detection |
| PyTorch | Deep learning framework |
| OpenCV | Image processing |
| FastAPI | Backend API |
| Streamlit | Interactive frontend |
| NumPy | Numerical and array operations |
| Pandas | Data processing and CSV reporting |
| Render | Backend deployment |
| Streamlit Community Cloud | Frontend deployment |

---

## Dataset and Model Training

The model was developed using the prepared **Empty Shelf Detection V2** dataset.

### Dataset Distribution

| Dataset Split | Images |
|---|---:|
| Training | 966 |
| Validation | 205 |
| Testing | 206 |
| **Total** | **1,377** |

### Dataset Preparation

The dataset contains two detection categories:

- Product annotations mapped to `Stocked` (Class 0).
- Missing-product annotations mapped to `Empty` (Class 1).

Preparation included exact duplicate removal and source grouping, as documented in the `dataset_v2` directory.

### Training Configuration

| Configuration | Value |
|---|---|
| Model | YOLO11n |
| Initialization | Official pretrained weights |
| Input Resolution | 960 pixels |
| Dataset | Empty Shelf Detection V2 |
| Classes | 2 |
| Training Images | 966 |
| Validation Images | 205 |
| Test Images | 206 |

### Training Resources

The repository includes the following training and evaluation resources:

```text
training/
├── train.py
├── validate_data.py
├── evaluate.py
├── results/
└── detection_evaluation.json
```

The trained V2 model weights are included in the repository. Retraining is not required to run the deployed application.

**Dataset availability:** The original dataset archive is maintained separately in Google Drive and is not included as a complete dataset in this repository.

---

## Model Evaluation

The existing V2 YOLO11n model was evaluated using **206 held-out test images**.

### Object Detection Performance

| Evaluation Metric | Result |
|---|---:|
| Precision | 76.90% |
| Recall | 67.34% |
| mAP@50 | 73.47% |
| mAP@50-95 | 40.58% |
| Empty-Class Recall | 50.67% |

These results represent object-detection performance. They should not be interpreted as shelf-level decision accuracy, physical inventory accuracy, or verified restocking accuracy.

The empty-class recall highlights an important opportunity to improve missing-product detection.

### Proposed Development Targets

The following are future performance targets, not experimentally achieved results.

| Metric | Proposed Target |
|---|---:|
| Detection mAP@50 | ≥ 70% |
| Shelf-Level Alert Recall | ≥ 80% |
| False-Alert Rate | ≤ 15% |
| Processing Time | ≤ 5 seconds |

### Additional Shelf-Level Evaluation

An additional evaluation workflow is available to measure shelf-level alert presence against dataset annotations.

To execute it:

1. Copy the prepared `dataset_v2/images` and `dataset_v2/labels` directories into the project's dataset directory.
2. Validate the dataset.
3. Run the evaluation workflow.

```bash
python training/validate_data.py

python training/evaluate.py --device 0 --imgsz 960
```

The resulting `training/shelf_evaluation.json` can be copied back into the project for dashboard reporting.

Independent physical occupancy and alert severity have not yet been established. The previous zone-based evaluation should not be reused for the current detection approach.

---

## Installation and Local Execution

### Prerequisites

- Python installed.
- pip package manager.
- Git.
- Project dependencies from `requirements.txt`.

### 1. Clone the Repository

```bash
git clone https://github.com/yesha75/RetailShelfAI.git

cd RetailShelfAI
```

### 2. Create a Virtual Environment

For Windows PowerShell:

```powershell
python -m venv venv

.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run Automated Tests

```bash
python -m pytest -q
```

### 5. Start the FastAPI Backend

```bash
python -m uvicorn backend.main:app --reload
```

Backend API:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

### 6. Launch the Streamlit Frontend

Open a second activated terminal:

```bash
python -m streamlit run frontend/app.py
```

The local application will be available at:

http://localhost:8501

---

## Production Deployment

The application is deployed using two independent cloud services.

### Frontend Deployment

**Platform:** Streamlit Community Cloud

**Production URL:**

https://retailshelfai-pcksvqweb6njv7wjk3vlnz.streamlit.app/

The deployed Streamlit application communicates with the production FastAPI backend.

### Backend Deployment

**Platform:** Render

**Production URL:**

https://retailshelfai.onrender.com

**API Documentation:**

https://retailshelfai.onrender.com/docs

**Production Start Command:**

```bash
uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

The V2 model weights must remain accessible at the expected model path in the deployed environment.

---

## Project Structure

```text
RetailShelfAI/
│
├── backend/
│   └── main.py
│
├── frontend/
│   └── app.py
│
├── models/
│   └── YOLO11n V2 model weights
│
├── dataset_v2/
│   └── Dataset preparation resources
│
├── training/
│   ├── train.py
│   ├── validate_data.py
│   ├── evaluate.py
│   ├── results/
│   └── detection_evaluation.json
│
├── tests/
│
├── requirements.txt
├── README.md
├── RUBRIC.md
├── TEST_RESULTS.md
└── TRAINING_GUIDE.md
```

---

## Limitations

RetailShelfAI is a visual decision-support application. Its results depend on image quality, object visibility, model generalization, and annotation completeness.

Known limitations include:

- **Empty-region recall:** Some missing-product regions may not be detected.
- **Class imbalance:** Differences in class representation can affect model performance.
- **Occlusion:** The V2 model does not have a separately trained occlusion category.
- **Lighting:** Glare and inconsistent illumination can affect detection.
- **Camera perspective:** Changes in viewing angle can influence bounding-box predictions.
- **Small objects:** Small or partially visible products may be missed.
- **Physical occupancy:** Vacancy is estimated from detected image footprints rather than actual shelf dimensions.

The application should therefore be used to support replenishment decisions, with manual or physical verification when necessary.

---

## Future Improvements

Potential development directions include:

- Improving empty-region detection recall through additional training data.
- Expanding the dataset with more diverse shelf layouts and lighting conditions.
- Improving detection robustness for partially visible products.
- Developing independent shelf-level occupancy validation.
- Measuring alert recall and false-alert rates using a dedicated evaluation dataset.
- Improving batch-processing performance.
- Adding historical shelf analysis and inventory trend reporting.
- Exploring model optimization for faster inference.

---

## Conclusion

RetailShelfAI demonstrates how deep learning and computer vision can be applied to retail shelf monitoring and inventory decision support.

By combining fine-tuned YOLO11n object detection, OpenCV image processing, vacancy estimation, evidence validation, and automated alert classification, the application converts shelf photographs into actionable visual insights.

The project also demonstrates an end-to-end machine learning deployment workflow, integrating model training and evaluation with a FastAPI backend and an interactive Streamlit frontend.

**Project:** RetailShelfAI  
**Domain:** Computer Vision and Artificial Intelligence  
**Model:** Fine-Tuned YOLO11n V2  
**Backend:** FastAPI  
**Frontend:** Streamlit  
**Deployment:** Render and Streamlit Community Cloud

### Links

- **[Launch Live Application](https://retailshelfai-pcksvqweb6njv7wjk3vlnz.streamlit.app/)**
- **[GitHub Repository](https://github.com/yesha75/RetailShelfAI)**
- **[Backend API](https://retailshelfai.onrender.com)**
- **[API Documentation](https://retailshelfai.onrender.com/docs)**
