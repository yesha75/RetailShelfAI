# RetailShelfAI — whole-shelf edition
Computer vision decision support for retail managers and stock associates. One frontal shelf photograph per analysis; single or batch upload (20 images, 10 MB each). Uses the included V2 YOLO11n weights, not simulation. Crop to the shelf bay.

## Windows setup
From the folder containing this README:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn backend.main:app --reload
```
In a second activated terminal: `python -m streamlit run frontend/app.py`. Open http://localhost:8501. API docs: http://127.0.0.1:8000/docs.

## Decisions
Stocked confidence >= .35, empty confidence >= .50 (provisional). Rasterized union of confident bounding boxes avoids double counting; overlapping conflicting classes are excluded from the denominator. Vacancy is the empty-only footprint divided by the combined unambiguous detected footprint; occupancy is its complement. This is not true total shelf area or inventory. Less than 20% image coverage, substantial unmatched low-confidence or conflicting regions, or explicit occlusion trigger review and suppress percentages and severity escalation. V2 has no trained occlusion class. A confident non-conflicting gap still triggers an alert alongside review. Above 30% vacancy = priority; above 50% = critical, replacing original flagged-zone rule. No rows or zones. No confident gap with adequate evidence = Stocked (not proof of absence). No simulated mode.

## Evaluation
Existing V2 detection results: 206 held-out images, precision 76.90%, recall 67.34%, mAP50 73.47%, mAP50-95 40.58%; empty recall 50.67%. These are detection metrics, not decision accuracy. See training/detection_evaluation.json. The full dataset is not included. In Colab, copy the prepared dataset_v2/images and labels to this project's dataset_v2, run `python training/validate_data.py`, then `python training/evaluate.py --device 0 --imgsz 960`. This measures shelf-level alert presence against annotations; independent physical occupancy and severity are not established. Copy training/shelf_evaluation.json back for dashboard display. Manual labels in the dashboard support additional verification. Do not reuse old zone evaluation. Proposed targets: detection mAP50 >=70%, alert recall >=80%, false-alert rate <=15%, processing <=5s; report actual values, not targets. Limitations: class imbalance, missed gaps, glare, occlusion, camera angle, small objects, incomplete labels. 

## Data and training
Prepared Empty Shelf Detection V2: 966 train, 205 validation, 206 test images, mapped product to stocked=0, missing to empty=1; exact duplicate removal and source grouping as recorded in dataset_v2. Original dataset ZIP remains in Drive. Official pretrained YOLO11n fine-tuned at 960 px. See training/train.py and training/results/ for configuration. No retraining needed to launch.

## Presentation
Demonstrate actual predictions on stocked and partially stocked photos, priority and critical alerts when supported, manual review, batch analysis and CSV. Explain scope change from original zone-based proposal. Report detection metrics and measured decision results separately.
