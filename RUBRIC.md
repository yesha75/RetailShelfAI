# Rubric coverage and scope amendment
1. Title: AI-Based Retail Shelf Gap Detection and Restocking Alert System.
2. Problem/users: retail managers and stock associates need visible shelf shortage alerts.
3. Data/CV: frontal still photographs, trained YOLO11n object detector, real V2 retail dataset, transfer learning; source details and split manifest in dataset_v2.
4. Backend: detected footprint union, gap alert, >30% priority, >50% critical, missing/conflicting evidence review. Scope amended from zone width/flagged-zone rule to whole-shelf detected area; no row inference.
5. UI: single/batch upload, annotated photos, counts, occupancy/vacancy estimates, priority and review queues, CSV, evaluation controls.
6. Evaluation: genuine held-out detection results included. Revised alert benchmark code and manual verification UI included; actual revised decision metrics pending execution. Proposed targets and limitations in README. No claim of measured physical inventory accuracy.
7. Scope/plan: one frontal shelf per image; backend, frontend, training and demonstration workflow in README. Local actual-model end-to-end verification still required.
Core: actual model predictions drive restocking decisions, rather than just drawing boxes. No simulation.
