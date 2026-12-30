---
title: Reservation Cancellation Prediction
emoji: 🏨
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
---

# Reservation Cancellation Prediction (Kaggle Playground Series S3E7)

Binary classification project predicting hotel reservation cancellations using a modular scikit-learn workflow and Streamlit interface.

## Dataset
- `train.csv`: 42,100 rows
- `test.csv`: 28,068 rows
- Target: `booking_status`
- Metric: ROC-AUC

## Feature Engineering
- `total_nights`: `no_of_weekend_nights + no_of_week_nights`
- `total_guests`: `no_of_adults + no_of_children`
- `total_revenue_proxy`: `avg_price_per_room * total_nights`
- `weekend_ratio`: `no_of_weekend_nights / (total_nights + 1)`
- One-hot encoding with train-test column alignment (`align`, 34 features total)

## Results
- Baseline `GradientBoostingClassifier`: ~0.8084 accuracy, **0.8821 ROC-AUC**
- Final `HistGradientBoostingClassifier` (with engineered features): **0.8952 ROC-AUC**
- Submission file: `submission.csv` (28,068 rows, probability outputs in `[0.0005, 0.9837]`, 0 nulls)

## Files
- `app.py`: Streamlit inference app
- `requirements.txt`: Python dependencies
- `model.joblib`: Saved `HistGradientBoostingClassifier` model
- `feature_columns.joblib`: Ordered list of 34 training feature columns

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py

## Live Demo
Streamlit App: https://hotel-booking-cancel-app.streamlit.app
