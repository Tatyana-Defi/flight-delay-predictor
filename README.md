# DFW Flight Delay Predictor

Predicts whether a flight departing DFW will leave 15+ minutes late, using only
information known at scheduling time, and serves the prediction with FastAPI.

Data: U.S. BTS On-Time Performance (Reporting Carrier). Split: train on 2024,
test on Jan-Jun 2025 (temporal split, no random shuffling).

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.download --start 2024-01 --end 2025-06   # ~18 zips; start with one month to test
python -m src.clean                                    # -> data/processed/dfw_clean.csv
python -m src.train --cutoff 2025-01-01                # -> models/best_model.joblib
uvicorn app.main:app --reload                          # http://127.0.0.1:8000/docs
```

Example request:
```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"airline":"AA","dest":"LAX","month":7,"day_of_week":4,"dep_hour":18,"distance":1235}'
```

## Features (all known before takeoff)
carrier, destination (top 20 + OTHER), month, day of week, scheduled departure hour,
departure bank (morning/afternoon/evening), distance.
Excluded as leakage: DEP_TIME, DEP_DELAY, ARR_DELAY, TAXI_OUT, ELAPSED_TIME, AIR_TIME,
and all *_DELAY cause columns.

## Results
_Fill in from `models/metrics.json` after training - don't invent numbers._

| Model | ROC AUC | Precision (delayed) | Recall (delayed) | Accuracy |
|---|---|---|---|---|
| Always on-time | 0.50 | - | 0 | |
| Logistic regression | | | | |
| Random forest | | | | |

## What drives delays
_Write up after viewing `models/feature_importance.png` and the logistic coefficients._

## Next steps
Weather join, HistGradientBoosting/XGBoost, threshold tuning on a validation set,
PostgreSQL prediction log, Streamlit dashboard.
