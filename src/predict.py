"""Load the saved model and score a single flight."""
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.joblib"
_bundle = None


def bank(hour: int) -> str:  # keep identical to clean.py
    return "morning" if hour < 12 else "afternoon" if hour < 17 else "evening"


def load():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def predict(airline: str, dest: str, month: int, day_of_week: int,
            dep_hour: int, distance: float) -> dict:
    b = load()
    dest = dest.upper()
    row = pd.DataFrame([{
        "carrier": airline.upper(),
        "dest_top": dest if dest in b["top_dests"] else "OTHER",
        "bank": bank(dep_hour),
        "month": month,
        "day_of_week": day_of_week,
        "dep_hour": dep_hour,
        "distance": distance,
    }])[b["features"]]
    p = float(b["model"].predict_proba(row)[0, 1])
    return {"delay_probability": round(p, 4), "will_delay": p >= b["threshold"]}


if __name__ == "__main__":
    print(predict("AA", "LAX", 7, 4, 18, 1235))
