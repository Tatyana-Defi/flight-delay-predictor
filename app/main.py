"""FastAPI service.  Run:  uvicorn app.main:app --reload   (docs at /docs)"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import load, predict

app = FastAPI(title="DFW Flight Delay Predictor")


class Flight(BaseModel):
    airline: str = Field(..., examples=["AA"], description="IATA carrier code")
    dest: str = Field(..., examples=["LAX"], description="Destination airport code")
    month: int = Field(..., ge=1, le=12)
    day_of_week: int = Field(..., ge=0, le=6, description="Monday=0 ... Sunday=6")
    dep_hour: int = Field(..., ge=0, le=23, description="Scheduled departure hour")
    distance: float = Field(..., gt=0, description="Miles")


class Prediction(BaseModel):
    delay_probability: float
    will_delay: bool


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict_endpoint(f: Flight):
    try:
        load()
    except FileNotFoundError:
        raise HTTPException(503, "Model not trained yet - run `python -m src.train`.")
    return predict(f.airline, f.dest, f.month, f.day_of_week, f.dep_hour, f.distance)
