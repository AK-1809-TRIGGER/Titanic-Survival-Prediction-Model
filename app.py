"""FastAPI entry point (uvicorn app:app)."""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from predictor import get_pipeline, predict_passenger


@asynccontextmanager
async def lifespan(app):
    # Fail at startup if neither training nor loading succeeds.
    get_pipeline()
    yield


app = FastAPI(
    title="Titanic Survival Predictor API",
    description="Educational historical dataset classifier, not a survival guarantee.",
    version="2.0.0",
    lifespan=lifespan,
)


class PassengerInput(BaseModel):
    pclass: int = Field(..., ge=1, le=3)
    sex: Literal["male", "female"]
    age: float | None = Field(..., ge=0, le=100, allow_inf_nan=False)
    fare: float | None = Field(..., ge=0, allow_inf_nan=False)

    @field_validator("sex", mode="before")
    @classmethod
    def normalize_sex(cls, value):
        return value.strip().lower() if isinstance(value, str) else value


class PredictionOutput(BaseModel):
    survived: bool
    probability: float = Field(..., ge=0, le=1)
    message: str


@app.get("/")
def root():
    return {"message": "Titanic Survival Prediction API is running"}


@app.post("/predict", response_model=PredictionOutput)
def predict(passenger: PassengerInput):
    survived, probability = predict_passenger(**passenger.model_dump())
    outcome = "survived" if survived else "did not survive"
    message = f"Historical model predicts: {outcome}. Survival probability: {probability:.1%}"
    return PredictionOutput(
        survived=survived, probability=round(probability, 4), message=message
    )


@app.get("/health")
def health():
    get_pipeline()
    return {"status": "ok"}
