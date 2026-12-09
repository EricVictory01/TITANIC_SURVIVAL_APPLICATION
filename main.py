"""
main.py - FastAPI app that serves the trained Titanic pipeline.
Run locally:  uvicorn main:app --reload     (from inside the api/ folder)
Swagger UI :  http://127.0.0.1:8000/docs
"""
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Load the saved pipeline once, when the server starts.
MODEL_PATH = Path(__file__).parent / "titanic_pipeline.joblib"
pipeline = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Send passenger details, get back whether they would have survived the Titanic.",
    version="1.0.0",
)

# Allow the Streamlit frontend (a different website) to call this API.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Passenger(BaseModel):
    """Input schema: FastAPI validates every request against this."""
    Pclass: Literal[1, 2, 3] = Field(..., description="Ticket class: 1, 2 or 3", examples=[3])
    Sex: Literal["male", "female"] = Field(..., examples=["male"])
    Age: float = Field(..., ge=0, le=120, description="Age in years", examples=[22])
    SibSp: int = Field(..., ge=0, le=10, description="Siblings/spouses aboard", examples=[1])
    Parch: int = Field(..., ge=0, le=10, description="Parents/children aboard", examples=[0])
    Fare: float = Field(..., ge=0, le=600, description="Ticket fare in pounds", examples=[7.25])
    Embarked: Literal["S", "C", "Q"] = Field(
        ..., description="Port: S=Southampton, C=Cherbourg, Q=Queenstown", examples=["S"])


class Prediction(BaseModel):
    """Output schema."""
    prediction: int = Field(description="1 = survived, 0 = died")
    result: str
    survival_probability: float = Field(description="Probability of survival (0 to 1)")


@app.get("/")
def home():
    """Welcome message - confirms the API is up."""
    return {"message": "Titanic Survival API is running. Open /docs to try it."}


@app.get("/health")
def health():
    """Health check used by Render."""
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(passenger: Passenger):
    """Predict survival for one passenger."""
    row = pd.DataFrame([passenger.model_dump()])        # one-row table, like the training data
    pred = int(pipeline.predict(row)[0])                # 0 or 1
    prob = float(pipeline.predict_proba(row)[0][1])     # probability of class 1 (survived)
    return Prediction(prediction=pred,
                      result="Survived" if pred == 1 else "Did not survive",
                      survival_probability=round(prob, 4))
