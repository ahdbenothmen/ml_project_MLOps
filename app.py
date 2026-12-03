import logging
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.prediction import predict
from src.train import MODEL_PATH, load_model

logger = logging.getLogger("uvicorn")

app = FastAPI(title="Churn Prediction API", version="1.0")

try:
    model = load_model()
    logger.info("Model loaded from %s", MODEL_PATH)
except Exception as exc:
    model = None
    logger.error("Impossible de charger le modèle : %s", exc)


class Customer(BaseModel):
    CreditScore: int = Field(..., examples=[619])
    Gender: Literal["Male", "Female"] = Field(..., examples=["Female"])
    Age: int = Field(..., examples=[42])
    Tenure: int = Field(..., examples=[2])
    Balance: float = Field(..., examples=[0.0])
    NumOfProducts: int = Field(..., examples=[1])
    HasCrCard: int = Field(..., examples=[1])
    IsActiveMember: int = Field(..., examples=[1])
    EstimatedSalary: float = Field(..., examples=[101348.88])


@app.get("/")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict_route(customer: Customer):
    """Effectue une prédiction de churn à partir des caractéristiques du client."""
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    try:
        return predict(model, customer.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
