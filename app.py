
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator


# Model storage
models = {}


# Load models ONCE when application starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    global models

    model_path = Path(__file__).parent / "ticket_classifier_models.joblib"
    models = joblib.load(model_path)

    print("ML models loaded successfully!")

    yield

    models.clear()


app = FastAPI(
    title="Customer Ticket Classification API",
    description="Predict ticket category and priority",
    version="1.0",
    lifespan=lifespan
)


# Input validation
class TicketRequest(BaseModel):
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        if not value.strip():
            raise ValueError("Text cannot be empty")
        return value.strip()


class BatchRequest(BaseModel):
    tickets: list[TicketRequest] = Field(min_length=1)


# Prediction function
def predict_ticket(text: str):

    category_model = models["category_model"]
    priority_model = models["priority_model"]

    category = category_model.predict([text])[0]
    priority = priority_model.predict([text])[0]

    category_probability = np.max(
        category_model.predict_proba([text])[0]
    )

    priority_probability = np.max(
        priority_model.predict_proba([text])[0]
    )

    confidence = float(
        (category_probability + priority_probability) / 2
    )

    return {
        "category": str(category),
        "priority": str(priority),
        "confidence": round(confidence, 4)
    }


# Health endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": bool(models)
    }


# Single ticket prediction
@app.post("/predict")
def predict(request: TicketRequest):

    return predict_ticket(request.text)


# Bonus: Batch prediction
@app.post("/predict-batch")
def predict_batch(request: BatchRequest):

    return {
        "predictions": [
            predict_ticket(ticket.text)
            for ticket in request.tickets
        ]
    }
