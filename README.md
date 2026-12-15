
# Customer Ticket Classification API

## Project Description

This project uses Machine Learning and FastAPI to classify customer support tickets.

It predicts:
- Ticket Category
- Ticket Priority
- Prediction Confidence

## Technologies Used

- Python
- Scikit-learn
- TF-IDF
- Logistic Regression
- FastAPI
- Pydantic
- Pytest

## Installation

Install dependencies:

```bash
pip install fastapi uvicorn httpx pytest joblib scikit-learn numpy
```

## Run the API

```bash
uvicorn app:app --reload
```

API address:

http://127.0.0.1:8000

Swagger documentation:

http://127.0.0.1:8000/docs

## Health Check

```bash
curl http://127.0.0.1:8000/health
```

## Predict a Ticket

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d "{\"text\":\"I was charged twice\"}"
```

Example response:

```json
{
  "category": "Billing",
  "priority": "High",
  "confidence": 0.93
}
```

Actual predictions and confidence depend on the trained models.

## Batch Prediction

```bash
curl -X POST "http://127.0.0.1:8000/predict-batch" -H "Content-Type: application/json" -d "{\"tickets\":[{\"text\":\"I was charged twice\"},{\"text\":\"My application keeps crashing\"}]}"
```

## Run Tests

```bash
pytest -v
```

## Features

- Models loaded once at application startup.
- Pydantic input validation.
- Empty text returns HTTP 422.
- Health monitoring endpoint.
- Single ticket prediction.
- Batch ticket prediction.
- Automated API testing.

## Automated Testing

Run the API test suite using:

python -m pytest -v

The test suite covers:
- Health endpoint
- Ticket prediction
- Empty text validation
- Missing text validation
- Batch prediction
- Empty batch validation

All six tests passed during development.
