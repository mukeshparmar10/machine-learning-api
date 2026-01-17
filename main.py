from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel
from typing import List

app = FastAPI()

class PredictionInput(BaseModel):
    features: List[float]

model = joblib.load("model.pkl")
@app.post("/predict")
def predict(data: PredictionInput):
    X = np.array(data.features).reshape(1, -1)
    prediction = model.predict(X)
    return {
        "prediction": prediction.tolist()
    }

