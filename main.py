from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal, Annotated
import pickle
import pandas as pd
import os

# Create FastAPI app (MUST be at top level)
app = FastAPI()

# Check current directory (debug)
print("Current working directory:", os.getcwd())

# Load model safely
MODEL_PATH = "INSURENCE.pkl"

if not os.path.exists(MODEL_PATH):
    print("❌ Model file not found:", MODEL_PATH)
    INSURENCE = None
else:
    try:
        with open(MODEL_PATH, "rb") as f:
            INSURENCE = pickle.load(f)
        print("✅ Model loaded successfully")
    except Exception as e:
        print("❌ Error loading model:", e)
        INSURENCE = None


# Root route (IMPORTANT for testing)
@app.get("/")
def home():
    return {"message": "API is running successfully 🚀"}





# Health check
@app.get("/health")
def health_check():
    return {"status": "OK"}




# Input model
class UserInput(BaseModel):
    age: Annotated[int, Field(..., gt=0, lt=120)]
    sex: Literal["male", "female"]
    bmi: Annotated[float, Field(..., gt=0)]
    children: Annotated[int, Field(..., ge=0)]
    smoker: Literal["yes", "no"]
    region: str


# Prediction API
@app.post("/predict")
def predict_premium(data: UserInput):

    if INSURENCE is None:
        return {"error": "Model not loaded. Check .pkl file."}

    try:
        input_df = pd.DataFrame([{
            "age": data.age,
            "sex": data.sex,
            "bmi": data.bmi,
            "children": data.children,
            "smoker": data.smoker,
            "region": data.region
        }])

        prediction = INSURENCE.predict(input_df)[0]

        return {
            "predicted_charges": round(float(prediction), 2)
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))