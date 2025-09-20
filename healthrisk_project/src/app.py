from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from inference import predict_transformer
import uvicorn

app = FastAPI(title="Medical Risk Prediction API")

# Enable CORS for all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],       # Allow all methods (GET, POST, OPTIONS, etc.)
    allow_headers=["*"],       # Allow all headers
)

class Patient(BaseModel):
    Symptoms: str = ""
    Doctor_Notes: str = ""
    Medical_History: str = ""
    Lab_Reports: str = ""
    Medications: str = ""
    Lifestyle: str = ""
    Age: int = None

@app.post("/predict")
def predict(p: Patient):
    text = " . ".join([
        p.Symptoms,
        p.Doctor_Notes,
        p.Medical_History,
        p.Lab_Reports,
        p.Medications,
        p.Lifestyle
    ])
    pred, probs = predict_transformer(text)
    return {"prediction": pred, "probabilities": probs}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
