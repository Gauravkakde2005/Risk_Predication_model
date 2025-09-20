import joblib
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ---------------- Classical model ---------------- #
pipe = joblib.load("models/tfidf_logreg.pkl")
le = joblib.load("models/label_encoder.pkl")
label_map = {i: lab for i, lab in enumerate(le.classes_)}

def predict_classical(text: str):
    pred = pipe.predict([text])[0]
    proba = pipe.predict_proba([text])[0]
    return label_map[pred], proba.tolist()

# ---------------- Transformer model ---------------- #
# Load Bio_ClinicalBERT directly from Hugging Face
MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(le.classes_))

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def predict_transformer(text: str):
    inputs = tokenizer(text, truncation=True, padding=True, return_tensors="pt", max_length=256).to(device)
    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1).cpu().detach().numpy()[0]
    pred = int(np.argmax(probs))
    return label_map[pred], probs.tolist()
