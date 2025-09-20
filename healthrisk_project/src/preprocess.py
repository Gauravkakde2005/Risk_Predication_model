import re
import pandas as pd
from sklearn.preprocessing import LabelEncoder

TEXT_COLS = ['Symptoms', 'Doctor_Notes', 'Medical_History', 'Lab_Reports', 'Medications', 'Lifestyle']

def combine_row_text(r):
    parts = [str(r.get(c,'')) for c in TEXT_COLS if r.get(c)]
    return " . ".join([p for p in parts if p and p.strip()!=''])

def clean_text(s):
    s = s.lower()
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'[^a-z0-9\.,;:\-\/ ]', ' ', s)
    return s.strip()

def preprocess(df):
    df['text'] = df.apply(combine_row_text, axis=1).fillna("").apply(clean_text)
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce').fillna(df['Age'].median())
    
    le = LabelEncoder()
    df['label'] = le.fit_transform(df['Risk_Level'].astype(str))
    label_map = {i: lab for i, lab in enumerate(le.classes_)}
    return df, le, label_map
