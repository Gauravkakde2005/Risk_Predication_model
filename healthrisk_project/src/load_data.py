from datasets import load_dataset
import pandas as pd

def load_healthrisk():
    ds = load_dataset("lvimuth/HealthRisk-1500-Medical-Risk-Prediction")
    hf = ds[list(ds.keys())[0]] if isinstance(ds, dict) else ds
    df = hf.to_pandas()
    return df

if __name__ == "__main__":
    df = load_healthrisk()
    print(df.head())
    print(df['Risk_Level'].value_counts())
