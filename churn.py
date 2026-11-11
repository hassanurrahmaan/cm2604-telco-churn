"""Reproduce the CM2604 churn analysis from the original Kaggle CSV."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def read_data():
    df = pd.read_csv(CSV)
    blank = df.TotalCharges.str.strip().eq("")
    df.loc[blank, "TotalCharges"] = "0"
    df["TotalCharges"] = pd.to_numeric(df.TotalCharges)
    df["Churn"] = df.Churn.eq("Yes").astype(int)
    print("Full sample", df.Churn.value_counts().to_dict())
    return df.drop(columns="customerID")


if __name__ == "__main__":
    data = read_data()
