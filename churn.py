"""Reproduce the CM2604 churn analysis from the original Kaggle CSV."""
from hashlib import sha256
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT = ROOT / "results"
SEED = 42
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]


def read_data():
    expected = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
    if sha256(CSV.read_bytes()).hexdigest() != expected:
        raise ValueError("Use the original CSV from the Kaggle zip file.")
    df = pd.read_csv(CSV)
    assert df.shape == (7043, 21) and df.customerID.is_unique
    assert set(df.Churn) == {"Yes", "No"}
    blank = df.TotalCharges.str.strip().eq("")
    assert blank.sum() == 11 and (blank == df.tenure.eq(0)).all()
    df.loc[blank, "TotalCharges"] = "0"
    df["TotalCharges"] = pd.to_numeric(df.TotalCharges)
    assert not df.isna().any().any() and (df[NUM] >= 0).all().all()
    df["Churn"] = df.Churn.eq("Yes").astype(int)
    print("Full sample", df.Churn.value_counts().to_dict())
    return df.drop(columns="customerID")


def explore(train):
    train[NUM].describe().T.to_csv(OUT / "summary.csv")
    train.groupby("Churn")[NUM].median().to_csv(OUT / "medians.csv")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = read_data()
    train, test = train_test_split(data, test_size=0.2, random_state=SEED,
                                   stratify=data.Churn)
    assert train.index.intersection(test.index).empty
    explore(train)
