"""Reproduce the CM2604 churn analysis from the original Kaggle CSV."""
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
    months = pd.cut(train.tenure, [-1, 12, 24, 48, 72],
                    labels=["0-12", "13-24", "25-48", "49-72"])
    groups = {"Contract": train.Contract, "Tenure (months)": months,
              "Internet service": train.InternetService}
    groups["Contract by tenure"] = [train.Contract, months]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), layout="constrained")
    for i, (title, key) in enumerate(groups.items()):
        table = train.groupby(key, observed=True).Churn.agg(["size", "sum", "mean"])
        table.to_csv(OUT / f"group_{i}.csv")
        if i == 3:
            continue
        ax = axes[i]
        rates = table["mean"] * 100
        x = np.arange(len(table))
        bars = ax.bar(x, rates, width=.62, color="0.60")
        ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=11)
        labels = [f"{k.replace('Month-to-month', 'Monthly')}\nn={n:,}"
                  for k, n in table["size"].items()]
        labels = [v.replace("Fiber", "Fibre") for v in labels]
        ax.set(xticks=x, xticklabels=labels, ylim=(0, 55), yticks=[])
        ax.set_title(title, loc="left", weight="normal", pad=8)
        ax.axhline(train.Churn.mean() * 100, color="black", ls="--", lw=1.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    fig.savefig(OUT / "rates.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = read_data()
    train, test = train_test_split(data, test_size=0.2, random_state=SEED,
                                   stratify=data.Churn)
    assert train.index.intersection(test.index).empty
    explore(train)
