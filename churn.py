"""Reproduce the CM2604 churn analysis from the original Kaggle CSV."""
import os
from hashlib import sha256
from pathlib import Path

# Keep distance calculations consistent across runs.
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[key] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT = ROOT / "results"
SEED = 42
AUDIT = ["gender", "SeniorCitizen"]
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
    charge_plot(train)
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


def charge_plot(train):
    by_service = train.groupby(["InternetService", "Churn"])
    bills = by_service.MonthlyCharges.median().unstack()
    bills.loc["All"] = train.groupby("Churn").MonthlyCharges.median()
    bills = bills.loc[["All", "Fiber optic", "DSL", "No"]]
    bills.to_csv(OUT / "charges.csv")
    by_service.size().to_csv(OUT / "service_counts.csv")
    fig, ax = plt.subplots(figsize=(9, 2.85), layout="constrained")
    y = np.arange(4)
    for offset, label, colour, target in [
        (0.18, "Stayed", "0.77", 0), (-0.18, "Left", "0.18", 1)
    ]:
        bars = ax.barh(y + offset, bills[target], .32, label=label, color=colour)
        labels = [f"{v:.2f}" for v in bills[target]]
        ax.bar_label(bars, labels=labels, padding=5, fontsize=10)
    ax.set(yticks=y, yticklabels=["All accounts", "Fibre optic", "DSL",
                                "No internet"], xlim=(0, 112), xticks=[])
    ax.invert_yaxis()
    ax.legend(loc="lower right", ncol=2, frameon=False)
    ax.tick_params(length=0, pad=7, labelsize=11)
    ax.spines[:].set_visible(False)
    fig.savefig(OUT / "charges.png", dpi=220)
    plt.close(fig)


def features(df):
    x = df.drop(columns=["Churn", *AUDIT]).copy()
    # Keep access type separately so absence is not counted for every add-on.
    x = x.replace({"No internet service": "No", "No phone service": "No"})
    x["tenure"] = np.log1p(x.tenure)
    return x


def fit_models(x, y):
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    categories = x.columns.difference(NUM).tolist()
    models = {
        "KNN": (KNeighborsClassifier(), {
            "n_neighbors": [5, 11, 21, 41, 81],
            "weights": ["uniform", "distance"], "p": [1, 2]}),
        "Logistic": (LogisticRegression(max_iter=2000), {
            "C": [0.01, 0.1, 1, 10], "class_weight": [None, "balanced"]}),
        "Forest": (RandomForestClassifier(random_state=SEED), {
            "max_depth": [6, 12, None], "min_samples_leaf": [1, 5, 15],
            "class_weight": [None, "balanced"]})
    }
    fits = {}
    for name, (model, grid) in models.items():
        scaler = "passthrough" if name == "Forest" else StandardScaler()
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        prep = ColumnTransformer([("num", scaler, NUM),
                                  ("cat", encoder, categories)])
        pipe = Pipeline([("prepare", prep), ("model", model)])
        params = {"model__" + key: values for key, values in grid.items()}
        search = GridSearchCV(pipe, params, scoring="f1", cv=folds,
                              n_jobs=2, error_score="raise")
        search.fit(x, y)
        scores = pd.DataFrame(search.cv_results_)
        cols = ["params", "mean_test_score", "std_test_score"]
        cols += [f"split{i}_test_score" for i in range(5)]
        scores[cols].to_csv(OUT / f"{name}_cv.csv", index=False)
        # Each grid contains the original model's default settings.
        default = {key: pipe.get_params()[key] for key in params}
        base = scores.index[scores.params == default].item()
        for setting, fitted, row in [
            ("Baseline", pipe.fit(x, y), base),
            ("Tuned", search.best_estimator_, search.best_index_)
        ]:
            fits[name, setting] = (fitted, scores.mean_test_score[row],
                                   scores.std_test_score[row])
        print(name, search.best_params_, search.best_score_, flush=True)
    return fits


def audit(test, prediction):
    rows = []
    for field in AUDIT:
        for group, part in test.groupby(field):
            tpred = prediction.loc[part.index]
            tn, fp, fn, tp = confusion_matrix(part.Churn, tpred).ravel()
            rows.append(dict(field=field, group=group, n=len(part),
                             tn=tn, fp=fp, fn=fn, tp=tp,
                             recall=tp/(tp+fn), fpr=fp/(fp+tn)))
    pd.DataFrame(rows).to_csv(OUT / "audit.csv", index=False)


def evaluate(fits, test):
    # Select by training folds before evaluating the held-out records.
    winner = max(fits, key=lambda key: fits[key][1])
    print("Selected by validation F1", winner)
    x, y = features(test), test.Churn
    rows = []
    for (model, setting), (pipe, mean, sd) in fits.items():
        p = pipe.predict_proba(x)[:, 1]
        pred = pd.Series((p > 0.5).astype(int), index=y.index)
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        rows.append(dict(model=model, setting=setting, cv_f1=mean, cv_sd=sd,
                         accuracy=accuracy_score(y, pred),
                         precision=precision_score(y, pred),
                         recall=recall_score(y, pred), f1=f1_score(y, pred),
                         auc=roc_auc_score(y, p), ap=average_precision_score(y, p),
                         tn=tn, fp=fp, fn=fn, tp=tp))
        if (model, setting) == winner:
            audit(test, pred)
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "scores.csv", index=False)
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = read_data()
    train, test = train_test_split(data, test_size=0.2, random_state=SEED,
                                   stratify=data.Churn)
    assert train.index.intersection(test.index).empty
    explore(train)
    fitted_models = fit_models(features(train), train.Churn)
    evaluate(fitted_models, test)
