# Telco customer churn

This project compares K-nearest neighbours, logistic regression and random forest using the IBM sample published by [BlastChar on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). The target records whether a customer left in the last month.

## Run the experiment

Use Python 3.12. Extract the original Kaggle archive into `data/` so that the file is named `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Keep the original line endings. The script checks the SHA-256 digest before reading the CSV. The raw data belongs to its original authors.

From this directory on macOS or Linux, set up the environment once.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

For each run, use the following command. It replaces the generated results.

```sh
.venv/bin/python churn.py
```

On Windows use `py -3.12 -m venv .venv` and replace `.venv/bin/python` with `.venv\Scripts\python.exe`.

## Read the outputs

The script reserves a stratified 20% test set. It explores the training rows and uses five stratified folds to compare 46 parameter combinations. Training folds determine the encodings, scaling and model choice. The seed is 42.

| Files under results/ | Contents |
| --- | --- |
| rates.png, charges.png | Training churn rates and median bills by service and outcome |
| group_0.csv to group_3.csv | Contract, tenure, internet service, then contract by tenure. The sum counts leavers and the mean gives the churn rate. |
| summary.csv, medians.csv | Training distributions and outcome medians |
| charges.csv, service_counts.csv | Median bills and group sizes. Outcome 1 means left and 0 means stayed. |
| KNN_cv.csv, Logistic_cv.csv, Forest_cv.csv | Every parameter combination, five validation F1 scores, their mean and standard deviation |
| scores.csv | Baseline and tuned test metrics and confusion counts alongside validation F1 |
| audit.csv | Group errors for the model selected by validation F1 |

The validation choice was balanced logistic regression with C = 10. It found 294 of 374 leavers and flagged 291 customers who stayed. The tuned forest recorded the highest test F1. These results describe one split of one snapshot. The data cannot show whether contacting a particular customer would change their decision.

The analysis uses CM2604 teaching materials on preprocessing, supervised learning, ensembles, evaluation and ethics. OpenAI Codex assisted with the code, execution, analysis and writing.
