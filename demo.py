"""Run the notebook's own preprocessing and baseline cells on the public Titanic passenger list.

Uses data/train.csv from Kaggle when it exists. Otherwise it downloads the 1,309-passenger list from OpenML
(https://www.openml.org/d/40945) and maps it to Kaggle's column names. Nothing here re-implements the notebook:
each step below executes a cell of titanic.ipynb.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parent
COLUMNS = {
    "survived": "Survived", "pclass": "Pclass", "name": "Name", "sex": "Sex", "age": "Age", "sibsp": "SibSp",
    "parch": "Parch", "ticket": "Ticket", "fare": "Fare", "cabin": "Cabin", "embarked": "Embarked",
}


def cell(text):
    """Return the source of the 1st notebook code cell that contains the text."""
    notebook = json.loads((ROOT / "titanic.ipynb").read_text(encoding="utf-8"))
    for item in notebook["cells"]:
        source = "".join(item["source"])
        if item["cell_type"] == "code" and text in source:
            return source
    raise SystemExit(f"Notebook cell not found: {text}")


def load_passengers():
    local = ROOT / "data" / "train.csv"
    if local.exists():
        return pd.read_csv(local), "data/train.csv (Kaggle)"
    raw = fetch_openml("titanic", version=1, as_frame=True, parser="auto").frame
    frame = raw[list(COLUMNS)].rename(columns=COLUMNS)
    for column in ("Name", "Sex", "Ticket", "Cabin", "Embarked"):
        frame[column] = frame[column].astype(object).where(frame[column].notna(), np.nan)
    for column in ("Survived", "Pclass", "SibSp", "Parch"):
        frame[column] = frame[column].astype(int)
    frame.insert(0, "PassengerId", range(1, len(frame) + 1))
    return frame, "OpenML dataset 40945"


def main():
    passengers, source = load_passengers()
    print(f"Passengers: {len(passengers)} from {source}")
    space = {
        "pd": pd, "np": np, "train_test_split": train_test_split, "cross_val_score": cross_val_score,
        "accuracy_score": accuracy_score, "confusion_matrix": confusion_matrix,
        "classification_report": classification_report, "LogisticRegression": LogisticRegression,
        "RandomForestClassifier": RandomForestClassifier, "MLPClassifier": MLPClassifier,
        "train_df": passengers.copy(), "test_df": passengers.drop(columns="Survived").head(10),
    }
    exec(cell("# Step 1: Handling missing values"), space)
    exec(cell("# The validation rows were separated"), space)
    print(f"Split before preprocessing: {len(space['X_train'])} training rows, {len(space['X_val'])} validation rows")
    exec(cell("# Step 2: Logistic Regression"), space)
    exec(cell("# Step 3: RandomForest"), space)

    guess = max(space["y_val"].mean(), 1 - space["y_val"].mean())
    print("\nValidation accuracy of the current notebook code")
    print(f"  always guess the larger class  {guess:.4f}")
    scores = {}
    for name, key in (("logistic regression", "logreg"), ("random forest", "rf")):
        scores[name] = accuracy_score(space["y_val"], space[key].predict(space["X_val"]))
        print(f"  {name:<30} {scores[name]:.4f}")
    if min(scores.values()) <= guess:
        sys.exit("FAILED: a model is no better than guessing")
    print("OK: both baselines beat guessing")


if __name__ == "__main__":
    main()
