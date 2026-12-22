"""
Fit one logistic regression for pre-eclampsia (pe) and write test-set
predictions plus three treatment decisions.

Edit the three constants below, then run the script with no arguments.
"""

# ---- Edit these before running ----
INPUT_CSV = "/home/aharonox/Decisions/UK_clean.csv"
OUTPUT_CSV = "/home/aharonox/Decisions/output.csv"
RISK_THRESHOLD = 0.10
# -----------------------------------

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20

OUTCOME = "pe"
EXCLUDED = ["aspirin", "pe", "pe_preterm", "ga_delivery"]
CATEGORICAL = ["cohort"]  # any other non-numeric column is also treated as categorical


def build_model(numeric_cols, categorical_cols):
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("logreg", LogisticRegression(max_iter=1000)),
    ])


def main():
    if not 0.0 <= RISK_THRESHOLD <= 1.0:
        raise ValueError("RISK_THRESHOLD must be between 0 and 1")

    df = pd.read_csv(INPUT_CSV)

    y = df[OUTCOME]
    if y.isna().any() or not set(y.unique()) <= {0, 1}:
        raise ValueError("'pe' must be binary (0/1) with no missing values")

    X = df.drop(columns=EXCLUDED)
    categorical_cols = [
        c for c in X.columns
        if c in CATEGORICAL or not pd.api.types.is_numeric_dtype(X[c])
    ]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]
    X[categorical_cols] = X[categorical_cols].astype("object")

    # Reproducible 80/20 split, stratified by the outcome
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # Preprocessing is fit inside the pipeline, on training rows only
    model = build_model(numeric_cols, categorical_cols)
    model.fit(X_train, y_train)

    prob = model.predict_proba(X_test)[:, 1]

    out = pd.DataFrame({
        "row_index": X_test.index,
        "pe": y_test.to_numpy(),
        "pred_prob": prob,
        "treat_none": 0,
        "treat_all": 1,
        "treat_threshold": (prob > RISK_THRESHOLD).astype(int),
    })
    out.to_csv(OUTPUT_CSV, index=False)


if __name__ == "__main__":
    main()
