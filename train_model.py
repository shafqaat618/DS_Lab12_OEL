from pathlib import Path
import json
import zipfile
import urllib.request

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error, accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
CSV_PATH = DATA_DIR / "hour.csv"
ZIP_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
CUTOFF = 100
RANDOM_STATE = 42
FEATURES = ["season", "yr", "mnth", "hr", "holiday", "weekday",
            "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
TARGET = "cnt"

def get_data():
    DATA_DIR.mkdir(exist_ok=True)
    if not CSV_PATH.exists():
        print("Downloading the UCI Bike Sharing dataset...")
        zip_path = DATA_DIR / "bike_sharing.zip"
        urllib.request.urlretrieve(ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            member = next(n for n in zf.namelist() if n.endswith("hour.csv"))
            with zf.open(member) as src, open(CSV_PATH, "wb") as dst:
                dst.write(src.read())
        zip_path.unlink(missing_ok=True)
    return pd.read_csv(CSV_PATH)

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    df = get_data()
    print("\n--- Pandas investigation ---")
    print("Shape before cleaning:", df.shape)
    print("\nData types and non-null counts:")
    df.info()
    print("\nMissing values:\n", df.isna().sum())
    print("\nDuplicated rows:", int(df.duplicated().sum()))

    # Keep repeated measurements unless they are exact duplicate rows.
    before = len(df)
    df = df.drop_duplicates().copy()
    after = len(df)
    print(f"Rows before/after exact-duplicate cleaning: {before}/{after}")
    print("Cleaning decision: remove only exact duplicate rows; repeated hourly "
          "measurements are retained because they can represent different dates.")

    # Keep only known-in-advance fields. casual and registered are excluded:
    # they sum to cnt and would reveal the outcome.
    data = df[FEATURES + [TARGET]].copy()
    data = data.dropna(subset=[TARGET])
    X = data[FEATURES]
    y = data[TARGET].astype(float)
    labels = (y >= CUTOFF).astype(int)

    # Reserve test first, then create validation from the remaining 80%.
    X_dev, X_test, y_dev, y_test, c_dev, c_test = train_test_split(
        X, y, labels, test_size=0.20, random_state=RANDOM_STATE, stratify=labels
    )
    X_train, X_val, y_train, y_val, c_train, c_val = train_test_split(
        X_dev, y_dev, c_dev, test_size=0.25, random_state=RANDOM_STATE,
        stratify=c_dev
    )
    for name, c in [("train", c_train), ("validation", c_val), ("test", c_test)]:
        if c.nunique() != 2:
            raise ValueError(f"Both classes must occur in {name}; change split strategy.")
    print("\nSplit sizes:", {"train": len(X_train), "validation": len(X_val), "test": len(X_test)})
    print("\nTraining class counts (0=below 100, 1=100 or more):\n", c_train.value_counts().sort_index())
    print("\nTraining grouped summary by hour:\n",
          pd.DataFrame({"rentals": y_train, "alert": c_train}).groupby("alert")["rentals"].agg(["count", "mean", "median", "max"]))

    # A simple summary supports the selected known-in-advance time/weather features.
    print("\nMean rentals by hour (training rows):\n",
          pd.DataFrame({"hour": X_train["hr"], "rentals": y_train}).groupby("hour")["rentals"].mean().round(1))

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), FEATURES)
    ])
    regression = Pipeline([
        ("preprocess", preprocessor),
        ("model", LinearRegression())
    ])
    regression.fit(X_train, y_train)
    val_reg_pred = regression.predict(X_val)
    baseline_value = float(y_train.median())
    baseline_pred = np.full(len(y_val), baseline_value)
    regression_val_mae = mean_absolute_error(y_val, val_reg_pred)
    baseline_val_mae = mean_absolute_error(y_val, baseline_pred)

    classifiers = {
        "Logistic Regression": Pipeline([
            ("preprocess", ColumnTransformer([("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), FEATURES)])),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))
        ]),
        "Decision Tree": Pipeline([
            ("preprocess", preprocessor),
            ("model", DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=RANDOM_STATE))
        ]),
        "Random Forest": Pipeline([
            ("preprocess", preprocessor),
            ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                             class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1))
        ]),
        "Support Vector Machine (SVM)": Pipeline([
            ("preprocess", ColumnTransformer([("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), FEATURES)])),
            ("model", SVC(C=2.0, kernel="rbf", class_weight="balanced"))
        ])
    }

    comparison = {}
    fitted = {}
    for name, pipe in classifiers.items():
        pipe.fit(X_train, c_train)
        pred = pipe.predict(X_val)
        comparison[name] = {
            "recall": float(recall_score(c_val, pred, zero_division=0)),
            "precision": float(precision_score(c_val, pred, zero_division=0)),
            "f1": float(f1_score(c_val, pred, zero_division=0)),
            "accuracy": float(accuracy_score(c_val, pred))
        }
        fitted[name] = pipe

    # Primary metric: recall, because missing a capacity shortage is treated
    # as more costly than arranging an unnecessary delivery.
    selected_name = max(comparison, key=lambda n: (comparison[n]["recall"], comparison[n]["precision"]))
    selected_classifier = fitted[selected_name]

    # Evaluate the two final fitted pipelines once on the reserved test partition.
    test_reg_pred = regression.predict(X_test)
    test_class_pred = selected_classifier.predict(X_test)
    test_results = {
        "regression_test_mae": float(mean_absolute_error(y_test, test_reg_pred)),
        "classification_test_recall": float(recall_score(c_test, test_class_pred, zero_division=0)),
        "classification_test_precision": float(precision_score(c_test, test_class_pred, zero_division=0)),
        "classification_test_f1": float(f1_score(c_test, test_class_pred, zero_division=0)),
        "classification_test_accuracy": float(accuracy_score(c_test, test_class_pred)),
        "confusion_matrix": confusion_matrix(c_test, test_class_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(c_test, test_class_pred, zero_division=0, output_dict=True)
    }

    artifact = {
        "regression_pipeline": regression,
        "classification_pipeline": selected_classifier,
        "classifier_name": selected_name,
        "features": FEATURES,
        "target": TARGET,
        "target_unit": "rentals per hour",
        "cutoff": CUTOFF,
        "class_labels": {0: "Below capacity", 1: "At or above capacity"},
        "validation_comparison": comparison,
        "regression_validation_mae": float(regression_val_mae),
        "baseline_validation_mae": float(baseline_val_mae),
        "baseline_value": baseline_value,
        "test_results": test_results,
        "split_sizes": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "cleaning_rows": {"before": before, "after": after}
    }
    joblib.dump(artifact, MODEL_DIR / "models.joblib")
    report = {k: v for k, v in artifact.items() if k not in ("regression_pipeline", "classification_pipeline")}
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n--- Validation classifier comparison ---")
    print(pd.DataFrame(comparison).T.round(4))
    print("\nRegression validation MAE:", round(regression_val_mae, 3), "rentals/hour")
    print("Median baseline validation MAE:", round(baseline_val_mae, 3), "rentals/hour")
    print("Selected classifier:", selected_name)
    print("\n--- Reserved test results ---")
    print(json.dumps(test_results, indent=2))
    print("\nSaved:", MODEL_DIR / "models.joblib")

if __name__ == "__main__":
    main()
