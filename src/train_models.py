
import os

# Limit excessive CPU thread usage
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.svm import LinearSVC

from src.ensemble import build_ensemble
from src.evaluation import evaluate_models


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "data" / "processed"
    / "extracted_features.csv"
)

MODELS_DIR = BASE_DIR / "models"

METRICS_DIR = (
    BASE_DIR / "results" / "metrics"
)

MODELS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42


def load_dataset():

    print("\nLoading dataset...")

    df = pd.read_csv(DATA_FILE)

    feature_columns = [
        column for column in df.columns
        if column not in ["label", "domain_group"]
    ]

    X = df[feature_columns]
    y = df["label"].astype(int)

    groups = df["domain_group"]

    if X.isnull().any().any():
        raise ValueError(
            "Missing values found in features."
        )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Non-finite feature values found."
        )

    if groups.isnull().any():
        raise ValueError(
            "Missing domain groups found."
        )

    print("Total records:", len(df))
    print("Total features:", len(feature_columns))
    print("Unique domain groups:", groups.nunique())

    return X, y, groups, feature_columns


def split_dataset(X, y, groups):

    print("\nSplitting training and testing data...")

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_index, test_index = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_index].copy()
    X_test = X.iloc[test_index].copy()

    y_train = y.iloc[train_index].copy()
    y_test = y.iloc[test_index].copy()

    train_domains = set(
        groups.iloc[train_index]
    )

    test_domains = set(
        groups.iloc[test_index]
    )

    overlap = train_domains.intersection(
        test_domains
    )

    if overlap:
        raise ValueError(
            "Domain leakage detected."
        )

    if (
        y_train.nunique() != 2
        or y_test.nunique() != 2
    ):
        raise ValueError(
            "Both datasets must contain both classes."
        )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Domain overlap:", len(overlap))

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nTesting class distribution:")
    print(y_test.value_counts())

    # Save split for reproducibility and SHAP

    np.savez_compressed(
        BASE_DIR / "data" / "processed" / "split_indices.npz",
        train_index=train_index,
        test_index=test_index
    )

    split_info = {
        "total_records": len(X),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "training_percentage": (
            len(X_train) / len(X) * 100
        ),
        "testing_percentage": (
            len(X_test) / len(X) * 100
        ),
        "training_legitimate": int(
            (y_train == 0).sum()
        ),
        "training_phishing": int(
            (y_train == 1).sum()
        ),
        "testing_legitimate": int(
            (y_test == 0).sum()
        ),
        "testing_phishing": int(
            (y_test == 1).sum()
        ),
        "domain_overlap": len(overlap),
        "random_state": RANDOM_STATE,
        "split_method": "StratifiedGroupKFold"
    }

    with open(
        METRICS_DIR / "dataset_split.json",
        "w"
    ) as file:
        json.dump(
            split_info,
            file,
            indent=4
        )

    return X_train, X_test, y_train, y_test


def create_models():

    models = {

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1500,
                    random_state=RANDOM_STATE
                )
            )
        ]),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=18,
            min_samples_leaf=2,
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=2,
            n_jobs=4,
            random_state=RANDOM_STATE
        ),

        "Support Vector Machine": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LinearSVC(
                    dual="auto",
                    max_iter=10000,
                    random_state=RANDOM_STATE
                )
            )
        ]),

        "Gradient Boosting": (
            HistGradientBoostingClassifier(
                max_iter=100,
                learning_rate=0.1,
                max_leaf_nodes=31,
                early_stopping=False,
                random_state=RANDOM_STATE
            )
        )
    }

    return models


def train_individual_models(
    models,
    X_train,
    y_train
):

    trained_models = {}
    training_times = {}

    print("\n" + "=" * 60)
    print("TRAINING INDIVIDUAL MACHINE LEARNING MODELS")
    print("=" * 60)

    total = len(models)

    for index, (name, model) in enumerate(
        models.items(),
        start=1
    ):

        print(
            f"\n[{index}/{total}] Training {name}...",
            flush=True
        )

        start_time = time.perf_counter()

        model.fit(
            X_train,
            y_train
        )

        elapsed = time.perf_counter() - start_time

        trained_models[name] = model
        training_times[name] = elapsed

        print(f"{name} training completed.")

        print(
            f"Training time: {elapsed:.2f} seconds",
            flush=True
        )

    return trained_models, training_times


def train_ensemble_model(
    models,
    X_train,
    y_train
):

    print("\n" + "=" * 60)
    print("TRAINING ENSEMBLE VOTING CLASSIFIER")
    print("=" * 60)

    ensemble = build_ensemble(models)

    start_time = time.perf_counter()

    ensemble.fit(
        X_train,
        y_train
    )

    elapsed = time.perf_counter() - start_time

    print("Ensemble training completed.")

    print(
        f"Training time: {elapsed:.2f} seconds"
    )

    return ensemble, elapsed


def save_models(
    trained_models,
    ensemble,
    feature_columns
):

    print("\nSaving trained models...")

    for name, model in trained_models.items():

        filename = (
            name.lower().replace(" ", "_")
            + ".joblib"
        )

        joblib.dump(
            model,
            MODELS_DIR / filename,
            compress=3
        )

        print("Saved:", filename)

    bundle = {
        "model": ensemble,
        "feature_columns": feature_columns,
        "label_map": {
            0: "Legitimate",
            1: "Phishing"
        },
        "random_state": RANDOM_STATE
    }

    joblib.dump(
        bundle,
        MODELS_DIR / "ensemble_model.joblib",
        compress=3
    )

    print("Saved: ensemble_model.joblib")

    with open(
        MODELS_DIR / "feature_columns.json",
        "w"
    ) as file:

        json.dump(
            feature_columns,
            file,
            indent=4
        )

    print("All models saved successfully!")


def main():

    overall_start = time.perf_counter()

    print("=" * 60)
    print("PHISHING URL DETECTION FRAMEWORK")
    print("MACHINE LEARNING TRAINING")
    print("=" * 60)

    X, y, groups, feature_columns = (
        load_dataset()
    )

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = split_dataset(
        X, y, groups
    )

    models = create_models()

    (
        trained_models,
        training_times
    ) = train_individual_models(
        models,
        X_train,
        y_train
    )

    ensemble, ensemble_time = (
        train_ensemble_model(
            models,
            X_train,
            y_train
        )
    )

    save_models(
        trained_models,
        ensemble,
        feature_columns
    )

    all_models = dict(trained_models)

    all_models["Voting Ensemble"] = ensemble

    training_times["Voting Ensemble"] = (
        ensemble_time
    )

    evaluate_models(
        all_models,
        X_test,
        y_test,
        training_times
    )

    total_time = (
        time.perf_counter() - overall_start
    )

    print("\n" + "=" * 60)
    print("PROJECT TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print(
        f"Total execution time: "
        f"{total_time:.2f} seconds"
    )


if __name__ == "__main__":
    main()
