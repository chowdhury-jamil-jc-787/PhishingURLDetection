
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.prediction import load_model


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "data" / "processed"
    / "extracted_features.csv"
)

SPLIT_FILE = (
    BASE_DIR / "data" / "processed"
    / "split_indices.npz"
)

FIGURES_DIR = BASE_DIR / "results" / "figures"
METRICS_DIR = BASE_DIR / "results" / "metrics"

RANDOM_STATE = 42

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def load_shap_data(feature_columns):

    df = pd.read_csv(DATA_FILE)

    with np.load(SPLIT_FILE) as split:

        train_index = split["train_index"]
        test_index = split["test_index"]

    X = df[feature_columns]

    X_train = X.iloc[train_index]
    X_test = X.iloc[test_index]

    return X_train, X_test


def load_background(feature_columns):

    X_train, _ = load_shap_data(
        feature_columns
    )

    background = X_train.sample(
        n=min(32, len(X_train)),
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    return background


def create_explainer(bundle, background):

    model = bundle["model"]
    columns = bundle["feature_columns"]

    positive_index = list(
        model.classes_
    ).index(1)

    def predict_phishing(data):

        frame = pd.DataFrame(
            data,
            columns=columns
        )

        return model.predict_proba(
            frame
        )[:, positive_index]

    masker = shap.maskers.Independent(
        background,
        max_samples=len(background)
    )

    explainer = shap.PermutationExplainer(
        predict_phishing,
        masker,
        feature_names=columns,
        seed=RANDOM_STATE
    )

    return explainer


def explain_prediction(
    bundle,
    background,
    features
):

    explainer = create_explainer(
        bundle,
        background
    )

    max_evals = 3 * (
        2 * len(bundle["feature_columns"]) + 1
    )

    explanation = explainer(
        features,
        max_evals=max_evals
    )

    return explanation


def generate_global_explanations():

    print("=" * 60)
    print("SHAP EXPLAINABLE AI ANALYSIS")
    print("=" * 60)

    bundle = load_model()

    columns = bundle["feature_columns"]

    _, X_test = load_shap_data(columns)

    background = load_background(columns)

    sample = X_test.sample(
        n=min(100, len(X_test)),
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    print("Background records:", len(background))
    print("Test records:", len(sample))
    print("Features:", len(columns))

    print("\nCalculating SHAP values...", flush=True)

    explanations = explain_prediction(
        bundle,
        background,
        sample
    )

    values = explanations.values

    positive_index = list(
        bundle["model"].classes_
    ).index(1)

    probabilities = bundle["model"].predict_proba(
        sample
    )[:, positive_index]

    reconstructed = (
        np.asarray(explanations.base_values).reshape(-1)
        + values.sum(axis=1)
    )

    np.testing.assert_allclose(
        reconstructed,
        probabilities,
        atol=1e-6
    )

    print("SHAP additivity check passed.")

    # Global feature importance

    importance = pd.DataFrame({
        "Feature": columns,
        "Mean Absolute SHAP": (
            np.abs(values).mean(axis=0)
        )
    })

    importance = importance.sort_values(
        "Mean Absolute SHAP",
        ascending=False
    )

    importance.to_csv(
        METRICS_DIR / "shap_feature_importance.csv",
        index=False
    )

    print("\nGLOBAL FEATURE IMPORTANCE")
    print(importance.to_string(index=False))

    # Global SHAP importance bar chart

    shap.plots.bar(
        explanations,
        max_display=15,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # SHAP beeswarm plot

    shap.plots.beeswarm(
        explanations,
        max_display=15,
        show=False
    )

    plt.savefig(
        FIGURES_DIR / "shap_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Local explanation: predicted phishing

    phishing_indices = np.flatnonzero(
        probabilities >= 0.5
    )

    if len(phishing_indices):

        shap.plots.waterfall(
            explanations[phishing_indices[0]],
            max_display=12,
            show=False
        )

        plt.savefig(
            FIGURES_DIR / "shap_phishing_waterfall.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    # Local explanation: predicted legitimate

    legitimate_indices = np.flatnonzero(
        probabilities < 0.5
    )

    if len(legitimate_indices):

        shap.plots.waterfall(
            explanations[legitimate_indices[0]],
            max_display=12,
            show=False
        )

        plt.savefig(
            FIGURES_DIR / "shap_legitimate_waterfall.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    print("\nSHAP analysis completed successfully!")
    print("Figures saved:", FIGURES_DIR)
    print("Metrics saved:", METRICS_DIR)


if __name__ == "__main__":
    generate_global_explanations()
