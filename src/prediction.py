
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import pandas as pd

from src.feature_extraction import extract_features


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "ensemble_model.joblib"
)


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. "
            "Run python -m src.train_models first."
        )

    return joblib.load(MODEL_PATH)


def prepare_url(url, feature_columns):

    url = url.strip()

    if not url:
        raise ValueError("Please enter a URL.")

    if len(url) > 4096:
        raise ValueError("URL is too long.")

    if any(char.isspace() for char in url):
        raise ValueError(
            "URL must not contain whitespace."
        )

    if "://" not in url:
        url = "https://" + url

    parsed = urlsplit(url)

    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            "Only HTTP and HTTPS URLs are supported."
        )

    if not parsed.hostname:
        raise ValueError("Invalid URL.")

    features = extract_features(url)

    frame = pd.DataFrame(
        [features],
        columns=feature_columns
    )

    if frame.isnull().any().any():
        raise ValueError(
            "Required model features are missing."
        )

    return url, frame


def predict_url(url, bundle=None):

    if bundle is None:
        bundle = load_model()

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    url, features = prepare_url(
        url,
        feature_columns
    )

    prediction = int(
        model.predict(features)[0]
    )

    probabilities = model.predict_proba(
        features
    )[0]

    probability_map = dict(
        zip(model.classes_, probabilities)
    )

    return {
        "url": url,
        "prediction": prediction,
        "classification": (
            bundle["label_map"][prediction]
        ),
        "legitimate_probability": float(
            probability_map[0]
        ),
        "phishing_probability": float(
            probability_map[1]
        ),
        "features": features
    }


if __name__ == "__main__":

    url = input("Enter URL: ")

    try:

        result = predict_url(url)

        print("\nPrediction:")
        print(result["classification"])

        print(
            "Legitimate score:",
            f"{result['legitimate_probability']:.2%}"
        )

        print(
            "Phishing score:",
            f"{result['phishing_probability']:.2%}"
        )

    except ValueError as error:
        print("Error:", error)
