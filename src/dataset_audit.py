
from pathlib import Path

import pandas as pd

from src.prediction import load_model, predict_url


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "data" / "processed"
    / "extracted_features.csv"
)


def audit_dataset():

    df = pd.read_csv(DATA_FILE)

    df["class_name"] = df["label"].map({
        0: "Legitimate",
        1: "Phishing"
    })

    print("=" * 60)
    print("DATASET QUALITY AND BIAS AUDIT")
    print("=" * 60)

    print("\n1. HTTPS DISTRIBUTION")

    print(pd.crosstab(
        df["class_name"],
        df["https"]
    ))

    print("\n2. HTTPS DISTRIBUTION (%)")

    print(pd.crosstab(
        df["class_name"],
        df["https"],
        normalize="index"
    ).mul(100).round(2))

    print("\n3. AVERAGE FEATURES BY CLASS")

    columns = [
        "url_length",
        "domain_length",
        "slash_count",
        "path_length",
        "digit_ratio",
        "https"
    ]

    print(
        df.groupby("class_name")[columns]
        .mean()
        .round(4)
        .T
    )

    print("\n4. BENIGN URL SMOKE TESTS")

    bundle = load_model()

    urls = [
        "https://example.com",
        "https://example.org",
        "https://example.net",
        "https://www.google.com",
        "https://www.apple.com",
        "https://www.microsoft.com",
        "https://www.github.com",
        "https://www.wikipedia.org",
        "https://www.python.org",
        "https://www.amazon.com"
    ]

    results = []

    for url in urls:

        result = predict_url(url, bundle)

        results.append({
            "URL": url,
            "Expected": "Legitimate",
            "Prediction": result["classification"],
            "Correct": result["prediction"] == 0
        })

    report = pd.DataFrame(results)

    print(report.to_string(index=False))

    print("\nCorrect predictions:",
          report["Correct"].sum())

    print("Incorrect predictions:",
          (~report["Correct"]).sum())

    print("\nSmoke test pass rate:",
          f"{report['Correct'].mean():.2%}")

    output = (
        BASE_DIR / "results" / "metrics"
        / "dataset_audit.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(output, index=False)

    print("\nAudit saved:", output)


if __name__ == "__main__":
    audit_dataset()
