
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = (
    BASE_DIR / "data" / "raw"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "cleaned_urls.csv"
)


def preprocess_data():

    print("=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)

    df = pd.read_csv(
        RAW_FILE,
        usecols=["URL", "label"]
    )

    print("Original records:", len(df))

    df = df.rename(columns={"URL": "url"})

    # Remove missing values
    df = df.dropna(subset=["url", "label"])

    # Clean whitespace
    df["url"] = df["url"].astype(str).str.strip()

    # Remove empty URLs
    df = df[df["url"] != ""]

    # Keep valid binary labels
    df = df[df["label"].isin([0, 1])].copy()

    # Remove URLs with conflicting labels
    conflicts = (
        df.groupby("url")["label"]
        .transform("nunique") > 1
    )

    print("Conflicting records:", conflicts.sum())

    df = df.loc[~conflicts].copy()

    # Remove duplicate URLs
    before = len(df)

    df = df.drop_duplicates(subset=["url"])

    print("Duplicates removed:", before - len(df))

    # Original UCI labels:
    # 0 = Phishing, 1 = Legitimate
    #
    # Our project labels:
    # 0 = Legitimate, 1 = Phishing

    df["label"] = 1 - df["label"].astype(int)

    # Randomize dataset order
    df = df.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nCleaned records:", len(df))

    print(
        "Legitimate URLs:",
        (df["label"] == 0).sum()
    )

    print(
        "Phishing URLs:",
        (df["label"] == 1).sum()
    )

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDataset saved:", OUTPUT_FILE)
    print("Preprocessing completed successfully!")


if __name__ == "__main__":
    preprocess_data()
