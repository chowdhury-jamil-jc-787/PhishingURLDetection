
import ipaddress
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import tldextract


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "cleaned_urls.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "extracted_features.csv"
)

# Use offline domain extraction.
# No connection to submitted websites.
extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)

SUSPICIOUS_KEYWORDS = [
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "password",
    "confirm",
    "bank",
    "signin",
    "payment",
    "wallet",
    "support"
]


def extract_features(url):

    url = str(url).strip()

    # Parse URL without visiting the website
    if "://" in url:
        parsed = urlsplit(url)
    else:
        parsed = urlsplit("//" + url)

    if parsed.scheme not in ("", "http", "https"):
        raise ValueError("Unsupported URL scheme")

    hostname = parsed.hostname or ""

    if not hostname:
        raise ValueError("Invalid hostname")

    hostname = hostname.lower().rstrip(".")

    domain_info = extractor(hostname)

    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

    subdomain_count = (
        len(domain_info.subdomain.split("."))
        if domain_info.subdomain and not has_ip
        else 0
    )

    lower_url = url.lower()

    digit_count = sum(
        char.isdigit() for char in url
    )

    letter_count = sum(
        char.isalpha() for char in url
    )

    special_count = sum(
        not char.isalnum() for char in url
    )

    features = {
        "url_length": len(url),
        "domain_length": len(hostname),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "underscore_count": url.count("_"),
        "slash_count": url.count("/"),
        "question_mark_count": url.count("?"),
        "equal_count": url.count("="),
        "at_symbol_count": url.count("@"),
        "percent_count": url.count("%"),
        "https": int(parsed.scheme == "https"),
        "has_ip_address": has_ip,
        "subdomain_count": subdomain_count,
        "digit_count": digit_count,
        "letter_count": letter_count,
        "special_char_count": special_count,
        "path_length": len(parsed.path),
        "query_length": len(parsed.query),
        "tld_length": len(domain_info.suffix),

        "suspicious_keyword_count": sum(
            keyword in lower_url
            for keyword in SUSPICIOUS_KEYWORDS
        ),

        "digit_ratio": digit_count / max(len(url), 1),

        "special_char_ratio": (
            special_count / max(len(url), 1)
        )
    }

    return features


def get_domain_group(url):

    parsed = urlsplit(
        url if "://" in url else "//" + url
    )

    hostname = (parsed.hostname or "").lower().rstrip(".")
    info = extractor(hostname)

    if info.domain and info.suffix:
        return f"{info.domain}.{info.suffix}"

    return hostname


def process_dataset():

    print("=" * 60)
    print("URL FEATURE EXTRACTION")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)

    print("Total URLs:", len(df))

    rows = []
    skipped = 0

    for index, row in enumerate(
        df.itertuples(index=False),
        start=1
    ):

        try:
            features = extract_features(row.url)

            features["domain_group"] = get_domain_group(
                row.url
            )

            features["label"] = int(row.label)

            rows.append(features)

        except (ValueError, UnicodeError):
            skipped += 1

        if index % 10000 == 0:
            print(
                f"Processed {index:,} / {len(df):,}"
            )

    features_df = pd.DataFrame(rows)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    features_df.to_csv(OUTPUT_FILE, index=False)

    print("\nFeature extraction completed!")
    print("Processed records:", len(features_df))
    print("Skipped invalid URLs:", skipped)
    print("Number of ML features:", len(features_df.columns) - 2)

    print("\nFeature names:")
    print(features_df.columns.tolist())

    print("\nDataset saved:", OUTPUT_FILE)


if __name__ == "__main__":
    process_dataset()
