"""Prepare the public Titanic dataset and write a cleaned CSV and quality report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

import pandas as pd


SOURCE_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
PROJECT_DIR = Path(__file__).resolve().parent
RAW_PATH = PROJECT_DIR / "data" / "raw" / "titanic.csv"
OUTPUT_PATH = PROJECT_DIR / "data" / "processed" / "titanic_cleaned.csv"
REPORT_PATH = PROJECT_DIR / "data" / "processed" / "quality_report.json"


def load_data(input_path: Path | None) -> tuple[pd.DataFrame, Path]:
    """Load a supplied local CSV or download/reuse the public source copy."""
    if input_path is not None:
        path = input_path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Input CSV does not exist: {path}")
        return pd.read_csv(path), path

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_PATH.exists():
        try:
            urlretrieve(SOURCE_URL, RAW_PATH)
        except (OSError, URLError) as exc:
            raise RuntimeError(
                "Could not download the Titanic CSV. Check your connection or use --input PATH."
            ) from exc
    return pd.read_csv(RAW_PATH), RAW_PATH


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply documented, basic cleaning decisions without mutating raw input."""
    if "survived" not in raw.columns:
        raise ValueError("Expected a 'survived' column in the input dataset.")

    before = {
        "rows": int(len(raw)),
        "columns": int(len(raw.columns)),
        "missing_values": {str(k): int(v) for k, v in raw.isna().sum().items()},
        "duplicate_rows": int(raw.duplicated().sum()),
        "dtypes": {str(k): str(v) for k, v in raw.dtypes.items()},
    }

    # Keep all source rows: without a passenger identifier, identical feature
    # rows cannot safely be assumed to be accidental duplicate records.
    cleaned = raw.copy()
    if "age" in cleaned.columns:
        cleaned["age"] = pd.to_numeric(cleaned["age"], errors="coerce")
        if cleaned["age"].notna().any():
            cleaned["age"] = cleaned["age"].fillna(cleaned["age"].median())
    if "embarked" in cleaned.columns:
        cleaned["embarked"] = cleaned["embarked"].astype("string").str.strip()
        cleaned["embarked"] = cleaned["embarked"].replace("", pd.NA)
        modes = cleaned["embarked"].mode(dropna=True)
        if not modes.empty:
            cleaned["embarked"] = cleaned["embarked"].fillna(modes.iloc[0])
    if "embark_town" in cleaned.columns:
        cleaned["embark_town"] = cleaned["embark_town"].astype("string").str.strip()
        cleaned["embark_town"] = cleaned["embark_town"].replace("", pd.NA)
        modes = cleaned["embark_town"].mode(dropna=True)
        if not modes.empty:
            cleaned["embark_town"] = cleaned["embark_town"].fillna(modes.iloc[0])

    dropped = [column for column in ("deck", "alive") if column in cleaned.columns]
    cleaned = cleaned.drop(columns=dropped)

    if "survived" in cleaned.columns:
        cleaned["survived"] = pd.to_numeric(cleaned["survived"], errors="raise").astype("int8")
    for column in ("sex", "embarked", "embark_town", "class", "who", "adult_male", "alone"):
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].astype("category")

    after = {
        "rows": int(len(cleaned)),
        "columns": int(len(cleaned.columns)),
        "missing_values": {str(k): int(v) for k, v in cleaned.isna().sum().items()},
        "duplicate_rows": int(cleaned.duplicated().sum()),
        "dtypes": {str(k): str(v) for k, v in cleaned.dtypes.items()},
    }
    report = {"source": SOURCE_URL, "before": before, "after": after, "dropped_columns": dropped}
    return cleaned, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional local input CSV; otherwise download/reuse Titanic CSV")
    args = parser.parse_args()

    raw, source_path = load_data(args.input)
    cleaned, report = clean_data(raw)
    report["input_path"] = str(source_path)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT_PATH, index=False)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Source: {source_path}")
    print(f"Cleaned data: {OUTPUT_PATH}")
    print(f"Quality report: {REPORT_PATH}")
    print(f"Rows: {report['before']['rows']} -> {report['after']['rows']}")
    print(f"Remaining missing values: {sum(report['after']['missing_values'].values())}")


if __name__ == "__main__":
    main()
