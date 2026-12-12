# SWYNEX Data Preparation: Titanic

This project demonstrates a reproducible data preparation workflow on the public Titanic passenger dataset.

## Dataset

The script downloads the Titanic training CSV from the `datasets` repository maintained by seaborn-data on GitHub. It includes passenger attributes and the `survived` outcome. The downloaded source is saved under `data/raw/` so the original remains unchanged.

## What the preparation does

- Checks dimensions, column types, missing values, and duplicate rows.
- Reports exact duplicate rows but preserves them because the dataset has no passenger identifier to establish that they are accidental duplicates.
- Fills missing `age` values with the median age and missing `embarked` values with the most frequent port.
- Fills missing `embark_town` values with its most frequent town label.
- Drops `deck` because most entries are missing, and drops `alive` because it duplicates the `survived` outcome.
- Converts categorical columns to pandas categorical types and `survived` to an integer indicator.
- Saves a cleaned CSV and a concise JSON quality report under `data/processed/`.

## Assumptions

1. This is an educational data-preparation example, not a causal or predictive analysis.
2. Median imputation for age is a simple baseline; it ignores group-level differences and should be reconsidered for modeling.
3. The mode is an acceptable simple fill for the small number of missing embarkation ports.
4. `deck` is excluded because its missingness is very high; recovering or imputing it would need a separate rationale.
5. `alive` is excluded to avoid keeping a text label that duplicates `survived`.
6. The source CSV is treated as the raw record; all changes are written to a separate processed file.
7. Rows with identical recorded attributes are retained because they may represent distinct passengers; the source has no unique passenger ID to distinguish them.

## Requirements and use

Python 3.9+ and pandas are required.

```bash
python -m pip install -r requirements.txt
python prepare_titanic.py
```

The first run needs internet access to download the public CSV. Subsequent runs reuse `data/raw/titanic.csv`. You can change the input path with `--input` to work offline with a local copy.

## Outputs

- `data/raw/titanic.csv`: downloaded source data (not edited)
- `data/processed/titanic_cleaned.csv`: prepared data
- `data/processed/quality_report.json`: before/after dimensions, missing values, dtypes, and duplicate counts

## Source

Dataset: [seaborn-data Titanic CSV](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv). Please retain this attribution when sharing the project.
