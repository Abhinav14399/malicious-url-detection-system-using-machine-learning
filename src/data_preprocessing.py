"""Dataset loading, cleaning, preprocessing, and stratified splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = PROJECT_ROOT / "dataset" / "malicious_phish.csv"
DEFAULT_CLEAN_PATH = PROJECT_ROOT / "dataset" / "cleaned_urls.csv"

VALID_TYPES = {"benign", "phishing", "malware", "defacement"}


def load_raw_dataset(raw_path: Path | str = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Load the raw malicious URL dataset from CSV."""
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{path}'. "
            "Please download 'malicious_phish.csv' (Kaggle: sid321axn/malicious-urls-dataset) "
            "and place it inside the 'dataset/' folder."
        )
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean raw URL dataframe, remove duplicates/invalid entries, and assign binary labels."""
    stats: Dict[str, int] = {"raw_rows": int(len(df))}

    required_cols = {"url", "type"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns {required_cols}, found {list(df.columns)}")

    cleaned = df[["url", "type"]].copy()
    cleaned = cleaned.dropna(subset=["url", "type"])
    stats["after_dropna"] = int(len(cleaned))

    cleaned["url"] = cleaned["url"].astype(str).str.strip()
    cleaned["type"] = cleaned["type"].astype(str).str.strip().str.lower()

    cleaned = cleaned[cleaned["url"].str.len() > 0]
    cleaned = cleaned[cleaned["type"].isin(VALID_TYPES)]
    stats["after_valid_filter"] = int(len(cleaned))

    cleaned = cleaned.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    stats["after_deduplication"] = int(len(cleaned))
    stats["duplicates_removed"] = stats["after_valid_filter"] - stats["after_deduplication"]

    cleaned["label"] = (cleaned["type"] != "benign").astype(int)
    return cleaned, stats


def prepare_and_save_dataset(
    raw_path: Path | str = DEFAULT_RAW_PATH,
    clean_path: Path | str = DEFAULT_CLEAN_PATH,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Load, clean, summarize, and persist the cleaned dataset to CSV."""
    raw_df = load_raw_dataset(raw_path)
    cleaned_df, stats = clean_dataset(raw_df)

    out_path = Path(clean_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(out_path, index=False)

    summary: Dict[str, object] = {
        **stats,
        "type_distribution": cleaned_df["type"].value_counts().to_dict(),
        "binary_distribution": {
            "legitimate (0)": int((cleaned_df["label"] == 0).sum()),
            "malicious (1)": int((cleaned_df["label"] == 1).sum()),
        },
        "clean_path": str(out_path),
    }
    return cleaned_df, summary


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a stratified train/test split preserving all 4 URL category proportions."""
    stratify_col = df["type"] if "type" in df.columns else df["label"]
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


if __name__ == "__main__":
    cleaned, info = prepare_and_save_dataset()
    print("Dataset preprocessing complete:")
    for k, v in info.items():
        print(f"  {k}: {v}")
