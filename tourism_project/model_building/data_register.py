"""Data registration: validate the dataset stored in the repo and print a summary."""
import sys
from pathlib import Path

import pandas as pd

DATA_PATH = Path("tourism_project/data/tourism.csv")

# Columns that must exist in the raw file (the unnamed index column is optional)
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "DurationOfPitch",
    "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups",
    "ProductPitched", "PreferredPropertyStar", "MaritalStatus", "NumberOfTrips",
    "Passport", "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting",
    "Designation", "MonthlyIncome",
]


def main():
    if not DATA_PATH.exists():
        sys.exit(f"ERROR: dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: expected columns missing from dataset: {missing}")
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]

    print(f"Dataset registered from: {DATA_PATH}")
    print(f"Validation passed: all {len(EXPECTED_COLUMNS)} expected columns are present.")
    print(f"Extra columns (will be removed in data prep): {extra}")
    print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values (total): {int(df.isna().sum().sum())}")
    print(f"Duplicate CustomerIDs: {int(df['CustomerID'].duplicated().sum())}")
    print("\nTarget distribution (ProdTaken):")
    print(df["ProdTaken"].value_counts().rename({0: "0 (no)", 1: "1 (yes)"}))
    print(f"Purchase rate: {df['ProdTaken'].mean():.4f}")
    print("\nColumn types:")
    print(df.dtypes.astype(str).to_string())


if __name__ == "__main__":
    main()
