"""Data preparation: clean the data, drop unnecessary columns, split and save train/test files."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("tourism_project/data/tourism.csv")
TARGET = "ProdTaken"
# Unnamed: 0 -> row index, CustomerID -> identifier (no predictive value),
# Designation -> one-to-one duplicate of ProductPitched (checked in the notebook)
DROP_COLS = ["Unnamed: 0", "CustomerID", "Designation"]
TEST_SIZE = 0.2
RANDOM_STATE = 42


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {DATA_PATH}: {df.shape}")

    # 1. Clean text columns: strip spaces and fix the 'Fe Male' typo
    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].str.strip()
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

    # 2. Remove unnecessary columns
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # 3. Remove duplicate customers (identical rows would leak between train and test)
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Dropped columns {DROP_COLS}; removed {n_before - len(df)} duplicate rows -> {df.shape}")
    print(f"Missing values after cleaning: {int(df.isna().sum().sum())}")

    # 4. Stratified split keeps the ~19% purchase rate the same in train and test
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    Xtrain.to_csv("Xtrain.csv", index=False)
    Xtest.to_csv("Xtest.csv", index=False)
    ytrain.to_csv("ytrain.csv", index=False)
    ytest.to_csv("ytest.csv", index=False)

    print(f"Train: {Xtrain.shape}, purchase rate {ytrain.mean():.4f}")
    print(f"Test : {Xtest.shape}, purchase rate {ytest.mean():.4f}")
    print("Saved: Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")


if __name__ == "__main__":
    main()
