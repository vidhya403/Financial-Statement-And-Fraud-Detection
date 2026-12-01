import pandas as pd
from sklearn.model_selection import train_test_split
from .config import FINANCIAL_FILE

TARGET = "misstate"
YEAR = "fyear"

def load_financial_data():
    if not FINANCIAL_FILE.exists():
        raise FileNotFoundError(
            f"JAR 2020 dataset not found: {FINANCIAL_FILE}\n"
            "Place data_FraudDetection_JAR2020.csv inside the datasets folder."
        )
    df = pd.read_csv(FINANCIAL_FILE)
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TARGET}'. Available columns: {df.columns.tolist()}")
    df = df.dropna(subset=[TARGET]).copy()
    # The target must be binary: 0 = not misstated, 1 = misstated.
    y = pd.to_numeric(df[TARGET], errors="coerce")
    valid = y.isin([0, 1])
    df, y = df.loc[valid].copy(), y.loc[valid].astype(int)
    excluded = [TARGET]
    if YEAR in df.columns:
        excluded.append(YEAR)
    # Exclude obvious identifiers, while retaining numeric financial variables and ratios.
    excluded += [c for c in df.columns if c.lower() in {"gvkey", "company_id", "id", "datadate"}]
    X = df.drop(columns=list(dict.fromkeys(excluded)), errors="ignore")
    # Remove columns that are entirely empty.
    X = X.dropna(axis=1, how="all")
    if X.empty:
        raise ValueError("No usable feature columns were found in the JAR dataset.")
    # If fiscal year exists, use an earlier-years train split and later-years test split.
    if YEAR in df.columns:
        years = pd.to_numeric(df[YEAR], errors="coerce")
        cutoff = years.quantile(0.8)
        train_mask = years <= cutoff
        test_mask = years > cutoff
        if train_mask.sum() and test_mask.sum() and y.loc[train_mask].nunique() == 2:
            return X.loc[train_mask], y.loc[train_mask], X.loc[test_mask], y.loc[test_mask]
    return train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
    )
