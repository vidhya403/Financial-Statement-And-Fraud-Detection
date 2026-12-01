import pandas as pd
from sklearn.model_selection import train_test_split
from .config import PAYSIM_FILE

TARGET = "isFraud"
FEATURES = [
    "step", "type", "amount", "oldbalanceOrg",
    "newbalanceOrig", "oldbalanceDest", "newbalanceDest"
]

def load_paysim_data():
    if not PAYSIM_FILE.exists():
        raise FileNotFoundError(
            f"PaySim dataset not found: {PAYSIM_FILE}\n"
            "Place Synthetic_Financial_datasets_log.csv inside the datasets folder."
        )
    df = pd.read_csv(PAYSIM_FILE, usecols=lambda c: c in set(FEATURES + [TARGET]))
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"PaySim is missing columns: {missing}")
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df[df[TARGET].isin([0, 1])].copy()
    df[TARGET] = df[TARGET].astype(int)
    df["type"] = df["type"].astype("string")
    for col in [c for c in FEATURES if c != "type"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # PaySim contains millions of rows. Training six models on every row can
    # take hours or exhaust memory on a student laptop. Use a reproducible,
    # stratified subset for a practical demo; increase MAX_ROWS if your PC allows.
    MAX_ROWS = 200_000
    if len(df) > MAX_ROWS:
        df = df.groupby(TARGET, group_keys=False).apply(
            lambda group: group.sample(
                n=max(1, round(MAX_ROWS * len(group) / len(df))),
                random_state=42
            )
        )
        # Ensure the cap is respected if rounding adds a few rows.
        if len(df) > MAX_ROWS:
            df = df.sample(n=MAX_ROWS, random_state=42)

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, y_train, X_test, y_test
