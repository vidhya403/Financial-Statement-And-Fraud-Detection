from pathlib import Path
import pandas as pd
from .config import REPORT_DIR

def main():
    paths = [
        REPORT_DIR / "financial_model_comparison.csv",
        REPORT_DIR / "paysim_model_comparison.csv"
    ]
    frames = []
    for path in paths:
        if path.exists():
            df = pd.read_csv(path)
            df.insert(0, "Dataset", "JAR 2020" if "financial" in path.name else "PaySim")
            frames.append(df)
        else:
            print(f"Not found yet: {path} (run the corresponding training file first)")
    if frames:
        combined = pd.concat(frames, ignore_index=True)
        out = REPORT_DIR / "all_datasets_model_comparison.csv"
        combined.to_csv(out, index=False)
        print(combined.to_string(index=False))
        print(f"\nCombined comparison saved to: {out}")
    else:
        print("No model comparison reports found. Train both datasets first.")

if __name__ == "__main__":
    main()
