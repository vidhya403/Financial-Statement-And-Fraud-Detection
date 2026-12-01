# Model pipelines are automatically saved by the training scripts using joblib.
# This file is a simple inventory helper.
from .config import MODEL_DIR

def main():
    models = sorted(MODEL_DIR.glob("*.joblib"))
    if not models:
        print("No saved models yet. Run financial_train.py and paysim_train.py first.")
        return
    print("Saved models:")
    for model in models:
        print("-", model.name)

if __name__ == "__main__":
    main()
