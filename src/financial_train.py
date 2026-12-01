from .financial_preprocessing import load_financial_data
from .common import evaluate_and_save

def main():
    print("=== JAR 2020 Financial Statement Fraud Detection ===")
    X_train, y_train, X_test, y_test = load_financial_data()
    print("Training shape:", X_train.shape, " Test shape:", X_test.shape)
    print("Training labels:\n", y_train.value_counts())
    print("Testing labels:\n", y_test.value_counts())
    results, _ = evaluate_and_save(
        "Financial", X_train, y_train, X_test, y_test, scale_numeric=True
    )
    print("\n=== FINANCIAL DATASET MODEL COMPARISON ===")
    print(results.to_string(index=False))
    print("\nSaved reports and plots in outputs/")

if __name__ == "__main__":
    main()
