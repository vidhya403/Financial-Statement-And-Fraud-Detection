from .paysim_preprocessing import load_paysim_data
from .common import evaluate_and_save

def main():
    print("=== PaySim Transaction Fraud Detection ===")
    X_train, y_train, X_test, y_test = load_paysim_data()
    print("Training shape:", X_train.shape, " Test shape:", X_test.shape)
    print("Training labels:\n", y_train.value_counts())
    print("Testing labels:\n", y_test.value_counts())
    results, _ = evaluate_and_save(
        "PaySim", X_train, y_train, X_test, y_test, scale_numeric=True
    )
    print("\n=== PAYSIM MODEL COMPARISON ===")
    print(results.to_string(index=False))
    print("\nSaved reports and plots in outputs/")

if __name__ == "__main__":

    main()
