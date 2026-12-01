import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "outputs" / "models"
REPORT_DIR = ROOT / "outputs" / "reports"

st.set_page_config(page_title="Fraud Detection", page_icon="🔎", layout="centered")
st.title("Financial Fraud Detection")
st.write(
    "This demo uses the trained PaySim model to estimate whether a transaction "
    "looks fraudulent or genuine. It is an educational ML prediction, not a banking decision."
)

model_options = sorted(MODEL_DIR.glob("paysim_*.joblib"))
if not model_options:
    st.error("No trained PaySim models found. First run: python -m src.paysim_train")
    st.stop()

preferred = next((p for p in model_options if "random_forest___gini" in p.name), model_options[0])
selected = st.selectbox("Choose a trained model", model_options,
                        index=model_options.index(preferred), format_func=lambda p: p.stem)
model = joblib.load(selected)

st.subheader("Enter transaction details")
transaction_type = st.selectbox("Transaction type", ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"])
step = st.number_input("Time step", min_value=1, value=1, step=1)
amount = st.number_input("Transaction amount", min_value=0.0, value=1000.0, step=100.0)
old_org = st.number_input("Sender balance before transaction", min_value=0.0, value=5000.0, step=100.0)
new_org = st.number_input("Sender balance after transaction", min_value=0.0, value=4000.0, step=100.0)
old_dest = st.number_input("Receiver balance before transaction", min_value=0.0, value=0.0, step=100.0)
new_dest = st.number_input("Receiver balance after transaction", min_value=0.0, value=1000.0, step=100.0)

if st.button("Predict transaction", type="primary"):
    sample = pd.DataFrame([{
        "step": step,
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": old_org,
        "newbalanceOrig": new_org,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest
    }])
    prediction = int(model.predict(sample)[0])
    probability = float(model.predict_proba(sample)[0, 1])
    st.metric("Estimated fraud probability", f"{probability:.2%}")
    if prediction == 1:
        st.error("Prediction: Potentially FRAUDULENT")
    else:
        st.success("Prediction: Likely GENUINE")
    st.caption("This prediction depends on the training data and should not be treated as proof of fraud.")

st.divider()
st.subheader("Model comparison")
comparison = REPORT_DIR / "paysim_model_comparison.csv"
if comparison.exists():
    st.dataframe(pd.read_csv(comparison), use_container_width=True)
else:
    st.info("Run PaySim training first to show accuracy, precision, recall and F1-score.")
