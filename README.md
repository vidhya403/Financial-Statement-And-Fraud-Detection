# Fraud Detection Project — JAR 2020 + PaySim

This project has two separate supervised-learning tasks:

1. **JAR 2020 Financial Statement Fraud**: target column `misstate`.
2. **PaySim Transaction Fraud**: target column `isFraud`.

The datasets have different schemas and targets, so each dataset has its own preprocessing and training script. Results are combined only for reporting.

## 1. Put the datasets in the right folder

Copy the datasets into `datasets/`:

- `data_FraudDetection_JAR2020.csv`
- `Synthetic_Financial_datasets_log.csv`

The filenames must match `src/config.py`. If your downloaded files have different names, rename them or edit the two file paths in `src/config.py`.

## 2. Set up VS Code

Open the `FraudDetectionProject` folder in VS Code. Open **Terminal → New Terminal**.

Create a virtual environment:

### Windows
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt terminal:
```bat
.venv\Scripts\activate.bat
```

Install packages:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Run the two datasets

Run from the project root folder (the folder containing `app.py`).

Train JAR 2020:
```bash
python -m src.financial_train
```

Train PaySim:
```bash
python -m src.paysim_train
```

Create a combined comparison report after both have completed:
```bash
python -m src.evaluate_models
```

List saved models:
```bash
python -m src.save_models
```

## 4. Run the Streamlit app

After `python -m src.paysim_train` finishes:
```bash
streamlit run app.py
```
Streamlit will show a local URL in the terminal, usually `http://localhost:8501`. Open it in your browser.

## 5. Where results are saved

- `outputs/models/` — trained model pipelines saved with Joblib.
- `outputs/reports/` — CSV comparison tables and text classification reports.
- `outputs/plots/` — model comparison charts and confusion matrices.

Metrics include accuracy, precision, recall, F1-score, ROC-AUC and PR-AUC. Since fraud datasets are highly imbalanced, do not judge models using accuracy alone.

## Notes about split criteria

- **Gini Index**: used by the Gini Decision Tree and Gini Random Forest.
- **Entropy / Information Gain**: scikit-learn's `criterion="entropy"` uses entropy-based information-gain splitting.
- **Gain Ratio**: standard `DecisionTreeClassifier` and `RandomForestClassifier` in scikit-learn do **not** provide a built-in `gain_ratio` criterion. This project does not claim that they do. If your supervisor requires a genuine Gain Ratio split implementation, it must be added separately (for example, a custom decision-tree splitter or a library that explicitly supports it).

## Important dataset checks

The JAR script expects a binary `misstate` target and optionally uses `fyear` for a chronological split. PaySim expects `isFraud` and the listed PaySim feature columns. If column names differ in your downloaded copy, check the error message and update the corresponding preprocessing file.

The PaySim interface uses the transaction type, amount, time step, and sender/receiver balance changes, matching the abstract. It does not use account identifiers as model features.


## Laptop-friendly training update
- PaySim training uses a reproducible stratified subset of up to 200,000 rows by default. This is much faster than fitting all millions of rows.
- The SVM option uses `LinearSVC` rather than probability-enabled RBF `SVC`, avoiding the particularly slow probability calibration step. ROC-AUC/PR-AUC for LinearSVC use decision scores.
- These speed settings make this an educational demo; results may differ from training on the full dataset.
