from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "datasets"
OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
PLOT_DIR = OUTPUT_DIR / "plots"
REPORT_DIR = OUTPUT_DIR / "reports"

FINANCIAL_FILE = DATA_DIR / "data_FraudDetection_JAR2020.csv"
PAYSIM_FILE = DATA_DIR / "Synthetic_Financial_datasets_log.csv"

for folder in (OUTPUT_DIR, MODEL_DIR, PLOT_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
