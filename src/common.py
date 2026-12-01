import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from .config import MODEL_DIR, PLOT_DIR, REPORT_DIR, RANDOM_STATE

def make_preprocessor(X, scale_numeric=True):
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline(num_steps), numeric))
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop")

def model_definitions(dataset_name):
    # Gini and entropy are the supported sklearn split criteria.
    # Entropy is equivalent to information-gain splitting.
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree - Gini": DecisionTreeClassifier(
            criterion="gini", class_weight="balanced",
            min_samples_leaf=2, random_state=RANDOM_STATE
        ),
        "Decision Tree - Entropy": DecisionTreeClassifier(
            criterion="entropy", class_weight="balanced",
            min_samples_leaf=2, random_state=RANDOM_STATE
        ),
        "Random Forest - Gini": RandomForestClassifier(
            n_estimators=150, criterion="gini", class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE, min_samples_leaf=2
        ),
        "Random Forest - Entropy": RandomForestClassifier(
            n_estimators=150, criterion="entropy", class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE, min_samples_leaf=2
        ),
        # LinearSVC is much faster and more memory-friendly than RBF SVC
        # on large datasets. It exposes decision_function scores, not probabilities.
        "SVM (LinearSVC)": LinearSVC(
            class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000,
            dual="auto"
        )
    }

def evaluate_and_save(dataset_name, X_train, y_train, X_test, y_test, scale_numeric=True):
    rows = []
    trained = {}
    for name, estimator in model_definitions(dataset_name).items():
        print(f"\n[{dataset_name}] Training {name} ...", flush=True)
        pipe = Pipeline([
            ("preprocessor", make_preprocessor(X_train, scale_numeric=scale_numeric)),
            ("classifier", estimator)
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        # Use probabilities when supported; otherwise use the model's decision scores.
        if hasattr(pipe, "predict_proba"):
            score = pipe.predict_proba(X_test)[:, 1]
        elif hasattr(pipe, "decision_function"):
            score = pipe.decision_function(X_test)
        else:
            score = pred
        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, score) if pd.Series(y_test).nunique() == 2 else np.nan,
            "PR-AUC": average_precision_score(y_test, score) if pd.Series(y_test).nunique() == 2 else np.nan
        }
        rows.append(row)
        trained[name] = pipe
        safe_name = name.lower().replace(" ", "_").replace("-", "")
        joblib.dump(pipe, MODEL_DIR / f"{dataset_name.lower()}_{safe_name}.joblib")
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Genuine/Normal", "Fraud"],
                    yticklabels=["Genuine/Normal", "Fraud"])
        plt.title(f"{dataset_name}: {name}\nConfusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f"{dataset_name.lower()}_{safe_name}_confusion_matrix.png", dpi=140)
        plt.close()
        with open(REPORT_DIR / f"{dataset_name.lower()}_{safe_name}_report.txt", "w", encoding="utf-8") as f:
            f.write(classification_report(y_test, pred, zero_division=0))
        print(f"Accuracy={row['Accuracy']:.4f}, Precision={row['Precision']:.4f}, "
              f"Recall={row['Recall']:.4f}, F1={row['F1-score']:.4f}", flush=True)

    results = pd.DataFrame(rows).sort_values("F1-score", ascending=False)
    results.to_csv(REPORT_DIR / f"{dataset_name.lower()}_model_comparison.csv", index=False)
    results.to_json(REPORT_DIR / f"{dataset_name.lower()}_model_comparison.json",
                    orient="records", indent=2)
    plt.figure(figsize=(11, 5))
    plot_df = results.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score"]]
    plot_df.plot(kind="bar", ax=plt.gca())
    plt.title(f"{dataset_name}: Model Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / f"{dataset_name.lower()}_model_comparison.png", dpi=140)
    plt.close()
    return results, trained
