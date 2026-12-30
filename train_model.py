"""
train_model.py
Training and evaluation pipeline for the Diabetes Prediction System.

Workflow:
1. Load and inspect Pima Indians Diabetes dataset.
2. Analyze feature distributions and physiologically implausible zeroes.
3. Perform stratified train-test split (80/20) to maintain class ratio.
4. Construct Scikit-learn Pipeline with custom ZeroReplacementImputer and StandardScaler.
5. Train Logistic Regression (Primary Model) and compare with Random Forest Classifier.
6. Evaluate models on unseen test data across multiple clinical screening metrics:
   - Accuracy, Precision, Recall (Sensitivity), F1-Score, ROC-AUC, Confusion Matrix.
7. Save serialized model pipeline and evaluation metrics artifacts.
"""

import json
import os
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Ensure project root is in sys.path
sys.path.append(str(Path(__file__).parent.resolve()))
from utils.preprocessing import (
    FEATURE_NAMES,
    TARGET_NAME,
    ZERO_IMPUTATION_COLS,
    ZeroReplacementImputer,
    load_data,
)


def run_training_pipeline(
    data_path: str = "diabetes.csv",
    output_model_path: str = "diabetes_model.pkl",
    artifacts_dir: str = "artifacts",
    random_state: int = 42,
):
    print("=" * 70)
    print("  DIABETES PREDICTION SYSTEM - MACHINE LEARNING PIPELINE")
    print("=" * 70)

    # 1. Load Data
    print(f"\n[Step 1] Loading dataset from: {data_path}")
    df = load_data(data_path)
    print(f"  Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"  Columns: {', '.join(df.columns.tolist())}")

    # 2. Inspect data types and missing / zero values
    print("\n[Step 2] Inspecting physiologically implausible zeros:")
    zero_summary = {}
    for col in FEATURE_NAMES:
        zero_count = int((df[col] == 0).sum())
        pct = (zero_count / len(df)) * 100
        is_implausible = col in ZERO_IMPUTATION_COLS
        status = "IMPLAUSIBLE (to be imputed)" if is_implausible and zero_count > 0 else "Valid zero"
        zero_summary[col] = {"zero_count": zero_count, "percent": round(pct, 2), "implausible": is_implausible}
        print(f"  - {col:<24}: {zero_count:>3} zeros ({pct:>5.1f}%) -> {status}")

    # Outcome distribution
    outcome_counts = df[TARGET_NAME].value_counts().to_dict()
    print(f"\n[Step 3] Class Distribution:")
    print(f"  - Class 0 (No Diabetes recorded)   : {outcome_counts.get(0, 0)} ({outcome_counts.get(0, 0)/len(df)*100:.1f}%)")
    print(f"  - Class 1 (Diabetes recorded)      : {outcome_counts.get(1, 0)} ({outcome_counts.get(1, 0)/len(df)*100:.1f}%)")

    # 4. Feature / Target Separation
    X = df[FEATURE_NAMES]
    y = df[TARGET_NAME]

    # 5. Stratified Train-Test Split (80/20)
    print(f"\n[Step 4] Performing Stratified Train-Test Split (80% Train, 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )
    print(f"  Training set size : {X_train.shape[0]} samples")
    print(f"  Testing set size  : {X_test.shape[0]} samples")

    # 6. Build Preprocessing & Modeling Pipelines
    print("\n[Step 5] Building ML Pipelines...")

    # Primary Model: Logistic Regression
    lr_pipeline = Pipeline([
        ("imputer", ZeroReplacementImputer(zero_cols=ZERO_IMPUTATION_COLS)),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=random_state, max_iter=1000, C=1.0)),
    ])

    # Comparative Model: Random Forest
    rf_pipeline = Pipeline([
        ("imputer", ZeroReplacementImputer(zero_cols=ZERO_IMPUTATION_COLS)),
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=150, max_depth=6, random_state=random_state)),
    ])

    # Comparative Model: Decision Tree
    dt_pipeline = Pipeline([
        ("imputer", ZeroReplacementImputer(zero_cols=ZERO_IMPUTATION_COLS)),
        ("scaler", StandardScaler()),
        ("classifier", DecisionTreeClassifier(max_depth=5, random_state=random_state)),
    ])

    models = {
        "Logistic Regression (Primary)": lr_pipeline,
        "Random Forest Classifier": rf_pipeline,
        "Decision Tree Classifier": dt_pipeline,
    }

    # 7. Train & Evaluate
    print("\n[Step 6] Training models & evaluating on unseen test data...")
    metrics_report = {
        "dataset_summary": {
            "total_records": int(len(df)),
            "feature_count": int(len(FEATURE_NAMES)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "class_distribution": {
                "class_0_no_diabetes": int(outcome_counts.get(0, 0)),
                "class_1_diabetes": int(outcome_counts.get(1, 0)),
            },
            "zero_counts": zero_summary,
        },
        "models": {},
    }

    for name, pipeline in models.items():
        print(f"\n  --- Fitting: {name} ---")
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        fpr, tpr, thresholds = roc_curve(y_test, y_prob)

        print(f"  Test Accuracy  : {acc * 100:.2f}%")
        print(f"  Precision      : {prec:.4f}")
        print(f"  Recall (Sens.) : {rec:.4f}  <-- Critical screening metric (False Negatives: {fn})")
        print(f"  F1-Score       : {f1:.4f}")
        print(f"  ROC-AUC        : {roc_auc:.4f}")
        print(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

        # Store in metrics report
        metrics_report["models"][name] = {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(roc_auc), 4),
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "matrix": cm.tolist(),
            },
            "roc_curve": {
                "fpr": [round(float(x), 4) for x in fpr.tolist()],
                "tpr": [round(float(x), 4) for x in tpr.tolist()],
            },
        }

    # Extract Logistic Regression coefficients for interpretability
    lr_clf = lr_pipeline.named_steps["classifier"]
    lr_coefs = {
        feat: round(float(coef), 4)
        for feat, coef in zip(FEATURE_NAMES, lr_clf.coef_[0])
    }
    metrics_report["models"]["Logistic Regression (Primary)"]["feature_coefficients"] = lr_coefs
    metrics_report["models"]["Logistic Regression (Primary)"]["intercept"] = round(float(lr_clf.intercept_[0]), 4)

    # Extract Random Forest feature importances
    rf_clf = rf_pipeline.named_steps["classifier"]
    rf_importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(FEATURE_NAMES, rf_clf.feature_importances_)
    }
    metrics_report["models"]["Random Forest Classifier"]["feature_importances"] = rf_importances

    # 8. Save Artifacts
    print(f"\n[Step 7] Serializing models and metrics artifacts...")
    os.makedirs(artifacts_dir, exist_ok=True)

    # Save primary model
    joblib.dump(lr_pipeline, output_model_path)
    print(f"  -> Saved primary model pipeline to: {output_model_path}")

    # Save comparative Random Forest model
    rf_model_path = os.path.join(artifacts_dir, "random_forest_model.pkl")
    joblib.dump(rf_pipeline, rf_model_path)
    print(f"  -> Saved Random Forest model pipeline to: {rf_model_path}")

    # Save metrics JSON
    metrics_json_path = os.path.join(artifacts_dir, "model_metrics.json")
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2)
    print(f"  -> Saved model metrics report to: {metrics_json_path}")

    print("\n" + "=" * 70)
    print("  TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\nKey Clinical Screening Insight:")
    print("In diabetes screening, Recall (Sensitivity) is paramount: a false negative")
    print("means a person with elevated likelihood is told they are low risk, missing")
    print("crucial early lifestyle interventions. Accuracy alone can be misleading due")
    print("to class imbalance in real-world screening populations.")


if __name__ == "__main__":
    run_training_pipeline()

