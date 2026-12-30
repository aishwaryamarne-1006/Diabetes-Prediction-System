"""
utils/preprocessing.py
Pre-processing and feature definitions for the Diabetes Prediction System.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Ordered feature list matching standard Pima Indians Diabetes Dataset
FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

TARGET_NAME = "Outcome"

# Physiologically implausible zero columns in Pima dataset
# (fasting/OGTT glucose, diastolic BP, triceps skin fold, 2-hr insulin, and BMI cannot be zero)
ZERO_IMPUTATION_COLS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# Detailed clinical metadata, validation ranges, units, and descriptions
FEATURE_INFO: Dict[str, Dict[str, Any]] = {
    "Pregnancies": {
        "label": "Number of Pregnancies",
        "unit": "count",
        "description": "Number of times the patient has been pregnant.",
        "min_val": 0,
        "max_val": 20,
        "default_val": 1,
        "step": 1,
        "allow_zero": True,
        "normal_range": "0 - 15",
    },
    "Glucose": {
        "label": "Plasma Glucose Concentration",
        "unit": "mg/dL",
        "description": "Plasma glucose concentration 2 hours in an oral glucose tolerance test (OGTT).",
        "min_val": 40.0,
        "max_val": 300.0,
        "default_val": 115.0,
        "step": 1.0,
        "allow_zero": False,
        "normal_range": "70 - 139 mg/dL (Normal fasting/post-load)",
    },
    "BloodPressure": {
        "label": "Diastolic Blood Pressure",
        "unit": "mm Hg",
        "description": "Diastolic blood pressure measurement (bottom number).",
        "min_val": 30.0,
        "max_val": 140.0,
        "default_val": 72.0,
        "step": 1.0,
        "allow_zero": False,
        "normal_range": "60 - 80 mm Hg",
    },
    "SkinThickness": {
        "label": "Triceps Skinfold Thickness",
        "unit": "mm",
        "description": "Measurement of triceps skin fold thickness as an indicator of body fat.",
        "min_val": 5.0,
        "max_val": 100.0,
        "default_val": 25.0,
        "step": 1.0,
        "allow_zero": False,
        "normal_range": "10 - 40 mm",
    },
    "Insulin": {
        "label": "2-Hour Serum Insulin",
        "unit": "µU/mL",
        "description": "Two-hour postprandial serum insulin level.",
        "min_val": 10.0,
        "max_val": 850.0,
        "default_val": 100.0,
        "step": 1.0,
        "allow_zero": False,
        "normal_range": "16 - 166 µU/mL (Postprandial typical)",
    },
    "BMI": {
        "label": "Body Mass Index (BMI)",
        "unit": "kg/m²",
        "description": "Weight in kilograms divided by the square of height in meters.",
        "min_val": 12.0,
        "max_val": 70.0,
        "default_val": 28.5,
        "step": 0.1,
        "allow_zero": False,
        "normal_range": "18.5 - 24.9 kg/m² (Healthy weight)",
    },
    "DiabetesPedigreeFunction": {
        "label": "Diabetes Pedigree Function",
        "unit": "score",
        "description": "Genetic score reflecting familial diabetes risk based on medical pedigree history.",
        "min_val": 0.05,
        "max_val": 2.50,
        "default_val": 0.45,
        "step": 0.01,
        "allow_zero": False,
        "normal_range": "0.08 - 0.90 (Typical range)",
    },
    "Age": {
        "label": "Age",
        "unit": "years",
        "description": "Age of the patient (all subjects in dataset are females >= 21 years old).",
        "min_val": 21,
        "max_val": 100,
        "default_val": 33,
        "step": 1,
        "allow_zero": False,
        "normal_range": "21 - 85 years",
    },
}


class ZeroReplacementImputer(BaseEstimator, TransformerMixin):
    """
    Custom Scikit-learn transformer that replaces biologically implausible zero
    values in specified clinical columns with the median learned strictly from
    the training set (where value > 0).

    This prevents data leakage and ensures clean handling of missing measurements
    recorded as zeros in historical datasets like Pima Indians.
    """

    def __init__(self, zero_cols: Optional[list] = None):
        self.zero_cols = zero_cols if zero_cols is not None else ZERO_IMPUTATION_COLS
        self.medians_: Dict[str, float] = {}
        self.feature_names_in_: Optional[list] = None

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
            for col in self.zero_cols:
                if col in X.columns:
                    valid = X.loc[X[col] > 0, col].dropna()
                    self.medians_[col] = float(valid.median()) if len(valid) > 0 else 0.0
        else:
            X_df = pd.DataFrame(
                X,
                columns=FEATURE_NAMES if X.shape[1] == len(FEATURE_NAMES) else None,
            )
            self.feature_names_in_ = list(X_df.columns)
            for col in self.zero_cols:
                if col in X_df.columns:
                    valid = X_df.loc[X_df[col] > 0, col].dropna()
                    self.medians_[col] = float(valid.median()) if len(valid) > 0 else 0.0
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            X_out = X.copy()
        else:
            cols = (
                self.feature_names_in_
                if self.feature_names_in_ is not None and len(self.feature_names_in_) == X.shape[1]
                else FEATURE_NAMES
            )
            X_out = pd.DataFrame(X, columns=cols).copy()

        for col, median_val in self.medians_.items():
            if col in X_out.columns:
                X_out[col] = X_out[col].replace(0, median_val).fillna(median_val)

        return X_out.to_numpy()


def load_data(filepath: str = "diabetes.csv") -> pd.DataFrame:
    """
    Safely load the diabetes dataset from the specified path.
    Raises FileNotFoundError if the CSV does not exist.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dataset file '{filepath}' not found. Please ensure diabetes.csv is placed in the project directory."
        )

    # Validate essential columns
    missing = [c for c in FEATURE_NAMES + [TARGET_NAME] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    return df


def validate_input_features(inputs: Dict[str, float]) -> Tuple[bool, list]:
    """
    Validate input feature values against physiological bounds.
    Returns (is_valid, list_of_warning_messages).
    """
    warnings = []
    is_valid = True

    for feat, info in FEATURE_INFO.items():
        if feat not in inputs:
            return False, [f"Missing value for required feature: {feat}"]

        val = inputs[feat]
        min_v = info["min_val"]
        max_v = info["max_val"]

        if not info["allow_zero"] and val <= 0:
            return False, [
                f"{info['label']} cannot be zero or negative. A valid physiological value is required."
            ]

        if val < min_v or val > max_v:
            warnings.append(
                f"{info['label']} ({val} {info['unit']}) is outside typical physiological limits [{min_v}, {max_v}]."
            )

    return is_valid, warnings


def get_sample_profiles() -> Dict[str, Dict[str, float]]:
    """
    Returns preset test profiles for quick interactive evaluation.
    """
    return {
        "Healthy Baseline (Low Likelihood)": {
            "Pregnancies": 1,
            "Glucose": 85.0,
            "BloodPressure": 66.0,
            "SkinThickness": 20.0,
            "Insulin": 80.0,
            "BMI": 22.4,
            "DiabetesPedigreeFunction": 0.25,
            "Age": 25,
        },
        "Elevated Clinical Indicators (Higher Likelihood)": {
            "Pregnancies": 6,
            "Glucose": 168.0,
            "BloodPressure": 86.0,
            "SkinThickness": 35.0,
            "Insulin": 210.0,
            "BMI": 36.8,
            "DiabetesPedigreeFunction": 0.82,
            "Age": 52,
        },
        "Borderline / Intermediate Profile": {
            "Pregnancies": 3,
            "Glucose": 125.0,
            "BloodPressure": 76.0,
            "SkinThickness": 28.0,
            "Insulin": 130.0,
            "BMI": 29.5,
            "DiabetesPedigreeFunction": 0.48,
            "Age": 41,
        },
    }

