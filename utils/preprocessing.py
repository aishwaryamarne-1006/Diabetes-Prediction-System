"""Preprocessing utilities (reconstructed from app.py, train_model.py, README and the saved model)."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FEATURE_NAMES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                 "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET_NAME = "Outcome"
ZERO_IMPUTATION_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def _info(label, unit, lo, hi, default, normal, desc):
    return dict(label=label, unit=unit, min_val=lo, max_val=hi,
                default_val=default, normal_range=normal, description=desc)


FEATURE_INFO = {
    "Pregnancies": _info("Pregnancies", "count", 0, 20, 1, "not applicable", "Number of times pregnant."),
    "Glucose": _info("Glucose", "mg/dL", 40, 300, 110, "2-hr OGTT below 140 mg/dL", "2-hour plasma glucose in OGTT."),
    "BloodPressure": _info("Diastolic Blood Pressure", "mm Hg", 30, 140, 72, "below 80 mm Hg", "Diastolic blood pressure."),
    "SkinThickness": _info("Skin Thickness", "mm", 5, 100, 29, "varies widely", "Triceps skinfold thickness."),
    "Insulin": _info("Insulin", "µU/mL", 10, 850, 125, "varies by lab", "2-hour serum insulin."),
    "BMI": _info("BMI", "kg/m²", 10, 70, 28.0, "18.5 to 24.9", "Body mass index."),
    "DiabetesPedigreeFunction": _info("Diabetes Pedigree Function", "score", 0.05, 2.50, 0.40, "not applicable", "Family history score."),
    "Age": _info("Age", "years", 21, 100, 33, "not applicable", "Age in years."),
}


def get_sample_profiles():
    rows = {"Healthy Baseline": [1, 90, 70, 22, 80, 22.5, 0.25, 25],
            "Elevated Clinical Indicators": [5, 175, 85, 35, 200, 36.0, 0.80, 50],
            "Borderline": [2, 130, 78, 29, 130, 30.0, 0.45, 40]}
    return {name: dict(zip(FEATURE_NAMES, v)) for name, v in rows.items()}


def validate_input_features(values):
    """Return (is_valid, messages): errors if invalid, otherwise notices."""
    errors = []
    for name in FEATURE_NAMES:
        info, v = FEATURE_INFO[name], values.get(name)
        if v is None or pd.isna(v) or not info["min_val"] <= v <= info["max_val"]:
            errors.append(f"{info['label']} must be between {info['min_val']} and {info['max_val']}.")
    if errors:
        return False, errors
    notices = []
    if values["Glucose"] >= 200:
        notices.append("Glucose of 200 mg/dL or more is very high. Please see a doctor promptly for testing.")
    if values["BloodPressure"] >= 90:
        notices.append("Diastolic blood pressure of 90 mm Hg or more is high.")
    return True, notices


def load_data(path="diabetes.csv"):
    df = pd.read_csv(path)
    missing = set(FEATURE_NAMES + [TARGET_NAME]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df


class ZeroReplacementImputer(BaseEstimator, TransformerMixin):
    """Replace zeros with the median of the positive training values."""

    def __init__(self, zero_cols=None):
        self.zero_cols = zero_cols

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        cols = self.zero_cols if self.zero_cols is not None else ZERO_IMPUTATION_COLS
        self.feature_names_in_ = list(X.columns)
        self.medians_ = {c: float(X.loc[X[c] > 0, c].median()) for c in cols if c in X}
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_).copy()
        for col, median in self.medians_.items():
            X[col] = X[col].replace(0, median)
        return X.to_numpy(dtype=float)
