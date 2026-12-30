# 🩺 Diabetes Prediction System Using Machine Learning

An end-to-end, educational machine learning clinical screening system built with **Python**, **Scikit-learn**, **Pandas**, and **Streamlit**. 

This system estimates the statistical likelihood that an individual may have an elevated risk of diabetes based on eight routine clinical biomarkers, emphasizing calibrated probability estimation, physiologically sound data imputation, stratified evaluation, and responsible medical disclaimers.

> **⚠️ IMPORTANT MEDICAL & EDUCATIONAL DISCLAIMER**  
> This project is designed strictly for **educational, academic, and demonstration purposes**. It is **NOT** a certified medical diagnostic device and does **NOT** provide medical diagnosis or treatment recommendations. A lower predicted likelihood does **not** rule out diabetes or prediabetes. Users should never alter medications or lifestyle interventions based on this software; always consult a licensed medical professional for clinical evaluations and lab screenings (e.g., HbA1c, FPG).

---

## 📑 Table of Contents
1. [Project Overview & Problem Statement](#-project-overview--problem-statement)
2. [Key Objectives](#-key-objectives)
3. [Dataset Description & Clinical Features](#-dataset-description--clinical-features)
4. [Physiological Zero Handling & Imputation](#-physiological-zero-handling--imputation)
5. [Machine Learning Workflow](#-machine-learning-workflow)
6. [Algorithms & Comparative Evaluation](#-algorithms--comparative-evaluation)
7. [Streamlit Multi-Page Dashboard](#-streamlit-multi-page-dashboard)
8. [Project Structure](#-project-structure)
9. [Installation & Setup](#-installation--setup)
10. [Execution Instructions](#-execution-instructions)
11. [Clinical & Technical Limitations](#-clinical--technical-limitations)
12. [Future Enhancements](#-future-enhancements)

---

## 🔍 Project Overview & Problem Statement

Diabetes mellitus is a chronic metabolic disorder affecting hundreds of millions of people globally. Characterized by persistent hyperglycemia resulting from defects in insulin secretion, insulin action, or both, long-term untreated diabetes leads to microvascular and macrovascular complications including nephropathy, retinopathy, neuropathy, and cardiovascular disease.

Early screening and lifestyle interventions (dietary modifications, exercise, weight management) can prevent or significantly delay type 2 diabetes progression. However, routine screening in resource-limited clinics can be challenging. 

This project explores how interpretable machine learning classification models can assist as a decision-support demonstration tool by analyzing non-invasive or routine metabolic measurements to classify an individual into:
- **Higher predicted likelihood of diabetes**
- **Lower predicted likelihood of diabetes**

---

## 🎯 Key Objectives

- **Educational Rigor:** Demonstrate good machine learning engineering practices from raw data loading to interactive web deployment.
- **Leakage-Free Preprocessing:** Handle missing data and biologically impossible zeroes strictly within a Scikit-Learn `Pipeline`, fitting transformers only on training splits.
- **Stratified Validation:** Preserve minority-class representation (34.9% positive cases) through stratified train/test partitioning.
- **Screening-Oriented Metrics:** Emphasize **Recall (Sensitivity)** and **ROC-AUC** rather than raw accuracy alone, explaining why false negatives carry severe clinical consequences.
- **Calibrated Probabilities:** Present probability scores alongside binary classifications to avoid overconfident determinations.
- **Safety & Ethical Guardrails:** Prevent false reassurance, validate physiological input boundaries, and provide clear clinical disclaimers on every view.

---

## 📊 Dataset Description & Clinical Features

The model utilizes the publicly available **Pima Indians Diabetes Dataset**, originally hosted by the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) and widely used as an academic benchmark.

- **Cohort Size:** 768 patient records
- **Cohort Demographics:** Female patients of Pima Indian heritage, aged 21 years or older
- **Target Variable:** `Outcome` (Binary: `0` = No diabetes recorded, `1` = Diabetes recorded)
  - Class 0: 500 instances (65.1%)
  - Class 1: 268 instances (34.9%)

### Clinical Feature Specifications

| Feature Name | Clinical Description | Unit | Physiological Bounds | Zero Feasibility |
| :--- | :--- | :---: | :---: | :---: |
| `Pregnancies` | Number of times pregnant | Count | 0 – 20 | **Valid Zero** (0 pregnancies is standard) |
| `Glucose` | Plasma glucose concentration (2 hours in OGTT) | mg/dL | 40 – 300 | **Implausible Zero** (Fasting/post-load glucose cannot be 0) |
| `BloodPressure` | Diastolic blood pressure | mm Hg | 30 – 140 | **Implausible Zero** (Zero indicates absence of life) |
| `SkinThickness` | Triceps skin fold thickness | mm | 5 – 100 | **Implausible Zero** (Anatomical body fat measure cannot be 0) |
| `Insulin` | 2-Hour post-load serum insulin | µU/mL | 10 – 850 | **Implausible Zero** (Indicates unrecorded measurement) |
| `BMI` | Body Mass Index (weight in kg / height in m²) | kg/m² | 10 – 70 | **Implausible Zero** (Mass index cannot be 0) |
| `DiabetesPedigreeFunction` | Genetic pedigree score based on family history | Score | 0.05 – 2.50 | **Valid Positive Score** |
| `Age` | Patient age | Years | 21 – 100 | **Valid Positive Integer** |

---

## 🧪 Physiological Zero Handling & Imputation

In the raw dataset, missing clinical lab values were historically encoded as `0`. A naive ML model would treat `0 mg/dL` glucose as an extreme low value rather than missing data, severely distorting feature weights.

Our pipeline employs a custom, pickle-safe `ZeroReplacementImputer`:
1. Identifies biologically implausible zeros in `['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']`.
2. Leaves `Pregnancies` and `Outcome` intact (since zero is biologically valid).
3. Computes the median value strictly from the **training partition** where `value > 0`.
4. Replaces zero values in both training and test/unseen inference data using the learned training medians.
5. Standardizes all features using `StandardScaler` to bring variables onto a consistent numerical scale.

---

## ⚙️ Machine Learning Workflow

```
[Raw Dataset: diabetes.csv (768 records)]
                   │
                   ▼
  [Stratified 80/20 Train-Test Split]
  ├── Train Set: 614 records (65.1% Class 0, 34.9% Class 1)
  └── Test Set:  154 records (65.1% Class 0, 34.9% Class 1)
                   │
                   ▼
 [Scikit-learn Training Pipeline]
  1. ZeroReplacementImputer (Calculates medians on Train Set only)
  2. StandardScaler (Scales features with zero mean & unit variance)
  3. Classifier Training (Logistic Regression / Random Forest)
                   │
                   ▼
      [Unseen Holdout Evaluation]
   (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix)
                   │
                   ▼
  [Artifact Serialization: diabetes_model.pkl & model_metrics.json]
                   │
                   ▼
  [Streamlit Healthcare Web Application: app.py]
```

---

## 📈 Algorithms & Comparative Evaluation

The primary deployed model is **Logistic Regression**, chosen for its clinical interpretability, calibrated log-odds coefficients, and stable probability estimates. For benchmarking, it was evaluated alongside **Random Forest** and **Decision Tree** classifiers on the exact same 154-sample holdout test set:

| Model Architecture | Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC | False Negatives (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Primary)** | **70.78%** | **0.6000** | **0.5000** | **0.5455** | **0.8130** | **27** |
| Random Forest Classifier | 74.03% | 0.6667 | 0.5185 | 0.5833 | 0.8117 | 26 |
| Decision Tree Classifier | 75.97% | 0.6393 | 0.7222 | 0.6783 | 0.7622 | 15 |

### Why Recall & ROC-AUC Outweigh Raw Accuracy in Healthcare
- **The Cost of False Negatives:** In disease screening, a **False Negative (FN)** means a patient with elevated diabetes likelihood is told they are at low risk. They miss opportunities for early lifestyle interventions, leading to disease progression.
- **Class Imbalance Resilience:** In real-world populations where diabetes prevalence might be 10%, a naive model predicting 0 for all cases achieves 90% accuracy but provides 0% recall.
- **ROC-AUC (0.813):** Demonstrates strong discriminatory ability across variable decision thresholds.

### Primary Model Feature Weights (Standardized Coefficients)
- **Glucose (+1.1826):** Dominant positive predictor of elevated likelihood.
- **BMI (+0.6887):** Second strongest metabolic indicator.
- **Pregnancies (+0.3774):** Correlated with gestational diabetes risk history.
- **Diabetes Pedigree Function (+0.2333):** Familial genetic predisposition.
- **Age (+0.1478):** Age-related metabolic decline.

---

## 💻 Streamlit Multi-Page Dashboard

The web dashboard is organized into five dedicated pages via the sidebar navigation:

1. **🏠 Home Dashboard:** High-level project overview, cohort size, biomarker count, target class distribution donut chart, key project pillars, and medical disclaimers.
2. **🩺 Risk Prediction:** Interactive form with input validation, physiological units, preset profile quick-loaders (Healthy Baseline, Elevated Risk, Borderline), probability gauge meter, and actionable consultation advice without diagnostic claims.
3. **📊 Data Analysis:** Interactive Plotly visualizations exploring biomarker distributions (box plots, histograms), correlation heatmaps, and multivariable interactions (Glucose vs. BMI vs. Age).
4. **📈 Model Performance:** Interactive confusion matrix heatmaps, ROC curves, comparative model benchmark tables, feature weight charts, and plain-language metric definitions.
5. **🔍 Dataset Explorer:** Interactive searchable dataset table with dynamic outcome, age, and glucose range filters, physiological zero audit summary, 5-number descriptive statistics, and filtered CSV export.

---

## 📂 Project Structure

```
Diabetes Prediction/
├── app.py                      # Multi-page interactive Streamlit web application
├── train_model.py              # ML pipeline training, evaluation & serialization script
├── requirements.txt            # Python package dependencies
├── README.md                   # Comprehensive documentation and clinical guide
├── presentation_content.md     # 10-slide student presentation guide with diagrams
├── diabetes.csv                # Benchmark Pima Indians Diabetes Dataset
├── diabetes_model.pkl          # Trained Scikit-Learn Pipeline (Primary Model)
├── .streamlit/
│   └── config.toml             # Streamlit server and theme configuration
├── artifacts/
│   ├── model_metrics.json      # Unseen test set evaluation metrics & ROC curves
│   └── random_forest_model.pkl # Comparative Random Forest pipeline
└── utils/
    ├── __init__.py             # Utility package initializer
    └── preprocessing.py        # Imputer class, metadata, and validation helpers
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.9 or higher (tested up to Python 3.14)
- Git (optional, for version control)

### Step 1: Clone or Navigate to Project Directory
```bash
cd "c:\Users\Dell\OneDrive\Desktop\Diabetes Prediction"
```

### Step 2: Create a Virtual Environment (Recommended)
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🏃 Execution Instructions

### 1. Train the Machine Learning Pipeline
Trains the primary Logistic Regression and comparative models on `diabetes.csv`, generates `diabetes_model.pkl`, and exports evaluation metrics to `artifacts/model_metrics.json`:
```bash
python train_model.py
```

### 2. Launch the Streamlit Web Application
Runs the interactive clinical screening dashboard:
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

---

## ⚠️ Clinical & Technical Limitations

1. **Cohort Homogeneity:** The Pima Indians dataset represents a specific demographic group (female indigenous North American population in Arizona) collected between 1965 and 1990. Results cannot be directly generalized to diverse global populations without external re-calibration.
2. **Missing Lab Values:** Nearly 48.7% of insulin values and 29.6% of skin thickness measurements in the original dataset were unrecorded (stored as zeros). While median imputation enables model convergence, real-world clinical validation requires complete laboratory panels.
3. **Binary Outcome Simplification:** Real-world diabetes represents a metabolic spectrum including normal glucose tolerance, impaired fasting glucose (IFG), impaired glucose tolerance (IGT), prediabetes, and type 2 diabetes. A binary label does not reflect this nuance.
4. **Absence of Contemporary Biomarkers:** Key modern diagnostic markers such as Glycated Hemoglobin (**HbA1c**), lipid profiles (HDL/LDL/Triglycerides), and high-sensitivity C-reactive protein (hs-CRP) are not present in this historical dataset.

---

## 🔮 Future Enhancements

- [ ] **Multi-Class Classification:** Expand classification to three tiers: Normal, Prediabetes, and Elevated Risk.
- [ ] **Modern Biomarker Integration:** Incorporate modern clinical datasets containing HbA1c and lipid panels.
- [ ] **Model Explainability with SHAP / LIME:** Integrate SHAP waterfall plots for local, patient-specific risk factor attribution.
- [ ] **Threshold Tuning for High Sensitivity:** Adjust the logistic classification decision threshold (e.g., from 0.50 to 0.35) to boost screening recall above 85%, deliberately reducing false negatives.
- [ ] **REST API Deployment:** Package the Scikit-learn pipeline behind a FastAPI microservice with Docker containerization.

---

## 📜 License & Acknowledgments
- Dataset provided by the **National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK)**.
- Built for academic and educational demonstrations.

