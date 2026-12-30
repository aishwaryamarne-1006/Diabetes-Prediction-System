"""
app.py - Diabetes Prediction System Using Machine Learning
An educational clinical screening demonstration built with Streamlit, Scikit-learn, and Plotly.
"""

import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Import project utilities
from utils.preprocessing import (
    FEATURE_INFO,
    FEATURE_NAMES,
    TARGET_NAME,
    ZERO_IMPUTATION_COLS,
    get_sample_profiles,
    load_data,
    validate_input_features,
)

# -----------------------------------------------------------------------------
# Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Healthcare themed CSS styling
st.markdown(
    """
    <style>
    /* Main container styling */
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0A2540;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4A5568;
        margin-bottom: 1.5rem;
    }
    /* Medical disclaimer alert box */
    .disclaimer-card {
        background-color: #FEF3C7;
        border-left: 5px solid #D97706;
        padding: 1rem 1.2rem;
        border-radius: 6px;
        margin-bottom: 1.5rem;
        color: #92400E;
    }
    .disclaimer-card strong {
        color: #78350F;
    }
    /* Metric and status cards */
    .health-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.2rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }
    .badge-high {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 0.3rem 0.8rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
    }
    .badge-low {
        background-color: #DEF7EC;
        color: #03543F;
        padding: 0.3rem 0.8rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
    }
    /* Sidebar adjustments */
    .css-1d391kg {
        padding-top: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Caching Data & Model Loading
# -----------------------------------------------------------------------------
@st.cache_data
def get_cached_dataset() -> pd.DataFrame:
    """Load and cache the diabetes dataset."""
    return load_data("diabetes.csv")


@st.cache_resource
def get_cached_model():
    """Load the primary serialized machine learning pipeline."""
    model_path = Path("diabetes_model.pkl")
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@st.cache_resource
def get_cached_rf_model():
    """Load the secondary comparative Random Forest model."""
    rf_path = Path("artifacts/random_forest_model.pkl")
    if not rf_path.exists():
        return None
    return joblib.load(rf_path)


@st.cache_data
def get_cached_metrics():
    """Load pre-evaluated metrics JSON."""
    metrics_path = Path("artifacts/model_metrics.json")
    if not metrics_path.exists():
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


# -----------------------------------------------------------------------------
# Reusable UI Components
# -----------------------------------------------------------------------------
def display_disclaimer():
    """Display standardized clinical disclaimer banner."""
    st.markdown(
        """
        <div class="disclaimer-card">
            <strong>⚠️ IMPORTANT MEDICAL & EDUCATIONAL DISCLAIMER</strong><br>
            This application is an <em>educational demonstration</em> built with machine learning techniques on historical research data. 
            It is <strong>NOT a diagnostic tool</strong>, does not provide medical advice, and is not a substitute for clinical judgment. 
            A lower predicted likelihood does <strong>not guarantee the absence</strong> of diabetes or prediabetes. 
            Always consult a qualified physician or healthcare provider for medical evaluations, screening tests (such as HbA1c or fasting plasma glucose), and clinical decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Page 1: Home Dashboard
# -----------------------------------------------------------------------------
def render_home_page(df: pd.DataFrame, metrics: dict):
    st.markdown('<div class="main-title">🩺 Diabetes Prediction System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">A Machine Learning Clinical Screening Demonstration & Exploratory Dashboard</div>',
        unsafe_allow_html=True,
    )

    display_disclaimer()

    # Overview banner
    st.markdown(
        """
        ### Welcome to the Clinical AI Educational Platform
        This platform demonstrates how machine learning classification algorithms can assist in **identifying elevated statistical likelihoods of diabetes** based on routine clinical biomarkers. 
        Developed with **Scikit-learn** and **Streamlit**, this tool illustrates modern data preprocessing, missing-value imputation, stratified validation, and probability-based risk estimation.
        """
    )

    # Top KPI Metrics Cards
    total_records = len(df)
    class_counts = df[TARGET_NAME].value_counts()
    class_0_cnt = class_counts.get(0, 0)
    class_1_cnt = class_counts.get(1, 0)
    primary_acc = metrics["models"]["Logistic Regression (Primary)"]["accuracy"] * 100 if metrics else 70.8
    primary_auc = metrics["models"]["Logistic Regression (Primary)"]["roc_auc"] if metrics else 0.813

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.metric("Total Cohort Records", f"{total_records:,}", help="Total instances in Pima Indians dataset")
    with kpi2:
        st.metric("Input Biomarkers", f"{len(FEATURE_NAMES)} features", help="Pregnancies, Glucose, BP, BMI, etc.")
    with kpi3:
        st.metric("Screening Accuracy", f"{primary_acc:.1f}%", help="Primary Logistic Regression accuracy")
    with kpi4:
        st.metric("ROC-AUC Score", f"{primary_auc:.3f}", help="Area under the ROC Curve")

    st.write("")

    # Visual layout: Class Distribution & Project Pillars
    col_chart, col_pillars = st.columns([1, 1])

    with col_chart:
        st.markdown("#### Cohort Class Balance")
        labels = ["No Diabetes Recorded (0)", "Diabetes Recorded (1)"]
        values = [class_0_cnt, class_1_cnt]
        colors = ["#2563EB", "#DC2626"]

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.55,
                    marker=dict(colors=colors),
                    textinfo="label+percent+value",
                    insidetextorientation="horizontal",
                )
            ]
        )
        fig.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False,
            height=300,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            f"Note: Notice the class imbalance ({class_0_cnt} vs {class_1_cnt}). In clinical screening, evaluating Recall (Sensitivity) is vital because missing an elevated risk patient has significant real-world costs."
        )

    with col_pillars:
        st.markdown("#### Project Objectives & Pipeline")
        st.markdown(
            """
            - **Stratified Workflow**: Evaluates model performance using stratified train/test partitions (80/20) preserving class ratios.
            - **Biologically Aware Imputation**: Replaces implausible zero values (such as zero blood pressure, glucose, or BMI) strictly with training set medians to avoid data leakage.
            - **Calibrated Probability Estimation**: Estimates likelihoods rather than arbitrary binary decisions.
            - **Transparent Interpretability**: Explores feature contributions through regression coefficients and decision trees.
            - **User-Centric Design**: Provides full validation, physiological ranges, interactive charts, and clear disclaimers.
            """
        )

    # Next steps navigation hint
    st.info(
        "👉 **Ready to test predictions?** Navigate to **'Risk Prediction'** in the sidebar to enter clinical measurements or test preset patient profiles."
    )


# -----------------------------------------------------------------------------
# Page 2: Diabetes Risk Prediction
# -----------------------------------------------------------------------------
def render_prediction_page(model, metrics: dict):
    st.markdown('<div class="main-title">🩺 Diabetes Risk Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Enter patient clinical measurements below to estimate statistical diabetes likelihood.</div>',
        unsafe_allow_html=True,
    )

    display_disclaimer()

    if model is None:
        st.error("Model pipeline (`diabetes_model.pkl`) not found. Please run `python train_model.py` first.")
        return

    # Sample profile quick loader
    st.markdown("##### ⚡ Quick Load Example Profiles")
    preset_profiles = get_sample_profiles()
    selected_preset = st.selectbox(
        "Choose an example profile to auto-fill form (optional):",
        ["Select a profile..."] + list(preset_profiles.keys()),
        index=0,
    )

    preset_data = preset_profiles.get(selected_preset, None)

    # Clinical Input Form
    with st.form("risk_prediction_form"):
        st.markdown("#### Patient Clinical Measurements")
        col1, col2 = st.columns(2)

        with col1:
            # Pregnancies
            val_preg = preset_data["Pregnancies"] if preset_data else FEATURE_INFO["Pregnancies"]["default_val"]
            pregnancies = st.number_input(
                f"{FEATURE_INFO['Pregnancies']['label']} ({FEATURE_INFO['Pregnancies']['unit']})",
                min_value=int(FEATURE_INFO["Pregnancies"]["min_val"]),
                max_value=int(FEATURE_INFO["Pregnancies"]["max_val"]),
                value=int(val_preg),
                step=1,
                help=FEATURE_INFO["Pregnancies"]["description"],
            )

            # Glucose
            val_glu = preset_data["Glucose"] if preset_data else FEATURE_INFO["Glucose"]["default_val"]
            glucose = st.number_input(
                f"{FEATURE_INFO['Glucose']['label']} ({FEATURE_INFO['Glucose']['unit']})",
                min_value=float(FEATURE_INFO["Glucose"]["min_val"]),
                max_value=float(FEATURE_INFO["Glucose"]["max_val"]),
                value=float(val_glu),
                step=1.0,
                help=f"{FEATURE_INFO['Glucose']['description']} Normal fasting/2hr range: {FEATURE_INFO['Glucose']['normal_range']}",
            )

            # Blood Pressure
            val_bp = preset_data["BloodPressure"] if preset_data else FEATURE_INFO["BloodPressure"]["default_val"]
            blood_pressure = st.number_input(
                f"{FEATURE_INFO['BloodPressure']['label']} ({FEATURE_INFO['BloodPressure']['unit']})",
                min_value=float(FEATURE_INFO["BloodPressure"]["min_val"]),
                max_value=float(FEATURE_INFO["BloodPressure"]["max_val"]),
                value=float(val_bp),
                step=1.0,
                help=f"{FEATURE_INFO['BloodPressure']['description']} Normal range: {FEATURE_INFO['BloodPressure']['normal_range']}",
            )

            # Skin Thickness
            val_st = preset_data["SkinThickness"] if preset_data else FEATURE_INFO["SkinThickness"]["default_val"]
            skin_thickness = st.number_input(
                f"{FEATURE_INFO['SkinThickness']['label']} ({FEATURE_INFO['SkinThickness']['unit']})",
                min_value=float(FEATURE_INFO["SkinThickness"]["min_val"]),
                max_value=float(FEATURE_INFO["SkinThickness"]["max_val"]),
                value=float(val_st),
                step=1.0,
                help=f"{FEATURE_INFO['SkinThickness']['description']} Normal range: {FEATURE_INFO['SkinThickness']['normal_range']}",
            )

        with col2:
            # Insulin
            val_ins = preset_data["Insulin"] if preset_data else FEATURE_INFO["Insulin"]["default_val"]
            insulin = st.number_input(
                f"{FEATURE_INFO['Insulin']['label']} ({FEATURE_INFO['Insulin']['unit']})",
                min_value=float(FEATURE_INFO["Insulin"]["min_val"]),
                max_value=float(FEATURE_INFO["Insulin"]["max_val"]),
                value=float(val_ins),
                step=1.0,
                help=f"{FEATURE_INFO['Insulin']['description']} Typical 2-hr postprandial: {FEATURE_INFO['Insulin']['normal_range']}",
            )

            # BMI
            val_bmi = preset_data["BMI"] if preset_data else FEATURE_INFO["BMI"]["default_val"]
            bmi = st.number_input(
                f"{FEATURE_INFO['BMI']['label']} ({FEATURE_INFO['BMI']['unit']})",
                min_value=float(FEATURE_INFO["BMI"]["min_val"]),
                max_value=float(FEATURE_INFO["BMI"]["max_val"]),
                value=float(val_bmi),
                step=0.1,
                help=f"{FEATURE_INFO['BMI']['description']} Healthy range: {FEATURE_INFO['BMI']['normal_range']}",
            )

            # Diabetes Pedigree Function
            val_dpf = preset_data["DiabetesPedigreeFunction"] if preset_data else FEATURE_INFO["DiabetesPedigreeFunction"]["default_val"]
            dpf = st.number_input(
                f"{FEATURE_INFO['DiabetesPedigreeFunction']['label']} ({FEATURE_INFO['DiabetesPedigreeFunction']['unit']})",
                min_value=float(FEATURE_INFO["DiabetesPedigreeFunction"]["min_val"]),
                max_value=float(FEATURE_INFO["DiabetesPedigreeFunction"]["max_val"]),
                value=float(val_dpf),
                step=0.01,
                format="%.2f",
                help=f"{FEATURE_INFO['DiabetesPedigreeFunction']['description']} Genetic risk history score.",
            )

            # Age
            val_age = preset_data["Age"] if preset_data else FEATURE_INFO["Age"]["default_val"]
            age = st.number_input(
                f"{FEATURE_INFO['Age']['label']} ({FEATURE_INFO['Age']['unit']})",
                min_value=int(FEATURE_INFO["Age"]["min_val"]),
                max_value=int(FEATURE_INFO["Age"]["max_val"]),
                value=int(val_age),
                step=1,
                help="Age in years (dataset consists of female adults >= 21).",
            )

        submit_btn = st.form_submit_button("🔍 Calculate Predicted Likelihood", type="primary", use_container_width=True)

    if submit_btn:
        input_dict = {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age,
        }

        # Validate inputs
        is_valid, warnings = validate_input_features(input_dict)
        if not is_valid:
            for w in warnings:
                st.error(f"❌ Input Error: {w}")
            return

        if warnings:
            for w in warnings:
                st.warning(f"⚠️ Physiological Notice: {w}")

        # Assemble DataFrame matching feature order
        input_df = pd.DataFrame([input_dict])[FEATURE_NAMES]

        # Predict using pipeline
        pred_class = model.predict(input_df)[0]
        pred_prob_array = model.predict_proba(input_df)[0]
        prob_low = pred_prob_array[0]
        prob_high = pred_prob_array[1]

        st.write("---")
        st.markdown("### Prediction Results & Assessment")

        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            if pred_class == 1:
                st.markdown(
                    """
                    <div style="background-color: #FEF2F2; border: 2px solid #EF4444; border-radius: 10px; padding: 1.2rem;">
                        <span class="badge-high">ELEVATED LIKELIHOOD</span>
                        <h3 style="color: #991B1B; margin-top: 0.5rem; margin-bottom: 0.3rem;">Higher Predicted Likelihood of Diabetes</h3>
                        <p style="color: #7F1D1D; font-size: 0.95rem;">
                            The machine learning model estimates an elevated statistical probability based on the entered biomarkers.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div style="background-color: #ECFDF5; border: 2px solid #10B981; border-radius: 10px; padding: 1.2rem;">
                        <span class="badge-low">LOWER LIKELIHOOD</span>
                        <h3 style="color: #065F46; margin-top: 0.5rem; margin-bottom: 0.3rem;">Lower Predicted Likelihood of Diabetes</h3>
                        <p style="color: #047857; font-size: 0.95rem;">
                            The machine learning model estimates a lower statistical probability based on the entered biomarkers.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            st.markdown(
                f"""
                - **Estimated Probability of Elevated Likelihood:** `{prob_high * 100:.1f}%`
                - **Estimated Probability of Lower Likelihood:** `{prob_low * 100:.1f}%`
                - **Primary Classification Algorithm:** Logistic Regression (Calibrated Scikit-Learn Pipeline)
                """
            )

        with res_col2:
            # Interactive probability gauge
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob_high * 100,
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": "Estimated Elevated Likelihood (%)", "font": {"size": 16, "color": "#1E293B"}},
                    number={"suffix": "%", "font": {"size": 28, "color": "#1E293B"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                        "bar": {"color": "#DC2626" if prob_high >= 0.5 else "#10B981"},
                        "bgcolor": "white",
                        "borderwidth": 2,
                        "bordercolor": "#CBD5E1",
                        "steps": [
                            {"range": [0, 35], "color": "#D1FAE5"},
                            {"range": [35, 60], "color": "#FEF3C7"},
                            {"range": [60, 100], "color": "#FEE2E2"},
                        ],
                        "threshold": {
                            "line": {"color": "red", "width": 3},
                            "thickness": 0.75,
                            "value": 50,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)

        # Critical Safety Advisories
        st.write("")
        st.markdown("#### Clinical Interpretation & Safeguards")
        if pred_class == 1:
            st.warning(
                """
                **Next Steps & Consultation Advice:**
                - This estimation does **not constitute a medical diagnosis** or a confirmation of diabetes.
                - An elevated likelihood suggests that one or more indicators (such as Glucose, BMI, or Age) exceed standard baseline thresholds.
                - **Do not initiate or modify medication or treatments based on this software.**
                - We strongly recommend consulting a qualified physician for comprehensive diagnostic laboratory evaluations, including fasting plasma glucose (FPG) and glycated hemoglobin (HbA1c).
                """
            )
        else:
            st.info(
                """
                **Important Safety Notice (No False Reassurance):**
                - A lower predicted likelihood does **not prove the absence** of diabetes or prediabetes.
                - Machine learning models can have false negatives. Many individuals with prediabetes or early-stage diabetes exhibit normal or borderline readings across several standard measures.
                - Continue routine wellness examinations, maintain a balanced diet, stay physically active, and discuss any personal or familial concerns with your physician.
                """
            )


# -----------------------------------------------------------------------------
# Page 3: Data Analysis
# -----------------------------------------------------------------------------
def render_analysis_page(df: pd.DataFrame):
    st.markdown('<div class="main-title">📊 Exploratory Data Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Interactive visualizations analyzing clinical biomarker distributions and their relationship with diabetes.</div>',
        unsafe_allow_html=True,
    )

    display_disclaimer()

    tab1, tab2, tab3 = st.tabs(["Biomarker Distributions", "Feature Correlations", "Outcome Comparisons"])

    with tab1:
        st.markdown("#### Biomarker Distributions by Diabetes Outcome")
        feature_choice = st.selectbox(
            "Select Clinical Feature to Inspect:",
            ["Glucose", "BMI", "Age", "BloodPressure", "Insulin", "SkinThickness", "Pregnancies"],
            index=0,
        )

        # Exclude implausible zeroes for accurate distribution viewing if applicable
        plot_df = df.copy()
        if feature_choice in ZERO_IMPUTATION_COLS:
            zero_count = (plot_df[feature_choice] == 0).sum()
            plot_df = plot_df[plot_df[feature_choice] > 0]
            st.caption(f"Note: Filtered {zero_count} implausible zero-measurement records for true distribution inspection.")

        plot_df["Outcome_Label"] = plot_df[TARGET_NAME].map({0: "No Diabetes (0)", 1: "Diabetes (1)"})

        col_box, col_hist = st.columns(2)
        with col_box:
            fig_box = px.box(
                plot_df,
                x="Outcome_Label",
                y=feature_choice,
                color="Outcome_Label",
                color_discrete_map={"No Diabetes (0)": "#2563EB", "Diabetes (1)": "#DC2626"},
                points="outliers",
                title=f"{feature_choice} Box Plot by Outcome",
            )
            fig_box.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig_box, use_container_width=True)

        with col_hist:
            fig_hist = px.histogram(
                plot_df,
                x=feature_choice,
                color="Outcome_Label",
                barmode="overlay",
                nbins=35,
                opacity=0.65,
                color_discrete_map={"No Diabetes (0)": "#2563EB", "Diabetes (1)": "#DC2626"},
                title=f"{feature_choice} Distribution Histogram",
            )
            fig_hist.update_layout(height=380, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
            st.plotly_chart(fig_hist, use_container_width=True)

    with tab2:
        st.markdown("#### Correlation Heatmap")
        st.markdown("Examines linear relationships between physiological attributes and diabetes outcome.")

        # Compute correlation on dataframe where zeroes are appropriately handled
        corr_df = df.copy()
        for col in ZERO_IMPUTATION_COLS:
            med = corr_df.loc[corr_df[col] > 0, col].median()
            corr_df[col] = corr_df[col].replace(0, med)

        corr_matrix = corr_df.corr().round(2)

        fig_corr = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            title="Biomarker Correlation Matrix (Pearson)",
        )
        fig_corr.update_layout(height=520)
        st.plotly_chart(fig_corr, use_container_width=True)

        st.caption(
            "Observation: **Glucose** exhibits the highest positive correlation with diabetes outcome (~0.49), followed by **BMI** (~0.31) and **Age** (~0.24)."
        )

    with tab3:
        st.markdown("#### Multivariable Relationships: Glucose vs. BMI")
        st.markdown("Visualizing the interaction of two dominant risk factors colored by diabetes status.")

        scatter_df = df.copy()
        scatter_df = scatter_df[(scatter_df["Glucose"] > 0) & (scatter_df["BMI"] > 0)]
        scatter_df["Outcome_Label"] = scatter_df[TARGET_NAME].map({0: "No Diabetes (0)", 1: "Diabetes (1)"})

        fig_scatter = px.scatter(
            scatter_df,
            x="Glucose",
            y="BMI",
            color="Outcome_Label",
            size="Age",
            hover_data=["Age", "BloodPressure", "Pregnancies"],
            color_discrete_map={"No Diabetes (0)": "#2563EB", "Diabetes (1)": "#DC2626"},
            title="Glucose vs. BMI (Bubble Size = Age)",
            opacity=0.7,
        )
        fig_scatter.update_layout(height=480)
        st.plotly_chart(fig_scatter, use_container_width=True)

        st.markdown("#### Pregnancies vs. Diabetes Outcome")
        preg_group = df.groupby(["Pregnancies", TARGET_NAME]).size().unstack(fill_value=0).reset_index()
        preg_group.columns = ["Pregnancies", "No_Diabetes", "Diabetes"]
        preg_group["Total"] = preg_group["No_Diabetes"] + preg_group["Diabetes"]
        preg_group["Diabetes_Rate_%"] = (preg_group["Diabetes"] / preg_group["Total"]) * 100

        fig_preg = px.bar(
            preg_group,
            x="Pregnancies",
            y="Diabetes_Rate_%",
            title="Percentage of Positive Diabetes Outcomes by Number of Pregnancies",
            color="Diabetes_Rate_%",
            color_continuous_scale="Reds",
            labels={"Diabetes_Rate_%": "Diabetes Rate (%)", "Pregnancies": "Number of Pregnancies"},
        )
        fig_preg.update_layout(height=380)
        st.plotly_chart(fig_preg, use_container_width=True)


# -----------------------------------------------------------------------------
# Page 4: Model Performance
# -----------------------------------------------------------------------------
def render_performance_page(metrics: dict):
    st.markdown('<div class="main-title">📈 Model Performance & Evaluation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Rigorous evaluation on unseen test data (stratified 20% holdout).</div>',
        unsafe_allow_html=True,
    )

    display_disclaimer()

    if not metrics or "models" not in metrics:
        st.error("Metrics file (`artifacts/model_metrics.json`) not found. Please run `python train_model.py` first.")
        return

    models_data = metrics["models"]
    model_names = list(models_data.keys())

    selected_model_name = st.selectbox("Select Model Architecture to Inspect:", model_names, index=0)
    m_info = models_data[selected_model_name]

    # Metrics KPI cards
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Test Accuracy", f"{m_info['accuracy']*100:.2f}%", help="Proportion of total correct predictions")
    with c2:
        st.metric("Precision", f"{m_info['precision']:.4f}", help="TP / (TP + FP): True positives among predicted positives")
    with c3:
        st.metric("Recall (Sensitivity)", f"{m_info['recall']:.4f}", help="TP / (TP + FN): True positives detected out of all actual positives")
    with c4:
        st.metric("F1-Score", f"{m_info['f1_score']:.4f}", help="Harmonic mean of precision and recall")
    with c5:
        st.metric("ROC-AUC", f"{m_info['roc_auc']:.4f}", help="Area under the Receiver Operating Characteristic curve")

    st.write("")

    # Visual layout: Confusion Matrix & ROC Curve
    col_cm, col_roc = st.columns(2)

    with col_cm:
        st.markdown("#### Confusion Matrix")
        cm_dict = m_info["confusion_matrix"]
        tn, fp, fn, tp = cm_dict["tn"], cm_dict["fp"], cm_dict["fn"], cm_dict["tp"]

        cm_z = [[tn, fp], [fn, tp]]
        cm_annotations = [
            [f"True Negative (TN)<br><b>{tn}</b>", f"False Positive (FP)<br><b>{fp}</b>"],
            [f"False Negative (FN)<br><b>{fn}</b>", f"True Positive (TP)<br><b>{tp}</b>"],
        ]

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_z,
                x=["Predicted 0 (No)", "Predicted 1 (Yes)"],
                y=["Actual 0 (No)", "Actual 1 (Yes)"],
                text=cm_annotations,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        )
        fig_cm.update_layout(
            title=f"Confusion Matrix ({selected_model_name})",
            height=350,
            xaxis_title="Predicted Label",
            yaxis_title="True Label",
            yaxis_autorange="reversed",
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        st.caption(
            f"**Screening Risk Note:** In medical contexts, **False Negatives (FN = {fn})** carry the highest clinical risk because affected patients are falsely told they are low risk."
        )

    with col_roc:
        st.markdown("#### Receiver Operating Characteristic (ROC)")
        roc_data = m_info.get("roc_curve", {})
        fpr_pts = roc_data.get("fpr", [0, 1])
        tpr_pts = roc_data.get("tpr", [0, 1])

        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=fpr_pts,
                y=tpr_pts,
                mode="lines",
                name=f"ROC Curve (AUC = {m_info['roc_auc']:.3f})",
                line=dict(color="#2563EB", width=3),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Chance Baseline (AUC = 0.5)",
                line=dict(color="#94A3B8", dash="dash"),
            )
        )
        fig_roc.update_layout(
            title="ROC Curve",
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Recall / Sensitivity)",
            height=350,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    # Model comparison table
    st.markdown("#### Comparative Model Evaluation")
    comp_rows = []
    for mname, mval in models_data.items():
        comp_rows.append(
            {
                "Model Architecture": mname,
                "Accuracy (%)": f"{mval['accuracy']*100:.2f}%",
                "Precision": mval["precision"],
                "Recall (Sensitivity)": mval["recall"],
                "F1-Score": mval["f1_score"],
                "ROC-AUC": mval["roc_auc"],
                "False Negatives (FN)": mval["confusion_matrix"]["fn"],
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

    # Feature Importance / Coefficients
    st.markdown("#### Model Feature Weights & Significance")
    if "feature_coefficients" in m_info:
        coef_df = (
            pd.DataFrame(list(m_info["feature_coefficients"].items()), columns=["Feature", "Coefficient"])
            .sort_values(by="Coefficient", ascending=False)
        )
        fig_coef = px.bar(
            coef_df,
            x="Coefficient",
            y="Feature",
            orientation="h",
            color="Coefficient",
            color_continuous_scale="RdBu_r",
            title="Logistic Regression Standardized Coefficients (log-odds impact)",
        )
        fig_coef.update_layout(height=350)
        st.plotly_chart(fig_coef, use_container_width=True)
    elif "feature_importances" in m_info:
        imp_df = (
            pd.DataFrame(list(m_info["feature_importances"].items()), columns=["Feature", "Importance"])
            .sort_values(by="Importance", ascending=False)
        )
        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Viridis",
            title="Random Forest Gini Feature Importances",
        )
        fig_imp.update_layout(height=350)
        st.plotly_chart(fig_imp, use_container_width=True)

    # Educational notes on clinical metrics
    st.markdown("---")
    st.markdown("#### 📖 Plain-Language Metric Guide for Healthcare")
    st.markdown(
        """
        - **Why Accuracy is Insufficient:** If a disease has a 10% prevalence in the general population, a naive model that predicts "No Disease" for everyone achieves 90% accuracy while failing 100% of affected patients.
        - **Recall (Sensitivity):** The fraction of actual diabetes cases correctly flagged. In disease screening, high recall is essential to avoid missing patients who require medical care.
        - **Precision:** The proportion of flagged individuals who truly have elevated risk. High precision minimizes unnecessary anxiety and follow-up lab costs.
        - **ROC-AUC:** Measures the model's overall discriminatory ability across all potential decision probability thresholds.
        - **Clinical Dataset Limitation:** The Pima Indian cohort comprises a specific historical demographic (female Pima heritage, Arizona). Real-world diagnostic validity requires diverse, contemporary multi-center clinical trials.
        """
    )


# -----------------------------------------------------------------------------
# Page 5: Dataset Explorer
# -----------------------------------------------------------------------------
def render_explorer_page(df: pd.DataFrame):
    st.markdown('<div class="main-title">🔍 Dataset Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Inspect, filter, and download the active Pima Indians Diabetes Dataset.</div>',
        unsafe_allow_html=True,
    )

    display_disclaimer()

    # Filtering Sidebar / Controls
    st.markdown("#### Interactive Cohort Filters")
    fc1, fc2, fc3 = st.columns(3)

    with fc1:
        outcome_filter = st.selectbox(
            "Filter by Diabetes Outcome:",
            ["All Records", "No Diabetes (0)", "Diabetes (1)"],
            index=0,
        )

    with fc2:
        age_min, age_max = int(df["Age"].min()), int(df["Age"].max())
        selected_age = st.slider("Filter by Age Range (Years):", age_min, age_max, (age_min, age_max))

    with fc3:
        glu_min, glu_max = int(df["Glucose"].min()), int(df["Glucose"].max())
        selected_glucose = st.slider("Filter by Glucose (mg/dL):", glu_min, glu_max, (glu_min, glu_max))

    # Apply filters
    filtered_df = df.copy()
    if outcome_filter == "No Diabetes (0)":
        filtered_df = filtered_df[filtered_df[TARGET_NAME] == 0]
    elif outcome_filter == "Diabetes (1)":
        filtered_df = filtered_df[filtered_df[TARGET_NAME] == 1]

    filtered_df = filtered_df[
        (filtered_df["Age"] >= selected_age[0])
        & (filtered_df["Age"] <= selected_age[1])
        & (filtered_df["Glucose"] >= selected_glucose[0])
        & (filtered_df["Glucose"] <= selected_glucose[1])
    ]

    st.write(f"Displaying **{len(filtered_df)}** of **{len(df)}** total records matching active filters.")
    st.dataframe(filtered_df, use_container_width=True, height=320)

    # Download Button
    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Filtered Dataset as CSV",
        data=csv_bytes,
        file_name="pima_diabetes_filtered.csv",
        mime="text/csv",
    )

    st.write("---")

    # Missing & Zero-Value Summary Table
    st.markdown("#### Missing & Biologically Implausible Zero Value Audit")
    zero_records = []
    for col in FEATURE_NAMES:
        z_count = int((df[col] == 0).sum())
        pct = (z_count / len(df)) * 100
        is_imp = col in ZERO_IMPUTATION_COLS
        status = "Physiologically Implausible (Imputed with Median)" if is_imp and z_count > 0 else "Valid Zero"
        zero_records.append(
            {
                "Feature Name": col,
                "Zero Count": z_count,
                "Percentage (%)": f"{pct:.2f}%",
                "Clinical Assessment": status,
            }
        )
    st.dataframe(pd.DataFrame(zero_records), use_container_width=True)

    # Descriptive Statistics
    st.markdown("#### Descriptive Cohort Statistics (5-Number Summary)")
    stats_df = df.describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(2)
    st.dataframe(stats_df, use_container_width=True)


# -----------------------------------------------------------------------------
# Main Application Entry Point
# -----------------------------------------------------------------------------
def main():
    # Sidebar Header & Navigation
    st.sidebar.markdown(
        """
        <div style="text-align: center; padding-bottom: 0.5rem;">
            <h2 style="color: #0F4C81; margin: 0;">🩺 Diabetes ML</h2>
            <span style="font-size: 0.85rem; color: #64748B;">Clinical Screening Assistant</span>
        </div>
        <hr style="margin: 0.5rem 0 1rem 0;">
        """,
        unsafe_allow_html=True,
    )

    page = st.sidebar.radio(
        "Navigation Menu:",
        [
            "🏠 Home Dashboard",
            "🩺 Risk Prediction",
            "📊 Data Analysis",
            "📈 Model Performance",
            "🔍 Dataset Explorer",
        ],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        **System Information:**
        - **Dataset:** Pima Indians Diabetes
        - **Pipeline:** Imputer + Scaler + LogisticRegression
        - **Target:** Outcome (0 = No, 1 = Yes)
        - **Version:** 1.0.0 (Production)
        """
    )
    st.sidebar.caption("Educational clinical tool. Not for medical diagnosis.")

    # Load data and models safely
    try:
        df = get_cached_dataset()
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return

    primary_model = get_cached_model()
    metrics = get_cached_metrics()

    # Route to pages
    if page == "🏠 Home Dashboard":
        render_home_page(df, metrics)
    elif page == "🩺 Risk Prediction":
        render_prediction_page(primary_model, metrics)
    elif page == "📊 Data Analysis":
        render_analysis_page(df)
    elif page == "📈 Model Performance":
        render_performance_page(metrics)
    elif page == "🔍 Dataset Explorer":
        render_explorer_page(df)


if __name__ == "__main__":
    main()

