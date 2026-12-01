

import streamlit as st

st.set_page_config(
    page_title="Bank Marketing | MLOps Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #f1f5f9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding: 2rem 3rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: #111c31;
    border-right: 1px solid #25334b;
}

[data-testid="stSidebar"] * {
    color: #dbeafe;
}

.hero {
    background: linear-gradient(120deg, #172554, #1d4ed8, #2563eb);
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 28px;
    border: 1px solid #3b82f6;
}

.hero h1 {
    color: white;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #dbeafe;
    font-size: 15px;
}

.section-title {
    color: #f8fafc;
    font-size: 22px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(145deg, #17243b, #111c31);
    border: 1px solid #2b3b55;
    border-radius: 14px;
    padding: 22px;
    min-height: 130px;
}

.metric-label {
    color: #94a3b8;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #60a5fa;
    font-size: 30px;
    font-weight: 800;
    margin-top: 10px;
}

.feature-card {
    background: #142138;
    border: 1px solid #293b56;
    border-radius: 12px;
    padding: 20px;
    min-height: 150px;
}

.feature-card h4 {
    color: #60a5fa;
    font-size: 16px;
    margin-bottom: 10px;
}

.feature-card p {
    color: #cbd5e1;
    font-size: 13px;
    line-height: 1.7;
}

.pipeline {
    background: #142138;
    border: 1px solid #293b56;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    color: #93c5fd;
    font-weight: 600;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 30px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 📊 BANK MLOPS")
    st.caption("Machine Learning Operations")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Overview", "ML Pipeline", "Models", "Experiment Tracking"]
    )

    st.divider()
    st.markdown("### Project Status")
    st.success("Application Online")
    st.caption("Version 1.0.0")


# ---------------- HERO SECTION ----------------
st.markdown("""
<div class="hero">
    <h1>Bank Marketing MLOps Dashboard</h1>
    <p>
        An end-to-end machine learning platform for customer
        subscription prediction, model optimization and experiment tracking.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- OVERVIEW ----------------
if page == "Overview":

    st.markdown('<div class="section-title">Project Overview</div>',
                unsafe_allow_html=True)

    st.write(
        "This project implements a complete machine learning workflow "
        "using multiple classification algorithms, hyperparameter "
        "optimization and MLflow experiment tracking."
    )

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("ML Algorithms", "05", "Classification Models"),
        ("Optimization", "Optuna", "Hyperparameter Tuning"),
        ("Tracking", "MLflow", "Experiment Management"),
        ("Validation", "Stratified CV", "Model Validation")
    ]

    for col, (label, value, description) in zip(
        [c1, c2, c3, c4], metrics
    ):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div style="color:#94a3b8;font-size:12px;">
                    {description}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Core Capabilities</div>',
                unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)

    features = [
        (f1, "🤖", "Machine Learning",
         "Train and evaluate multiple classification algorithms."),
        (f2, "⚙️", "Hyperparameter Optimization",
         "Use Optuna to optimize Random Forest parameters."),
        (f3, "📈", "Experiment Tracking",
         "Track model parameters, metrics and experiments using MLflow."),
        (f1, "🔬", "Cross Validation",
         "Apply stratified cross-validation for reliable evaluation."),
        (f2, "📊", "Performance Evaluation",
         "Compare model performance using classification metrics."),
        (f3, "🚀", "MLOps Workflow",
         "Organize the complete machine learning lifecycle.")
    ]

    for col, icon, title, description in features:
        with col:
            st.markdown(f"""
            <div class="feature-card">
                <h4>{icon} &nbsp; {title}</h4>
                <p>{description}</p>
            </div>
            """, unsafe_allow_html=True)
            st.write("")

    st.markdown('<div class="section-title">ML Workflow</div>',
                unsafe_allow_html=True)

    p1, p2, p3, p4, p5 = st.columns(5)

    steps = [
        (p1, "01", "Data Input"),
        (p2, "02", "Preprocessing"),
        (p3, "03", "Model Training"),
        (p4, "04", "Optimization"),
        (p5, "05", "Evaluation")
    ]

    for col, number, name in steps:
        with col:
            st.markdown(f"""
            <div class="pipeline">
                <div style="font-size:12px;color:#64748b;">STEP {number}</div>
                <div style="margin-top:8px;">{name}</div>
            </div>
            """, unsafe_allow_html=True)


# ---------------- ML PIPELINE ----------------
elif page == "ML Pipeline":

    st.markdown("## Machine Learning Pipeline")

    st.info("End-to-end workflow for bank marketing prediction.")

    pipeline_steps = [
        "1. Dataset Loading",
        "2. Data Cleaning and Preprocessing",
        "3. Feature Engineering",
        "4. Train-Test Split",
        "5. Stratified Cross Validation",
        "6. Model Training",
        "7. Hyperparameter Optimization",
        "8. Model Evaluation"
    ]

    for step in pipeline_steps:
        st.markdown(f"**{step}**")
        st.progress(100)


# ---------------- MODELS ----------------
elif page == "Models":

    st.markdown("## Machine Learning Models")

    models = [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "Support Vector Machine"
    ]

    for model in models:
        st.markdown(f"""
        <div class="feature-card" style="min-height:65px;margin-bottom:12px;">
            <h4>🤖 {model}</h4>
        </div>
        """, unsafe_allow_html=True)


# ---------------- EXPERIMENT TRACKING ----------------
elif page == "Experiment Tracking":

    st.markdown("## Experiment Tracking")

    st.markdown("""
    <div class="feature-card">
        <h4>MLflow Experiment Management</h4>
        <p>
        MLflow is used to record model parameters, evaluation metrics,
        experiment runs and model information.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Tracking Components")

    st.write("- Experiment Runs")
    st.write("- Hyperparameters")
    st.write("- Accuracy and F1 Score")
    st.write("- Model Artifacts")
    st.write("- Run Comparison")

    st.info(
        "To view actual experiment results, connect this page "
        "to your MLflow tracking database."
    )


# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    BANK MARKETING MLOPS PROJECT | Built with Python, Streamlit, Optuna & MLflow
</div>
""", unsafe_allow_html=True)
