
import streamlit as st

st.set_page_config(
    page_title="Bank Marketing MLOps",
    page_icon="📊",
    layout="wide"
)

st.title("Bank Marketing MLOps Dashboard")

st.write(
    "Welcome to the Bank Marketing Machine Learning Operations project."
)

st.info(
    "Streamlit application is running successfully!"
)

st.subheader("Project Overview")

col1, col2, col3 = st.columns(3)

col1.metric("ML Algorithms", "5")
col2.metric("Optimization", "Optuna")
col3.metric("Experiment Tracking", "MLflow")

st.subheader("Project Features")

st.markdown("""
- Multiple machine learning classification algorithms
- Random Forest hyperparameter tuning using Optuna
- Stratified cross-validation
- MLflow experiment tracking
- Model performance evaluation
""")
