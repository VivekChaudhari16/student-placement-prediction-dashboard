import streamlit as st
import pandas as pd
import joblib
import os
from xgboost import XGBClassifier

st.set_page_config(page_title="Student Placement Predictor", page_icon="🎓", layout="centered")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_artifacts():
    model = XGBClassifier()
    model.load_model(os.path.join(SCRIPT_DIR, "best_model.json"))
    
    label_encoders = joblib.load(os.path.join(SCRIPT_DIR, "label_encoders.pkl"))
    feature_names = joblib.load(os.path.join(SCRIPT_DIR, "feature_names.pkl"))
    model_name = joblib.load(os.path.join(SCRIPT_DIR, "best_model_name.pkl"))
    return model, label_encoders, feature_names, model_name
model, label_encoders, feature_names, model_name = load_artifacts()

st.title("🎓 Student Placement Prediction Dashboard")
st.caption(f"Powered by **{model_name}** | Enter student details for an instant prediction")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        branch = st.selectbox("Branch", label_encoders["branch"].classes_)
        college_tier = st.selectbox("College Tier", label_encoders["college_tier"].classes_)
        cgpa = st.slider("CGPA", 4.0, 10.0, 7.2, 0.05)
        backlogs = st.number_input("Active backlogs", 0, 10, 0)
        internships = st.number_input("Internships completed", 0, 6, 1)
        projects_count = st.number_input("Projects completed", 0, 10, 3)
        certifications = st.number_input("Certifications", 0, 10, 1)
        hackathons = st.number_input("Hackathons participated", 0, 10, 1)

    with col2:
        coding_skills = st.slider("Coding skills (0-10)", 0.0, 10.0, 6.0, 0.1)
        dsa_score = st.slider("DSA score (0-10)", 0.0, 10.0, 5.5, 0.1)
        aptitude_score = st.slider("Aptitude score (0-100)", 0.0, 100.0, 65.0, 1.0)
        communication_skills = st.slider("Communication skills (0-10)", 0.0, 10.0, 6.0, 0.1)
        ml_knowledge = st.slider("ML knowledge (0-10)", 0.0, 10.0, 4.0, 0.1)
        system_design = st.slider("System design (0-10)", 0.0, 10.0, 3.0, 0.1)
        open_source_contributions = st.number_input("Open source contributions", 0, 10, 0)
        extracurriculars = st.number_input("Extracurricular activities", 0, 10, 1)

    submitted = st.form_submit_button("Predict Placement", use_container_width=True)

if submitted:
    input_dict = {
        "branch": label_encoders["branch"].transform([branch])[0],
        "college_tier": label_encoders["college_tier"].transform([college_tier])[0],
        "cgpa": cgpa,
        "backlogs": backlogs,
        "coding_skills": coding_skills,
        "dsa_score": dsa_score,
        "aptitude_score": aptitude_score,
        "communication_skills": communication_skills,
        "ml_knowledge": ml_knowledge,
        "system_design": system_design,
        "internships": internships,
        "projects_count": projects_count,
        "certifications": certifications,
        "hackathons": hackathons,
        "open_source_contributions": open_source_contributions,
        "extracurriculars": extracurriculars,
    }
    input_df = pd.DataFrame([input_dict])[feature_names]

    pred = model.predict(input_df)[0]
    prob = float(model.predict_proba(input_df)[0][1])

    st.divider()
    if pred == 1:
        st.success(f"✅ Prediction: **Likely to be Placed** (confidence: {prob*100:.1f}%)")
    else:
        st.error(f"⚠️ Prediction: **Likely NOT to be Placed** (confidence: {(1-prob)*100:.1f}%)")

    st.progress(min(max(prob, 0.0), 1.0))

st.divider()
st.caption("Built as a portfolio project | Trained on a synthetic 100K-student placement dataset (Kaggle) using Logistic Regression, Random Forest, and XGBoost comparison.")

