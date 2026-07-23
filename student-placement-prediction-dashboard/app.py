import streamlit as st
import pandas as pd
import joblib
import os
from xgboost import XGBClassifier

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Placement Predictor", page_icon="🎓", layout="centered")

# ---------- Custom CSS: gradient header, cards, polished form ----------
st.markdown("""
<style>
    .main {
        background-color: #f7f8fc;
    }
    .hero {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
        padding: 2.2rem 2rem;
        border-radius: 18px;
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 30px rgba(99, 102, 241, 0.25);
    }
    .hero h1 {
        color: white;
        font-size: 2rem;
        margin: 0;
        font-weight: 800;
    }
    .hero p {
        color: rgba(255,255,255,0.9);
        margin-top: 0.4rem;
        font-size: 1rem;
    }
    .section-card {
        background: white;
        border-radius: 16px;
        padding: 1.5rem 1.6rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        border: 1px solid #eef0f6;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #4338ca;
        margin-bottom: 0.8rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    div.stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.7rem 1rem;
        font-weight: 700;
        font-size: 1rem;
        width: 100%;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45);
    }
    .result-card-success {
        background: linear-gradient(135deg, #10b981, #34d399);
        padding: 1.6rem;
        border-radius: 16px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 24px rgba(16, 185, 129, 0.3);
    }
    .result-card-fail {
        background: linear-gradient(135deg, #f43f5e, #fb7185);
        padding: 1.6rem;
        border-radius: 16px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 24px rgba(244, 63, 94, 0.3);
    }
    .result-card-success h2, .result-card-fail h2 {
        margin: 0;
        font-size: 1.6rem;
    }
    .result-card-success p, .result-card-fail p {
        margin: 0.3rem 0 0 0;
        font-size: 1rem;
        opacity: 0.95;
    }
    .metric-pill {
        display: inline-block;
        background: #eef0ff;
        color: #4338ca;
        padding: 0.3rem 0.9rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Load model artifacts ----------
@st.cache_resource
def load_artifacts():
    model = XGBClassifier()
    model.load_model(os.path.join(SCRIPT_DIR, "best_model.json"))
    label_encoders = joblib.load(os.path.join(SCRIPT_DIR, "label_encoders.pkl"))
    feature_names = joblib.load(os.path.join(SCRIPT_DIR, "feature_names.pkl"))
    model_name = joblib.load(os.path.join(SCRIPT_DIR, "best_model_name.pkl"))
    return model, label_encoders, feature_names, model_name

model, label_encoders, feature_names, model_name = load_artifacts()

# ---------- Hero header ----------
st.markdown(f"""
<div class="hero">
    <h1>🎓 Student Placement Predictor</h1>
    <p>Powered by {model_name} · Instant AI-driven placement insights</p>
</div>
""", unsafe_allow_html=True)

# ---------- Input form ----------
with st.form("prediction_form"):

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🏫 Academic Background</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        branch = st.selectbox("Branch", label_encoders["branch"].classes_)
        cgpa = st.slider("CGPA", 4.0, 10.0, 7.2, 0.05)
    with col2:
        college_tier = st.selectbox("College Tier", label_encoders["college_tier"].classes_)
        backlogs = st.number_input("Active backlogs", 0, 10, 0)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">💻 Technical Skills</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        coding_skills = st.slider("Coding skills (0-10)", 0.0, 10.0, 6.0, 0.1)
        dsa_score = st.slider("DSA score (0-10)", 0.0, 10.0, 5.5, 0.1)
        ml_knowledge = st.slider("ML knowledge (0-10)", 0.0, 10.0, 4.0, 0.1)
    with col2:
        system_design = st.slider("System design (0-10)", 0.0, 10.0, 3.0, 0.1)
        aptitude_score = st.slider("Aptitude score (0-100)", 0.0, 100.0, 65.0, 1.0)
        communication_skills = st.slider("Communication skills (0-10)", 0.0, 10.0, 6.0, 0.1)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🚀 Experience & Activities</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        internships = st.number_input("Internships completed", 0, 6, 1)
        projects_count = st.number_input("Projects completed", 0, 10, 3)
        certifications = st.number_input("Certifications", 0, 10, 1)
    with col2:
        hackathons = st.number_input("Hackathons participated", 0, 10, 1)
        open_source_contributions = st.number_input("Open source contributions", 0, 10, 0)
        extracurriculars = st.number_input("Extracurricular activities", 0, 10, 1)
    st.markdown('</div>', unsafe_allow_html=True)

    submitted = st.form_submit_button("🔮 Predict My Placement Chances")

# ---------- Prediction result ----------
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

    if pred == 1:
        st.markdown(f"""
        <div class="result-card-success">
            <h2>✅ Likely to be Placed</h2>
            <p>Confidence: {prob*100:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-card-fail">
            <h2>⚠️ Likely NOT to be Placed</h2>
            <p>Confidence: {(1-prob)*100:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.progress(min(max(prob, 0.0), 1.0))

st.write("")

# ---------- Model insights ----------
comparison_data = {
    "Model": ["XGBoost", "Random Forest", "Logistic Regression"],
    "Accuracy": ["69.6%", "64.3%", "63.0%"],
    "Recall": ["92.6%", "67.8%", "62.2%"],
    "F1 Score": ["80.7%", "72.2%", "69.7%"],
}
comparison_df = pd.DataFrame(comparison_data)

tab1, tab2 = st.tabs(["📊 Model Comparison", "ℹ️ About"])

with tab1:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown("""
    <div class="section-card">
        <span class="metric-pill">100K records</span>
        <span class="metric-pill">16 features</span>
        <span class="metric-pill">XGBoost</span>
        <p style="margin-top: 1rem; color: #555;">
        Built as a portfolio project. Trained on a synthetic Kaggle student placement
        dataset, comparing Logistic Regression, Random Forest, and XGBoost — XGBoost
        selected for its strong recall and lightweight deployability.
        </p>
    </div>
    """, unsafe_allow_html=True)