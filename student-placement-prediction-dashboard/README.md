# 🎓 Student Placement Prediction Dashboard

Predicts whether a student will be placed based on academics, coding/DSA scores,
internships, and more. Trained on a synthetic 100K-student dataset (Kaggle),
comparing Logistic Regression, Random Forest, and XGBoost — **XGBoost selected**
(92.6% recall, 80.7% F1).

## Folder contents (all flat — no subfolders)
```
├── app.py                  # Streamlit dashboard
├── requirements.txt        # Dependencies
├── best_model.pkl          # Trained XGBoost model
├── label_encoders.pkl      # Encoders for branch & college_tier
├── feature_names.pkl       # Feature order expected by the model
└── best_model_name.pkl     # Name of the model in use (for display)
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this entire folder to a GitHub repo (all files at the root — don't nest them in subfolders)
2. Go to share.streamlit.io → New app
3. Select your repo, branch `main`, main file path: `app.py`
4. Click Deploy

## Notes
- `salary_package_lpa` was intentionally excluded from training — it only exists
  for placed students, so including it would leak the target.
- Data leakage check, model comparison, and feature importance details are in the
  full project writeup (ask for it if you'd like the extended README).
