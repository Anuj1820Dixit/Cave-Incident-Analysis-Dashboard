
# Cave Risk ML Dashboard

A Streamlit app to explore machine learning based cave risk scores, view top risks, and compare with an external CRI metric.

## Features
- Leaderboard of ML risk scores
- Feature importance image
- Top 3 risky caves, top 3 frequent caves, top 3 causes
- Upload your CRI CSV and compare with ML (scatter, correlation, rank shift)
- Download rank-shift CSV

## Quickstart
1. Install dependencies
```
pip install -r requirements.txt
```
2. Put the following files in the project folder:
- app.py
- cave_risk_ml.csv
- ml_risk_feature_importance.png
3. Run the app
```
streamlit run app.py
```

## Data
Place your ML output file as cave_risk_ml.csv. Optionally upload your CRI CSV in the app.

## Deploy
You can deploy on Streamlit Community Cloud by connecting this repo and setting the main file to app.py.
