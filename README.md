# Machine failure prediction

Flags machines likely to fail from sensor readings and explains why, using machine learning and SHAP explainability.

## Data
[AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
from the UCI repository (CC BY 4.0). The data is **synthetic**, so results do not show
how this would perform on real machines. A copy, `ai4i2020.csv` is included in this repository.

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Method
- The failure-type columns (TWF, HDF, PWF, OSF, RNF) are dropped to avoid leakage.
- Two added features: temperature difference and mechanical power.
- Class imbalance is handled with class weights.
- Models are compared by 5-fold cross-validation on average precision.
- The alert threshold minimises an assumed cost: Rs 10,000 per missed failure,
  Rs 500 per false alarm. The test set is held out until the end.
- SHAP shows which readings drove each prediction.

Scores are written to `results.md`.

## Results

### Cross-validation (training data)

| Model | Average precision | ROC AUC |
|---|---|---|
| Baseline | 0.034 | 0.498 |
| Logistic regression | 0.478 | 0.919 |
| Random forest | 0.857 | 0.975 |
| XGBoost | 0.830 | 0.975 |

### Test data: Random forest, threshold 0.23

- Failures in test set: 68 of 2000
- Recall: 0.882
- Precision: 0.536
- Average precision: 0.849
- Cost at chosen threshold: Rs 106,000
- Cost at default 0.50: Rs 143,000

![Cost curve](cost_curve.png)
![SHAP summary](shap_summary.png)

## Application Demo

An interactive machine failure prediction application built using Streamlit.

### Features

- Interactive machine parameter sliders.
- Real-time machine failure risk scoring.
- Risk alerts based on a tuned classification threshold.
- SHAP-based explainability to understand factors influencing predictions.

### Application Screenshots

#### Streamlit Dashboard

![Streamlit Dashboard](streamlit-dashboard.png)

#### SHAP Explainability

![SHAP Explainability](shap-explainability.png)

*Note: The application was demonstrated using Google Colab. The temporary demo URL is session-dependent and may not remain accessible.*
