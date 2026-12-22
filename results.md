# Results

## Cross-validation (training data)

| Model | Average precision | ROC AUC |
|---|---|---|
| Baseline | 0.034 | 0.498 |
| Logistic regression | 0.478 | 0.919 |
| Random forest | 0.852 | 0.977 |
| XGBoost | 0.830 | 0.975 |

## Test data: Random forest, threshold 0.23

- Failures in test set: 68 of 2000
- Recall: 0.941
- Precision: 0.358
- Average precision: 0.824
- Cost at chosen threshold: Rs 97,500
- Cost at default 0.50: Rs 123,000
