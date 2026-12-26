# Model Card: Customer Churn Classifier

## Model details

- Type: scikit-learn `RandomForestClassifier` inside a shared preprocessing `Pipeline`.
- Version: `0.2.0` platform / registry model name `churn-classifier`.
- Intended use: synthetic-data demonstration and evaluation of an MLOps workflow.
- Out of scope: real customer decisions, automated adverse actions, or production use without local validation, privacy review, and monitoring.

## Data

The default configuration generates 5,000 synthetic telecom customer rows with 4,000 training and 1,000 held-out test rows. Labels are calibrated on the training split only to a target positive rate of 26.5%. The held-out labels are not recalibrated. Charges are positive and constrained to the API ranges.

## Evaluation example

Measured with seed 42 and `configs/default.yaml` on the held-out synthetic test set:

| Metric | Value |
|---|---:|
| Accuracy | 0.798 |
| Precision | 0.597 |
| Recall | 0.630 |
| F1 | 0.613 |
| ROC AUC | 0.835 |
| PR AUC | 0.613 |
| Brier score | 0.149 |
| Expected calibration error | 0.103 |

These values describe only the synthetic dataset and are not a claim of real-world performance. Re-run evaluation for any new data, seed, configuration, or model version.

## Ethical and operational considerations

- Synthetic data does not represent a real population; assess fairness and calibration before any real deployment.
- Do not use the model for automated denial of service, credit, employment, or other high-impact decisions.
- Monitor input drift, prediction drift, latency, errors, and held-out performance after deployment.
- Keep registry artifacts authenticated and immutable; serving images use non-root users and integrity manifests.
