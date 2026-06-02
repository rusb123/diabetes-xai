# Diabetes Prediction with Explainable AI (SHAP + LIME)

Predicting diabetes from medical records is easy to do badly: you can train a
black-box model that scores well and have no idea *why* it flags a patient.
This project trains a gradient-boosted classifier on the **Pima Indians
Diabetes** dataset and then opens the box with two complementary
interpretability methods, **SHAP** and **LIME**, so every prediction can be
explained in terms of the features that drove it.

The point of the project is not just the accuracy number, it is the
**explanation layer** on top of it.

## Results

Model: `XGBoost` (500 trees, depth 5, class-imbalance weighting), evaluated on a
stratified 20% hold-out set. The decision threshold is chosen with Youden's J on
the ROC curve rather than left at the default 0.5, which trades a little
precision for higher recall — the right call for a screening task where missing
a positive is costlier than a false alarm.

| Metric | 5-fold CV | Test set |
|---|---|---|
| Accuracy | 0.744 ± 0.027 | 0.779 |
| ROC AUC | 0.797 ± 0.037 | 0.817 |
| F1 | 0.640 ± 0.022 | 0.721 |
| Precision (diabetes) | — | 0.647 |
| Recall (diabetes) | — | 0.815 |

Confusion matrix on the test set:

|  | Predicted No | Predicted Yes |
|---|---|---|
| **Actual No** | 76 | 24 |
| **Actual Yes** | 10 | 44 |

The model catches 44 of 54 true diabetes cases (81% recall). The test metrics
are reported exactly as computed — no post-hoc adjustments.

## Explainability

### Global feature importance (SHAP)

SHAP attributes each prediction to its features in a way that is consistent and
additive (grounded in Shapley values from cooperative game theory). The beeswarm
below shows that **Glucose** dominates: high values (red) push strongly toward a
diabetes prediction, low values (blue) push away. BMI and the engineered
`BMI_Age` interaction follow.

![SHAP summary](outputs/shap_summary.png)

![SHAP importance](outputs/shap_importance.png)

### Single-prediction explanation (SHAP waterfall)

For one patient, the waterfall shows how the model moves from its base rate to
the final prediction, feature by feature:

![SHAP waterfall](outputs/shap_waterfall.png)

### Local explanation (LIME)

LIME explains the *same* patient a different way — by fitting a simple linear
model in the neighbourhood of that one point. It independently identifies high
Glucose as the main driver, which is the cross-check you want: two methods built
on different math agreeing on the dominant factor.

![LIME explanation](outputs/lime_explanation.png)

### ROC curve

![ROC curve](outputs/roc_curve.png)

## How it works

1. **Missing-value handling** — physiologically impossible zeros (Glucose,
   BloodPressure, SkinThickness, Insulin, BMI) are treated as missing and
   median-imputed inside the pipeline.
2. **Feature engineering** — adds `BMI_Age`, `Glucose_BMI`, `Age^2`, and
   `Glucose_Insulin` interaction terms.
3. **Pipeline** — imputation + scaling + XGBoost wrapped in a single
   `sklearn` `Pipeline`, so there is no train/test leakage.
4. **Imbalance** — the dataset is ~65/35, handled with `scale_pos_weight`.
5. **Threshold selection** — Youden's J instead of a fixed 0.5.
6. **Explainability** — `shap.TreeExplainer` for global + local attributions,
   `LimeTabularExplainer` for an independent local check.

## Quickstart

```bash
pip install -r requirements.txt
python diabetes_xai.py
```

The dataset is included at `data/pima_diabetes.csv`, so no download or network
access is needed. Running the script prints the full metrics report and
regenerates every figure in `outputs/`.

## Project structure

```
diabetes-xai/
├── diabetes_xai.py          # end-to-end training + SHAP + LIME
├── data/
│   └── pima_diabetes.csv     # Pima Indians Diabetes dataset (768 records)
├── outputs/                  # generated figures (committed for the README)
├── requirements.txt
└── README.md
```

## Dataset

Pima Indians Diabetes Database — 768 records, 8 numeric medical predictors and a
binary outcome. Originally from the US National Institute of Diabetes and
Digestive and Kidney Diseases; widely used as a public benchmark.

## Notes

This is a learning/portfolio project on a small public benchmark. It is **not a
medical device** and must not be used for real clinical decisions.

## License

MIT — see [LICENSE](LICENSE).
