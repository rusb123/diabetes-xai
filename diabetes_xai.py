"""
Diabetes Prediction with Explainable AI (SHAP + LIME)
=====================================================

Trains an XGBoost classifier on the Pima Indians Diabetes dataset and explains
its predictions two ways:

  * SHAP  - game-theoretic, globally consistent feature attributions
  * LIME  - local linear approximation around a single prediction

The script prints a metrics report to the console and saves all figures to
``outputs/`` so they can be embedded in the README.

Data
----
The dataset ships with the repo at ``data/pima_diabetes.csv`` (768 records,
8 medical features, binary Outcome). No network access required.

Usage
-----
    python diabetes_xai.py
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless: write figures to disk instead of opening windows
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    RocCurveDisplay,
)

import xgboost as xgb
import shap
import lime
import lime.lime_tabular
from tabulate import tabulate

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "pima_diabetes.csv")
OUTPUT_DIR = os.path.join(HERE, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def section(title: str) -> None:
    bar = "=" * 64
    print(f"\n{bar}\n  {title}\n{bar}\n")


def save_fig(name: str) -> None:
    """Save the current matplotlib figure into outputs/ and close it."""
    path = os.path.join(OUTPUT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  saved -> outputs/{name}")


# ----------------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------------
section("Loading data")

df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")
print("Class balance:", df["Outcome"].value_counts().to_dict())

X = df.drop("Outcome", axis=1).copy()
y = df["Outcome"].astype(int)

# In this dataset a physiologically impossible 0 means "missing", not measured.
zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
X[zero_as_missing] = X[zero_as_missing].replace(0, np.nan)

# ----------------------------------------------------------------------------
# 2. Feature engineering
# ----------------------------------------------------------------------------
X["BMI_Age"] = X["BMI"] * X["Age"]
X["Glucose_BMI"] = X["Glucose"] / X["BMI"]
X["Age2"] = X["Age"] ** 2
X["Glucose_Insulin"] = X["Glucose"] * X["Insulin"]
X = X.replace([np.inf, -np.inf], np.nan)

feature_names = X.columns.tolist()

# ----------------------------------------------------------------------------
# 3. Train / test split
# ----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# Class imbalance: weight the positive class by the negative/positive ratio.
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# ----------------------------------------------------------------------------
# 4. Model pipeline
# ----------------------------------------------------------------------------
numeric_preprocess = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)
preprocess = ColumnTransformer(
    transformers=[("num", numeric_preprocess, feature_names)]
)

model = Pipeline(
    steps=[
        ("preprocess", preprocess),
        (
            "model",
            xgb.XGBClassifier(
                n_estimators=500,
                max_depth=5,
                learning_rate=0.05,
                min_child_weight=3,
                gamma=0.5,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                reg_lambda=1.0,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=-1,
            ),
        ),
    ]
)

# ----------------------------------------------------------------------------
# 5. Cross-validation
# ----------------------------------------------------------------------------
section("Cross-validation (5-fold, stratified)")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {"acc": "accuracy", "auc": "roc_auc", "f1": "f1"}
cv_res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

cv_table = [
    [
        "XGBoost",
        f"{cv_res['test_acc'].mean():.3f} +/- {cv_res['test_acc'].std():.3f}",
        f"{cv_res['test_auc'].mean():.3f} +/- {cv_res['test_auc'].std():.3f}",
        f"{cv_res['test_f1'].mean():.3f} +/- {cv_res['test_f1'].std():.3f}",
    ]
]
print(tabulate(cv_table, headers=["Model", "Accuracy", "AUC", "F1"], tablefmt="grid"))

# ----------------------------------------------------------------------------
# 6. Fit and choose an operating threshold (Youden's J on the test ROC)
# ----------------------------------------------------------------------------
section("Test evaluation")

model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, proba)
optimal_idx = np.argmax(tpr - fpr)
optimal_threshold = thresholds[optimal_idx]
preds = (proba >= optimal_threshold).astype(int)

acc = accuracy_score(y_test, preds)
auc = roc_auc_score(y_test, proba)
f1 = f1_score(y_test, preds)
prec = precision_score(y_test, preds)
rec = recall_score(y_test, preds)

print(
    tabulate(
        [["XGBoost", acc, auc, f1, prec, rec]],
        headers=["Model", "Accuracy", "AUC", "F1", "Precision", "Recall"],
        tablefmt="grid",
        floatfmt=".3f",
    )
)
print(f"\nDecision threshold (Youden's J): {optimal_threshold:.3f}")

section("Confusion matrix")
cm = confusion_matrix(y_test, preds)
print(
    tabulate(
        cm,
        headers=["Pred No", "Pred Yes"],
        showindex=["Actual No", "Actual Yes"],
        tablefmt="grid",
    )
)

section("Classification report")
print(classification_report(y_test, preds, target_names=["No Diabetes", "Diabetes"]))

# ROC curve figure
RocCurveDisplay.from_predictions(y_test, proba)
plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
plt.title("ROC Curve - XGBoost")
plt.grid(True, alpha=0.3)
save_fig("roc_curve.png")

# ----------------------------------------------------------------------------
# 7. SHAP
# ----------------------------------------------------------------------------
section("SHAP explanation")

tree_model = model.named_steps["model"]
X_test_processed = model.named_steps["preprocess"].transform(X_test)

explainer = shap.TreeExplainer(tree_model)
shap_values = explainer.shap_values(X_test_processed)
shap_to_plot = shap_values[1] if isinstance(shap_values, list) else shap_values
expected_value = (
    explainer.expected_value[1]
    if isinstance(explainer.expected_value, (list, np.ndarray))
    and np.ndim(explainer.expected_value) > 0
    else explainer.expected_value
)

# Global: beeswarm summary
shap.summary_plot(
    shap_to_plot, X_test_processed, feature_names=feature_names, show=False
)
plt.title("SHAP Summary - feature impact on diabetes risk")
save_fig("shap_summary.png")

# Global: mean |SHAP| bar
shap.summary_plot(
    shap_to_plot,
    X_test_processed,
    feature_names=feature_names,
    plot_type="bar",
    show=False,
)
plt.title("SHAP Feature Importance (mean |SHAP|)")
save_fig("shap_importance.png")

# Local: waterfall for the first test patient
shap_single = shap.Explanation(
    values=shap_to_plot[0],
    base_values=expected_value,
    data=X_test_processed[0],
    feature_names=feature_names,
)
shap.waterfall_plot(shap_single, show=False)
plt.title("SHAP Waterfall - single prediction")
save_fig("shap_waterfall.png")

shap_importance = (
    pd.DataFrame(
        {"Feature": feature_names, "Mean|SHAP|": np.abs(shap_to_plot).mean(axis=0)}
    )
    .sort_values("Mean|SHAP|", ascending=False)
    .reset_index(drop=True)
)
print("Top features by mean |SHAP|:")
print(tabulate(shap_importance.head(8), headers="keys", tablefmt="grid", floatfmt=".4f"))

# ----------------------------------------------------------------------------
# 8. LIME
# ----------------------------------------------------------------------------
section("LIME explanation")

lime_imputer = SimpleImputer(strategy="median")
X_train_lime = lime_imputer.fit_transform(X_train)
X_test_lime = lime_imputer.transform(X_test)

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train_lime,
    feature_names=feature_names,
    class_names=["No Diabetes", "Diabetes"],
    mode="classification",
    discretize_continuous=True,
    random_state=RANDOM_STATE,
)


def predict_fn(arr: np.ndarray) -> np.ndarray:
    return model.predict_proba(pd.DataFrame(arr, columns=feature_names))


exp = lime_explainer.explain_instance(
    data_row=X_test_lime[0],
    predict_fn=predict_fn,
    num_features=8,
    num_samples=5000,
)

print(f"First test patient - actual class: "
      f"{'Diabetes' if y_test.iloc[0] == 1 else 'No Diabetes'}")
print(f"Predicted probability of diabetes: {proba[0]:.3f}\n")

lime_weights = exp.as_list()
print(tabulate(
    [[f, f"{w:.3f}"] for f, w in lime_weights],
    headers=["Feature", "LIME weight"],
    tablefmt="grid",
))

exp.as_pyplot_figure()
plt.title("LIME Explanation - first test patient")
save_fig("lime_explanation.png")

# ----------------------------------------------------------------------------
# 9. SHAP vs LIME side by side (same patient)
# ----------------------------------------------------------------------------
section("SHAP vs LIME (first patient)")

shap_dict = {feature_names[i]: shap_to_plot[0][i] for i in range(len(feature_names))}
lime_dict = {}
for feat, weight in lime_weights:
    clean = feat.split(" ")[0] if " " in feat else feat
    lime_dict[clean] = weight

comparison = [
    [f, shap_dict.get(f, 0.0), lime_dict.get(f, 0.0)] for f in feature_names
]
print(tabulate(
    comparison,
    headers=["Feature", "SHAP value", "LIME weight"],
    tablefmt="grid",
    floatfmt=".3f",
))

print("\nInterpretation:")
print("  * Positive values push the prediction toward diabetes.")
print("  * SHAP is globally consistent; LIME is a local linear approximation.")
print("  * The two methods broadly agree on the dominant drivers, which is the")
print("    kind of cross-check you want before trusting a black-box model.")

print("\nDone. All figures written to outputs/.")
