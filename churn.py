"""Compare churn rankings at a fixed outreach budget. Python 3.12."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SOURCE = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"


def evaluate(frame):
    assert frame.customerID.is_unique
    assert set(frame.Churn) == {"Yes", "No"}
    y = frame.Churn.eq("Yes").astype(int)
    x = frame.drop(columns=["customerID", "Churn", "gender", "SeniorCitizen"])
    x["TotalCharges"] = pd.to_numeric(x.TotalCharges, errors="coerce")
    assert x.loc[x.TotalCharges.isna(), "tenure"].eq(0).all()
    x["TotalCharges"] = x.TotalCharges.fillna(0)
    x["NewAccount"] = (x.tenure <= 6).astype(int)
    x["ServiceCount"] = x[["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                            "TechSupport", "StreamingTV", "StreamingMovies"]].eq("Yes").sum(axis=1)
    train, test, y_train, y_test = train_test_split(
        x, y, stratify=y, random_state=42, test_size=0.2
    )
    assert train.index.intersection(test.index).empty
    transform = ColumnTransformer([
        ("numeric", StandardScaler(), list(x.select_dtypes("number"))),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         list(x.select_dtypes(exclude="number")))
    ], verbose_feature_names_out=False)
    model = make_pipeline(transform, LogisticRegression(max_iter=2000))
    model.fit(train, y_train)
    scores = model.predict_proba(test)[:, 1]
    assert np.isfinite(scores).all()
    print(f"Test N={len(test)}, churn={y_test.mean():.2%}")
    for name, prob in [("Base rate", np.repeat(y_train.mean(), len(test))), ("Logit", scores)]:
        print(name, "ROC AUC / AP / Brier", *[round(float(fn(y_test, prob)), 4)
              for fn in (roc_auc_score, average_precision_score, brier_score_loss)])
    print("Budget | contacts | churners | precision | recall | lift | break-even save rate")
    for share in (0.05, 0.10, 0.20, 0.30):
        n = int(share * len(test))
        found = int(y_test.iloc[np.argsort(-scores, kind="stable")[:n]].sum())
        precision = found / n
        # Scenario only. $5 to contact anyone, $100 contribution per saved churner.
        threshold = 5 / (100 * precision) if found else np.inf
        print(f"{share:.0%} {n} {found} {precision:.1%} {found/y_test.sum():.1%} "
              f"{precision/y_test.mean():.2f}x {threshold:.1%}")
    explainer = shap.LinearExplainer(model[-1], transform.transform(train))
    explained = explainer(transform.transform(test))
    np.testing.assert_allclose(explained.values.sum(axis=1) + explained.base_values,
                               model.decision_function(test), atol=1e-6)
    importance = pd.Series(abs(explained.values).mean(axis=0),
                           index=transform.get_feature_names_out())
    print("Mean absolute SHAP (log odds)")
    print(importance.nlargest(6).round(3).to_string())


if __name__ == "__main__":
    evaluate(pd.read_csv(Path(sys.argv[1]) if len(sys.argv) > 1 else SOURCE))
