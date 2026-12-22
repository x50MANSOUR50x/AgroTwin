"""Train the irrigation-system classifier.   python train_model.py   (a few seconds)

Setup chosen earlier by cross-validation on the training part (see README):
5 long-term inputs, Logistic Regression, no class weights.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "irrigation_dataset.csv"
MODEL = HERE / "models" / "irrigation_system_model.joblib"
CATEGORICAL = ["type_crop", "type_soil", "water_source"]
NUMERIC = ["wind_speed_m_s", "area_ha"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "irrigation_system"


def make_model():
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="error"), CATEGORICAL)])
    return make_pipeline(prep, LogisticRegression(C=10, max_iter=5000))


def train(model_path=MODEL):
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(make_model(), X_tr, y_tr, cv=cv, scoring="f1_macro")
    model = make_model().fit(X_tr, y_tr)
    pred = model.predict(X_te)
    base = DummyClassifier().fit(X_tr, y_tr).predict(X_te)
    metrics = {"cv_f1_macro": round(float(cv_f1.mean()), 3), "test_f1_macro": round(f1_score(y_te, pred, average="macro"), 3),
               "test_accuracy": round(float((pred == y_te).mean()), 3),
               "baseline_f1_macro": round(f1_score(y_te, base, average="macro"), 3),
               "baseline_accuracy": round(float((base == y_te).mean()), 3), "test_rows": len(y_te)}
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_te, pred, digits=3))

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    final = make_model().fit(X, y)
    joblib.dump({"model": final, "sklearn": sklearn.__version__,
                 "ranges": {c: (float(X[c].min()), float(X[c].max())) for c in NUMERIC}}, model_path)
    (model_path.parent / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    train()
