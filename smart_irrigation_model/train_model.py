"""تدريب ومقارنة موديلات قرار الري (نشغّل ولا لأ) على بيانات حساسات.   python train_model.py

البيانات: Ahmad, Z. (2025). Irrigation-Dataset. Mendeley Data. doi:10.17632/67gkrzbwrr.1 (CC BY 4.0)
التقسيم بالزمن: الاختيار على أيام validation، وأيام الاختبار للتقرير فقط.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "irrigation.xlsx"
MODEL = HERE / "models" / "irrigation_decision.joblib"
FEATURES = ["soil_moisture_pct", "temperature_c", "humidity_pct"]
TARGET = "irrigation_on"
RENAME = {"Time": "timestamp", "Temperature": "temperature_c", "Humidity": "humidity_pct",
          "Soil Moisture": "soil_moisture_pct", "irrigation": TARGET, "best time": "best_time"}
WARMUP_END = pd.Timestamp("2022-12-30 16:00")     # أول 12 ساعة قراءاتها غير مستقرة
VAL_START, TEST_START = pd.Timestamp("2023-01-03"), pd.Timestamp("2023-01-05")
# مرتبة من الأسهل في الشرح للأصعب: عند التعادل نختار الأسهل
ORDER = ["Decision Tree", "Logistic Regression", "Random Forest", "Gradient Boosting"]


def candidates():
    return {
        "Decision Tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, class_weight="balanced", random_state=42),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
        "Random Forest": RandomForestClassifier(200, min_samples_leaf=5, class_weight="balanced", random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(learning_rate=0.05, class_weight="balanced", random_state=42),
    }


def load_data():
    df = pd.read_excel(DATA)
    df = df.rename(columns=lambda c: c.strip()).rename(columns=RENAME).dropna()
    valid = (df["soil_moisture_pct"] > 5) & (df["humidity_pct"] >= 5) & (df["temperature_c"] <= 45)
    df = df[valid & (df["timestamp"] >= WARMUP_END)].sort_values("timestamp").reset_index(drop=True)
    return df.astype({TARGET: int})


def train(model_path=MODEL):
    df = load_data()
    t = df["timestamp"]
    tr, va, te = df[t < VAL_START], df[(t >= VAL_START) & (t < TEST_START)], df[t >= TEST_START]
    before_test = df[t < TEST_START]
    print(f"train {len(tr)}, validation {len(va)}, test {len(te)}\n")
    rows = []
    for name in ORDER:
        val = f1_score(va[TARGET], candidates()[name].fit(tr[FEATURES], tr[TARGET]).predict(va[FEATURES]))
        p = candidates()[name].fit(before_test[FEATURES], before_test[TARGET]).predict(te[FEATURES])
        rows.append({"model": name, "validation_F1": val, "test_F1": f1_score(te[TARGET], p),
                     "test_precision": precision_score(te[TARGET], p), "test_recall": recall_score(te[TARGET], p)})
    results = pd.DataFrame(rows).round(3)
    best = ORDER[int(results["validation_F1"].idxmax())]      # idxmax يرجع الأول عند التعادل
    print(results.to_string(index=False), f"\n\nالموديل المختار: {best}")
    final = candidates()[best].fit(df[FEATURES], df[TARGET])
    if best == "Decision Tree":
        print(export_text(final, feature_names=FEATURES))
    on = df[df[TARGET] == 1]
    by_hour = on.groupby(on["timestamp"].dt.hour)["best_time"].mean()
    avoid = sorted(int(h) for h, v in by_hour.items() if v < 0.5)
    print("ساعات يُفضل تجنب الري فيها:", avoid)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "name": best, "avoid_hours": avoid, "sklearn": sklearn.__version__}, model_path)
    results.to_csv(model_path.parent / "model_comparison.csv", index=False)
    (model_path.parent / "metrics.json").write_text(
        json.dumps({"chosen": best, "results": results.to_dict("records"), "avoid_hours": avoid}, indent=2), encoding="utf-8")
    return best, results, avoid


if __name__ == "__main__":
    train()
