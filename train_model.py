import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
import pickle
import json

columns = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"
]

df = pd.read_csv("adult.data", names=columns, sep=", ", engine="python")

df = df.replace("?", pd.NA).dropna()
print("Shape after dropping rows with missing values:", df.shape)

df["target"] = (df["income"] == ">50K").astype(int)
df = df.drop(columns=["income"])

categorical_cols = ["workclass", "education", "marital_status", "occupation",
                     "relationship", "race", "sex", "native_country"]

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = {label: int(idx) for idx, label in enumerate(le.classes_)}

feature_cols = [c for c in df.columns if c != "target"]
X = df[feature_cols]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    eval_metric="logloss",
    random_state=42,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["<=50K", ">50K"]))
print(f"ROC AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("encoders.json", "w") as f:
    json.dump(encoders, f)

with open("feature_cols.json", "w") as f:
    json.dump(feature_cols, f)

print("\nSaved model.pkl, encoders.json, feature_cols.json")