import os, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

def train_model():
    print("Loading dataset...")
    df = pd.read_csv("data/creditcard.csv")
    X, y = df.drop(columns=["Class"]), df["Class"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = RobustScaler()
    X_train_s, X_test_s = X_train.copy(), X_test.copy()
    X_train_s[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])
    X_test_s[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])
    print("Applying SMOTE...")
    X_res, y_res = SMOTE(sampling_strategy=0.2, random_state=42).fit_resample(X_train_s, y_train)
    print("Training XGBoost...")
    model = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="aucpr", random_state=42, n_jobs=-1)
    model.fit(X_res, y_res)
    probs = model.predict_proba(X_test_s)[:, 1]
    print(f"ROC-AUC: {roc_auc_score(y_test, probs):.4f} | PR-AUC: {average_precision_score(y_test, probs):.4f}")
    print(classification_report(y_test, (probs >= 0.5).astype(int), digits=4))
    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "feature_names": list(X.columns), "threshold": 0.5}, "models/fraud_pipeline.joblib")
    print("Model saved to models/fraud_pipeline.joblib")

if __name__ == "__main__":
    train_model()
