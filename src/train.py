import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

FEATURES = ["opens_7d", "clicks_30d", "app_sessions_7d", "days_since_booking"]
TARGET = "clicked"

def main():
    df = pd.read_csv("data/engagement.csv")
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    preds = (probs >= 0.5).astype(int)

    print(f"AUC: {auc:.4f}")
    print(classification_report(y_test, preds))

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/ctr_model.joblib")
    print("Saved: models/ctr_model.joblib")

if __name__ == "__main__":
    main()
