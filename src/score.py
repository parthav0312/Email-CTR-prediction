import joblib
import pandas as pd

FEATURES = ["opens_7d", "clicks_30d", "app_sessions_7d", "days_since_booking"]

def main():
    model = joblib.load("models/ctr_model.joblib")

    new_data = pd.DataFrame([
        {"opens_7d": 0, "clicks_30d": 0, "app_sessions_7d": 0, "days_since_booking": 300},
        {"opens_7d": 3, "clicks_30d": 1, "app_sessions_7d": 4, "days_since_booking": 10},
        {"opens_7d": 5, "clicks_30d": 2, "app_sessions_7d": 2, "days_since_booking": 40},
    ])

    probs = model.predict_proba(new_data[FEATURES])[:, 1]
    out = new_data.copy()
    out["click_probability"] = probs
    print(out)

if __name__ == "__main__":
    main()
