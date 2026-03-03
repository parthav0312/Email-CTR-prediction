import numpy as np
import pandas as pd

def main():
    np.random.seed(42)
    n = 5000

    opens_7d = np.random.poisson(lam=2.0, size=n)
    clicks_30d = np.random.poisson(lam=1.0, size=n)
    app_sessions_7d = np.random.poisson(lam=3.0, size=n)
    days_since_booking = np.random.randint(0, 365, size=n)

    logit = (
        0.35 * opens_7d +
        0.60 * clicks_30d +
        0.15 * app_sessions_7d -
        0.01 * days_since_booking -
        2.0
    )
    prob = 1 / (1 + np.exp(-logit))
    clicked = (np.random.rand(n) < prob).astype(int)

    df = pd.DataFrame({
        "opens_7d": opens_7d,
        "clicks_30d": clicks_30d,
        "app_sessions_7d": app_sessions_7d,
        "days_since_booking": days_since_booking,
        "clicked": clicked
    })

    df.to_csv("data/engagement.csv", index=False)
    print("Saved: data/engagement.csv")
    print(df.head())

if __name__ == "__main__":
    main()
