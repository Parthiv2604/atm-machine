import numpy as np
import pandas as pd

def generate_synthetic_atm_data(n_samples: int = 2000, contamination: float = 0.05, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = int(n_samples * contamination)
    n_normal = n_samples - n_fraud

    normal = pd.DataFrame({
        "amount": np.clip(np.round(rng.exponential(140, n_normal), -1), 20, 800),
        "hour": np.clip(np.round(rng.normal(14, 4.2, n_normal)), 0, 23).astype(int),
        "dist_km": np.round(np.clip(rng.exponential(3.2, n_normal), 0, 28), 1),
        "mins_since_last": np.round(np.clip(rng.exponential(360, n_normal), 15, 1440)).astype(int),
        "daily_withdrawals": rng.integers(1, 4, size=n_normal),
        "is_fraud": 0,
    })

    fraud = pd.DataFrame({
        "amount": np.round(rng.uniform(550, 2200, n_fraud), -1),
        "hour": rng.choice([0, 1, 2, 3, 4, 23], size=n_fraud),
        "dist_km": np.round(22 + rng.exponential(48, n_fraud), 1),
        "mins_since_last": rng.integers(1, 15, size=n_fraud),
        "daily_withdrawals": rng.integers(4, 9, size=n_fraud),
        "is_fraud": 1,
    })

    df = pd.concat([normal, fraud], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df
