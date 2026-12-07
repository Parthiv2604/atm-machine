from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, roc_auc_score
from data_gen import generate_synthetic_atm_data

FEATURES = ["amount", "hour", "dist_km", "mins_since_last", "daily_withdrawals"]

class FraudDetector:
    def __init__(self, contamination: float = 0.05):
        self.model = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=42,
        )

    def fit(self, df):
        self.model.fit(df[FEATURES])
        return self

    def predict(self, X):
        pred = self.model.predict(X)[0]  # -1 = anomaly, 1 = normal
        raw_score = -self.model.score_samples(X)[0]
        return pred == -1, round(float(raw_score), 4)

if __name__ == "__main__":
    df = generate_synthetic_atm_data(2000, contamination=0.05)
    detector = FraudDetector(contamination=0.05).fit(df)
    preds = (detector.model.predict(df[FEATURES]) == -1).astype(int)
    scores = -detector.model.score_samples(df[FEATURES])

    print(classification_report(df["is_fraud"], preds, digits=3))
    print("ROC-AUC:", round(roc_auc_score(df["is_fraud"], scores), 4))
