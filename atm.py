import random
from db import ATMDatabase
from fraud_model import FraudDetector

class ATMSession:
    def __init__(self, db: ATMDatabase, detector: FraudDetector):
        self.db = db
        self.detector = detector
        self.state = "CARD_IDLE"
        self.current_card = None

    def insert_card(self, card_no: str) -> str:
        account = self.db.get_account(card_no)
        if not account:
            return "ERROR: Card not recognized."
        if account["locked"]:
            self.state = "CARD_LOCKED"
            return "LOCKED: Card blocked after 3 failed PIN attempts."
        self.current_card = card_no
        self.state = "PIN_ENTRY"
        return "PIN_ENTRY: Please enter your 4-digit PIN."

    def verify_pin(self, pin: str) -> bool:
        ok = self.db.verify_pin(self.current_card, pin)
        if ok:
            self.state = "MAIN_MENU"
            return True
        account = self.db.get_account(self.current_card)
        if account["locked"]:
            self.state = "CARD_LOCKED"
        return False

    def withdraw(self, amount: float, hour: int, dist_km: float, mins_since_last: int):
        account = self.db.get_account(self.current_card)
        if amount <= 0 or amount > account["balance"]:
            return {"status": "FAILED", "reason": "Insufficient balance"}

        features = [[amount, hour, dist_km, mins_since_last, account["daily_withdrawals"] + 1]]
        is_anomaly, score = self.detector.predict(features)

        if is_anomaly:
            otp = f"{random.randint(100000, 999999)}"
            return {
                "status": "OTP_REQUIRED",
                "score": score,
                "otp_challenge": otp,
                "reason": "Flagged by IsolationForest anomaly detector"
            }

        new_bal = self.db.update_balance(self.current_card, -amount)
        self.db.log_transaction(self.current_card, "WITHDRAWAL", amount, new_bal, score, "COMPLETED")
        return {"status": "COMPLETED", "balance": new_bal, "score": score}
