import hashlib
import os
import sqlite3
from datetime import datetime

class ATMDatabase:
    def __init__(self, db_path: str = "atm_ledger.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        cur = self.conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS accounts (
                card_no TEXT PRIMARY KEY,
                holder_name TEXT NOT NULL,
                salt TEXT NOT NULL,
                pin_hash TEXT NOT NULL,
                balance REAL NOT NULL DEFAULT 0.0,
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                locked INTEGER NOT NULL DEFAULT 0,
                daily_withdrawals INTEGER NOT NULL DEFAULT 0
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                card_no TEXT NOT NULL,
                tx_type TEXT NOT NULL,
                amount REAL NOT NULL,
                balance_after REAL NOT NULL,
                fraud_score REAL NOT NULL,
                status TEXT NOT NULL
            )
        """)
        self.conn.commit()

    @staticmethod
    def hash_pin(pin: str, salt: str) -> str:
        return hashlib.sha256(f"{salt}:{pin}".encode("utf-8")).hexdigest()

    def create_account(self, card_no: str, holder: str, pin: str, balance: float):
        salt = os.urandom(8).hex()
        pin_hash = self.hash_pin(pin, salt)
        self.conn.execute(
            "INSERT OR IGNORE INTO accounts VALUES (?, ?, ?, ?, ?, 0, 0, 0)",
            (card_no, holder, salt, pin_hash, balance),
        )
        self.conn.commit()

    def verify_pin(self, card_no: str, pin: str) -> bool:
        acc = self.get_account(card_no)
        if not acc or acc["locked"]:
            return False
        if self.hash_pin(pin, acc["salt"]) == acc["pin_hash"]:
            self.conn.execute("UPDATE accounts SET failed_attempts = 0 WHERE card_no = ?", (card_no,))
            self.conn.commit()
            return True
        attempts = acc["failed_attempts"] + 1
        locked = 1 if attempts >= 3 else 0
        self.conn.execute(
            "UPDATE accounts SET failed_attempts = ?, locked = ? WHERE card_no = ?",
            (attempts, locked, card_no),
        )
        self.conn.commit()
        return False

    def get_account(self, card_no: str):
        row = self.conn.execute("SELECT * FROM accounts WHERE card_no = ?", (card_no,)).fetchone()
        return dict(row) if row else None

    def update_balance(self, card_no: str, delta: float) -> float:
        acc = self.get_account(card_no)
        new_bal = round(acc["balance"] + delta, 2)
        inc = 1 if delta < 0 else 0
        self.conn.execute(
            "UPDATE accounts SET balance = ?, daily_withdrawals = daily_withdrawals + ? WHERE card_no = ?",
            (new_bal, inc, card_no),
        )
        self.conn.commit()
        return new_bal

    def log_transaction(self, card_no: str, tx_type: str, amount: float, bal: float, score: float, status: str):
        self.conn.execute(
            "INSERT INTO transactions (timestamp, card_no, tx_type, amount, balance_after, fraud_score, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (datetime.utcnow().isoformat(), card_no, tx_type, amount, bal, score, status),
        )
        self.conn.commit()

    def change_pin(self, card_no: str, new_pin: str):
        new_salt = os.urandom(8).hex()
        new_hash = self.hash_pin(new_pin, new_salt)
        self.conn.execute(
            "UPDATE accounts SET salt = ?, pin_hash = ? WHERE card_no = ?",
            (new_salt, new_hash, card_no),
        )
        self.conn.commit()
