import random
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from atm import ATMSession
from data_gen import generate_synthetic_atm_data
from db import ATMDatabase
from forecast import forecast_cash_demand
from fraud_model import FEATURES, FraudDetector

st.set_page_config(page_title="Sentinel ATM & ML Lab", layout="wide")


@st.cache_resource
def get_db():
    db = ATMDatabase("atm_ledger.db")
    db.create_account("4532-0000-0000-1048", "Elena Vance", "1234", 4850.0)
    db.create_account("5412-0000-0000-8821", "Marcus Chen", "4321", 12400.0)
    db.create_account("4916-0000-0000-3309", "Priya Nair", "9090", 2650.0)
    return db


@st.cache_resource
def train_fraud_model(n_samples: int = 1200, contamination: float = 0.05):
    df = generate_synthetic_atm_data(n_samples=n_samples, contamination=contamination)
    detector = FraudDetector(contamination=contamination).fit(df)
    preds = (detector.model.predict(df[FEATURES]) == -1).astype(int)
    scores = -detector.model.score_samples(df[FEATURES])
    metrics = {
        "precision": precision_score(df["is_fraud"], preds, zero_division=0),
        "recall": recall_score(df["is_fraud"], preds, zero_division=0),
        "roc_auc": roc_auc_score(df["is_fraud"], scores),
    }
    return detector, df, scores, metrics


db = get_db()

if "atm_state" not in st.session_state:
    st.session_state.atm_state = "CARD_IDLE"
    st.session_state.active_card = None
    st.session_state.pending_otp = None
    st.session_state.pending_amount = 0.0

st.title("Sentinel ATM & ML Lab")
st.caption("Streamlit Deployment · Salted SHA-256 · SQLite · Isolation Forest · Holt-Winters")

tab_atm, tab_fraud, tab_forecast, tab_queue = st.tabs(
    ["ATM Simulator", "Fraud Model", "Cash Forecast", "Queue & RL"]
)

with tab_fraud:
    col_ctrl1, col_ctrl2 = st.columns(2)
    n_samples = col_ctrl1.slider("Synthetic Transactions", 400, 3000, 1200, step=200)
    contamination = col_ctrl2.slider("Contamination Rate", 0.01, 0.12, 0.05, step=0.01)

    detector, df_syn, scores, metrics = train_fraud_model(n_samples, contamination)

    m1, m2, m3 = st.columns(3)
    m1.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    m2.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
    m3.metric("Recall", f"{metrics['recall'] * 100:.1f}%")

    df_plot = df_syn.copy()
    df_plot["anomaly_score"] = scores
    st.scatter_chart(df_plot, x="dist_km", y="amount", color="is_fraud")

with tab_atm:
    left, right = st.columns([1, 1.3], gap="large")

    with left:
        st.subheader("ATM Terminal")
        state = st.session_state.atm_state

        if state == "CARD_IDLE":
            card_choice = st.selectbox(
                "Select Synthetic Card",
                [
                    "4532-0000-0000-1048",
                    "5412-0000-0000-8821",
                    "4916-0000-0000-3309",
                ],
            )
            st.caption("Demo PINs: 1234 (1048), 4321 (8821), 9090 (3309)")
            if st.button("Insert Card", type="primary", use_container_width=True):
                acc = db.get_account(card_choice)
                st.session_state.active_card = card_choice
                st.session_state.atm_state = "CARD_LOCKED" if acc["locked"] else "PIN_ENTRY"
                st.rerun()

        elif state == "PIN_ENTRY":
            acc = db.get_account(st.session_state.active_card)
            st.info(f"Card: {acc['card_no']} | Failed Attempts: {acc['failed_attempts']}/3")
            pin_in = st.text_input("Enter 4-digit PIN", type="password", max_chars=4)
            c1, c2 = st.columns(2)
            if c1.button("Verify PIN", type="primary", use_container_width=True):
                if db.verify_pin(acc["card_no"], pin_in):
                    st.session_state.atm_state = "MAIN_MENU"
                else:
                    updated = db.get_account(acc["card_no"])
                    if updated["locked"]:
                        st.session_state.atm_state = "CARD_LOCKED"
                    else:
                        st.error("Incorrect PIN.")
                st.rerun()
            if c2.button("Eject Card", use_container_width=True):
                st.session_state.atm_state = "CARD_IDLE"
                st.rerun()

        elif state == "CARD_LOCKED":
            st.error("Card blocked after 3 failed PIN attempts.")
            if st.button("Eject Card", use_container_width=True):
                st.session_state.atm_state = "CARD_IDLE"
                st.rerun()

        elif state == "MAIN_MENU":
            acc = db.get_account(st.session_state.active_card)
            st.success(f"Welcome, {acc['holder_name']} · Balance: ${acc['balance']:,.2f}")

            action = st.radio(
                "Select Operation",
                ["Withdraw Cash", "Deposit Funds", "Change PIN"],
                horizontal=True,
            )

            if action == "Withdraw Cash":
                amt = st.number_input("Amount ($10 multiples)", min_value=10, max_value=2500, value=200, step=10)
                if st.button("Withdraw", type="primary", use_container_width=True):
                    session = ATMSession(db, detector)
                    session.current_card = acc["card_no"]
                    res = session.withdraw(
                        amt,
                        st.session_state.get("ctx_hour", 14),
                        st.session_state.get("ctx_dist", 2.4),
                        st.session_state.get("ctx_mins", 240),
                    )
                    if res["status"] == "OTP_REQUIRED":
                        st.session_state.pending_otp = res["otp_challenge"]
                        st.session_state.pending_amount = amt
                        st.session_state.atm_state = "OTP_CHALLENGE"
                        st.rerun()
                    elif res["status"] == "COMPLETED":
                        st.success(f"Dispensed ${amt:,.2f}. New balance: ${res['balance']:,.2f}")
                    else:
                        st.error(res["reason"])

            elif action == "Deposit Funds":
                dep = st.number_input("Deposit Amount", min_value=10, max_value=5000, value=100, step=10)
                if st.button("Confirm Deposit", type="primary", use_container_width=True):
                    new_bal = db.update_balance(acc["card_no"], float(dep))
                    db.log_transaction(acc["card_no"], "DEPOSIT", float(dep), new_bal, 0.1, "COMPLETED")
                    st.success(f"Deposited ${dep:,.2f}. New balance: ${new_bal:,.2f}")

            elif action == "Change PIN":
                new_pin = st.text_input("New 4-digit PIN", type="password", max_chars=4)
                if st.button("Update PIN", type="primary", use_container_width=True):
                    if len(new_pin) == 4 and new_pin.isdigit():
                        db.change_pin(acc["card_no"], new_pin)
                        st.success("PIN updated with a new cryptographic salt.")
                    else:
                        st.warning("Enter 4 numeric digits.")

            if st.button("Eject Card", use_container_width=True):
                st.session_state.atm_state = "CARD_IDLE"
                st.rerun()

        elif state == "OTP_CHALLENGE":
            st.warning(f"Anomaly detected! Simulated SMS OTP: {st.session_state.pending_otp}")
            otp_in = st.text_input("Enter 6-digit OTP", max_chars=6)
            if st.button("Verify OTP & Dispense", type="primary", use_container_width=True):
                acc = db.get_account(st.session_state.active_card)
                if otp_in == st.session_state.pending_otp:
                    new_bal = db.update_balance(acc["card_no"], -float(st.session_state.pending_amount))
                    db.log_transaction(acc["card_no"], "WITHDRAWAL", float(st.session_state.pending_amount), new_bal, 0.72, "OTP_VERIFIED")
                    st.session_state.atm_state = "MAIN_MENU"
                    st.rerun()
                else:
                    db.log_transaction(acc["card_no"], "BLOCKED", float(st.session_state.pending_amount), acc["balance"], 0.72, "FLAGGED_BLOCKED")
                    st.session_state.atm_state = "MAIN_MENU"
                    st.error("Invalid OTP. Transaction blocked.")
                    st.rerun()

    with right:
        st.subheader("Live ML Context & SQLite Ledger")
        c1, c2, c3 = st.columns(3)
        st.session_state.ctx_hour = c1.slider("Hour of Day", 0, 23, 14)
        st.session_state.ctx_dist = c2.slider("Distance (km)", 0.0, 120.0, 2.4)
        st.session_state.ctx_mins = c3.slider("Mins Since Last Tx", 1, 720, 240)

        rows = db.conn.execute("SELECT timestamp, card_no, tx_type, amount, balance_after, fraud_score, status FROM transactions ORDER BY id DESC LIMIT 15").fetchall()
        if rows:
            st.dataframe([dict(r) for r in rows], use_container_width=True)
        else:
            st.info("No transactions logged yet. Perform an ATM action on the left.")

with tab_forecast:
    horizon = st.slider("Forecast Horizon (Days)", 7, 28, 14)
    days = pd.date_range("2026-01-01", periods=42, freq="D")
    rng = np.random.default_rng(7)
    base = 8200 + np.arange(42) * 40
    weekend = np.where(days.dayofweek >= 5, 1.32, 0.94)
    history = pd.Series(np.round(base * weekend * rng.uniform(0.92, 1.08, 42), 0), index=days)
    fc = forecast_cash_demand(history, horizon)
    combined = pd.DataFrame({"Historical": history, "Forecast": fc})
    st.line_chart(combined)

with tab_queue:
    lam = st.slider("Arrival Rate (customers/hr)", 6, 34, 18)
    mu = st.slider("Service Rate (tx/hr)", 12, 40, 24)
    rho = lam / mu
    avg_wait = (rho / (mu * (1 - rho))) * 60 if rho < 1 else float("inf")
    q1, q2 = st.columns(2)
    q1.metric("Queue Utilization (rho)", f"{rho:.2f}", delta="Congested" if rho >= 0.9 else "Nominal")
    q2.metric("Expected M/M/1 Wait", f"{avg_wait:.2f} min" if rho < 1 else "Unstable (rho >= 1)")

    rng_q = np.random.default_rng(42)
    t, server_free, waits = 0.0, 0.0, []
    while t < 480:
        t += rng_q.exponential(60.0 / lam)
        if t >= 480:
            break
        start = max(t, server_free)
        waits.append(start - t)
        server_free = start + rng_q.exponential(60.0 / mu)
    st.bar_chart(pd.DataFrame({"Wait (mins)": waits}))
