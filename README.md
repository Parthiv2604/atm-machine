# Sentinel ATM & ML Lab (Streamlit)

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Push all files (`app.py`, `atm.py`, `db.py`, `data_gen.py`, `fraud_model.py`, `forecast.py`, `requirements.txt`) to a GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, select your repository and branch, and set **Main file path** to `app.py`.
4. Click **Deploy**.
