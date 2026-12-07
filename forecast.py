import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def forecast_cash_demand(daily_totals: pd.Series, horizon: int = 14) -> pd.Series:
    model = ExponentialSmoothing(
        daily_totals,
        trend="add",
        seasonal="mul",
        seasonal_periods=7,
    ).fit(optimized=True)
    return model.forecast(horizon).round(2)
