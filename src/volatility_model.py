"""
Volatility Forecasting Model & Backtesting Engine using GARCH(1,1), EWMA, and Rolling Historical Volatility.
Self-contained SciPy Maximum Likelihood Estimation (MLE) for GARCH(1,1).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Dict

def fit_garch_model(log_returns: pd.Series) -> Dict:
    """
    Fit GARCH(1,1) model using SciPy Maximum Likelihood Estimation (MLE).
    GARCH(1,1): sigma_t^2 = omega + alpha * return_{t-1}^2 + beta * sigma_{t-1}^2
    """
    returns = log_returns.dropna().values
    n = len(returns)
    if n < 30:
        raise ValueError("Need at least 30 observations to fit GARCH(1,1).")

    uncond_var = np.var(returns)

    # Objective function: Negative Log-Likelihood
    def garch_nll(params):
        omega, alpha, beta = params
        if omega <= 1e-6 or alpha < 0 or beta < 0 or (alpha + beta) >= 0.999:
            return 1e10

        sigma2 = np.zeros(n)
        sigma2[0] = uncond_var

        for t in range(1, n):
            sigma2[t] = omega + alpha * (returns[t-1] ** 2) + beta * sigma2[t-1]
            if sigma2[t] <= 1e-8:
                sigma2[t] = 1e-8

        # Gaussian Log-Likelihood
        nll = 0.5 * np.sum(np.log(2 * np.pi * sigma2) + (returns ** 2) / sigma2)
        return nll if not np.isnan(nll) else 1e10

    # Initial parameter guess [omega, alpha, beta]
    init_params = [uncond_var * 0.05, 0.10, 0.85]
    bounds = [(1e-6, None), (0.0, 0.5), (0.0, 0.99)]

    res = minimize(garch_nll, init_params, method='L-BFGS-B', bounds=bounds)
    
    if res.success:
        omega, alpha, beta = res.x
    else:
        omega, alpha, beta = uncond_var * 0.05, 0.10, 0.85

    # Filter conditional volatility series over full sample
    sigma2 = np.zeros(n)
    sigma2[0] = uncond_var
    for t in range(1, n):
        sigma2[t] = omega + alpha * (returns[t-1] ** 2) + beta * sigma2[t-1]

    # 1-day ahead forecast
    next_day_var = omega + alpha * (returns[-1] ** 2) + beta * sigma2[-1]
    forecast_ann_vol = np.sqrt(next_day_var) * np.sqrt(252)

    cond_vol_series = pd.Series(np.sqrt(sigma2) * np.sqrt(252), index=log_returns.dropna().index)

    return {
        'omega': float(omega),
        'alpha': float(alpha),
        'beta': float(beta),
        'forecast_volatility_annualized': float(forecast_ann_vol),
        'conditional_volatility': cond_vol_series
    }


def fit_ewma_model(log_returns: pd.Series, lambda_param: float = 0.94) -> pd.Series:
    """
    Fit EWMA (Exponentially Weighted Moving Average) volatility model.
    """
    returns = log_returns.dropna().values
    n = len(returns)
    variance = np.zeros(n)
    
    variance[0] = np.var(returns)
    for t in range(1, n):
        variance[t] = lambda_param * variance[t-1] + (1 - lambda_param) * (returns[t-1] ** 2)

    annualized_ewma_vol = np.sqrt(variance) * np.sqrt(252)
    return pd.Series(annualized_ewma_vol, index=log_returns.dropna().index)


def backtest_volatility_forecasting(log_returns: pd.Series, window_size: int = 126, forward_horizon: int = 20) -> Dict:
    """
    Backtest GARCH(1,1), EWMA, and Rolling Volatility forecasts against realized forward volatility.
    """
    clean_returns = log_returns.dropna()
    n = len(clean_returns)
    
    if n < window_size + forward_horizon:
        raise ValueError(f"Insufficient historical data ({n} days) for backtesting window size {window_size}.")

    dates = []
    garch_forecasts = []
    ewma_forecasts = []
    rolling_forecasts = []
    realized_vols = []

    # Realized future volatility (20-day forward returns std annualized)
    realized_vol_series = clean_returns.rolling(window=forward_horizon).std().shift(-forward_horizon) * np.sqrt(252)

    step = 5
    for i in range(window_size, n - forward_horizon, step):
        hist_window = clean_returns.iloc[i - window_size:i]
        target_date = clean_returns.index[i]
        realized = realized_vol_series.iloc[i]

        if np.isnan(realized):
            continue

        # 1. Rolling Volatility
        roll_vol = hist_window.std() * np.sqrt(252)

        # 2. EWMA Forecast
        ewma_series = fit_ewma_model(hist_window)
        ewma_vol = ewma_series.iloc[-1]

        # 3. SciPy MLE GARCH(1,1) Forecast
        try:
            garch_res = fit_garch_model(hist_window)
            garch_vol = garch_res['forecast_volatility_annualized']
        except Exception:
            garch_vol = roll_vol

        dates.append(target_date)
        garch_forecasts.append(garch_vol)
        ewma_forecasts.append(ewma_vol)
        rolling_forecasts.append(roll_vol)
        realized_vols.append(realized)

    df_results = pd.DataFrame({
        'Date': dates,
        'Realized_Vol': realized_vols,
        'GARCH_Forecast': garch_forecasts,
        'EWMA_Forecast': ewma_forecasts,
        'Rolling_Hist_Vol': rolling_forecasts
    }).set_index('Date')

    def compute_metrics(pred, actual):
        rmse = np.sqrt(np.mean((pred - actual) ** 2))
        mae = np.mean(np.abs(pred - actual))
        return {'RMSE': float(rmse), 'MAE': float(mae)}

    metrics = {
        'GARCH(1,1)': compute_metrics(df_results['GARCH_Forecast'], df_results['Realized_Vol']),
        'EWMA': compute_metrics(df_results['EWMA_Forecast'], df_results['Realized_Vol']),
        'Rolling_Hist': compute_metrics(df_results['Rolling_Hist_Vol'], df_results['Realized_Vol'])
    }

    return {
        'results_df': df_results,
        'metrics': metrics
    }
