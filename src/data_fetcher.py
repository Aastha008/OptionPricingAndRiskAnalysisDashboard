"""
Data Fetcher module using yfinance for stock history, treasury rates, and live option chains.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from typing import Tuple, Dict, List, Optional

def get_stock_data(ticker_symbol: str, period: str = "1y") -> Tuple[pd.DataFrame, float, float]:
    """
    Fetch historical stock price data and compute current spot price & historical annualized volatility.

    Returns:
        tuple: (df_history, current_spot, historical_volatility)
    """
    ticker = yf.Ticker(ticker_symbol.strip().upper())
    df = ticker.history(period=period)

    if df.empty:
        raise ValueError(f"No historical price data found for ticker '{ticker_symbol}'.")

    current_spot = float(df['Close'].iloc[-1])
    
    # Calculate daily log returns
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # Annualized historical volatility (252 trading days)
    daily_std = df['Log_Return'].std()
    historical_volatility = float(daily_std * np.sqrt(252))

    return df, current_spot, historical_volatility


def get_risk_free_rate() -> float:
    """
    Fetch the 10-year US Treasury yield (^TNX) as a proxy for the risk-free rate.
    Fallback to 4.5% (0.045) if network/API fails.
    """
    try:
        tnx = yf.Ticker("^TNX")
        history = tnx.history(period="5d")
        if not history.empty:
            rate = float(history['Close'].iloc[-1]) / 100.0
            return max(0.001, rate)
    except Exception:
        pass
    return 0.045  # Default 4.5% fallback


def get_option_expiration_dates(ticker_symbol: str) -> List[str]:
    """
    Get available option chain expiration dates for a given ticker.
    """
    ticker = yf.Ticker(ticker_symbol.strip().upper())
    expirations = ticker.options
    return list(expirations) if expirations else []


def get_option_chain(ticker_symbol: str, expiration_date: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch call and put option chains for a given expiration date.

    Returns:
        tuple: (calls_df, puts_df)
    """
    ticker = yf.Ticker(ticker_symbol.strip().upper())
    opt_chain = ticker.option_chain(expiration_date)
    return opt_chain.calls, opt_chain.puts
