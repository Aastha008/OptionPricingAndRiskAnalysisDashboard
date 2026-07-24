"""
Implied Volatility Solver using Newton-Raphson and Brent's Method.
Includes Volatility Smile and Surface generation functions.
"""

import numpy as np
from scipy.optimize import brentq
from .black_scholes import black_scholes_price, black_scholes_greeks

def implied_volatility_newton_raphson(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = 'call',
    max_iter: int = 100,
    tol: float = 1e-6
) -> float:
    """
    Calculate Implied Volatility using Newton-Raphson root finding method.
    """
    # Intrinsic value bound check
    intrinsic_value = max(0.0, S - K) if option_type.lower() == 'call' else max(0.0, K - S)
    if market_price <= intrinsic_value:
        return np.nan

    sigma = 0.25  # Initial guess
    for _ in range(max_iter):
        bs_price = black_scholes_price(S, K, T, r, sigma, option_type)
        greeks = black_scholes_greeks(S, K, T, r, sigma, option_type)
        vega = greeks['vega'] * 100.0  # Unscale vega (dV/dsigma)

        diff = bs_price - market_price
        if abs(diff) < tol:
            return sigma

        if abs(vega) < 1e-8:
            break  # Vega too small for Newton-Raphson step

        sigma = sigma - diff / vega
        if sigma <= 1e-4:
            sigma = 1e-4  # Floor to prevent non-positive vol

    return np.nan


def implied_volatility_brent(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = 'call',
    lower_bound: float = 1e-4,
    upper_bound: float = 5.0
) -> float:
    """
    Calculate Implied Volatility using Brent's Method (scipy.optimize.brentq).
    Guaranteed convergence if a root exists within [lower_bound, upper_bound].
    """
    intrinsic_value = max(0.0, S - K) if option_type.lower() == 'call' else max(0.0, K - S)
    if market_price <= intrinsic_value:
        return np.nan

    def objective(sigma):
        return black_scholes_price(S, K, T, r, sigma, option_type) - market_price

    f_low = objective(lower_bound)
    f_high = objective(upper_bound)

    # Check if root is bracketed
    if f_low * f_high > 0:
        return np.nan

    try:
        iv = brentq(objective, lower_bound, upper_bound, xtol=1e-5)
        return float(iv)
    except Exception:
        return np.nan


def calculate_implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = 'call'
) -> float:
    """
    Robust hybrid implied volatility solver: try Newton-Raphson first, fallback to Brent's method.
    """
    iv = implied_volatility_newton_raphson(market_price, S, K, T, r, option_type)
    if np.isnan(iv) or iv < 1e-3 or iv > 4.0:
        iv = implied_volatility_brent(market_price, S, K, T, r, option_type)
    return iv
