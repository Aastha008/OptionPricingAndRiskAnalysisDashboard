"""
Black-Scholes-Merton European Option Pricing and Analytical Greeks.
"""

import numpy as np
from scipy.stats import norm

def calculate_d1_d2(S: float, K: float, T: float, r: float, sigma: float):
    """
    Calculate Black-Scholes d1 and d2 parameters.

    Parameters:
        S (float): Current underlying stock price
        K (float): Strike price
        T (float): Time to maturity in years (e.g. 0.5 for 6 months)
        r (float): Risk-free interest rate (annualized, e.g. 0.05 for 5%)
        sigma (float): Volatility of underlying asset returns (annualized, e.g. 0.20 for 20%)

    Returns:
        tuple: (d1, d2)
    """
    if T <= 0 or sigma <= 0:
        raise ValueError("Time to maturity (T) and volatility (sigma) must be strictly positive.")
    
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def black_scholes_price(S: float, K: float, T: float, r: float, sigma: float, option_type: str = 'call') -> float:
    """
    Calculate European Option Price using the Black-Scholes-Merton formula.

    Returns:
        float: Option price
    """
    if T <= 0:
        # At expiration: payoff
        if option_type.lower() == 'call':
            return max(0.0, S - K)
        else:
            return max(0.0, K - S)

    d1, d2 = calculate_d1_d2(S, K, T, r, sigma)
    
    if option_type.lower() == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type.lower() == 'put':
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be either 'call' or 'put'")
        
    return float(price)


def black_scholes_greeks(S: float, K: float, T: float, r: float, sigma: float, option_type: str = 'call') -> dict:
    """
    Calculate analytical Black-Scholes Greeks:
    - Delta: dV/dS
    - Gamma: d^2V/dS^2
    - Vega: dV/d(sigma) [expressed per 1% change, i.e., /100]
    - Theta: dV/dT [expressed per calendar day, i.e., /365]
    - Rho: dV/dr [expressed per 1% change, i.e., /100]

    Returns:
        dict: Greek values
    """
    if T <= 0 or sigma <= 0:
        return {'delta': 0.0, 'gamma': 0.0, 'vega': 0.0, 'theta': 0.0, 'rho': 0.0}

    d1, d2 = calculate_d1_d2(S, K, T, r, sigma)
    pdf_d1 = norm.pdf(d1)
    cdf_d1 = norm.cdf(d1)
    cdf_d2 = norm.cdf(d2)
    
    # Common Gamma and Vega (same for Call and Put)
    gamma = pdf_d1 / (S * sigma * np.sqrt(T))
    vega = (S * pdf_d1 * np.sqrt(T)) / 100.0  # Per 1% change in volatility

    if option_type.lower() == 'call':
        delta = cdf_d1
        theta = (- (S * pdf_d1 * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * cdf_d2) / 365.0
        rho = (K * T * np.exp(-r * T) * cdf_d2) / 100.0
    elif option_type.lower() == 'put':
        delta = cdf_d1 - 1.0
        theta = (- (S * pdf_d1 * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365.0
        rho = (- K * T * np.exp(-r * T) * norm.cdf(-d2)) / 100.0
    else:
        raise ValueError("option_type must be either 'call' or 'put'")

    return {
        'delta': float(delta),
        'gamma': float(gamma),
        'vega': float(vega),
        'theta': float(theta),
        'rho': float(rho)
    }


def finite_difference_greeks(S: float, K: float, T: float, r: float, sigma: float, option_type: str = 'call', dS: float = 0.01) -> dict:
    """
    Calculate Greeks using Finite Difference (numerical derivative) methods to verify closed-form formulas.
    """
    p0 = black_scholes_price(S, K, T, r, sigma, option_type)
    p_up = black_scholes_price(S + dS, K, T, r, sigma, option_type)
    p_down = black_scholes_price(S - dS, K, T, r, sigma, option_type)

    delta = (p_up - p_down) / (2 * dS)
    gamma = (p_up - 2 * p0 + p_down) / (dS ** 2)

    dvol = 0.001
    p_vol_up = black_scholes_price(S, K, T, r, sigma + dvol, option_type)
    p_vol_down = black_scholes_price(S, K, T, r, sigma - dvol, option_type)
    vega = ((p_vol_up - p_vol_down) / (2 * dvol)) / 100.0

    dT = 1.0 / 365.0
    if T > dT:
        p_t_next = black_scholes_price(S, K, T - dT, r, sigma, option_type)
        theta = p_t_next - p0  # daily change
    else:
        theta = 0.0

    dr = 0.0001
    p_r_up = black_scholes_price(S, K, T, r + dr, sigma, option_type)
    p_r_down = black_scholes_price(S, K, T, r - dr, sigma, option_type)
    rho = ((p_r_up - p_r_down) / (2 * dr)) / 100.0

    return {
        'delta': float(delta),
        'gamma': float(gamma),
        'vega': float(vega),
        'theta': float(theta),
        'rho': float(rho)
    }
