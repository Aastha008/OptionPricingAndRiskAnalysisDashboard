"""
Monte Carlo Engine for European Option Pricing using Geometric Brownian Motion (GBM).
Includes Variance Reduction (Antithetic Variates) and Convergence Tracking.
"""

import numpy as np

def monte_carlo_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = 'call',
    n_simulations: int = 100_000,
    use_antithetic: bool = True,
    seed: int = 42
) -> dict:
    """
    Price European Call/Put option using Monte Carlo simulation.

    Parameters:
        S (float): Spot price
        K (float): Strike price
        T (float): Expiry in years
        r (float): Risk-free rate
        sigma (float): Volatility
        option_type (str): 'call' or 'put'
        n_simulations (int): Number of simulated paths
        use_antithetic (bool): If True, use antithetic variates for variance reduction
        seed (int): Random seed for reproducibility

    Returns:
        dict: {
            'price': float,
            'std_error': float,
            'confidence_interval': (float, float),
            'payoffs': np.ndarray,
            'spot_paths_sample': np.ndarray (first 50 time-series paths for visual display)
        }
    """
    np.random.seed(seed)

    if use_antithetic:
        # Generate half as many random draws and mirror them with -Z
        n_half = n_simulations // 2
        Z_half = np.random.standard_normal(n_half)
        Z = np.concatenate([Z_half, -Z_half])
    else:
        Z = np.random.standard_normal(n_simulations)

    # Terminal Stock Prices under Risk-Neutral Measure GBM
    drift = (r - 0.5 * sigma**2) * T
    diffusion = sigma * np.sqrt(T) * Z
    ST = S * np.exp(drift + diffusion)

    # Compute Payoffs at Expiration
    if option_type.lower() == 'call':
        payoffs = np.maximum(0.0, ST - K)
    elif option_type.lower() == 'put':
        payoffs = np.maximum(0.0, K - ST)
    else:
        raise ValueError("option_type must be either 'call' or 'put'")

    # Discount back to present value
    discount_factor = np.exp(-r * T)
    discounted_payoffs = discount_factor * payoffs

    price = float(np.mean(discounted_payoffs))
    std_dev = float(np.std(discounted_payoffs, ddof=1))
    std_error = std_dev / np.sqrt(len(discounted_payoffs))

    ci_lower = price - 1.96 * std_error
    ci_upper = price + 1.96 * std_error

    # Generate a sample of multi-step paths (50 paths, 50 time steps) for UI visualization
    n_visual_paths = 50
    n_steps = 50
    dt = T / n_steps
    path_Z = np.random.standard_normal((n_visual_paths, n_steps))
    path_drifts = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * path_Z
    
    paths = np.zeros((n_visual_paths, n_steps + 1))
    paths[:, 0] = S
    for step in range(n_steps):
        paths[:, step + 1] = paths[:, step] * np.exp(path_drifts[:, step])

    return {
        'price': price,
        'std_error': float(std_error),
        'confidence_interval': (float(ci_lower), float(ci_upper)),
        'sample_paths': paths
    }


def monte_carlo_convergence(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = 'call',
    max_simulations: int = 50_000,
    step_size: int = 1_000
) -> dict:
    """
    Generate Monte Carlo convergence curve showing how estimated price converges to exact BS price as N increases.
    """
    from .black_scholes import black_scholes_price
    
    bs_exact = black_scholes_price(S, K, T, r, sigma, option_type)
    n_steps_list = list(range(step_size, max_simulations + 1, step_size))
    
    mc_prices = []
    ci_lowers = []
    ci_uppers = []

    for N in n_steps_list:
        res = monte_carlo_price(S, K, T, r, sigma, option_type, n_simulations=N, use_antithetic=True, seed=42)
        mc_prices.append(res['price'])
        ci_lowers.append(res['confidence_interval'][0])
        ci_uppers.append(res['confidence_interval'][1])

    return {
        'simulation_counts': n_steps_list,
        'mc_prices': mc_prices,
        'ci_lowers': ci_lowers,
        'ci_uppers': ci_uppers,
        'bs_exact': bs_exact
    }
