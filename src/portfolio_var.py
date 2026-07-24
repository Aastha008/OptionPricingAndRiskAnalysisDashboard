"""
Portfolio Value-at-Risk (VaR) and Expected Shortfall (CVaR) Engine.
Supports Historical Simulation and Monte Carlo Simulation methods.
"""

import numpy as np
import pandas as pd
from typing import List, Dict
from .black_scholes import black_scholes_price

class Position:
    """
    Represents a position in an asset (Stock or Option).
    """
    def __init__(
        self,
        symbol: str,
        asset_type: str,  # 'stock' or 'option'
        quantity: float,
        spot: float,
        strike: float = 0.0,
        expiry_years: float = 0.0,
        volatility: float = 0.20,
        option_type: str = 'call'
    ):
        self.symbol = symbol
        self.asset_type = asset_type.lower()
        self.quantity = quantity
        self.spot = spot
        self.strike = strike
        self.expiry_years = expiry_years
        self.volatility = volatility
        self.option_type = option_type.lower()

    def get_current_value(self, r: float = 0.045) -> float:
        if self.asset_type == 'stock':
            return self.quantity * self.spot
        elif self.asset_type == 'option':
            opt_price = black_scholes_price(
                self.spot, self.strike, self.expiry_years, r, self.volatility, self.option_type
            )
            # Contract multiplier = 100 for standard options if expressed per share
            return self.quantity * opt_price * 100.0
        else:
            raise ValueError(f"Unknown asset_type: {self.asset_type}")

    def reprice(self, new_spot: float, time_elapsed_years: float, r: float = 0.045) -> float:
        """
        Re-price position after a specified time horizon with a new spot price.
        """
        if self.asset_type == 'stock':
            return self.quantity * new_spot
        elif self.asset_type == 'option':
            rem_time = max(0.0, self.expiry_years - time_elapsed_years)
            opt_price = black_scholes_price(
                new_spot, self.strike, rem_time, r, self.volatility, self.option_type
            )
            return self.quantity * opt_price * 100.0
        else:
            return 0.0


def calculate_var_cvar(pnl_array: np.ndarray, confidence_levels: List[float] = [0.95, 0.99]) -> Dict:
    """
    Calculate VaR and Expected Shortfall (CVaR) from a distribution of PnL values.

    Loss is negative PnL. VaR is reported as a positive loss value.
    """
    losses = -pnl_array  # Positive numbers represent losses
    
    results = {}
    for level in confidence_levels:
        percentile_idx = level * 100.0
        var_val = np.percentile(losses, percentile_idx)
        cvar_val = np.mean(losses[losses >= var_val])
        
        results[f'VaR_{int(level*100)}'] = float(var_val)
        results[f'CVaR_{int(level*100)}'] = float(cvar_val)

    return results


def historical_simulation_var(
    positions: List[Position],
    historical_returns_df: pd.DataFrame,
    r: float = 0.045,
    horizon_days: int = 1
) -> Dict:
    """
    Calculate Portfolio VaR using Historical Simulation.

    Parameters:
        positions (List[Position]): Portfolio components
        historical_returns_df (pd.DataFrame): Daily return series for each stock symbol
        r (float): Risk-free rate
        horizon_days (int): Time horizon in days

    Returns:
        dict: {
            'portfolio_current_value': float,
            'pnl_distribution': np.ndarray,
            'var_cvar': dict
        }
    """
    current_portfolio_val = sum(pos.get_current_value(r) for pos in positions)
    horizon_years = horizon_days / 252.0

    # Scale daily historical returns to horizon returns
    if horizon_days > 1:
        horizon_returns = historical_returns_df.rolling(horizon_days).sum().dropna()
    else:
        horizon_returns = historical_returns_df.dropna()

    pnl_list = []
    for idx, row in horizon_returns.iterrows():
        simulated_portfolio_val = 0.0
        for pos in positions:
            symbol = pos.symbol
            if symbol in row:
                ret = row[symbol]
            else:
                ret = 0.0
            
            sim_spot = pos.spot * np.exp(ret)
            sim_pos_val = pos.reprice(sim_spot, time_elapsed_years=horizon_years, r=r)
            simulated_portfolio_val += sim_pos_val

        pnl = simulated_portfolio_val - current_portfolio_val
        pnl_list.append(pnl)

    pnl_array = np.array(pnl_list)
    var_metrics = calculate_var_cvar(pnl_array)

    return {
        'portfolio_current_value': float(current_portfolio_val),
        'pnl_distribution': pnl_array,
        'var_cvar': var_metrics
    }


def monte_carlo_portfolio_var(
    positions: List[Position],
    cov_matrix: np.ndarray,
    symbols: List[str],
    r: float = 0.045,
    n_simulations: int = 10_000,
    horizon_days: int = 1,
    seed: int = 42
) -> Dict:
    """
    Calculate Portfolio VaR using Monte Carlo Simulation with multivariate normal returns.
    """
    np.random.seed(seed)
    current_portfolio_val = sum(pos.get_current_value(r) for pos in positions)
    horizon_years = horizon_days / 252.0

    # Mean return vector (assume 0 or risk-free rate under risk-neutral)
    num_assets = len(symbols)
    dt = horizon_years
    mean_vec = (r - 0.5 * np.diag(cov_matrix)) * dt
    cov_scaled = cov_matrix * dt

    # Generate correlated random returns using Cholesky Decomposition
    sim_returns = np.random.multivariate_normal(mean_vec, cov_scaled, size=n_simulations)

    symbol_to_idx = {sym: i for i, sym in enumerate(symbols)}
    pnl_list = []

    for sim_idx in range(n_simulations):
        simulated_portfolio_val = 0.0
        for pos in positions:
            idx = symbol_to_idx.get(pos.symbol, 0)
            ret = sim_returns[sim_idx, idx]
            sim_spot = pos.spot * np.exp(ret)
            sim_pos_val = pos.reprice(sim_spot, time_elapsed_years=horizon_years, r=r)
            simulated_portfolio_val += sim_pos_val

        pnl = simulated_portfolio_val - current_portfolio_val
        pnl_list.append(pnl)

    pnl_array = np.array(pnl_list)
    var_metrics = calculate_var_cvar(pnl_array)

    return {
        'portfolio_current_value': float(current_portfolio_val),
        'pnl_distribution': pnl_array,
        'var_cvar': var_metrics
    }
