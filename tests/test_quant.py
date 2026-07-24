import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import unittest
import numpy as np
import pandas as pd
from src.black_scholes import black_scholes_price, black_scholes_greeks, finite_difference_greeks
from src.monte_carlo import monte_carlo_price, monte_carlo_convergence
from src.implied_volatility import calculate_implied_volatility, implied_volatility_brent
from src.volatility_model import fit_ewma_model
from src.portfolio_var import Position, calculate_var_cvar, historical_simulation_var

class TestQuantEngine(unittest.TestCase):
    def setUp(self):
        self.S = 100.0
        self.K = 100.0
        self.T = 1.0
        self.r = 0.05
        self.sigma = 0.20

    def test_black_scholes_call(self):
        price = black_scholes_price(self.S, self.K, self.T, self.r, self.sigma, 'call')
        self.assertAlmostEqual(price, 10.45058, places=4)

    def test_black_scholes_put(self):
        price = black_scholes_price(self.S, self.K, self.T, self.r, self.sigma, 'put')
        self.assertAlmostEqual(price, 5.57352, places=4)

    def test_monte_carlo_convergence_to_bs(self):
        bs_price = black_scholes_price(self.S, self.K, self.T, self.r, self.sigma, 'call')
        mc_res = monte_carlo_price(self.S, self.K, self.T, self.r, self.sigma, 'call', n_simulations=50_000, seed=42)
        
        # Monte Carlo price should be within 0.10 of exact Black-Scholes price
        self.assertAlmostEqual(mc_res['price'], bs_price, delta=0.10)
        self.assertTrue(mc_res['confidence_interval'][0] <= bs_price <= mc_res['confidence_interval'][1])

    def test_analytical_vs_numerical_greeks(self):
        analytical = black_scholes_greeks(self.S, self.K, self.T, self.r, self.sigma, 'call')
        numerical = finite_difference_greeks(self.S, self.K, self.T, self.r, self.sigma, 'call')

        self.assertAlmostEqual(analytical['delta'], numerical['delta'], places=3)
        self.assertAlmostEqual(analytical['gamma'], numerical['gamma'], places=3)
        self.assertAlmostEqual(analytical['vega'], numerical['vega'], places=3)

    def test_implied_volatility_recovery(self):
        true_sigma = 0.25
        bs_price = black_scholes_price(self.S, self.K, self.T, self.r, true_sigma, 'call')
        recovered_iv = calculate_implied_volatility(bs_price, self.S, self.K, self.T, self.r, 'call')
        
        self.assertAlmostEqual(recovered_iv, true_sigma, places=3)

    def test_portfolio_var_calculation(self):
        pos = Position(symbol='AAPL', asset_type='stock', quantity=100, spot=150.0)
        pnl = np.random.normal(0, 100, 1000)
        res = calculate_var_cvar(pnl)
        
        self.assertIn('VaR_95', res)
        self.assertIn('CVaR_95', res)
        self.assertGreater(res['CVaR_95'], res['VaR_95'])

if __name__ == '__main__':
    unittest.main()
