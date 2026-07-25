# Options Pricing & Risk Analytics Dashboard

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://optionpricingandriskanalysisdashboard.streamlit.app/)

A full-stack quantitative finance and data science web platform built with Python, SciPy, NumPy, Plotly, and Streamlit. This project bridges financial engineering mathematics with data science, econometrics, and interactive data visualization.

---

## 🌐 Live Web Application

> **Live Interactive Web Dashboard**: [https://optionpricingandriskanalysisdashboard.streamlit.app/](https://optionpricingandriskanalysisdashboard.streamlit.app/)

---

## Key Features & Modules

### 1. Black-Scholes European Option Pricing & Analytical Greeks (`src/black_scholes.py`)
- **Closed-Form Pricing**: Black-Scholes-Merton model for European Call and Put options.
- **Analytical Greeks**: Closed-form formulas for Delta ($\Delta$), Gamma ($\Gamma$), Vega ($\mathcal{V}$), Theta ($\Theta$), and Rho ($\rho$).
- **Numerical Verification**: Finite-difference derivative solver to validate closed-form Greeks against central differences.

### 2. Monte Carlo Simulation Engine (`src/monte_carlo.py`)
- **Geometric Brownian Motion (GBM)**: Simulates asset price trajectories under risk-neutral measure $Q$.
- **Variance Reduction**: Implements Antithetic Variates for variance reduction and standard error minimization.
- **Convergence Tracking**: Interactive visual convergence curve showing Monte Carlo estimate approaching exact Black-Scholes price as $N$ increases.

### 3. Implied Volatility & Live Market Option Chains (`src/implied_volatility.py`, `src/data_fetcher.py`)
- **Numerical Solvers**: Hybrid Newton-Raphson and Brent's method (`scipy.optimize.brentq`) root-finders to invert Black-Scholes and extract Implied Volatility (IV).
- **Live Market Data**: Integrates `yfinance` to fetch live ticker prices, 10-year US Treasury yield (^TNX), and live option chain quotes.
- **Volatility Smile & Surface**: 2D Volatility Smile per expiration date and 3D Implied Volatility Surface.

### 4. Volatility Forecasting & Econometric Backtesting (`src/volatility_model.py`)
- **GARCH(1,1) Model**: Maximum Likelihood Estimation (MLE) of GARCH(1,1) conditional volatility $\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2$.
- **EWMA Model**: Exponentially Weighted Moving Average baseline ($\lambda=0.94$).
- **Backtesting Framework**: Out-of-sample rolling evaluation comparing 1-step/multi-step ahead forecasts against realized forward volatility with evaluation metrics (RMSE, MAE).

### 5. Portfolio Risk & Value-at-Risk Engine (`src/portfolio_var.py`)
- **Multi-Asset Portfolio**: Position tracking across underlying equity shares and option contracts.
- **Historical Simulation VaR**: Empirical risk measurement using historical asset return matrices.
- **Monte Carlo Portfolio VaR**: Multivariate normal return simulation with asset covariance matrices.
- **Risk Metrics**: 95% and 99% Value-at-Risk (VaR) & Expected Shortfall (CVaR).

---

## 🚀 Quick Start Guide

### Option A: Access Live Online Dashboard (No Installation Required)
Open your browser directly at:
**[https://optionpricingandriskanalysisdashboard.streamlit.app/](https://optionpricingandriskanalysisdashboard.streamlit.app/)**

---

### Option B: Run Locally on Your Machine

#### 1. Install Dependencies
```bash
cd options_pricing_dashboard
py -m pip install -r requirements.txt
```

#### 2. Run Unit Test Suite
```bash
py -m unittest discover tests
```

#### 3. Launch Local Streamlit Dashboard
```bash
py -m streamlit run app.py
```
Then open your local browser at `http://localhost:8501`.

---

## Project Structure
```
options_pricing_dashboard/
├── app.py                      # Main Streamlit Dashboard
├── requirements.txt            # Python Dependencies
├── README.md                   # Project Documentation
├── src/                        # Quantitative Finance & DS Engine
│   ├── __init__.py
│   ├── black_scholes.py        # Black-Scholes & Analytical Greeks
│   ├── monte_carlo.py          # Monte Carlo Simulation Engine
│   ├── implied_volatility.py   # Newton-Raphson & Brent IV Solvers
│   ├── data_fetcher.py         # yfinance Live Data Wrapper
│   ├── volatility_model.py     # GARCH(1,1) & EWMA Forecasting
│   └── portfolio_var.py        # Historical & Monte Carlo VaR / CVaR
└── tests/                      # Automated Unit Test Suite
    └── test_quant.py
```
