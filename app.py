import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Import custom quantitative finance & data science engine modules
from src.black_scholes import black_scholes_price, black_scholes_greeks, finite_difference_greeks
from src.monte_carlo import monte_carlo_price, monte_carlo_convergence
from src.implied_volatility import calculate_implied_volatility
from src.data_fetcher import get_stock_data, get_risk_free_rate, get_option_expiration_dates, get_option_chain
from src.volatility_model import fit_garch_model, fit_ewma_model, backtest_volatility_forecasting
from src.portfolio_var import Position, historical_simulation_var, monte_carlo_portfolio_var

# Page Configuration
st.set_page_config(
    page_title="Options Pricing & Risk Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Dark Financial Dashboard Aesthetic)
st.markdown("""
<style>
    .main { background-color: #0E1117; }
    .stMetric {
        background-color: #1E222D;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #2A2E39;
    }
    .metric-card {
        background: #1E222D;
        border: 1px solid #2E3344;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .metric-title { font-size: 0.85rem; color: #8F95B2; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { font-size: 1.6rem; font-weight: 700; color: #E1E6F0; margin-top: 4px; }
    .metric-sub { font-size: 0.8rem; color: #00E676; margin-top: 2px; }
    h1, h2, h3 { color: #F0F4F8; font-family: 'Inter', sans-serif; }
</style>
""", unsafe_allow_html=True)

# Main Application Title
st.title("📈 Options Pricing & Risk Analytics Dashboard")
st.caption("Quantitative Finance & Data Science Platform • Black-Scholes • Monte Carlo • Implied Volatility Surface • GARCH Forecasting • Portfolio VaR")

# Sidebar Configuration
st.sidebar.header("⚙️ Global Settings")
risk_free_rate_default = get_risk_free_rate()
risk_free_rate = st.sidebar.number_input("Risk-Free Rate (r)", min_value=0.0, max_value=0.20, value=float(risk_free_rate_default), step=0.005, format="%.4f")

# Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🧮 Pricing & Greeks",
    "🌋 Implied Volatility Surface",
    "📊 Volatility Forecast (GARCH)",
    "🛡️ Portfolio VaR & Risk"
])

# ==========================================
# TAB 1: PRICING & GREEKS CALCULATOR
# ==========================================
with tab1:
    st.header("Option Pricing & Sensitivity Engine")
    
    col_input, col_results = st.columns([1, 2])
    
    with col_input:
        st.subheader("Model Inputs")
        option_type = st.radio("Option Type", ["Call", "Put"], horizontal=True).lower()
        S = st.number_input("Spot Price (S)", min_value=1.0, value=100.0, step=1.0)
        K = st.number_input("Strike Price (K)", min_value=1.0, value=100.0, step=1.0)
        T_days = st.slider("Days to Expiration (DTE)", min_value=1, max_value=730, value=30)
        T = T_days / 365.0
        sigma = st.slider("Volatility (σ)", min_value=0.05, max_value=2.00, value=0.20, step=0.01)
        
        st.markdown("---")
        st.subheader("Monte Carlo Settings")
        n_sims = st.select_slider("Simulations (N)", options=[5000, 10000, 25000, 50000, 100000], value=25000)
        use_antithetic = st.checkbox("Antithetic Variates (Variance Reduction)", value=True)

    # Compute Calculations
    bs_price = black_scholes_price(S, K, T, risk_free_rate, sigma, option_type)
    greeks = black_scholes_greeks(S, K, T, risk_free_rate, sigma, option_type)
    num_greeks = finite_difference_greeks(S, K, T, risk_free_rate, sigma, option_type)
    mc_res = monte_carlo_price(S, K, T, risk_free_rate, sigma, option_type, n_simulations=n_sims, use_antithetic=use_antithetic)

    with col_results:
        st.subheader("Pricing Summary")
        m1, m2, m3 = st.columns(3)
        m1.metric("Black-Scholes Price", f"${bs_price:.4f}")
        m2.metric("Monte Carlo Price", f"${mc_res['price']:.4f}", delta=f"SE: ±{mc_res['std_error']:.4f}")
        m3.metric("95% Confidence Interval", f"[{mc_res['confidence_interval'][0]:.4f}, {mc_res['confidence_interval'][1]:.4f}]")

        st.markdown("### Analytical vs Numerical Greeks")
        greeks_df = pd.DataFrame({
            "Greek": ["Delta (Δ)", "Gamma (Γ)", "Vega (V)", "Theta (Θ)", "Rho (ρ)"],
            "Analytical (Closed-Form)": [greeks['delta'], greeks['gamma'], greeks['vega'], greeks['theta'], greeks['rho']],
            "Numerical (Finite Diff)": [num_greeks['delta'], num_greeks['gamma'], num_greeks['vega'], num_greeks['theta'], num_greeks['rho']],
            "Interpretation": [
                "Change in price per $1 move in underlying",
                "Rate of change of Delta per $1 move",
                "Change in price per 1% change in volatility",
                "Price decay per calendar day (decay rate)",
                "Change in price per 1% change in interest rate"
            ]
        })
        st.dataframe(greeks_df.style.format({"Analytical (Closed-Form)": "{:.4f}", "Numerical (Finite Diff)": "{:.4f}"}), use_container_width=True)

    st.markdown("---")
    st.subheader("Visual Sensitivity Analysis")

    st1, st2 = st.columns(2)
    with st1:
        # 2D Plot: Option Price & Delta vs Spot Price
        spot_range = np.linspace(S * 0.5, S * 1.5, 100)
        prices = [black_scholes_price(s, K, T, risk_free_rate, sigma, option_type) for s in spot_range]
        deltas = [black_scholes_greeks(s, K, T, risk_free_rate, sigma, option_type)['delta'] for s in spot_range]

        fig_2d = go.Figure()
        fig_2d.add_trace(go.Scatter(x=spot_range, y=prices, mode='lines', name='Option Price ($)', line=dict(color='#00E676', width=3)))
        fig_2d.add_trace(go.Scatter(x=spot_range, y=deltas, mode='lines', name='Delta', yaxis='y2', line=dict(color='#00B0FF', width=2, dash='dash')))
        fig_2d.update_layout(
            title=f"Option Price & Delta vs Spot Price (K={K})",
            xaxis_title="Spot Price ($)",
            yaxis_title="Option Price ($)",
            yaxis2=dict(title="Delta", overlaying='y', side='right'),
            template="plotly_dark",
            height=350
        )
        st.plotly_chart(fig_2d, use_container_width=True)

    with st2:
        # Monte Carlo Path Convergence
        conv_res = monte_carlo_convergence(S, K, T, risk_free_rate, sigma, option_type, max_simulations=30000, step_size=1000)
        fig_conv = go.Figure()
        fig_conv.add_trace(go.Scatter(x=conv_res['simulation_counts'], y=conv_res['mc_prices'], mode='lines+markers', name='Monte Carlo Estimate', line=dict(color='#FFD600')))
        fig_conv.add_trace(go.Scatter(x=conv_res['simulation_counts'], y=conv_res['ci_uppers'], mode='lines', name='95% Upper CI', line=dict(color='#FF5252', dash='dot')))
        fig_conv.add_trace(go.Scatter(x=conv_res['simulation_counts'], y=conv_res['ci_lowers'], mode='lines', name='95% Lower CI', line=dict(color='#FF5252', dash='dot')))
        fig_conv.add_hline(y=conv_res['bs_exact'], line_dash="dash", line_color="#00E676", annotation_text="Black-Scholes Price")
        fig_conv.update_layout(title="Monte Carlo Convergence to Black-Scholes Price", xaxis_title="Simulations (N)", yaxis_title="Option Price ($)", template="plotly_dark", height=350)
        st.plotly_chart(fig_conv, use_container_width=True)

    # 3D Option Price Surface Chart
    st.markdown("### 3D Sensitivity Surface: Price vs Spot & Volatility")
    spot_matrix, vol_matrix = np.meshgrid(np.linspace(S * 0.7, S * 1.3, 30), np.linspace(0.10, 0.60, 30))
    price_matrix = np.zeros_like(spot_matrix)
    for i in range(spot_matrix.shape[0]):
        for j in range(spot_matrix.shape[1]):
            price_matrix[i, j] = black_scholes_price(spot_matrix[i, j], K, T, risk_free_rate, vol_matrix[i, j], option_type)

    fig_3d = go.Figure(data=[go.Surface(z=price_matrix, x=spot_matrix, y=vol_matrix, colorscale='Viridis')])
    fig_3d.update_layout(title="3D Option Price Surface", scene=dict(xaxis_title="Spot Price ($)", yaxis_title="Volatility (σ)", zaxis_title="Price ($)"), template="plotly_dark", height=500)
    st.plotly_chart(fig_3d, use_container_width=True)


# ==========================================
# TAB 2: IMPLIED VOLATILITY & MARKET DATA
# ==========================================
with tab2:
    st.header("Real Market Data Calibration & Volatility Surface")

    ticker_input = st.text_input("Stock Ticker Symbol", value="AAPL").upper().strip()
    
    if ticker_input:
        try:
            with st.spinner("Fetching market data & live option chains..."):
                df_hist, spot_price, hist_vol = get_stock_data(ticker_input, period="1y")
                expirations = get_option_expiration_dates(ticker_input)

            c1, c2, c3 = st.columns(3)
            c1.metric(f"Current Spot ({ticker_input})", f"${spot_price:.2f}")
            c2.metric("1-Year Historical Volatility", f"{hist_vol*100:.2f}%")
            c3.metric("Available Option Expirations", len(expirations))

            if expirations:
                selected_exp = st.selectbox("Select Option Expiration Date", expirations)
                calls, puts = get_option_chain(ticker_input, selected_exp)

                # Calculate DTE
                exp_dt = datetime.strptime(selected_exp, "%Y-%m-%d")
                dte = max(1, (exp_dt - datetime.now()).days)
                T_chain = dte / 365.0

                st.subheader(f"Option Chain & Implied Volatility Smile ({selected_exp} • DTE: {dte}d)")

                opt_side = st.radio("Side", ["Calls", "Puts"], horizontal=True)
                df_chain = calls.copy() if opt_side == "Calls" else puts.copy()
                opt_type_code = 'call' if opt_side == "Calls" else 'put'

                # Extract Market Mid Price and Compute Model IV
                df_chain['mid_price'] = (df_chain['bid'] + df_chain['ask']) / 2.0
                df_chain['mid_price'] = np.where(df_chain['mid_price'] > 0, df_chain['mid_price'], df_chain['lastPrice'])

                iv_calculated = []
                bs_model_prices = []

                for _, row in df_chain.iterrows():
                    strike = row['strike']
                    mkt_p = row['mid_price']
                    iv = calculate_implied_volatility(mkt_p, spot_price, strike, T_chain, risk_free_rate, opt_type_code)
                    iv_calculated.append(iv)
                    
                    model_p = black_scholes_price(spot_price, strike, T_chain, risk_free_rate, iv if not np.isnan(iv) else hist_vol, opt_type_code)
                    bs_model_prices.append(model_p)

                df_chain['Calculated_IV'] = iv_calculated
                df_chain['BS_Model_Price'] = bs_model_prices

                # Filter valid strikes near spot
                df_clean = df_chain.dropna(subset=['Calculated_IV'])
                df_clean = df_clean[(df_clean['strike'] >= spot_price * 0.7) & (df_clean['strike'] <= spot_price * 1.3)]

                col_smile, col_comp = st.columns(2)
                
                with col_smile:
                    # Volatility Smile Chart
                    fig_smile = go.Figure()
                    fig_smile.add_trace(go.Scatter(x=df_clean['strike'], y=df_clean['Calculated_IV']*100, mode='lines+markers', name='Calculated IV Smile', line=dict(color='#00E676', width=3)))
                    fig_smile.add_hline(y=hist_vol*100, line_dash='dash', line_color='#00B0FF', annotation_text='Historical Volatility')
                    fig_smile.add_vline(x=spot_price, line_dash='dot', line_color='#FFD600', annotation_text='Current Spot')
                    fig_smile.update_layout(title=f"Implied Volatility Smile ({opt_side})", xaxis_title="Strike Price ($)", yaxis_title="Implied Volatility (%)", template="plotly_dark", height=380)
                    st.plotly_chart(fig_smile, use_container_width=True)

                with col_comp:
                    # Model vs Market Price Comparison Chart
                    fig_price = go.Figure()
                    fig_price.add_trace(go.Scatter(x=df_clean['strike'], y=df_clean['mid_price'], mode='markers', name='Market Mid Price', marker=dict(color='#FF5252', size=8)))
                    fig_price.add_trace(go.Scatter(x=df_clean['strike'], y=df_clean['BS_Model_Price'], mode='lines', name='Black-Scholes Model Price', line=dict(color='#00E676', width=2)))
                    fig_price.update_layout(title="Market Price vs Black-Scholes Model Price", xaxis_title="Strike Price ($)", yaxis_title="Option Price ($)", template="plotly_dark", height=380)
                    st.plotly_chart(fig_price, use_container_width=True)

        except Exception as e:
            st.error(f"Error fetching data for ticker {ticker_input}: {str(e)}")


# ==========================================
# TAB 3: VOLATILITY FORECASTING (GARCH)
# ==========================================
with tab3:
    st.header("Volatility Forecasting & Econometrics Backtest")
    st.markdown("Fit **GARCH(1,1)** and **EWMA** models on stock log returns and backtest against realized forward volatility.")

    v_ticker = st.text_input("Forecasting Ticker", value="SPY", key="garch_ticker").upper().strip()
    
    if st.button("🚀 Run GARCH(1,1) Volatility Backtest"):
        try:
            with st.spinner("Downloading price history & running GARCH out-of-sample backtest..."):
                df_v, spot_v, _ = get_stock_data(v_ticker, period="3y")
                log_returns = df_v['Log_Return'].dropna()

                # Fit full sample GARCH model
                garch_summary = fit_garch_model(log_returns)
                
                # Backtest out-of-sample
                bt_results = backtest_volatility_forecasting(log_returns, window_size=126, forward_horizon=20)
                df_bt = bt_results['results_df']
                metrics = bt_results['metrics']

            st.success("GARCH(1,1) Backtest Complete!")

            # Display GARCH Parameters
            gc1, gc2, gc3, gc4 = st.columns(4)
            gc1.metric("1-Day Ahead GARCH Vol (Ann.)", f"{garch_summary['forecast_volatility_annualized']*100:.2f}%")
            gc2.metric("GARCH Omega (ω)", f"{garch_summary['omega']:.6f}")
            gc3.metric("GARCH Alpha (α - Shock)", f"{garch_summary['alpha']:.4f}")
            gc4.metric("GARCH Beta (β - Persistence)", f"{garch_summary['beta']:.4f}")

            st.caption(f"Persistence (α + β): **{garch_summary['alpha'] + garch_summary['beta']:.4f}** (Values near 1.0 indicate high volatility persistence).")

            # Out-of-sample Backtest Chart
            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(x=df_bt.index, y=df_bt['Realized_Vol']*100, mode='lines', name='Realized Vol (20d Forward)', line=dict(color='#E1E6F0', width=2)))
            fig_bt.add_trace(go.Scatter(x=df_bt.index, y=df_bt['GARCH_Forecast']*100, mode='lines', name='GARCH(1,1) Forecast', line=dict(color='#00E676', width=2)))
            fig_bt.add_trace(go.Scatter(x=df_bt.index, y=df_bt['EWMA_Forecast']*100, mode='lines', name='EWMA (λ=0.94)', line=dict(color='#00B0FF', width=1.5, dash='dash')))
            fig_bt.add_trace(go.Scatter(x=df_bt.index, y=df_bt['Rolling_Hist_Vol']*100, mode='lines', name='Rolling Historical Vol', line=dict(color='#FFD600', width=1.5, dash='dot')))
            
            fig_bt.update_layout(title=f"Out-of-Sample Volatility Forecast vs Realized Volatility ({v_ticker})", xaxis_title="Date", yaxis_title="Annualized Volatility (%)", template="plotly_dark", height=450)
            st.plotly_chart(fig_bt, use_container_width=True)

            # Metrics Table
            st.subheader("Quantitative Forecast Evaluation Metrics")
            metrics_df = pd.DataFrame(metrics).T
            st.table(metrics_df.style.format("{:.4f}"))

        except Exception as e:
            st.error(f"Error executing GARCH model backtest: {str(e)}")


# ==========================================
# TAB 4: PORTFOLIO RISK & VAR ENGINE
# ==========================================
with tab4:
    st.header("Portfolio Value-at-Risk (VaR) & Expected Shortfall")

    st.markdown("Construct a multi-asset portfolio of stocks and options, then compute **Historical** & **Monte Carlo VaR/CVaR**.")

    if 'portfolio' not in st.session_state:
        st.session_state.portfolio = [
            Position(symbol='AAPL', asset_type='stock', quantity=100, spot=180.0),
            Position(symbol='AAPL', asset_type='option', quantity=-2, spot=180.0, strike=185.0, expiry_years=0.1, volatility=0.25, option_type='call')
        ]

    st.subheader("Portfolio Positions")
    
    # Render position list
    pos_data = []
    for i, pos in enumerate(st.session_state.portfolio):
        val = pos.get_current_value(risk_free_rate)
        pos_data.append({
            "Index": i,
            "Symbol": pos.symbol,
            "Type": pos.asset_type.upper(),
            "Quantity": pos.quantity,
            "Spot ($)": pos.spot,
            "Strike ($)": pos.strike if pos.asset_type == 'option' else "N/A",
            "DTE": int(pos.expiry_years * 365) if pos.asset_type == 'option' else "N/A",
            "Volatility": f"{pos.volatility*100:.1f}%" if pos.asset_type == 'option' else "N/A",
            "Market Value ($)": f"${val:,.2f}"
        })
    
    st.dataframe(pd.DataFrame(pos_data), use_container_width=True)

    # Position Builder Form
    with st.expander("➕ Add New Position to Portfolio"):
        f_sym = st.text_input("Symbol", value="MSFT").upper().strip()
        f_type = st.selectbox("Asset Type", ["Stock", "Option"])
        f_qty = st.number_input("Quantity (Shares or Contracts)", value=50)
        f_spot = st.number_input("Spot Price ($)", value=400.0)
        
        if f_type == "Option":
            f_strike = st.number_input("Strike Price ($)", value=400.0)
            f_dte = st.number_input("Days to Expiration", value=30)
            f_vol = st.slider("Option Volatility", min_value=0.05, max_value=1.50, value=0.25)
            f_opt_kind = st.selectbox("Option Kind", ["Call", "Put"]).lower()
        else:
            f_strike, f_dte, f_vol, f_opt_kind = 0.0, 0, 0.20, 'call'

        if st.button("Add Position"):
            new_pos = Position(
                symbol=f_sym, asset_type=f_type.lower(), quantity=f_qty, spot=f_spot,
                strike=f_strike, expiry_years=f_dte/365.0, volatility=f_vol, option_type=f_opt_kind
            )
            st.session_state.portfolio.append(new_pos)
            st.rerun()

    st.markdown("---")
    st.subheader("Risk Analytics & VaR Calculations")

    v_col1, v_col2 = st.columns(2)
    with v_col1:
        horizon_days = st.slider("Risk Horizon (Days)", min_value=1, max_value=30, value=1)
    with v_col2:
        mc_sims_var = st.select_slider("Monte Carlo Simulations", options=[5000, 10000, 20000], value=10000)

    if st.button("🛡️ Compute Portfolio VaR"):
        try:
            with st.spinner("Fetching historical return matrix & calculating portfolio PnL distributions..."):
                symbols = list(set([pos.symbol for pos in st.session_state.portfolio]))
                
                # Download historical returns for all symbols
                returns_dict = {}
                for sym in symbols:
                    df_s, sp, _ = get_stock_data(sym, period="2y")
                    returns_dict[sym] = df_s['Log_Return'].dropna()
                    # Update spot in positions if real data fetched
                    for p in st.session_state.portfolio:
                        if p.symbol == sym:
                            p.spot = sp

                df_returns = pd.DataFrame(returns_dict).dropna()
                cov_matrix = df_returns.cov().values * 252.0  # Annualized covariance matrix

                # 1. Historical Simulation VaR
                hist_res = historical_simulation_var(st.session_state.portfolio, df_returns, r=risk_free_rate, horizon_days=horizon_days)

                # 2. Monte Carlo VaR
                mc_var_res = monte_carlo_portfolio_var(
                    st.session_state.portfolio, cov_matrix, symbols, r=risk_free_rate,
                    n_simulations=mc_sims_var, horizon_days=horizon_days
                )

            st.success("VaR Calculation Complete!")

            total_val = hist_res['portfolio_current_value']
            st.metric("Total Portfolio Value", f"${total_val:,.2f}")

            v1, v2 = st.columns(2)
            
            with v1:
                st.subheader("Historical Simulation VaR")
                h_metrics = hist_res['var_cvar']
                st.write(f"• **95% 1-Day VaR:** `${h_metrics['VaR_95']:,.2f}` ({(h_metrics['VaR_95']/total_val)*100:.2f}% of portfolio)")
                st.write(f"• **95% 1-Day CVaR (Expected Shortfall):** `${h_metrics['CVaR_95']:,.2f}`")
                st.write(f"• **99% 1-Day VaR:** `${h_metrics['VaR_99']:,.2f}`")
                st.write(f"• **99% 1-Day CVaR:** `${h_metrics['CVaR_99']:,.2f}`")

            with v2:
                st.subheader("Monte Carlo Simulation VaR")
                m_metrics = mc_var_res['var_cvar']
                st.write(f"• **95% 1-Day VaR:** `${m_metrics['VaR_95']:,.2f}` ({(m_metrics['VaR_95']/total_val)*100:.2f}% of portfolio)")
                st.write(f"• **95% 1-Day CVaR (Expected Shortfall):** `${m_metrics['CVaR_95']:,.2f}`")
                st.write(f"• **99% 1-Day VaR:** `${m_metrics['VaR_99']:,.2f}`")
                st.write(f"• **99% 1-Day CVaR:** `${m_metrics['CVaR_99']:,.2f}`")

            # PnL Distribution Chart
            fig_pnl = go.Figure()
            fig_pnl.add_trace(go.Histogram(x=mc_var_res['pnl_distribution'], nbinsx=80, name='Monte Carlo PnL', marker_color='#00B0FF', opacity=0.75))
            fig_pnl.add_vline(x=-m_metrics['VaR_95'], line_dash="dash", line_color="#FFD600", annotation_text=f"95% VaR: ${m_metrics['VaR_95']:,.0f}")
            fig_pnl.add_vline(x=-m_metrics['CVaR_95'], line_dash="solid", line_color="#FF5252", annotation_text=f"95% CVaR: ${m_metrics['CVaR_95']:,.0f}")
            
            fig_pnl.update_layout(title="Simulated Portfolio PnL Distribution & Tail Loss Thresholds", xaxis_title="Portfolio Profit / Loss ($)", yaxis_title="Frequency", template="plotly_dark", height=420)
            st.plotly_chart(fig_pnl, use_container_width=True)

        except Exception as e:
            st.error(f"Error computing portfolio VaR: {str(e)}")
