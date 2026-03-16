"""
Market Data Acquisition and Preprocessing for BPINNs

This script fetches real option market data and preprocesses it
for volatility calibration (inverse problem) with BPINNs.

Usage:
    python src/data_market.py --source yfinance --ticker SPY
    python src/data_market.py --source tushare   # INE原油期权
    python src/data_market.py --source csv --csv_path path/to/options.csv
"""

import argparse
import os
import time
import numpy as np
from scipy.stats import qmc, norm
from scipy.optimize import brentq

# Data directory path
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data',
                        'BlackScholesInv', 'BlackScholes_RealMarket')

# Data directory for American call forward problem
AMERICAN_DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data',
                                 'BlackScholesAmerican',
                                 'BlackScholes_AmericanCall_Real')


def bs_call_price(S, K, tau, r, sigma):
    """Black-Scholes call price."""
    if tau <= 1e-10:
        return max(S - K, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)


def implied_vol(price, S, K, tau, r, low=0.01, high=3.0):
    """
    Compute implied volatility via Brent's method.
    Returns NaN if no solution found.
    """
    if tau <= 1e-10 or price <= 0:
        return np.nan
    intrinsic = max(S - K * np.exp(-r * tau), 0.0)
    if price < intrinsic:
        return np.nan
    try:
        iv = brentq(lambda sig: bs_call_price(S, K, tau, r, sig) - price,
                    low, high, xtol=1e-6, maxiter=100)
        return iv
    except (ValueError, RuntimeError):
        return np.nan


def _retry_with_backoff(func, max_retries=5, initial_delay=2.0):
    """
    Retry a function with exponential backoff.

    Args:
        func: Function to call
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay in seconds

    Returns:
        Function result
    """
    delay = initial_delay
    last_exception = None

    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            last_exception = e
            error_msg = str(e).lower()

            # Retryable: rate-limit errors AND transient network errors
            # (ChunkedEncodingError, ProtocolError, ConnectionError, timeout …)
            _network_keywords = ('rate', 'limit', 'too many',
                                 'connection', 'chunk', 'protocol',
                                 'timeout', 'broken', 'reset', 'eof')
            if any(kw in error_msg for kw in _network_keywords):
                if attempt < max_retries - 1:
                    print(f"Transient error ({type(e).__name__}). "
                          f"Waiting {delay:.1f}s before retry "
                          f"({attempt + 1}/{max_retries})...")
                    time.sleep(delay)
                    delay *= 2  # Exponential backoff
                continue
            else:
                # Unrecognised error — propagate immediately
                raise e

    raise last_exception


def fetch_from_yfinance(ticker: str = "SPY", max_retries: int = 5) -> dict:
    """
    Fetch real-time option data from Yahoo Finance.

    Args:
        ticker: Stock ticker symbol (default: SPY)
        max_retries: Maximum retry attempts for rate-limited requests

    Returns:
        Dictionary with keys: S, tau, K, V, IV, option_type
    """
    try:
        import yfinance as yf
        import pandas as pd
    except ImportError:
        raise ImportError("Please install yfinance and pandas: pip install yfinance pandas")

    # Create ticker object
    stock = yf.Ticker(ticker)

    # Fetch spot price with retry
    print("Fetching spot price...")
    def get_spot():
        hist = stock.history(period="5d")  # Use 5d for more reliability
        if hist.empty:
            raise ValueError(f"No price data available for {ticker}")
        return hist['Close'].iloc[-1]

    spot_price = _retry_with_backoff(get_spot, max_retries)
    print(f"Spot price: ${spot_price:.2f}")

    # Wait before next request
    time.sleep(1.0)

    # Get expiration dates with retry
    print("Fetching expiration dates...")
    def get_expirations():
        exp = stock.options
        if not exp:
            raise ValueError(f"No options available for {ticker}")
        return exp

    expirations = _retry_with_backoff(get_expirations, max_retries)
    print(f"Found {len(expirations)} expiration dates")

    all_data = []

    # Fetch option chains with delays between requests
    for i, exp_date in enumerate(expirations[:8]):  # Limit to first 8 expirations
        try:
            # Calculate time to maturity in years
            exp_datetime = pd.to_datetime(exp_date)
            today = pd.Timestamp.now().normalize()
            tau = (exp_datetime - today).days / 365.0

            if tau < 7/365:  # Skip options with less than 7 days to expiry
                print(f"  Skipping {exp_date} (too close to expiry)")
                continue

            # Wait between requests to avoid rate limiting
            if i > 0:
                time.sleep(1.5)

            print(f"  Fetching {exp_date} (tau={tau:.3f}y)...", end=" ")

            # Fetch option chain with retry
            def get_chain():
                return stock.option_chain(exp_date)

            opt_chain = _retry_with_backoff(get_chain, max_retries)
            calls = opt_chain.calls

            count_before = len(all_data)

            for _, row in calls.iterrows():
                strike = row['strike']
                mid_price = (row['bid'] + row['ask']) / 2
                iv = row.get('impliedVolatility', np.nan)
                volume = row.get('volume', 0)
                open_interest = row.get('openInterest', 0)
                bid = row['bid']
                ask = row['ask']

                # Skip invalid data
                if pd.isna(mid_price) or mid_price <= 0:
                    continue
                if pd.isna(iv) or iv <= 0:
                    continue

                # Liquidity filters
                if volume is None or pd.isna(volume):
                    volume = 0
                if open_interest is None or pd.isna(open_interest):
                    open_interest = 0
                if volume < 10 or open_interest < 100:
                    continue

                # Bid-ask spread filter (< 20% of mid price)
                if ask > 0 and bid >= 0:
                    spread = (ask - bid) / mid_price
                    if spread > 0.2:
                        continue

                # Moneyness filter (ATM-ish: 0.9 to 1.1)
                moneyness = spot_price / strike
                if moneyness < 0.85 or moneyness > 1.15:
                    continue

                all_data.append({
                    'S': spot_price,
                    'tau': tau,
                    'K': strike,
                    'V': mid_price,
                    'IV': iv,
                    'moneyness': moneyness
                })

            added = len(all_data) - count_before
            print(f"added {added} contracts")

        except Exception as e:
            print(f"\n  Warning: Could not fetch options for {exp_date}: {e}")
            time.sleep(2.0)  # Extra delay after error
            continue

    if len(all_data) == 0:
        raise ValueError(
            "No valid option data found. Possible reasons:\n"
            "  - Market is closed (try during trading hours)\n"
            "  - Ticker has no liquid options\n"
            "  - Rate limiting (try again later)\n"
            "  - Network issues"
        )

    # Convert to arrays
    data = {
        'S': np.array([d['S'] for d in all_data]),
        'tau': np.array([d['tau'] for d in all_data]),
        'K': np.array([d['K'] for d in all_data]),
        'V': np.array([d['V'] for d in all_data]),
        'IV': np.array([d['IV'] for d in all_data]),
        'moneyness': np.array([d['moneyness'] for d in all_data])
    }

    print(f"\n=== Fetch Summary ===")
    print(f"Total contracts: {len(all_data)}")
    print(f"Spot price: ${spot_price:.2f}")
    print(f"Moneyness range: [{data['moneyness'].min():.3f}, {data['moneyness'].max():.3f}]")
    print(f"Tau range: [{data['tau'].min():.3f}, {data['tau'].max():.3f}] years")
    print(f"IV range: [{data['IV'].min():.3f}, {data['IV'].max():.3f}]")

    return data


def load_from_csv(csv_path: str) -> dict:
    """
    Load option data from a CSV file (e.g., Kaggle dataset).

    Expected CSV columns:
        - underlying_price or S: spot price
        - strike or K: strike price
        - dte or tau: days to expiration (or time to maturity in years)
        - mid_price or V: option price
        - implied_volatility or IV: implied volatility

    Args:
        csv_path: Path to CSV file

    Returns:
        Dictionary with keys: S, tau, K, V, IV, moneyness
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("Please install pandas: pip install pandas")

    df = pd.read_csv(csv_path)

    # Map column names (support multiple naming conventions)
    col_map = {
        'S': ['underlying_price', 'S', 'spot', 'stock_price', 'UnderlyingPrice'],
        'K': ['strike', 'K', 'strike_price', 'Strike'],
        'tau': ['dte', 'tau', 'days_to_expiration', 'DTE', 'time_to_maturity'],
        'V': ['mid_price', 'V', 'price', 'option_price', 'Last', 'lastPrice'],
        'IV': ['implied_volatility', 'IV', 'impliedVolatility', 'impl_vol']
    }

    data = {}
    for key, candidates in col_map.items():
        for col in candidates:
            if col in df.columns:
                data[key] = df[col].values
                break
        if key not in data:
            raise ValueError(f"Could not find column for {key}. Expected one of: {candidates}")

    # Convert DTE (days) to tau (years) if needed
    if data['tau'].max() > 10:  # Assume it's in days
        data['tau'] = data['tau'] / 365.0

    # Calculate moneyness
    data['moneyness'] = data['S'] / data['K']

    # Apply filters
    mask = (
        (data['V'] > 0) &
        (data['IV'] > 0) &
        (data['tau'] > 7/365) &
        (data['moneyness'] >= 0.9) &
        (data['moneyness'] <= 1.1)
    )

    for key in data:
        data[key] = data[key][mask]

    print(f"Loaded {len(data['S'])} valid option contracts from {csv_path}")
    print(f"Moneyness range: [{data['moneyness'].min():.3f}, {data['moneyness'].max():.3f}]")
    print(f"Tau range: [{data['tau'].min():.3f}, {data['tau'].max():.3f}] years")

    return data


def fetch_from_tushare(token: str = None, trade_date: str = None, n_days: int = 30,
                       max_retries: int = 5) -> dict:
    """
    从 tushare 获取 INE 原油期权数据（支持多交易日聚合）。

    标的：上海国际能源交易中心 (INE) 原油期货 (SC)
    期权代码以 SC 开头，看涨期权。

    Args:
        token: tushare API token
        trade_date: 截止交易日期 (YYYYMMDD格式)，默认为最近交易日
        n_days: 向前获取的交易日数量，默认30天（约6周）

    Returns:
        Dictionary with keys: S, tau, K, V, IV, moneyness
    """
    try:
        import tushare as ts
        import pandas as pd
    except ImportError:
        raise ImportError("请安装 tushare 和 pandas: pip install tushare pandas")

    # 初始化 tushare pro 接口
    if token is None:
        token = '09fbd3baca1b76119e66f0bd5dbdf49a7dbde34b8d7018aeafeb9413'
    pro = ts.pro_api(token)

    # 获取交易日历 (使用 INE 交易所)
    end_str = trade_date if trade_date else pd.Timestamp.now().strftime('%Y%m%d')
    # 30 交易日约需 60 自然日窗口（节假日、周末等）
    start_str = (pd.to_datetime(end_str) - pd.Timedelta(days=max(60, n_days * 2))).strftime('%Y%m%d')

    cal = _retry_with_backoff(
        lambda: pro.trade_cal(exchange='INE', is_open='1',
                              start_date=start_str, end_date=end_str),
        max_retries)
    if cal.empty:
        # 回退到 SSE 交易日历
        cal = _retry_with_backoff(
            lambda: pro.trade_cal(exchange='SSE', is_open='1',
                                  start_date=start_str, end_date=end_str),
            max_retries)
    if cal.empty:
        raise ValueError("无法获取交易日历")

    # 取最近 n_days 个交易日
    trade_dates = sorted(cal['cal_date'].values)[-n_days:]
    print(f"将从 {len(trade_dates)} 个交易日获取数据: {trade_dates[0]} ~ {trade_dates[-1]}")

    # 获取期权基本信息 (INE 原油期权，代码以 SC 开头，看涨)
    print("获取 INE 原油期权合约信息...")
    opt_basic = _retry_with_backoff(
        lambda: pro.opt_basic(exchange='INE',
                              fields='ts_code,name,call_put,exercise_price,maturity_date'),
        max_retries)
    if opt_basic.empty:
        raise ValueError("无法获取 INE 期权基本信息，请检查 tushare 权限")

    opt_basic = opt_basic[opt_basic['ts_code'].str.startswith('SC')]
    opt_basic = opt_basic[opt_basic['call_put'] == 'C']
    print(f"找到 {len(opt_basic)} 个原油看涨期权合约")

    all_data = []

    for td in trade_dates:
        time.sleep(0.3)  # tushare 限频

        # 获取原油期货主力合约价格作为标的价格
        # 使用 fut_daily 获取 SC 主力连续合约
        try:
            fut_df = _retry_with_backoff(
                lambda: pro.fut_daily(ts_code='SC.INE', trade_date=td), max_retries)
            if fut_df.empty:
                # 尝试获取任意 SC 合约的价格
                fut_df = _retry_with_backoff(
                    lambda: pro.fut_daily(exchange='INE', trade_date=td), max_retries)
                if not fut_df.empty:
                    fut_df = fut_df[fut_df['ts_code'].str.startswith('SC')]
                # 取成交量最大的合约作为主力
                if not fut_df.empty:
                    fut_df = fut_df.sort_values('vol', ascending=False).head(1)
        except Exception as e:
            print(f"\n  Warning: 获取 {td} 期货价格失败（已重试）: {e}")
            time.sleep(2.0)
            continue

        if fut_df.empty:
            continue

        spot_price = fut_df['close'].iloc[0]

        # 获取当日 INE 期权行情（加重试，防止连接中断）
        time.sleep(0.3)
        def _get_opt_daily():
            return pro.opt_daily(trade_date=td, exchange='INE')
        try:
            opt_daily = _retry_with_backoff(_get_opt_daily, max_retries)
        except Exception as e:
            print(f"\n  Warning: 获取 {td} 期权行情失败（已重试）: {e}")
            time.sleep(2.0)
            continue
        if opt_daily.empty:
            continue

        merged = pd.merge(opt_daily, opt_basic, on='ts_code', how='inner')
        count_before = len(all_data)

        for _, row in merged.iterrows():
            try:
                strike = float(row['exercise_price'])
                price = row.get('settle', row.get('close', np.nan))
                if pd.isna(price) or price <= 0:
                    continue

                maturity = pd.to_datetime(row['maturity_date'])
                today = pd.to_datetime(td)
                tau = (maturity - today).days / 365.0

                if tau < 7/365:
                    continue

                moneyness = spot_price / strike
                if moneyness < 0.85 or moneyness > 1.15:
                    continue

                # Compute implied volatility via Brent's method
                iv = implied_vol(price, spot_price, strike, tau, 0.03)
                if np.isnan(iv) or iv < 0.05 or iv > 1.0:
                    continue  # 原油波动率可能较高，放宽上限

                volume = row.get('vol', 0)
                oi = row.get('oi', 0)
                if pd.isna(volume):
                    volume = 0
                if pd.isna(oi):
                    oi = 0
                if volume < 1 and oi < 10:
                    continue

                all_data.append({
                    'S': spot_price,
                    'tau': tau,
                    'K': strike,
                    'V': price,
                    'IV': iv,
                    'moneyness': moneyness
                })
            except Exception:
                continue

        added = len(all_data) - count_before
        print(f"  {td}: 原油期货={spot_price:.2f}, 新增 {added} 条, 累计 {len(all_data)} 条")

    if len(all_data) == 0:
        raise ValueError(
            "没有找到有效的期权数据。可能原因:\n"
            "  - 非交易日\n"
            "  - API 权限不足\n"
            "  - 数据延迟"
        )

    data = {
        'S': np.array([d['S'] for d in all_data]),
        'tau': np.array([d['tau'] for d in all_data]),
        'K': np.array([d['K'] for d in all_data]),
        'V': np.array([d['V'] for d in all_data]),
        'IV': np.array([d['IV'] for d in all_data]),
        'moneyness': np.array([d['moneyness'] for d in all_data])
    }

    print(f"\n=== 数据获取摘要 ===")
    print(f"合约数量: {len(all_data)} (来自 {len(trade_dates)} 个交易日)")
    print(f"Moneyness 范围: [{data['moneyness'].min():.3f}, {data['moneyness'].max():.3f}]")
    print(f"到期时间范围: [{data['tau'].min():.3f}, {data['tau'].max():.3f}] 年")
    print(f"隐含波动率范围: [{data['IV'].min():.3f}, {data['IV'].max():.3f}]")

    return data


def generate_pde_collocation(n_points: int, moneyness_range: tuple, tau_range: tuple) -> np.ndarray:
    """
    Generate PDE collocation points using Sobol sequence.

    Args:
        n_points: Number of collocation points
        moneyness_range: (min, max) for moneyness
        tau_range: (min, max) for time to maturity

    Returns:
        Array of shape (n_points, 2) with columns [moneyness, tau]
    """
    sampler = qmc.Sobol(d=2, scramble=True, seed=42)
    samples = sampler.random(n_points)

    # Scale to domain
    m_min, m_max = moneyness_range
    t_min, t_max = tau_range

    samples[:, 0] = m_min + samples[:, 0] * (m_max - m_min)
    samples[:, 1] = t_min + samples[:, 1] * (t_max - t_min)

    return samples


def generate_boundary_conditions(n_points: int, moneyness_range: tuple,
                                  t_range: tuple, r: float = 0.045,
                                  T_max: float = 1.0) -> tuple:
    """
    Generate boundary condition points for Black-Scholes PDE.

    Uses calendar time t (not tau). At t=T_max (maturity): V = max(m - 1, 0).

    Args:
        n_points: Total number of boundary points
        moneyness_range: Domain range for moneyness
        t_range: Domain range for calendar time t
        r: Risk-free rate
        T_max: Maturity time

    Returns:
        Tuple of (dom_bnd, sol_bnd) arrays
    """
    n_per_boundary = n_points // 3

    # Boundary 1: At maturity (t = T_max): payoff condition
    m1 = np.linspace(moneyness_range[0], moneyness_range[1], n_per_boundary)
    t1 = np.full(n_per_boundary, T_max)
    v1 = np.maximum(m1 - 1.0, 0)  # Payoff: max(S/K - 1, 0)

    # Boundary 2: Low moneyness (deep OTM call) -> V ≈ 0
    m2 = np.full(n_per_boundary, moneyness_range[0])
    t2 = np.linspace(t_range[0], t_range[1], n_per_boundary)
    v2 = np.zeros(n_per_boundary)

    # Boundary 3: High moneyness (deep ITM call) -> V ≈ m - exp(-r*(T-t))
    m3 = np.full(n_per_boundary, moneyness_range[1])
    t3 = np.linspace(t_range[0], t_range[1], n_per_boundary)
    v3 = m3 - np.exp(-r * (T_max - t3))

    dom_bnd = np.column_stack([
        np.concatenate([m1, m2, m3]),
        np.concatenate([t1, t2, t3])
    ])
    sol_bnd = np.concatenate([v1, v2, v3]).reshape(-1, 1)

    return dom_bnd, sol_bnd


def preprocess_data(data: dict, save_path: str = None, r: float = 0.045) -> dict:
    """
    Preprocess market data and save as .npy files for BPINNs.

    Processing steps:
    1. Normalize S to moneyness (S/K)
    2. Normalize option price V by strike K
    3. Split into train/param/test sets (60/20/20)
    4. Generate PDE collocation points
    5. Generate boundary conditions
    6. Save all arrays to disk

    Args:
        data: Dictionary with S, tau, K, V, IV, moneyness
        save_path: Directory to save .npy files
        r: Risk-free rate

    Returns:
        Dictionary with all processed arrays
    """
    if save_path is None:
        save_path = DATA_DIR

    os.makedirs(save_path, exist_ok=True)

    # Extract data
    moneyness = data['moneyness']
    tau = data['tau']
    K = data['K']
    V = data['V']
    IV = data['IV']

    # Normalize option price by strike
    V_normalized = V / K

    # Convert tau (time-to-maturity) to t (calendar time) for PDE compatibility
    # PDE uses: ∂V/∂t + 0.5*σ²*S²*∂²V/∂S² + r*S*∂V/∂S - r*V = 0
    # where t goes from 0 to T. At t=T (maturity), V = payoff.
    # tau = T - t, so t = T_max - tau
    T_max = tau.max() * 1.1  # Slightly larger than max tau to keep t > 0
    t = T_max - tau

    # Create domain and solution arrays
    dom = np.column_stack([moneyness, t])  # (N, 2): (moneyness, t)
    sol = V_normalized.reshape(-1, 1)       # (N, 1)
    par = IV.reshape(-1, 1)                 # (N, 1)

    # Shuffle data
    n_samples = len(moneyness)
    indices = np.random.permutation(n_samples)

    # Split: 60% train, 20% param, 20% test
    n_train = int(0.6 * n_samples)
    n_param = int(0.2 * n_samples)

    train_idx = indices[:n_train]
    param_idx = indices[n_train:n_train + n_param]
    test_idx = indices[n_train + n_param:]

    # Training data (solution fitting)
    dom_sol = dom[train_idx]
    sol_train = sol[train_idx]

    # Parameter data (volatility observations)
    dom_par = dom[param_idx]
    par_train = par[param_idx]

    # Test data
    dom_test = dom[test_idx]
    sol_test = sol[test_idx]
    par_test = par[test_idx]

    # Domain ranges
    m_range = (0.85, 1.15)  # Slightly wider than data
    t_range = (0.0, T_max)  # Calendar time range

    # Generate PDE collocation points (in moneyness, t space)
    n_pde = 256
    dom_pde = generate_pde_collocation(n_pde, m_range, t_range)

    # Generate boundary conditions (in moneyness, t space)
    n_bnd = 48
    dom_bnd, sol_bnd = generate_boundary_conditions(n_bnd, m_range, t_range, r, T_max)

    # Prepare output dictionary
    output = {
        'dom_sol': dom_sol,
        'sol_train': sol_train,
        'dom_par': dom_par,
        'par_train': par_train,
        'dom_test': dom_test,
        'sol_test': sol_test,
        'par_test': par_test,
        'dom_pde': dom_pde,
        'dom_bnd': dom_bnd,
        'sol_bnd': sol_bnd,
    }

    # Save all arrays
    for name, arr in output.items():
        filepath = os.path.join(save_path, f"{name}.npy")
        np.save(filepath, arr)
        print(f"Saved {name}: shape {arr.shape} -> {filepath}")

    # Save metadata
    metadata = {
        'n_samples': n_samples,
        'n_train': len(train_idx),
        'n_param': len(param_idx),
        'n_test': len(test_idx),
        'moneyness_range': m_range,
        't_range': t_range,
        'T_max': T_max,
        'r': r,
        'IV_mean': float(IV.mean()),
        'IV_std': float(IV.std()),
        'V_normalized_mean': float(V_normalized.mean()),
        'V_normalized_std': float(V_normalized.std()),
    }

    metadata_path = os.path.join(save_path, 'metadata.txt')
    with open(metadata_path, 'w') as f:
        for key, val in metadata.items():
            f.write(f"{key}: {val}\n")
    print(f"Saved metadata -> {metadata_path}")

    print("\n=== Data Summary ===")
    print(f"Training samples (sol): {len(dom_sol)}")
    print(f"Parameter samples (par): {len(dom_par)}")
    print(f"Test samples: {len(dom_test)}")
    print(f"PDE collocation points: {len(dom_pde)}")
    print(f"Boundary points: {len(dom_bnd)}")
    print(f"Mean IV: {IV.mean():.4f}")

    return output


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Fetch and preprocess market data for BPINNs volatility calibration"
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["yfinance", "csv", "tushare"],
        default="tushare",
        help="Data source: yfinance (SPY), tushare (INE crude oil options), or csv (file)"
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default="SPY",
        help="Stock ticker for yfinance (default: SPY)"
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        default=None,
        help="Path to CSV file (required if source=csv)"
    )
    parser.add_argument(
        "--trade_date",
        type=str,
        default="20251231",
        help="Trade date for tushare (YYYYMMDD), default: 20251231"
    )
    parser.add_argument(
        "--tushare_token",
        type=str,
        default=None,
        help="Tushare API token (optional, has default)"
    )
    parser.add_argument(
        "--problem",
        type=str,
        choices=["inverse", "american_forward", "both"],
        default="both",
        help="Problem type: 'inverse', 'american_forward', or 'both' (default: both)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for .npy files (default depends on --problem)"
    )
    parser.add_argument(
        "--r",
        type=float,
        default=0.03,
        help="Risk-free rate (default: 0.03 for China)"
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=5,
        help="Max retry attempts for rate-limited requests (default: 5)"
    )
    parser.add_argument(
        "--n_days",
        type=int,
        default=30,
        help="Number of trading days to fetch for tushare (default: 30)"
    )

    args = parser.parse_args()

    # Fetch data
    if args.source == "yfinance":
        print(f"Fetching option data for {args.ticker} from Yahoo Finance...")
        print("(This may take a moment due to rate limiting...)\n")
        data = fetch_from_yfinance(args.ticker, max_retries=args.max_retries)
    elif args.source == "tushare":
        print("从 tushare 获取 INE 原油期权数据...")
        data = fetch_from_tushare(token=args.tushare_token,
                                  trade_date=args.trade_date,
                                  n_days=args.n_days,
                                  max_retries=args.max_retries)
    else:  # csv
        if args.csv_path is None:
            raise ValueError("--csv_path is required when source=csv")
        print(f"Loading option data from {args.csv_path}...")
        data = load_from_csv(args.csv_path)

    # Preprocess and save
    if args.problem == "american_forward":
        output_dir = args.output_dir if args.output_dir else AMERICAN_DATA_DIR
        preprocess_american_forward(data, output_dir, args.r)
        print(f"\nData saved to: {output_dir}")
    elif args.problem == "both":
        # Generate data for both forward and inverse problems
        inv_dir = args.output_dir if args.output_dir else DATA_DIR
        fwd_dir = AMERICAN_DATA_DIR
        print("\n===== 生成反问题数据（波动率校准） =====")
        preprocess_data(data, inv_dir, args.r)
        print(f"反问题数据保存至: {inv_dir}")
        print("\n===== 生成正问题数据（美式期权定价） =====")
        preprocess_american_forward(data, fwd_dir, args.r)
        print(f"正问题数据保存至: {fwd_dir}")
    else:  # inverse (volatility calibration)
        output_dir = args.output_dir if args.output_dir else DATA_DIR
        preprocess_data(data, output_dir, args.r)
        print(f"\nData saved to: {output_dir}")

    print("You can now run training with: python src/main.py")


# ---------------------------------------------------------------------------
# American Option Forward Problem: data preprocessing
# ---------------------------------------------------------------------------

def _generate_american_boundary(n_points, moneyness_range, t_range, r, T_max):
    """
    Boundary conditions for American call option (moneyness formulation, K=1).

    Three boundaries:
      1. t = T_max (maturity)  : V = max(m - 1, 0)        [call payoff]
      2. m = m_min (deep OTM)  : V = 0
      3. m = m_max (deep ITM)  : V ≈ m - exp(-r*(T_max-t)) [intrinsic, always exercise]
    """
    n_each = n_points // 3
    m_min, m_max = moneyness_range
    t_lo,  t_hi  = t_range

    # --- Boundary 1: maturity ---
    m1 = np.linspace(m_min, m_max, n_each)
    t1 = np.full(n_each, T_max)
    v1 = np.maximum(m1 - 1.0, 0.0)

    # --- Boundary 2: deep OTM call (m = m_min) ---
    m2 = np.full(n_each, m_min)
    t2 = np.linspace(t_lo, t_hi, n_each)
    v2 = np.zeros(n_each)

    # --- Boundary 3: deep ITM call (m = m_max) ---
    m3 = np.full(n_each, m_max)
    t3 = np.linspace(t_lo, t_hi, n_each)
    v3 = m3 - np.exp(-r * (T_max - t3))   # continuous exercise lower bound

    dom_bnd = np.column_stack([np.concatenate([m1, m2, m3]),
                               np.concatenate([t1, t2, t3])])
    sol_bnd = np.concatenate([v1, v2, v3]).reshape(-1, 1)
    return dom_bnd, sol_bnd


def preprocess_american_forward(data, save_path=None, r=0.03):
    """
    Preprocess market option data for the American call forward problem and
    save as .npy files for BPINNs.

    Differences from preprocess_data() (inverse problem):
      - par_train / par_test store the CONSTANT mean IV (σ is known in forward problem)
      - Boundary conditions use the American call payoff
      - Saved to BlackScholesAmerican/BlackScholes_AmericanCall_Real/

    Processing steps:
      1. Normalise S → moneyness (S/K),  V → V/K
      2. Convert tau → t = T_max - tau
      3. Split 60% train / 20% test-sol / 20% test-par
      4. Generate Sobol PDE collocation points
      5. Generate boundary conditions
      6. Save all arrays + metadata

    Args:
        data    : dict with keys S, tau, K, V, IV, moneyness
        save_path: directory for .npy output (default: AMERICAN_DATA_DIR)
        r       : risk-free rate

    Returns:
        dict of all saved arrays, plus 'mean_IV' and 'T_max'
    """
    if save_path is None:
        save_path = AMERICAN_DATA_DIR
    os.makedirs(save_path, exist_ok=True)

    moneyness = data['moneyness']
    tau       = data['tau']
    K         = data['K']
    V         = data['V']
    IV        = data['IV']

    # --- 1. Normalise option price by strike ---
    V_norm = V / K

    # --- 2. Convert tau → calendar time t (t=T_max at maturity) ---
    T_max = float(tau.max() * 1.1)
    t     = T_max - tau

    # --- 3. Train / test split ---
    dom      = np.column_stack([moneyness, t])   # (N, 2)
    sol      = V_norm.reshape(-1, 1)              # (N, 1)
    mean_IV  = float(IV.mean())

    n        = len(moneyness)
    idx      = np.random.permutation(n)
    n_train  = int(0.6 * n)
    n_param  = int(0.2 * n)

    train_idx = idx[:n_train]
    param_idx = idx[n_train:n_train + n_param]
    test_idx  = idx[n_train + n_param:]

    dom_sol   = dom[train_idx]
    sol_train = sol[train_idx]

    # par_train: constant mean IV (σ known), just for normalisation housekeeping
    dom_par   = dom[param_idx]
    par_train = np.full((len(param_idx), 1), mean_IV, dtype=np.float32)

    dom_test  = dom[test_idx]
    sol_test  = sol[test_idx]
    par_test  = np.full((len(test_idx),  1), mean_IV, dtype=np.float32)

    # --- 4. Sobol PDE collocation points ---
    m_range = (0.85, 1.15)
    t_range = (0.0,  T_max)
    dom_pde = generate_pde_collocation(256, m_range, t_range)

    # --- 5. Boundary conditions (American call) ---
    dom_bnd, sol_bnd = _generate_american_boundary(
        n_points=48, moneyness_range=m_range, t_range=t_range, r=r, T_max=T_max)

    # --- 6. Save ---
    output = {
        'dom_sol':   dom_sol,
        'sol_train': sol_train,
        'dom_par':   dom_par,
        'par_train': par_train,
        'dom_test':  dom_test,
        'sol_test':  sol_test,
        'par_test':  par_test,
        'dom_pde':   dom_pde,
        'dom_bnd':   dom_bnd,
        'sol_bnd':   sol_bnd,
    }
    for name, arr in output.items():
        np.save(os.path.join(save_path, f"{name}.npy"), arr)
        print(f"Saved {name}: {arr.shape} → {os.path.join(save_path, name+'.npy')}")

    metadata = {
        'n_samples':   n,
        'n_train':     len(train_idx),
        'n_param':     len(param_idx),
        'n_test':      len(test_idx),
        'mean_IV':     mean_IV,
        'std_IV':      float(IV.std()),
        'T_max':       T_max,
        'r':           r,
        'moneyness_range': m_range,
        't_range':     t_range,
    }
    with open(os.path.join(save_path, 'metadata.txt'), 'w') as f:
        for k, v in metadata.items():
            f.write(f"{k}: {v}\n")

    print(f"\n=== American Forward Data Summary ===")
    print(f"Training samples : {len(dom_sol)}")
    print(f"Test samples     : {len(dom_test)}")
    print(f"PDE points       : {len(dom_pde)}")
    print(f"Boundary points  : {len(dom_bnd)}")
    print(f"Mean IV (σ)      : {mean_IV:.4f}")
    print(f"T_max            : {T_max:.4f}")

    output['mean_IV'] = mean_IV
    output['T_max']   = T_max
    return output


if __name__ == "__main__":
    main()
