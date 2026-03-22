"""
data_market_2asset.py

Fetch real market data for two Chinese indices (CSI 300 + SSE 50) from Tushare,
compute realised volatilities and correlation, then generate two-asset basket
American put option training data for BPINNs forward and inverse problems.

Usage:
    python src/data_market_2asset.py
    python src/data_market_2asset.py --problem inverse
    python src/data_market_2asset.py --problem both
"""

import os, sys, time, argparse
import numpy as np
import pandas as pd
from scipy.stats import qmc

# ── Tushare token (same as data_market.py) ─────────────────────────────
DEFAULT_TOKEN = '09fbd3baca1b76119e66f0bd5dbdf49a7dbde34b8d7018aeafeb9413'

# ── Index codes ────────────────────────────────────────────────────────
INDEX_S1 = '000300.SH'   # 沪深300
INDEX_S2 = '000016.SH'   # 上证50


def _retry(fn, max_retries=5, delay=2.0):
    """Call *fn* with exponential back-off on failure."""
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait = delay * (2 ** attempt)
            print(f"  Retry {attempt+1}/{max_retries} after {wait:.0f}s: {e}")
            time.sleep(wait)


# =====================================================================
#  1.  Fetch index daily data from Tushare
# =====================================================================

def fetch_index_data(token, ts_code, start_date, end_date):
    """
    Download daily closing prices for a single index.
    Returns a DataFrame with columns ['trade_date', 'close'], sorted ascending.
    """
    import tushare as ts
    pro = ts.pro_api(token)

    print(f"  Fetching {ts_code} from {start_date} to {end_date} ...")
    df = _retry(lambda: pro.index_daily(
        ts_code=ts_code,
        start_date=start_date,
        end_date=end_date,
        fields='trade_date,close'
    ))
    df['trade_date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
    df = df.sort_values('trade_date').reset_index(drop=True)
    print(f"    Got {len(df)} trading days, close range [{df.close.min():.2f}, {df.close.max():.2f}]")
    return df


def fetch_two_asset_data(token, start_date, end_date):
    """
    Fetch and align daily data for both indices.
    Returns merged DataFrame with columns: trade_date, S1, S2
    """
    df1 = fetch_index_data(token, INDEX_S1, start_date, end_date)
    df2 = fetch_index_data(token, INDEX_S2, start_date, end_date)

    df1 = df1.rename(columns={'close': 'S1'})
    df2 = df2.rename(columns={'close': 'S2'})

    df = pd.merge(df1, df2, on='trade_date', how='inner')
    df = df.sort_values('trade_date').reset_index(drop=True)
    print(f"\n  Aligned: {len(df)} common trading days")
    return df


# =====================================================================
#  2.  Compute realised statistics
# =====================================================================

def compute_statistics(df, window=60):
    """
    Compute annualised realised volatilities and correlation
    from daily log-returns.

    Args:
        df: DataFrame with columns S1, S2
        window: rolling window in trading days (default 60 ≈ 3 months)

    Returns:
        dict with sigma1, sigma2, rho, r and auxiliary arrays
    """
    trading_days_per_year = 252

    ret1 = np.log(df['S1'] / df['S1'].shift(1)).dropna().values
    ret2 = np.log(df['S2'] / df['S2'].shift(1)).dropna().values

    # Annualised volatility (full-sample)
    sigma1 = float(np.std(ret1) * np.sqrt(trading_days_per_year))
    sigma2 = float(np.std(ret2) * np.sqrt(trading_days_per_year))

    # Correlation (full-sample)
    rho = float(np.corrcoef(ret1, ret2)[0, 1])

    # Risk-free rate (China 1-year deposit rate proxy)
    r = 0.015

    # Time span in years
    dates = df['trade_date'].values
    T_years = (dates[-1] - dates[0]) / np.timedelta64(1, 'D') / 365.0

    stats = {
        'sigma1': round(sigma1, 4),
        'sigma2': round(sigma2, 4),
        'rho':    round(rho, 4),
        'r':      r,
        'T':      round(float(T_years), 4),
        'S1_0':   float(df['S1'].iloc[0]),   # initial price
        'S2_0':   float(df['S2'].iloc[0]),
        'S1_T':   float(df['S1'].iloc[-1]),
        'S2_T':   float(df['S2'].iloc[-1]),
    }

    print("\n  === Realised Statistics ===")
    for k, v in stats.items():
        print(f"    {k:10s}: {v}")

    return stats


# =====================================================================
#  3.  Generate option training data
# =====================================================================

def _mc_two_asset_american(S1, S2, K, T, t, r, sigma1, sigma2, rho,
                            option_type="put", n_paths=30000, n_steps=40, seed=42):
    """LSM Monte Carlo for two-asset basket American option (same as config)."""
    tau = T - t
    if tau <= 1e-10:
        A = (S1 + S2) / 2.0
        if option_type == "put":
            return float(max(K - A, 0.0))
        return float(max(A - K, 0.0))

    rng = np.random.default_rng(seed)
    dt = tau / n_steps
    disc = np.exp(-r * dt)

    cov = np.array([[1.0, rho], [rho, 1.0]])
    L = np.linalg.cholesky(cov)

    dW = rng.standard_normal((n_steps, n_paths, 2)) @ L.T
    drift1 = (r - 0.5 * sigma1**2) * dt
    drift2 = (r - 0.5 * sigma2**2) * dt
    vol1 = sigma1 * np.sqrt(dt)
    vol2 = sigma2 * np.sqrt(dt)

    path1 = np.empty((n_steps + 1, n_paths))
    path2 = np.empty((n_steps + 1, n_paths))
    path1[0] = S1
    path2[0] = S2
    for i in range(n_steps):
        path1[i + 1] = path1[i] * np.exp(drift1 + vol1 * dW[i, :, 0])
        path2[i + 1] = path2[i] * np.exp(drift2 + vol2 * dW[i, :, 1])

    basket = (path1 + path2) / 2.0
    if option_type == "put":
        payoff = np.maximum(K - basket, 0.0)
    else:
        payoff = np.maximum(basket - K, 0.0)

    cash_flow = payoff[-1].copy()
    for step in range(n_steps - 1, 0, -1):
        cash_flow *= disc
        itm = payoff[step] > 0
        if itm.sum() < 10:
            continue
        A_itm = basket[step, itm]
        X = np.column_stack([np.ones(itm.sum()), A_itm, A_itm**2,
                             path1[step, itm], path2[step, itm]])
        y = cash_flow[itm]
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        cv = X @ coef
        ex = payoff[step, itm] > cv
        cash_flow[itm] = np.where(ex, payoff[step, itm], cash_flow[itm])

    return float(np.mean(cash_flow) * disc)


def generate_training_data(stats, n_inner=512, n_test=4096, n_bnd=96,
                            option_type='put', noise_sol=0.01, noise_par=0.02):
    """
    Generate basket option prices on a Sobol grid in moneyness space.

    Moneyness: m_i = S_i / S_i(0),  so m=1 is at-the-money.
    Domain: m1 ∈ [0.7, 1.3],  m2 ∈ [0.7, 1.3],  t ∈ [0, T]

    Returns dict of numpy arrays ready to save.
    """
    sigma1, sigma2 = stats['sigma1'], stats['sigma2']
    rho, r, T = stats['rho'], stats['r'], stats['T']
    K = 1.0   # moneyness formulation

    print(f"\n  Generating basket {option_type} option prices (LSM MC)...")
    print(f"    Domain: m1,m2 ∈ [0.7, 1.3], t ∈ [0, {T:.3f}]")
    print(f"    sigma1={sigma1}, sigma2={sigma2}, rho={rho}, r={r}")

    # ── Sobol grids ──────────────────────────────────────────────────
    def sobol_grid(n, dim=3):
        sampler = qmc.Sobol(d=dim, scramble=True, seed=42)
        pts = sampler.random(n)
        # Scale: dim0,1 → [0.7, 1.3],  dim2 → [0, T]
        pts[:, 0] = pts[:, 0] * 0.6 + 0.7   # m1
        pts[:, 1] = pts[:, 1] * 0.6 + 0.7   # m2
        pts[:, 2] = pts[:, 2] * T            # t
        return pts.astype(np.float64)

    dom_inner = sobol_grid(n_inner)
    dom_test  = sobol_grid(n_test)

    # ── Boundary points (t ≈ T, maturity boundary) ───────────────────
    sampler_bnd = qmc.Sobol(d=2, scramble=True, seed=123)
    pts_bnd = sampler_bnd.random(n_bnd)
    pts_bnd[:, 0] = pts_bnd[:, 0] * 0.6 + 0.7
    pts_bnd[:, 1] = pts_bnd[:, 1] * 0.6 + 0.7
    t_bnd = np.full((n_bnd, 1), T)   # at maturity
    dom_bnd = np.hstack([pts_bnd, t_bnd]).astype(np.float64)
    # Payoff at maturity
    basket_bnd = (dom_bnd[:, 0] + dom_bnd[:, 1]) / 2.0
    if option_type == 'put':
        sol_bnd = np.maximum(K - basket_bnd, 0.0).reshape(-1, 1)
    else:
        sol_bnd = np.maximum(basket_bnd - K, 0.0).reshape(-1, 1)

    # ── Price options (slow: ~1 min per 512 points) ──────────────────
    def price_grid(dom, label):
        n = len(dom)
        prices = np.empty(n)
        print(f"    Pricing {label} ({n} points) ...", end='', flush=True)
        for i in range(n):
            prices[i] = _mc_two_asset_american(
                dom[i, 0], dom[i, 1], K, T, dom[i, 2],
                r, sigma1, sigma2, rho,
                option_type=option_type,
                n_paths=20000, n_steps=40,
                seed=42 + i
            )
            if (i + 1) % 100 == 0:
                print(f" {i+1}", end='', flush=True)
        print(f" done.")
        return prices.reshape(-1, 1)

    sol_inner = price_grid(dom_inner, 'inner')
    sol_test  = price_grid(dom_test,  'test')

    # ── Parameter field (σ₁, σ₂ with small spatial variation) ────────
    def make_par(dom):
        m1, m2 = dom[:, 0], dom[:, 1]
        sig1 = np.full_like(m1, sigma1) + 0.02 * (m1 - 1.0)
        sig2 = np.full_like(m2, sigma2) + 0.02 * (m2 - 1.0)
        return np.column_stack([sig1, sig2])

    par_inner = make_par(dom_inner)
    par_test  = make_par(dom_test)

    # ── Add observation noise ────────────────────────────────────────
    rng = np.random.default_rng(42)
    sol_train = sol_inner + rng.normal(0, noise_sol, sol_inner.shape)
    par_train = par_inner + rng.normal(0, noise_par, par_inner.shape)

    # ── PDE collocation points (same as inner domain) ────────────────
    dom_pde = sobol_grid(n_inner)

    data = {
        'dom_sol':   dom_inner,       # (n_inner, 3)
        'sol_train': sol_train.astype(np.float32),  # (n_inner, 1)  with noise
        'dom_par':   dom_inner,       # same domain
        'par_train': par_train.astype(np.float32),  # (n_inner, 2)  with noise
        'dom_pde':   dom_pde,         # (n_inner, 3)
        'dom_bnd':   dom_bnd,         # (n_bnd, 3)
        'sol_bnd':   sol_bnd.astype(np.float32),    # (n_bnd, 1)
        'dom_test':  dom_test,        # (n_test, 3)
        'sol_test':  sol_test.astype(np.float32),   # (n_test, 1)
        'par_test':  par_test.astype(np.float32),   # (n_test, 2)
    }

    return data, stats


# =====================================================================
#  4.  Save to BPINNs data directory
# =====================================================================

def save_data(data, stats, problem_dir, case_name):
    """Save numpy arrays and metadata to BPINNs data directory."""
    out_dir = os.path.join('data', problem_dir, case_name)
    os.makedirs(out_dir, exist_ok=True)

    for name, arr in data.items():
        path = os.path.join(out_dir, f'{name}.npy')
        np.save(path, arr)
        print(f"  Saved {name:12s}: {str(arr.shape):15s} → {path}")

    # Metadata
    meta_path = os.path.join(out_dir, 'metadata.txt')
    with open(meta_path, 'w') as f:
        for k, v in stats.items():
            f.write(f"{k}: {v}\n")
    print(f"  Saved metadata → {meta_path}")


# =====================================================================
#  5.  Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description='Two-asset market data for BPINNs')
    parser.add_argument('--token', default=DEFAULT_TOKEN, help='Tushare API token')
    parser.add_argument('--start', default='20250101', help='Start date (YYYYMMDD)')
    parser.add_argument('--end',   default='20260101', help='End date (YYYYMMDD)')
    parser.add_argument('--problem', default='both', choices=['forward', 'inverse', 'both'],
                        help='Which problem to generate data for')
    parser.add_argument('--n_inner', type=int, default=512, help='Inner grid points')
    parser.add_argument('--n_test',  type=int, default=4096, help='Test grid points')
    parser.add_argument('--option_type', default='put', choices=['put', 'call'])
    args = parser.parse_args()

    print("=" * 70)
    print("  Two-Asset Market Data Generator for BPINNs")
    print("  S1: CSI 300 (沪深300)  |  S2: SSE 50 (上证50)")
    print("=" * 70)

    # Step 1: Fetch market data
    print("\n[Step 1] Fetching index data from Tushare ...")
    df = fetch_two_asset_data(args.token, args.start, args.end)

    # Step 2: Compute statistics
    print("\n[Step 2] Computing realised volatilities and correlation ...")
    stats = compute_statistics(df)

    # Step 3: Generate option prices
    print("\n[Step 3] Generating basket option training data ...")
    data, stats = generate_training_data(
        stats,
        n_inner=args.n_inner,
        n_test=args.n_test,
        option_type=args.option_type
    )

    # Step 4: Save
    print("\n[Step 4] Saving data ...")

    if args.problem in ('forward', 'both'):
        save_data(data, stats, 'TwoAssetAmerican', 'TwoAsset_RealMarket')
        print(f"\n  Forward problem data saved.")

    if args.problem in ('inverse', 'both'):
        save_data(data, stats, 'TwoAssetAmericanInv', 'TwoAsset_RealMarketInv')
        print(f"\n  Inverse problem data saved.")

    # Print summary
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  Assets:       CSI 300 ({INDEX_S1}) + SSE 50 ({INDEX_S2})")
    print(f"  Period:       {args.start} ~ {args.end}")
    print(f"  Trading days: {len(df)}")
    print(f"  σ₁ (CSI300):  {stats['sigma1']}")
    print(f"  σ₂ (SSE50):   {stats['sigma2']}")
    print(f"  ρ:            {stats['rho']}")
    print(f"  r:            {stats['r']}")
    print(f"  T (years):    {stats['T']}")
    print(f"  Option:       Basket {args.option_type}")
    print(f"  Train points: {args.n_inner}")
    print(f"  Test  points: {args.n_test}")
    print("=" * 70)

    # Print JSON config snippet for user
    print(f"""
  Suggested physics config for JSON:
  "physics": {{
      "sigma1": {stats['sigma1']},
      "sigma2": {stats['sigma2']},
      "rho":    {stats['rho']},
      "r":      {stats['r']},
      "K":      1.0,
      "T":      {stats['T']},
      "option_type": "{args.option_type}"
  }}
""")


if __name__ == '__main__':
    main()
