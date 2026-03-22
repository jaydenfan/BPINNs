from ..template import (BlackScholes1D_Forward, BlackScholes1D_Inverse, BlackScholes1D_AmericanForward,
                        BlackScholes2D_AmericanForward, BlackScholes2D_AmericanInverse)
from dataclasses import dataclass
import numpy as np
from scipy.stats import norm
import os

def black_scholes_call(S, t, K, T, r, sigma):
    """
    Analytical solution for European call option price

    Args:
        S: asset price
        t: current time
        K: strike price
        T: maturity time
        r: risk-free rate
        sigma: volatility

    Returns:
        V: call option price
    """
    tau = T - t  # time to maturity

    # Handle edge cases
    if isinstance(tau, np.ndarray):
        result = np.zeros_like(S)
        # At maturity
        at_maturity = tau <= 1e-10
        result[at_maturity] = np.maximum(S[at_maturity] - K, 0)

        # Before maturity
        valid = ~at_maturity
        if np.any(valid):
            sqrt_tau = np.sqrt(tau[valid])
            d1 = (np.log(S[valid] / K) + (r + 0.5 * sigma**2) * tau[valid]) / (sigma * sqrt_tau)
            d2 = d1 - sigma * sqrt_tau
            result[valid] = S[valid] * norm.cdf(d1) - K * np.exp(-r * tau[valid]) * norm.cdf(d2)
        return result
    else:
        if tau <= 1e-10:
            return max(S - K, 0)
        sqrt_tau = np.sqrt(tau)
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
        d2 = d1 - sigma * sqrt_tau
        return S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)


def black_scholes_put(S, t, K, T, r, sigma):
    """
    Analytical solution for European put option price using put-call parity
    """
    call_price = black_scholes_call(S, t, K, T, r, sigma)
    tau = T - t
    return call_price - S + K * np.exp(-r * tau)


@dataclass
class BlackScholes_EuroCall(BlackScholes1D_Forward):
    """
    European Call Option - Forward Problem

    Domain:
    - S ∈ [0.5*K, 2*K] (asset price around strike)
    - t ∈ [0, T] (time from 0 to maturity)

    Boundary conditions:
    - V(0, t) = 0 (zero asset price → zero call value)
    - V(S, T) = max(S - K, 0) (payoff at maturity)
    - V(S_max, t) ≈ S_max - K*exp(-r*(T-t)) (deep ITM approximation)
    """
    name = "BlackScholes_EuroCall"
    physics = {
        "sigma": 0.2,   # 20% annual volatility
        "r": 0.05,      # 5% risk-free rate
        "K": 100.0,     # Strike price
        "T": 1.0        # 1 year maturity
    }
    # Mesh specifications
    mesh = {
        "mesh_type": "sobol",
        "test_res": 64,
        "inner_res": 128,
        "outer_res": 8
    }
    # Domain boundaries: S ∈ [50, 200], t ∈ [0, 1]
    domains = {
        "sol": [[(50., 200.), (0., 1.)]],   # Solution domain
        "par": [[(50., 200.), (0., 1.)]],   # Parameter domain (not used for forward)
        "full": [(50., 200.), (0., 1.)]     # Full domain
    }

    @property
    def values(self):
        sigma = self.physics["sigma"]
        r = self.physics["r"]
        K = self.physics["K"]
        T = self.physics["T"]

        def u_func(x):
            """Option price V(S, t)"""
            S, t = x[0], x[1]
            V = black_scholes_call(S, t, K, T, r, sigma)
            return [V]

        def f_func(x):
            """Parameter field (returns sigma for normalization, though not used in forward problem)"""
            S = x[0]
            return [np.full_like(S, sigma)]

        return {"u": u_func, "f": f_func}


@dataclass
class BlackScholes_EuroCall_Sparse(BlackScholes1D_Forward):
    """
    European Call Option - Forward Problem with sparse data

    Same as BlackScholes_EuroCall but with limited observations
    to test the data efficiency of BPINNs
    """
    name = "BlackScholes_EuroCall_Sparse"
    physics = {
        "sigma": 0.3,   # 30% volatility (higher uncertainty)
        "r": 0.03,      # 3% risk-free rate
        "K": 100.0,
        "T": 0.5        # 6 months maturity
    }
    mesh = {
        "mesh_type": "sobol",
        "test_res": 64,
        "inner_res": 32,
        "outer_res": 4
    }
    domains = {
        "sol": [[(60., 150.), (0., 0.5)]],
        "par": [[(60., 150.), (0., 0.5)]],
        "full": [(60., 150.), (0., 0.5)]
    }

    @property
    def values(self):
        sigma = self.physics["sigma"]
        r = self.physics["r"]
        K = self.physics["K"]
        T = self.physics["T"]

        def u_func(x):
            S, t = x[0], x[1]
            V = black_scholes_call(S, t, K, T, r, sigma)
            return [V]

        def f_func(x):
            """Parameter field (returns sigma for normalization, though not used in forward problem)"""
            S = x[0]
            return [np.full_like(S, sigma)]

        return {"u": u_func, "f": f_func}


@dataclass
class BlackScholes_VolCalib(BlackScholes1D_Inverse):
    """
    Volatility Calibration - Inverse Problem

    Given observed option prices, infer the volatility parameter.
    This is the classic volatility calibration problem in finance.

    In this setup:
    - Solution (V): observed option prices
    - Parameter field (σ): unknown volatility to be inferred

    The network learns both V and σ such that:
    1. V matches observed prices (data_u loss)
    2. The PDE is satisfied (pde loss)
    3. σ has a reasonable prior (prior loss)
    """
    name = "BlackScholes_VolCalib"
    physics = {
        "sigma": 0.25,  # True volatility (to be inferred)
        "r": 0.05,
        "K": 100.0,
        "T": 1.0
    }
    mesh = {
        "mesh_type": "sobol",
        "test_res": 64,
        "inner_res": 128,
        "outer_res": 4
    }
    domains = {
        "sol": [[(70., 130.), (0., 1.)]],   # Narrower S range for stability
        "par": [[(70., 130.), (0., 1.)]],
        "full": [(70., 130.), (0., 1.)]
    }

    @property
    def values(self):
        sigma_true = self.physics["sigma"]
        r = self.physics["r"]
        K = self.physics["K"]
        T = self.physics["T"]

        def u_func(x):
            """Option price (generated with true sigma)"""
            S, t = x[0], x[1]
            V = black_scholes_call(S, t, K, T, r, sigma_true)
            return [V]

        def f_func(x):
            """True volatility field with small spatial variation to avoid zero std"""
            S = x[0]
            # Add S-dependent perturbation so std is meaningful for normalization
            return [np.full_like(S, sigma_true) + 0.01 * (S / 100.0 - 1.0)]

        return {"u": u_func, "f": f_func}


@dataclass
class BlackScholes_LocalVol(BlackScholes1D_Inverse):
    """
    Local Volatility Calibration - Inverse Problem

    Infer a non-constant (local) volatility surface σ(S, t)
    from option prices across multiple strikes and maturities.

    This models the volatility smile/skew observed in real markets.

    The local volatility is modeled as:
    σ(S, t) = σ_0 * (1 + α * (S/K - 1)² + β * (T - t))

    where α creates the smile and β creates term structure.
    """
    name = "BlackScholes_LocalVol"
    physics = {
        "sigma": 0.2,   # Base volatility
        "r": 0.05,
        "K": 100.0,
        "T": 1.0,
        "alpha": 0.5,   # Smile parameter
        "beta": 0.1     # Term structure parameter
    }
    mesh = {
        "mesh_type": "sobol",
        "test_res": 64,
        "inner_res": 48,
        "outer_res": 6
    }
    domains = {
        "sol": [[(60., 140.), (0., 1.)]],
        "par": [[(60., 140.), (0., 1.)]],
        "full": [(60., 140.), (0., 1.)]
    }

    @property
    def values(self):
        sigma_0 = self.physics["sigma"]
        r = self.physics["r"]
        K = self.physics["K"]
        T = self.physics["T"]
        alpha = self.physics.get("alpha", 0.5)
        beta = self.physics.get("beta", 0.1)

        def local_vol(S, t):
            """Local volatility surface with smile and term structure"""
            moneyness = S / K - 1
            return sigma_0 * (1 + alpha * moneyness**2 + beta * (T - t))

        def u_func(x):
            """Option price (approximated with local vol at that point)"""
            S, t = x[0], x[1]
            sigma_local = local_vol(S, t)
            V = black_scholes_call(S, t, K, T, r, sigma_local)
            return [V]

        def f_func(x):
            """True local volatility field"""
            S, t = x[0], x[1]
            return [local_vol(S, t)]

        return {"u": u_func, "f": f_func}


# ---------------------------------------------------------------------------
# Helper: read sigma and T_max from pre-generated market metadata
# ---------------------------------------------------------------------------

def _read_american_meta(key, default):
    """
    Read a scalar value from BlackScholes_AmericanCall_Real/metadata.txt.
    Returns `default` if the file does not exist (data not yet generated).
    """
    meta_path = os.path.join(
        os.path.dirname(__file__), '..', '..', '..', 'data',
        'BlackScholesAmerican', 'BlackScholes_AmericanCall_Real', 'metadata.txt')
    try:
        with open(meta_path) as fh:
            for line in fh:
                if line.startswith(f"{key}:"):
                    return float(line.split(':', 1)[1].strip())
    except FileNotFoundError:
        pass
    return default


# Read once at import time (after data_market.py has run)
_amer_sigma = _read_american_meta('mean_IV', default=0.30)
_amer_T_max = _read_american_meta('T_max',   default=1.10)


def _read_inv_meta(key, default):
    """
    Read a scalar value from BlackScholes_RealMarket/metadata.txt.
    Returns `default` if the file does not exist (data not yet generated).
    """
    meta_path = os.path.join(
        os.path.dirname(__file__), '..', '..', '..', 'data',
        'BlackScholesInv', 'BlackScholes_RealMarket', 'metadata.txt')
    try:
        with open(meta_path) as fh:
            for line in fh:
                if line.startswith(f"{key}:"):
                    return float(line.split(':', 1)[1].strip())
    except FileNotFoundError:
        pass
    return default

_inv_sigma = _read_inv_meta('IV_mean', default=0.20)
_inv_T_max = _read_inv_meta('T_max',   default=1.10)


@dataclass
class BlackScholes_RealMarket(BlackScholes1D_Inverse):
    """
    Real Market Data - Volatility Calibration

    Uses actual option market data for volatility calibration.
    Input is normalized to moneyness (S/K) to avoid numerical issues.

    Domain:
    - moneyness ∈ [0.85, 1.15] (S/K ratio, centered around ATM)
    - t ∈ [0.0, 1.1] (calendar time, t=T at maturity)

    Data is loaded from pre-generated .npy files created by data_market.py.
    data_market.py converts tau to t = T_max - tau internally.
    Set gen_flag=False in config since data comes from market.
    """
    name = "BlackScholes_RealMarket"
    physics = {
        "sigma": _inv_sigma,    # Prior mean for volatility (from metadata)
        "r": 0.03,              # Risk-free rate (China)
        "K": 1.0,               # Normalized (moneyness formulation)
        "T": _inv_T_max,        # T_max from market data
        "option_type": "call",
        "futures_model": True   # Black (1976) PDE: no drift term for futures (INE crude oil)
    }
    mesh = {
        "mesh_type": "sobol",
        "test_res": 64,
        "inner_res": 128,
        "outer_res": 8
    }
    # Domain: (moneyness, calendar time t)
    domains = {
        "sol": [[(0.85, 1.15), (0.0, _inv_T_max)]],
        "par": [[(0.85, 1.15), (0.0, _inv_T_max)]],
        "full": [(0.85, 1.15), (0.0, _inv_T_max)]
    }

    @property
    def values(self):
        """
        Fallback analytical functions (used only if gen_flag=True).
        For real market data, set gen_flag=False and use pre-generated .npy files.
        """
        sigma = self.physics["sigma"]
        r = self.physics["r"]
        K = self.physics["K"]  # K=1 in moneyness formulation
        T = self.physics["T"]

        def u_func(x):
            """Option price in moneyness formulation: V(m, t)"""
            m, t = x[0], x[1]
            V = black_scholes_call(m, t, K, T, r, sigma)
            return [V]

        def f_func(x):
            """Volatility field (constant prior for fallback)"""
            m = x[0]
            return [np.full_like(m, sigma)]

        return {"u": u_func, "f": f_func}


# ---------------------------------------------------------------------------
# Helper: CRR binomial tree for American option pricing
# ---------------------------------------------------------------------------

def _crr_american(S, K, tau, r, sigma, option_type="put", N=150):
    """
    Price a single American option via the CRR binomial tree.

    Args:
        S          : spot price (or moneyness when K=1)
        K          : strike price (1.0 in moneyness formulation)
        tau        : time to maturity (years), tau = T - t
        r          : risk-free rate
        sigma      : volatility
        option_type: "put" or "call"
        N          : number of time steps

    Returns:
        Scalar option price.
    """
    if tau <= 1e-10:
        if option_type == "put":
            return float(max(K - S, 0.0))
        return float(max(S - K, 0.0))

    dt   = tau / N
    u    = np.exp(sigma * np.sqrt(dt))
    d    = 1.0 / u
    p    = (np.exp(r * dt) - d) / (u - d)
    disc = np.exp(-r * dt)

    # Terminal asset prices at each node
    j  = np.arange(N + 1, dtype=np.float64)
    ST = S * (d ** (N - j)) * (u ** j)

    # Terminal payoffs
    if option_type == "put":
        V = np.maximum(K - ST, 0.0)
    else:
        V = np.maximum(ST - K, 0.0)

    # Backward induction with early exercise
    for i in range(N - 1, -1, -1):
        j_i  = np.arange(i + 1, dtype=np.float64)
        S_ij = S * (d ** (i - j_i)) * (u ** j_i)
        V    = disc * (p * V[1:i + 2] + (1.0 - p) * V[0:i + 1])
        if option_type == "put":
            V = np.maximum(V, np.maximum(K - S_ij, 0.0))
        else:
            V = np.maximum(V, np.maximum(S_ij - K, 0.0))

    return float(V[0])


def _crr_american_grid(m_arr, t_arr, K, T, r, sigma, option_type="put", N=150):
    """
    Vectorised wrapper: compute American option price for arrays of
    moneyness m and calendar time t.

    t is calendar time (t=T at maturity).  Remaining time = T - t.
    """
    m_flat   = np.asarray(m_arr, dtype=np.float64).ravel()
    t_flat   = np.asarray(t_arr, dtype=np.float64).ravel()
    tau_flat = T - t_flat          # remaining time to maturity
    prices   = np.empty(len(m_flat), dtype=np.float64)

    for i, (m_i, tau_i) in enumerate(zip(m_flat, tau_flat)):
        prices[i] = _crr_american(m_i, K, tau_i, r, sigma, option_type, N)

    return prices.reshape(np.asarray(m_arr).shape)


# ---------------------------------------------------------------------------
# American Put – Forward Problem Configuration
# ---------------------------------------------------------------------------

@dataclass
class BlackScholes_AmericanPut(BlackScholes1D_AmericanForward):
    """
    American Put Option – Forward Problem

    Given KNOWN volatility σ = 0.30 and interest rate r = 0.05, solve for
    the option price V(m, t) that satisfies the Black-Scholes free-boundary
    PDE (LCP formulation):

        ∂V/∂t + 0.5 σ² m² ∂²V/∂m² + r m ∂V/∂m − r V ≤ 0
        V(m, t) ≥ max(1 − m, 0)
        (LV) · (V − payoff) = 0

    Here m = S/K is moneyness (K = 1 in this formulation).

    Training data is generated from the CRR binomial tree, which provides
    the reference American put price at arbitrary (m, t) points.

    Hard constraint (PhysNN output transform):
        V_norm = payoff_norm(m) + softplus(ũ(m, t))
    enforces V ≥ payoff analytically.

    Soft complementarity penalty (LossNN 'complementarity' key):
        penalty = LV_norm · (V_norm − payoff_norm)  →  0

    Domain:
        m ∈ [0.70, 1.30]   (moneyness, K = 1)
        t ∈ [0.0,  1.0]    (calendar time; t = T = 1.0 at maturity)
    """
    name    = "BlackScholes_AmericanPut"
    physics = {
        "sigma":       0.30,   # known volatility (30 %)
        "r":           0.05,   # risk-free rate (5 %)
        "K":           1.0,    # strike = 1 (moneyness formulation)
        "T":           1.0,    # maturity (1 year)
        "option_type": "put"
    }
    mesh = {
        "mesh_type": "sobol",
        "test_res":   64,
        "inner_res": 128,
        "outer_res":   8
    }
    # Domain: (moneyness, calendar time t)
    domains = {
        "sol": [[(0.70, 1.30), (0.0, 1.0)]],
        "par": [[(0.70, 1.30), (0.0, 1.0)]],   # not used (n_out_par=0)
        "full":  [(0.70, 1.30), (0.0, 1.0)]
    }

    @property
    def values(self):
        sigma       = self.physics["sigma"]
        r           = self.physics["r"]
        K           = self.physics["K"]
        T           = self.physics["T"]
        option_type = self.physics["option_type"]

        def u_func(x):
            """
            American put price V(m, t) from CRR binomial tree.
            x[0] = moneyness array, x[1] = calendar-time array.
            """
            m, t = np.asarray(x[0]), np.asarray(x[1])
            V = _crr_american_grid(m, t, K, T, r, sigma, option_type)
            return [V]

        def f_func(x):
            """
            Constant volatility field (used only for normalization statistics;
            not fitted during training since n_out_par = 0).
            """
            m = np.asarray(x[0])
            return [np.full_like(m, sigma, dtype=np.float64)]

        return {"u": u_func, "f": f_func}


# ---------------------------------------------------------------------------
# American Call Forward Problem – Real Market Data Configuration
# ---------------------------------------------------------------------------

@dataclass
class BlackScholes_AmericanCall_Real(BlackScholes1D_AmericanForward):
    """
    American Call Option – Forward Problem with real INE crude oil option data.

    The network solves the Black-Scholes free-boundary problem:
        ∂V/∂t + 0.5σ²m²∂²V/∂m² + rm∂V/∂m - rV ≤ 0
        V(m,t) ≥ max(m - 1, 0)
        LV · (V - payoff) = 0

    using the mean implied volatility from the INE market as the KNOWN σ.
    Training targets are real option prices (normalised by strike).

    Data must be generated first:
        python src/data_market.py --source tushare --problem american_forward

    σ and T_max are read from data/BlackScholesAmerican/
        BlackScholes_AmericanCall_Real/metadata.txt at import time.
    """
    name    = "BlackScholes_AmericanCall_Real"
    physics = {
        "sigma":        _amer_sigma,   # mean IV from market (read from metadata)
        "r":            0.03,          # China risk-free rate
        "K":            1.0,           # moneyness formulation
        "T":            _amer_T_max,   # T_max from market data
        "option_type":  "call",
        "futures_model": True          # Black (1976) PDE: no drift term for futures
    }
    mesh = {
        "mesh_type": "sobol",
        "test_res":   64,
        "inner_res": 128,
        "outer_res":   8
    }
    domains = {
        "sol": [[(0.85, 1.15), (0.0, _amer_T_max)]],
        "par": [[(0.85, 1.15), (0.0, _amer_T_max)]],
        "full":  [(0.85, 1.15), (0.0, _amer_T_max)]
    }

    @property
    def values(self):
        """
        Fallback analytical values (only used if gen_flag=True).
        For real market data keep gen_flag=False in the config JSON.
        """
        sigma = self.physics["sigma"]
        r     = self.physics["r"]
        K     = self.physics["K"]
        T     = self.physics["T"]

        def u_func(x):
            m, t = np.asarray(x[0]), np.asarray(x[1])
            return [black_scholes_call(m, t, K, T, r, sigma)]

        def f_func(x):
            m = np.asarray(x[0])
            return [np.full_like(m, sigma, dtype=np.float64)]

        return {"u": u_func, "f": f_func}


# ---------------------------------------------------------------------------
# Two-Asset American Option – Monte Carlo reference solver
# ---------------------------------------------------------------------------

def _mc_two_asset_american(S1, S2, K, T, t, r, sigma1, sigma2, rho,
                            option_type="put", n_paths=50000, n_steps=50, seed=42):
    """
    Price a two-asset basket American option via Longstaff-Schwartz LSM.

    Basket: A = (S1 + S2) / 2
    Payoff: put  -> max(K - A, 0)
            call -> max(A - K, 0)

    Args:
        S1, S2     : scalar spot prices
        K          : strike
        T          : maturity
        t          : current calendar time (tau = T - t)
        r          : risk-free rate
        sigma1/2   : volatilities
        rho        : correlation
        option_type: "put" or "call"
        n_paths    : number of MC paths
        n_steps    : number of exercise dates

    Returns:
        Scalar option price.
    """
    tau = T - t
    if tau <= 1e-10:
        A = (S1 + S2) / 2.0
        if option_type == "put":
            return float(max(K - A, 0.0))
        return float(max(A - K, 0.0))

    rng  = np.random.default_rng(seed)
    dt   = tau / n_steps
    disc = np.exp(-r * dt)

    # Cholesky decomposition for correlated BMs
    cov  = np.array([[1.0, rho], [rho, 1.0]])
    L    = np.linalg.cholesky(cov)

    # Simulate paths  (n_steps, n_paths, 2)
    dW = rng.standard_normal((n_steps, n_paths, 2)) @ L.T  # correlated increments
    drift1 = (r - 0.5 * sigma1**2) * dt
    drift2 = (r - 0.5 * sigma2**2) * dt
    vol1   = sigma1 * np.sqrt(dt)
    vol2   = sigma2 * np.sqrt(dt)

    path1 = np.empty((n_steps + 1, n_paths))
    path2 = np.empty((n_steps + 1, n_paths))
    path1[0] = S1
    path2[0] = S2
    for i in range(n_steps):
        path1[i + 1] = path1[i] * np.exp(drift1 + vol1 * dW[i, :, 0])
        path2[i + 1] = path2[i] * np.exp(drift2 + vol2 * dW[i, :, 1])

    basket = (path1 + path2) / 2.0   # (n_steps+1, n_paths)

    if option_type == "put":
        payoff = np.maximum(K - basket, 0.0)
    else:
        payoff = np.maximum(basket - K, 0.0)

    # LSM backward induction
    cash_flow = payoff[-1].copy()                           # terminal payoff

    for step in range(n_steps - 1, 0, -1):
        cash_flow *= disc                                   # discount one step
        itm = payoff[step] > 0                             # in-the-money mask
        if itm.sum() < 10:
            continue
        # Basis functions: [1, A, A², S1, S2]
        A_itm = basket[step, itm]
        X = np.column_stack([
            np.ones(itm.sum()),
            A_itm,
            A_itm**2,
            path1[step, itm],
            path2[step, itm]
        ])
        y     = cash_flow[itm]
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        cv    = X @ coef                                   # continuation value
        ex    = payoff[step, itm] > cv                    # exercise decision
        cash_flow[itm] = np.where(ex, payoff[step, itm], cash_flow[itm])

    return float(np.mean(cash_flow) * disc)  # discount back one step (step 0 already discounted)


def _mc_two_asset_grid(S1_arr, S2_arr, t_arr, K, T, r, sigma1, sigma2, rho,
                       option_type="put", n_paths=20000, n_steps=40, base_seed=42):
    """
    Vectorised wrapper: compute prices for arrays of (S1, S2, t).
    Uses a different random seed per point to avoid correlation artefacts.
    """
    S1_flat = np.asarray(S1_arr, dtype=np.float64).ravel()
    S2_flat = np.asarray(S2_arr, dtype=np.float64).ravel()
    t_flat  = np.asarray(t_arr,  dtype=np.float64).ravel()
    prices  = np.empty(len(S1_flat), dtype=np.float64)

    for i, (s1, s2, t) in enumerate(zip(S1_flat, S2_flat, t_flat)):
        prices[i] = _mc_two_asset_american(
            s1, s2, K, T, t, r, sigma1, sigma2, rho,
            option_type=option_type,
            n_paths=n_paths, n_steps=n_steps,
            seed=base_seed + i
        )
    return prices.reshape(np.asarray(S1_arr).shape)


# ---------------------------------------------------------------------------
# Two-Asset American Put – Forward Problem Configuration
# ---------------------------------------------------------------------------

@dataclass
class TwoAsset_AmericanPut(BlackScholes2D_AmericanForward):
    """
    Two-Asset Basket American Put – Forward Problem (simulated data).

    PDE (basket put, equity model):
        ∂V/∂t + ½σ₁²S₁²∂²V/∂S₁² + ½σ₂²S₂²∂²V/∂S₂²
               + ρσ₁σ₂S₁S₂∂²V/∂S₁∂S₂
               + rS₁∂V/∂S₁ + rS₂∂V/∂S₂ - rV ≤ 0
        V(S₁,S₂,t) ≥ max(K - (S₁+S₂)/2, 0)

    Reference prices generated by Longstaff-Schwartz Monte Carlo.
    Training data: reference prices + small Gaussian noise.

    Domain (moneyness formulation, K=1):
        S₁ ∈ [0.70, 1.30],  S₂ ∈ [0.70, 1.30],  t ∈ [0.0, 1.0]
    """
    name    = "TwoAsset_AmericanPut"
    physics = {
        "sigma1":      0.25,   # volatility asset 1
        "sigma2":      0.30,   # volatility asset 2
        "rho":         0.50,   # correlation
        "r":           0.05,   # risk-free rate
        "K":           1.0,    # strike (moneyness formulation)
        "T":           1.0,    # maturity (1 year)
        "option_type": "put"
    }
    mesh = {
        "mesh_type": "sobol",
        "test_res":   16,      # 16³ = 4096 test points
        "inner_res": 512,
        "outer_res":  16
    }
    # Domain: (S1, S2, t)
    domains = {
        "sol": [[(0.70, 1.30), (0.70, 1.30), (0.0, 1.0)]],
        "par": [[(0.70, 1.30), (0.70, 1.30), (0.0, 1.0)]],
        "full":  [(0.70, 1.30), (0.70, 1.30), (0.0, 1.0)]
    }

    @property
    def values(self):
        sigma1      = self.physics["sigma1"]
        sigma2      = self.physics["sigma2"]
        rho         = self.physics["rho"]
        r           = self.physics["r"]
        K           = self.physics["K"]
        T           = self.physics["T"]
        option_type = self.physics["option_type"]

        def u_func(x):
            """
            Two-asset American put price via LSM Monte Carlo.
            x[0]=S1_array, x[1]=S2_array, x[2]=t_array
            """
            S1 = np.asarray(x[0])
            S2 = np.asarray(x[1])
            t  = np.asarray(x[2])
            V  = _mc_two_asset_grid(S1, S2, t, K, T, r, sigma1, sigma2, rho,
                                    option_type=option_type)
            return [V]

        def f_func(x):
            """
            Dummy volatility field for normalisation stats (n_out_par=0, not fitted).
            Returns a single array consistent with the forward-problem convention.
            """
            S1 = np.asarray(x[0])
            return [np.full_like(S1, sigma1, dtype=np.float64)]

        return {"u": u_func, "f": f_func}


# ---------------------------------------------------------------------------
# Two-Asset American Put – Inverse Problem Configuration
# ---------------------------------------------------------------------------

@dataclass
class TwoAsset_AmericanPutInv(BlackScholes2D_AmericanInverse):
    """
    Two-Asset Basket American Put – Inverse Problem (simulated data).

    Given noisy option prices V (generated from known σ₁=0.25, σ₂=0.30),
    recover the volatility surfaces σ₁(S₁,S₂,t) and σ₂(S₁,S₂,t).

    The network outputs [V, σ₁, σ₂]:  n_out_sol=1, n_out_par=2
    ρ = 0.50 and r = 0.05 are treated as known constants.

    True volatilities are spatially uniform constants with small additive noise
    (noise level controlled by uncertainty.par in the JSON config).
    """
    name    = "TwoAsset_AmericanPutInv"
    physics = {
        "sigma1":      0.25,
        "sigma2":      0.30,
        "rho":         0.50,
        "r":           0.05,
        "K":           1.0,
        "T":           1.0,
        "option_type": "put"
    }
    mesh = {
        "mesh_type": "sobol",
        "test_res":   16,
        "inner_res": 512,
        "outer_res":  16
    }
    domains = {
        "sol": [[(0.70, 1.30), (0.70, 1.30), (0.0, 1.0)]],
        "par": [[(0.70, 1.30), (0.70, 1.30), (0.0, 1.0)]],
        "full":  [(0.70, 1.30), (0.70, 1.30), (0.0, 1.0)]
    }

    @property
    def values(self):
        sigma1      = self.physics["sigma1"]
        sigma2      = self.physics["sigma2"]
        rho         = self.physics["rho"]
        r           = self.physics["r"]
        K           = self.physics["K"]
        T           = self.physics["T"]
        option_type = self.physics["option_type"]

        def u_func(x):
            """
            Two-asset American put prices (training targets for V).
            """
            S1 = np.asarray(x[0])
            S2 = np.asarray(x[1])
            t  = np.asarray(x[2])
            V  = _mc_two_asset_grid(S1, S2, t, K, T, r, sigma1, sigma2, rho,
                                    option_type=option_type)
            return [V]

        def f_func(x):
            """
            True volatility fields (σ₁, σ₂) — training targets for the parameter field.
            Small S-dependent spatial variation ensures std > 0 for normalization.
            σ₁(S₁,S₂) ≈ sigma1 + 0.02*(S₁-1),  σ₂(S₁,S₂) ≈ sigma2 + 0.02*(S₂-1)
            """
            S1 = np.asarray(x[0])
            S2 = np.asarray(x[1])
            sig1 = np.full_like(S1, sigma1, dtype=np.float64) + 0.02 * (S1 - 1.0)
            sig2 = np.full_like(S2, sigma2, dtype=np.float64) + 0.02 * (S2 - 1.0)
            return [sig1, sig2]

        return {"u": u_func, "f": f_func}


# ---------------------------------------------------------------------------
# Two-Asset Real Market Data (CSI300 + SSE50)
# ---------------------------------------------------------------------------

@dataclass
class TwoAsset_RealMarket(BlackScholes2D_AmericanForward):
    name    = "TwoAsset_RealMarket"
    physics = {
        "sigma1": 0.1507, "sigma2": 0.1282, "rho": 0.9325,
        "r": 0.015, "K": 1.0, "T": 0.9945, "option_type": "put"
    }
    mesh = {"mesh_type": "sobol", "test_res": 16, "inner_res": 512, "outer_res": 16}
    domains = {
        "sol": [[(0.70, 1.30), (0.70, 1.30), (0.0, 0.9945)]],
        "par": [[(0.70, 1.30), (0.70, 1.30), (0.0, 0.9945)]],
        "full":  [(0.70, 1.30), (0.70, 1.30), (0.0, 0.9945)]
    }
    @property
    def values(self):
        sigma1 = self.physics["sigma1"]
        def u_func(x): return [np.zeros_like(np.asarray(x[0]))]
        def f_func(x): return [np.full_like(np.asarray(x[0]), sigma1, dtype=np.float64)]
        return {"u": u_func, "f": f_func}


@dataclass
class TwoAsset_RealMarketInv(BlackScholes2D_AmericanInverse):
    name    = "TwoAsset_RealMarketInv"
    physics = {
        "sigma1": 0.1507, "sigma2": 0.1282, "rho": 0.9325,
        "r": 0.015, "K": 1.0, "T": 0.9945, "option_type": "put"
    }
    mesh = {"mesh_type": "sobol", "test_res": 16, "inner_res": 512, "outer_res": 16}
    domains = {
        "sol": [[(0.70, 1.30), (0.70, 1.30), (0.0, 0.9945)]],
        "par": [[(0.70, 1.30), (0.70, 1.30), (0.0, 0.9945)]],
        "full":  [(0.70, 1.30), (0.70, 1.30), (0.0, 0.9945)]
    }
    @property
    def values(self):
        sigma1, sigma2 = self.physics["sigma1"], self.physics["sigma2"]
        def u_func(x): return [np.zeros_like(np.asarray(x[0]))]
        def f_func(x):
            S1, S2 = np.asarray(x[0]), np.asarray(x[1])
            return [np.full_like(S1, sigma1) + 0.02*(S1-1), np.full_like(S2, sigma2) + 0.02*(S2-1)]
        return {"u": u_func, "f": f_func}
