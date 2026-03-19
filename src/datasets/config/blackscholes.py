from ..template import BlackScholes1D_Forward, BlackScholes1D_Inverse, BlackScholes1D_AmericanForward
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
        "futures_model": False  # Use standard BS with drift for inverse (stronger PDE constraint)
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
