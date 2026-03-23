from .template import Data_Config
from dataclasses import dataclass

@dataclass
class BlackScholes(Data_Config):
    """
    Base template for Black-Scholes equation problems

    The Black-Scholes PDE:
    ∂V/∂t + 0.5*σ²*S²*∂²V/∂S² + r*S*∂V/∂S - r*V = 0

    Physics parameters:
    - sigma: volatility
    - r: risk-free interest rate
    - K: strike price (for analytical solution)
    - T: maturity time
    """
    pde = "blackscholes"
    physics = {
        "sigma": float,
        "r": float,
        "K": float,
        "T": float
    }


@dataclass
class BlackScholes1D_Forward(BlackScholes):
    """
    Black-Scholes forward problem template

    Input: (S, t) - asset price and time
    Output: V - option price
    No parameter field (sigma is known)
    """
    problem  = "BlackScholes"
    inv_flag = False
    # Physical domain dimensions
    phys_dom = {
        "n_input":   2,   # S, t
        "n_out_sol": 1,   # V (option price)
        "n_out_par": 0    # No parameter field
    }
    # Computational domain dimensions
    comp_dom = {
        "n_input":   2,
        "n_out_sol": 1,
        "n_out_par": 0
    }


@dataclass
class BlackScholes1D_Inverse(BlackScholes):
    """
    Black-Scholes inverse problem template (volatility calibration)

    Input: (S, t) - asset price and time
    Output: V - option price
    Parameter field: σ(S, t) - local volatility surface
    """
    problem  = "BlackScholesInv"
    inv_flag = True
    # Physical domain dimensions
    phys_dom = {
        "n_input":   2,   # S, t
        "n_out_sol": 1,   # V (option price)
        "n_out_par": 1    # σ (volatility field)
    }
    # Computational domain dimensions
    comp_dom = {
        "n_input":   2,
        "n_out_sol": 1,
        "n_out_par": 1
    }


@dataclass
class BlackScholes1D_AmericanForward(BlackScholes):
    """
    American option forward problem template

    Input:  (S, t) - asset price (or moneyness) and calendar time
    Output: V      - option price (hard-constrained to V >= payoff)
    No parameter field (σ is a known constant)
    """
    problem  = "BlackScholesAmerican"
    inv_flag = False
    # Physical domain dimensions
    phys_dom = {
        "n_input":   2,   # S (moneyness), t
        "n_out_sol": 1,   # V (option price)
        "n_out_par": 0    # no unknown parameter field
    }
    # Computational domain dimensions
    comp_dom = {
        "n_input":   2,
        "n_out_sol": 1,
        "n_out_par": 0
    }


@dataclass
class BlackScholes2D_ExchangeForward(BlackScholes):
    """
    Two-asset American exchange option forward problem template.

    Input:  (S1, S2, t) - two asset prices and calendar time
    Output: V           - exchange option price (hard-constrained V >= payoff)
    No parameter field (σ₁, σ₂ are known constants)
    """
    problem  = "TwoAssetExchange"
    inv_flag = False
    phys_dom = {
        "n_input":   3,   # S1, S2, t
        "n_out_sol": 1,   # V (exchange option price)
        "n_out_par": 0    # no unknown parameter field
    }
    comp_dom = {
        "n_input":   3,
        "n_out_sol": 1,
        "n_out_par": 0
    }


@dataclass
class BlackScholes2D_ExchangeInverse(BlackScholes):
    """
    Two-asset American exchange option inverse problem template.

    Input:  (S1, S2, t) - two asset prices and calendar time
    Output: V           - exchange option price
    Parameter field: (σ₁(S1,S2,t), σ₂(S1,S2,t)) - volatility surfaces
    """
    problem  = "TwoAssetExchangeInv"
    inv_flag = True
    phys_dom = {
        "n_input":   3,   # S1, S2, t
        "n_out_sol": 1,   # V (option price)
        "n_out_par": 2    # σ₁, σ₂ (two volatility fields)
    }
    comp_dom = {
        "n_input":   3,
        "n_out_sol": 1,
        "n_out_par": 2
    }
