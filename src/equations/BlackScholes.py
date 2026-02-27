from .Equation  import Equation
from .Operators import Operators
import tensorflow as tf

class BlackScholes(Equation):
    """
    Black-Scholes PDE constraint implementation

    The Black-Scholes equation for option pricing:
    ∂V/∂t + 0.5*σ²*S²*∂²V/∂S² + r*S*∂V/∂S - r*V = 0

    Where:
    - V(S, t): option price (solution)
    - S: underlying asset price
    - t: time
    - σ (sigma): volatility
    - r: risk-free interest rate

    Input format: inputs[:, 0] = S (asset price), inputs[:, 1] = t (time)
    """

    def __init__(self, par):
        super().__init__(par)
        self.phys_coeff = (par.physics["sigma"], par.physics["r"])

    @property
    def phys_coeff(self):
        return self.phys

    @phys_coeff.setter
    def phys_coeff(self, phys):
        self.phys["sigma"] = phys[0]
        self.phys["r"]     = phys[1]

    @property
    def norm_coeff(self):
        return self.norm

    @norm_coeff.setter
    def norm_coeff(self, norm):
        self.norm["V_std"]  = norm["sol_std"]
        self.norm["V_mean"] = norm["sol_mean"]
        # For inverse problem with parameter field
        if "par_std" in norm and norm["par_std"] is not None:
            self.norm["sigma_std"]  = norm["par_std"]
            self.norm["sigma_mean"] = norm["par_mean"]

    def comp_residual(self, inputs, out_sol, out_par, tape):
        """
        Compute the PDE residual for Black-Scholes equation

        PDE: ∂V/∂t + 0.5*σ²*S²*∂²V/∂S² + r*S*∂V/∂S - r*V = 0

        Args:
            inputs: (N, 2) tensor where inputs[:,0]=S, inputs[:,1]=t
            out_sol: (N, 1) network output for V (normalized)
            out_par: (N, 1) network output for σ (for inverse problem, or None)
            tape: GradientTape for automatic differentiation

        Returns:
            residual: (N, 1) PDE residual
        """
        # Extract coordinates
        S = inputs[:, 0:1]  # Asset price (N, 1)

        # Get physical parameters
        r = self.phys["r"]
        sigma = self.phys["sigma"]

        # V is the normalized solution output
        V = out_sol

        # Use Operators for gradient computation (consistent with other equations)
        # Unpack solution to list format
        V_list = Operators.tf_unpack(out_sol)  # List of (N, 1) tensors

        # First order gradient: ∇V = (∂V/∂S, ∂V/∂t)
        grad_V = Operators.gradient_scalar(tape, V_list[0], inputs)  # (N, 2)
        dV_dS = grad_V[:, 0:1]  # ∂V/∂S
        dV_dt = grad_V[:, 1:2]  # ∂V/∂t

        # Second order derivative: ∂²V/∂S²
        # Use gradient of dV_dS with respect to inputs, take S component
        grad_dV_dS = Operators.gradient_scalar(tape, dV_dS, inputs)
        d2V_dS2 = grad_dV_dS[:, 0:1]  # ∂²V/∂S²

        # Construct PDE residual
        # ∂V/∂t + 0.5*σ²*S²*∂²V/∂S² + r*S*∂V/∂S - r*V = 0
        sigma_sq = sigma ** 2

        residual = (dV_dt +
                    0.5 * sigma_sq * (S ** 2) * d2V_dS2 +
                    r * S * dV_dS -
                    r * V)

        return residual


class BlackScholesInverse(Equation):
    """
    Black-Scholes for inverse problem (volatility calibration)

    In the inverse problem, we want to infer the volatility σ from
    observed option prices. The network outputs both V and σ.

    PDE: ∂V/∂t + 0.5*σ(S,t)²*S²*∂²V/∂S² + r*S*∂V/∂S - r*V = 0

    Supports American option constraint: V(S,t) ≥ payoff(S)
    """

    def __init__(self, par):
        super().__init__(par)
        # For inverse problem, sigma is unknown, only r is given
        self.phys_coeff = par.physics["r"]
        # Option type for American constraint: "call" or "put"
        self.option_type = par.physics.get("option_type", "call")
        # Strike in normalized formulation (K=1 for moneyness)
        self.K = par.physics.get("K", 1.0)

    @property
    def phys_coeff(self):
        return self.phys

    @phys_coeff.setter
    def phys_coeff(self, phys):
        self.phys["r"] = phys

    @property
    def norm_coeff(self):
        return self.norm

    @norm_coeff.setter
    def norm_coeff(self, norm):
        self.norm["V_std"]     = norm["sol_std"]
        self.norm["V_mean"]    = norm["sol_mean"]
        self.norm["sigma_std"]  = norm["par_std"]
        self.norm["sigma_mean"] = norm["par_mean"]
        # Normalization coefficient for PDE scaling
        self.norm["V_sigma_norm"] = self.norm["V_std"] / self.norm["sigma_std"]

    def comp_residual(self, inputs, out_sol, out_par, tape):
        """
        Compute residual for inverse problem where σ is unknown

        The parameter field out_par represents the volatility σ(S,t)
        """
        # Extract coordinates
        S = inputs[:, 0:1]  # Asset price

        # Get known parameters
        r = self.phys["r"]

        # Volatility comes from network output (parameter field)
        # out_par is normalized, denormalize it
        sigma = out_par * self.norm["sigma_std"] + self.norm["sigma_mean"]

        # V is the normalized solution output
        V = out_sol

        # Use Operators for gradient computation
        V_list = Operators.tf_unpack(out_sol)

        # First order gradient
        grad_V = Operators.gradient_scalar(tape, V_list[0], inputs)
        dV_dS = grad_V[:, 0:1]
        dV_dt = grad_V[:, 1:2]

        # Second order derivative
        grad_dV_dS = Operators.gradient_scalar(tape, dV_dS, inputs)
        d2V_dS2 = grad_dV_dS[:, 0:1]

        # PDE residual with learned volatility
        sigma_sq = sigma ** 2
        residual = (dV_dt +
                    0.5 * sigma_sq * (S ** 2) * d2V_dS2 +
                    r * S * dV_dS -
                    r * V)

        # Normalize residual by characteristic PDE scale to prevent loss explosion
        # Use actual S scale from input data (adapts to both S~100 and moneyness~1)
        sigma_mean = self.norm["sigma_mean"]
        S_mean_sq = tf.reduce_mean(S ** 2)
        char_scale = tf.maximum(0.5 * sigma_mean ** 2 * S_mean_sq, 1e-6)
        residual = residual / char_scale

        return residual

    def comp_payoff(self, S):
        """
        Compute the intrinsic payoff for early exercise constraint.

        For moneyness formulation (K=1):
          Call: max(S - 1, 0)
          Put:  max(1 - S, 0)

        Args:
            S: (N, 1) tensor of asset prices (or moneyness)

        Returns:
            payoff: (N, 1) tensor
        """
        K = self.K
        if self.option_type == "put":
            return tf.maximum(K - S, 0.0)
        else:  # call
            return tf.maximum(S - K, 0.0)

    def comp_american_penalty(self, inputs, out_sol):
        """
        Compute American option early exercise penalty.

        Penalty = ReLU(payoff - V)^2
        This is zero when V >= payoff (constraint satisfied),
        and positive when V < payoff (violation).

        The penalty is denormalized to physical scale before computing
        the violation, ensuring correct comparison.

        Args:
            inputs: (N, 2) tensor [S, t]
            out_sol: (N, 1) normalized network output for V

        Returns:
            penalty: (N, 1) tensor of per-point penalties
        """
        S = inputs[:, 0:1]

        # Denormalize V to physical scale
        V_std = tf.cast(self.norm["V_std"], tf.float32)
        V_mean = tf.cast(self.norm["V_mean"], tf.float32)
        V_phys = out_sol * V_std + V_mean

        # Compute payoff
        payoff = self.comp_payoff(S)

        # Violation: how much V is below payoff
        violation = tf.maximum(payoff - V_phys, 0.0)

        # Normalize violation by V_std for consistent loss scale
        penalty = violation / tf.maximum(V_std, 1e-8)

        return penalty
