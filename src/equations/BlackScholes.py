from .Equation  import Equation
from .Operators import Operators
import tensorflow as tf


class BlackScholesAmericanForward(Equation):
    """
    American option forward problem (σ and r are known constants).

    Free-boundary PDE (LCP formulation):
        ∂V/∂t + 0.5*σ²*S²*∂²V/∂S² + r*S*∂V/∂S - r*V ≤ 0
        V(S,t) ≥ payoff(S)
        (∂V/∂t + 0.5σ²S²∂²V/∂S² + rS∂V/∂S - rV) * (V - payoff) = 0

    Hard constraint via output transform (applied in PhysNN.forward):
        V_norm(S,t) = payoff_norm(S) + softplus(ũ(S,t))
    enforces V ≥ payoff everywhere analytically.

    Soft complementarity penalty (enforces free-boundary condition):
        penalty = LV_norm * (V_norm - payoff_norm)  →  0

    Input: inputs[:,0] = S (moneyness), inputs[:,1] = t (calendar time)
    Output: V_norm (normalized option price)
    """

    def __init__(self, par):
        super().__init__(par)
        self.phys_coeff = (par.physics["sigma"], par.physics["r"])
        self.option_type = par.physics.get("option_type", "call")
        self.K = par.physics.get("K", 1.0)
        # If True, use Black (1976) futures PDE: drop the r*S*∂V/∂S drift term.
        # Equity options (AmericanPut synthetic): futures_model=False (default)
        # Futures options (crude oil INE):        futures_model=True
        self.futures_model = par.physics.get("futures_model", False)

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

    def _payoff_norm(self, S):
        """
        Payoff in normalized V-space:
          call: (max(S - K, 0) - V_mean) / V_std
          put:  (max(K - S, 0) - V_mean) / V_std
        """
        K      = tf.cast(self.K,             tf.float32)
        V_std  = tf.cast(self.norm["V_std"],  tf.float32)
        V_mean = tf.cast(self.norm["V_mean"], tf.float32)
        if self.option_type == "put":
            payoff_phys = tf.maximum(K - S, 0.0)
        else:
            payoff_phys = tf.maximum(S - K, 0.0)
        return (payoff_phys - V_mean) / tf.maximum(V_std, 1e-8)

    def transform_output(self, u_tilde, inputs):
        """
        Hard-constraint output transformation:
            V_norm = payoff_norm(S) + softplus(ũ)

        softplus(x) = log(1 + exp(x)) > 0, so V_norm > payoff_norm always.
        Called inside PhysNN.forward() before returning the solution tensor.
        """
        S = tf.cast(inputs[:, 0:1], tf.float32)
        return self._payoff_norm(S) + tf.math.softplus(u_tilde)

    def comp_residual(self, inputs, out_sol, out_par, tape):
        """
        PDE residual (BS differential operator applied to V):
            LV = ∂V/∂t + 0.5*σ²*S²*∂²V/∂S² + r*S*∂V/∂S - r*V

        out_sol is the TRANSFORMED V_norm (hard constraint already applied).
        Residual is divided by char_scale for numerical stability.
        """
        S     = inputs[:, 0:1]
        sigma = self.phys["sigma"]
        r     = self.phys["r"]

        V_list   = Operators.tf_unpack(out_sol)
        grad_V   = Operators.gradient_scalar(tape, V_list[0], inputs)
        dV_dS    = grad_V[:, 0:1]
        dV_dt    = grad_V[:, 1:2]

        grad_dV_dS = Operators.gradient_scalar(tape, dV_dS, inputs)
        d2V_dS2    = grad_dV_dS[:, 0:1]

        if self.futures_model:
            # Black (1976) PDE for futures options: no drift term r*S*∂V/∂S
            # ∂V/∂t + 0.5σ²S²∂²V/∂S² - rV = 0
            residual = (dV_dt
                        + 0.5 * sigma**2 * S**2 * d2V_dS2
                        - r * out_sol)
        else:
            # Standard Black-Scholes PDE for equity options
            # ∂V/∂t + 0.5σ²S²∂²V/∂S² + rS∂V/∂S - rV = 0
            residual = (dV_dt
                        + 0.5 * sigma**2 * S**2 * d2V_dS2
                        + r * S * dV_dS
                        - r * out_sol)

        S_mean_sq  = tf.reduce_mean(S ** 2)
        char_scale = tf.maximum(0.5 * sigma**2 * S_mean_sq, 1e-6)
        return residual / char_scale

    def comp_complementarity(self, inputs, out_sol, tape):
        """
        Complementarity condition penalty:
            penalty_i = LV_norm_i * (V_norm_i - payoff_norm_i)

        By the LCP, exactly one factor must be zero at every point:
          - Continuation region: V > payoff  → LV = 0
          - Exercise region:     V = payoff  → LV ≤ 0 (slack = 0)

        The product is identically 0 at the solution; we penalise deviations.
        Since V_norm >= payoff_norm by the hard constraint, slack >= 0 always.
        """
        S           = tf.cast(inputs[:, 0:1], tf.float32)
        payoff_norm = self._payoff_norm(S)
        slack       = out_sol - payoff_norm           # >= 0 by transform_output
        LV_norm     = self.comp_residual(inputs, out_sol, None, tape)
        return LV_norm * slack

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
        # If True, use Black (1976) futures PDE: drop the r*S*∂V/∂S drift term.
        self.futures_model = par.physics.get("futures_model", False)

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
        if self.futures_model:
            # Black (1976) PDE for futures options: no drift term r*S*∂V/∂S
            residual = (dV_dt +
                        0.5 * sigma_sq * (S ** 2) * d2V_dS2 -
                        r * V)
        else:
            # Standard BS PDE: includes drift term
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
