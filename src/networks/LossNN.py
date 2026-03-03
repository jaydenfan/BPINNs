from .PhysNN import PhysNN
from networks.Theta import Theta
import tensorflow as tf

class LossNN(PhysNN):
    """
    Evaluate PDEs residuals (using pde constraint)
    Compute mean-squared-errors and loglikelihood
        - residual loss (pdes)
        - boundary loss (boundary conditions)
        - data loss (fitting)
        - prior loss
    Losses structure
        - loss_total: tuple (mse, loglikelihood)
        - mse, loglikelihood: dictionaries with keys relative to loss type
    """

    def __init__(self, par, **kw):
        super(LossNN, self).__init__(par, **kw)
        self.metric = [k for k,v in par.metrics.items() if v]
        self.keys   = [k for k,v in  par.losses.items() if v]
        self.vars   = par.uncertainty
        # Loss weights: default to 1.0 if not specified in config
        default_weights = {"data_u": 1.0, "data_f": 1.0, "data_b": 1.0, "pde": 1.0,
                           "prior": 1.0, "american": 1.0, "complementarity": 1.0}
        self.loss_weights = getattr(par, 'loss_weights', default_weights)

    @staticmethod
    def __mse(vect):
        """ Mean Squared Error """
        norm = tf.norm(vect, axis = -1)
        return tf.keras.losses.MSE(norm, tf.zeros_like(norm))

    @staticmethod
    def __normal_loglikelihood(mse, n, log_var):
        """ Negative log-likelihood """
        return 0.5 * n * ( mse * tf.math.exp(log_var) - log_var)

    def __loss_data(self, outputs, targets, log_var):
        """ Auxiliary loss function for the computation of Normal(output | target, 1 / beta * I) """
        post_data = self.__mse(outputs-targets)
        log_data = self.__normal_loglikelihood(post_data, outputs.shape[0], log_var)
        return self.tf_convert(post_data), self.tf_convert(log_data)

    def __loss_data_u(self, data):
        """ Fitting loss on u; computation of the residual at points of measurement of u """
        outputs = self.forward(data["dom"])
        log_var = tf.math.log(1/self.vars["sol"]**2)
        return self.__loss_data(outputs[0], data["sol"], log_var)

    def __loss_data_f(self, data):
        """ Fitting loss on f; computation of the residual at points of measurement of f """
        outputs = self.forward(data["dom"])
        log_var = tf.math.log(1/self.vars["par"]**2)
        return self.__loss_data(outputs[1], data["par"], log_var)

    def __loss_data_b(self, data):
        """ Boundary loss; computation of the residual on boundary conditions """
        outputs = self.forward(data["dom"])
        log_var = tf.math.log(1/self.vars["bnd"]**2)
        return self.__loss_data(outputs[0], data["sol"], log_var)

    def __loss_residual(self, data):
        """ Physical loss; computation of the residual of the PDE """
        inputs = self.tf_convert(data["dom"])
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(inputs)
            u, f = self.forward(inputs)
            residuals = self.pinn.comp_residual(inputs, u, f, tape)
        mse = self.__mse(residuals)
        log_var =  tf.math.log(1/self.vars["pde"]**2)
        log_res = self.__normal_loglikelihood(mse, inputs.shape[0], log_var)
        return mse, log_res

    def __loss_american(self, data):
        """
        American option early exercise penalty.

        Evaluates V >= payoff constraint on PDE collocation points.
        Penalty = mean(ReLU(payoff - V)^2), treated as a likelihood term.

        Uses the same collocation points as PDE loss (dom_pde),
        since the constraint must hold everywhere in the domain.
        """
        inputs = self.tf_convert(data["dom"])
        u, f = self.forward(inputs)
        penalty = self.pinn.comp_american_penalty(inputs, u)
        mse = self.__mse(penalty)
        log_var = tf.math.log(1/self.vars.get("american", 0.01)**2)
        log_res = self.__normal_loglikelihood(mse, inputs.shape[0], log_var)
        return mse, log_res

    def __loss_complementarity(self, data):
        """
        Soft complementarity condition: LV * (V - payoff) = 0 everywhere.

        Used with BlackScholesAmericanForward where the hard output transform
        already enforces V >= payoff. This penalty additionally enforces the
        free-boundary condition by requiring the product of PDE residual and
        the slack (V - payoff) to be zero at all collocation points.

        A GradientTape is needed because comp_complementarity calls
        comp_residual internally (which uses automatic differentiation).
        """
        inputs = self.tf_convert(data["dom"])
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(inputs)
            u, f = self.forward(inputs)
            penalty = self.pinn.comp_complementarity(inputs, u, tape)
        mse     = self.__mse(penalty)
        log_var = tf.math.log(1 / self.vars.get("complementarity", 0.05)**2)
        log_res = self.__normal_loglikelihood(mse, inputs.shape[0], log_var)
        return mse, log_res

    def __loss_prior(self):
        """ Prior for neural network parameters, assuming them to be distributed as a gaussian N(0,stddev^2) """
        theta = Theta(self.model.trainable_variables)
        log_var = tf.math.log(1/self.stddev**2)
        prior   = theta.ssum()/theta.size()
        loglike = self.__normal_loglikelihood(prior, theta.size(), log_var)
        return prior, loglike

    def __compute_loss(self, dataset, keys, full_loss = True):
        """ Computation of the losses listed keys """
        pst, llk = dict(), dict()
        if "data_u"   in keys: pst["data_u"],   llk["data_u"]   = self.__loss_data_u(dataset.data_sol)
        if "data_f"   in keys: pst["data_f"],   llk["data_f"]   = self.__loss_data_f(dataset.data_par)
        if "data_b"   in keys: pst["data_b"],   llk["data_b"]   = self.__loss_data_b(dataset.data_bnd)
        if "prior"    in keys: pst["prior"],    llk["prior"]    = self.__loss_prior()
        if "pde"      in keys: pst["pde"],      llk["pde"]      = self.__loss_residual(dataset.data_pde) if full_loss else (0.0, 0.0)
        if "american"        in keys: pst["american"],        llk["american"]        = self.__loss_american(dataset.data_pde) if full_loss else (0.0, 0.0)
        if "complementarity" in keys: pst["complementarity"], llk["complementarity"] = self.__loss_complementarity(dataset.data_pde) if full_loss else (0.0, 0.0)
        return pst, llk

    def metric_total(self, dataset, full_loss = True):
        """ Computation of the losses required to be tracked """
        pst, llk = self.__compute_loss(dataset, self.metric, full_loss)
        pst["Total"] = sum(pst.values())
        llk["Total"] = sum(llk.values())
        return pst, llk

    def loss_total(self, dataset, full_loss = True):
        """ Creation of the dictionary containing all posteriors and log-likelihoods """
        _, llk = self.__compute_loss(dataset, self.keys, full_loss)
        # Apply loss weights
        weighted_sum = sum(self.loss_weights.get(k, 1.0) * v for k, v in llk.items())
        return weighted_sum

    def grad_loss(self, dataset, full_loss = True):
        """ Computation of the gradient of the loss function with respect to the network trainable parameters """
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(self.model.trainable_variables)
            diff_llk = self.loss_total(dataset, full_loss)
        grad_thetas = tape.gradient(diff_llk, self.model.trainable_variables)
        return Theta(grad_thetas)

