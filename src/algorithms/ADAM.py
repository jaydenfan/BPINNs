from algorithms.Algorithm import Algorithm

class ADAM(Algorithm):
    """
    Class for ADAM (deterministic) training
    """
    def __init__(self, bayes_nn, param_method, debug_flag):
        super().__init__(bayes_nn, param_method, debug_flag)
        self.burn_in = param_method.get("burn_in", self.epochs)
        self.beta_1  = param_method["beta_1"]
        self.beta_2  = param_method["beta_2"]
        self.eps     = param_method["eps"]
        self.lr      = param_method["lr"]
        # Learning rate decay: lr decays to lr_min over training
        self.lr_decay = param_method.get("lr_decay", 1.0)
        self.lr_min   = param_method.get("lr_min", self.lr * 0.01)
        self.__initialize_momentum()

    def __initialize_momentum(self):
        self.m = self.model.nn_params*0
        self.v = self.model.nn_params*0

    def __current_lr(self):
        """ Compute current learning rate with exponential decay """
        if self.lr_decay >= 1.0:
            return self.lr
        progress = self.curr_ep / max(self.epochs, 1)
        lr = self.lr * (self.lr_decay ** (progress * self.epochs))
        return max(lr, self.lr_min)

    def sample_theta(self, theta_0):
        """ Samples one parameter vector given its previous value """
        self._full_loss = self.curr_ep > self.burn_in   # shared with __update_history
        grad_theta = self.model.grad_loss(self.data_batch, self._full_loss)
        theta = theta_0.copy()

        current_lr = self.__current_lr()
        self.m = self.m*self.beta_1 + (grad_theta)*(1-self.beta_1)
        self.v = self.v*self.beta_2 + (grad_theta**2)*(1-self.beta_2)
        theta -= (self.m/(1-self.beta_1)*current_lr) / ((self.v/(1-self.beta_2))**0.5+self.eps)

        return theta

    def select_thetas(self, thetas_train):
        """ Compute burn-in and skip samples """
        return thetas_train[-1:]