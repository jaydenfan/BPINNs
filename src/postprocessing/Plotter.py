import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401 — registers 3D projection
import numpy as np
import os
from scipy.interpolate import griddata

class Plotter():
    """ 
    Class for plotting utilities:
    Methods:
        - plot_losses: plots MSE and log-likelihood History
        - plot_nn_samples: plots all samples of solution and parametric field
        - plot_confidence: plots mean and std of solution and parametric field
        - show_plot: enables plot visualization
    """
    
    def __init__(self, path_folder):
        
        self.path_plot = os.path.join(path_folder,"plot")
        self.path_log  = os.path.join(path_folder,"log")
        with open(os.path.join(self.path_log,"parameters.txt"), "r") as file_params:
            problem = file_params.readlines()[2][10:].strip()
        self.only_sol = problem in ["Regression", "Oscillator", "BlackScholes", "BlackScholesAmerican"]

    def __order_inputs(self, inputs):
        """ Sorting the input points by label """
        idx = np.argsort(inputs)
        inputs = inputs[idx]
        return inputs, idx

    def __save_plot(self, path, title):
        """ Auxiliary function used in all plot functions for saving """
        path = os.path.join(path, title)
        plt.savefig(path, bbox_inches = 'tight')

    def __plot_confidence_1D(self, x, func, title, label = ("",""), fit = None):
        """ Plots mean and standard deviation of func (1D case); used in plot_confidence """
        x, idx = self.__order_inputs(x)
        func = [f[idx] for f in func]

        plt.figure()
        plt.plot(x, func[0], 'r-',  label='true')
        plt.plot(x, func[1], 'b--', label='mean')
        plt.plot(x, func[1] - func[2], 'g--', label='mean-std')
        plt.plot(x, func[1] + func[2], 'g--', label='mean+std')
        if fit is not None:
            plt.plot(fit[0], fit[1], 'r*')

        plt.xlabel(label[0])
        plt.ylabel(label[1])
        plt.legend(prop={'size': 9})
        plt.title(title)

    def __plot_confidence_2D(self, x, func, title, label = ("",""), fit = None):
        """ Plots mean and standard deviation of func (2D case); used in plot_confidence """

        func_ex = func[0]
        func_nn = func[1]

        xx = np.unique(x[:,0])
        xx, _ = self.__order_inputs(xx)
        yy = np.unique(x[:,1])
        yy, _ = self.__order_inputs(yy)

        X, Y = np.meshgrid(xx, yy)
        grid_shape = (len(yy), len(xx))

        # Check if data lies on a regular grid
        if len(xx) * len(yy) == len(func_ex):
            Z_ex = np.reshape(func_ex, grid_shape)
            Z_nn = np.reshape(func_nn, grid_shape)
        else:
            # Irregular scattered data: interpolate onto grid
            Z_ex = griddata(x, func_ex.ravel(), (X, Y), method='cubic', fill_value=np.nan)
            Z_nn = griddata(x, func_nn.ravel(), (X, Y), method='cubic', fill_value=np.nan)

        fig, (ax1,ax2) = plt.subplots(1,2)
        fig.tight_layout()

        # First subplot - Exact solution
        ax1.set_box_aspect(1)
        p1 = ax1.pcolor(X, Y, Z_ex, cmap=matplotlib.cm.RdBu, vmin=np.nanmin(abs(Z_ex)), vmax=np.nanmax(abs(Z_ex)))
        cb1 = fig.colorbar(p1, ax=ax1)
        # Second subplot - NN solution
        ax2.set_box_aspect(1)
        p2 = ax2.pcolor(X, Y, Z_nn, cmap=matplotlib.cm.RdBu, vmin=np.nanmin(abs(Z_nn)), vmax=np.nanmax(abs(Z_nn)))
        cb2 = fig.colorbar(p2, ax=ax2)

        ax1.set_title(f"Exact solution for {title}")
        ax2.set_title(f"Mean predicted solution for {title}")

    def __plot_nn_samples_1D(self, x, func, label = ("",""), fit = None):
        """ Plots all the samples of func; used in plot_nn_samples """
        x, idx = self.__order_inputs(x)

        plt.figure()
        blurring = min(1.0, 2/len(func[1]))
        for func_sample in func[1]:
            plt.plot(x, func_sample[idx,0], 'b-', markersize=0.01, alpha=blurring)

        func_ex = func[0][idx]
        plt.plot(x, func_ex, 'r-', label='true')
        if fit is not None:
            plt.plot(fit[0], fit[1], 'r*')

        plt.xlabel(label[0])
        plt.ylabel(label[1])
        plt.legend(prop={'size': 9})
        plt.title('Samples from ' + label[1] + ' reconstructed distribution')

    def __plot_train(self, losses, name, title):
        """ Plots all the loss history; used in plot_losses """
        plt.figure()
        x = list(range(1, len(losses['Total']) + 1))
        is_log_loss = (name[:-4] == "LogLoss")
        if is_log_loss:
            plt.semilogx(x, losses['Total'], 'k--', lw=2.0, alpha=1.0, label='Total')
        for key, value in losses.items():
            if key == "Total": continue
            plt.semilogx(x, value, lw=1.0, alpha=0.7, label=key)
        # Use symlog y-scale so all components remain visible even when
        # PDE loss starts orders of magnitude above the data terms.
        if is_log_loss:
            vals = [v for v in losses.values() if len(v) > 0]
            all_vals = [abs(vv) for arr in vals for vv in arr if np.isfinite(vv) and vv != 0]
            linthresh = np.percentile(all_vals, 5) if all_vals else 1.0
            plt.yscale('symlog', linthresh=max(linthresh, 1e-3))
        plt.title(f"History of {title}")
        plt.xlabel('Epochs')
        plt.ylabel(title)
        plt.legend(prop={'size': 9})
        self.__save_plot(self.path_plot, title)

    def __plot_scatter_2D(self, data, title):
        """
        Scatter plot of all training and boundary data points in (moneyness, t)
        space, coloured by option price.  Shows where the observations are
        distributed relative to the full domain.
        """
        dom_sol, val_sol = data["sol_ns"]   # training  points (N_train, 2), (N_train, 1)
        dom_bnd, val_bnd = data["bnd_ns"]   # boundary  points (N_bnd,   2), (N_bnd,   1)

        vmin = float(min(val_sol.min(), val_bnd.min()))
        vmax = float(max(val_sol.max(), val_bnd.max()))

        fig, ax = plt.subplots(figsize=(8, 5))
        sc = ax.scatter(dom_sol[:, 0], dom_sol[:, 1],
                        c=val_sol[:, 0], cmap='RdYlBu_r', s=40,
                        vmin=vmin, vmax=vmax, label='Training', zorder=2)
        ax.scatter(dom_bnd[:, 0], dom_bnd[:, 1],
                   c=val_bnd[:, 0], cmap='RdYlBu_r', s=20,
                   marker='^', edgecolors='k', linewidths=0.5,
                   vmin=vmin, vmax=vmax, label='Boundary', zorder=3)
        plt.colorbar(sc, ax=ax, label='Option price V (normalised)')
        ax.set_xlabel('Moneyness  m = S/K')
        ax.set_ylabel('Calendar time  t')
        ax.set_title(title)
        ax.legend(loc='upper left', fontsize=9)

    def __plot_true_vs_pred(self, data, functions, title):
        """
        Scatter of true price (market / reference) vs BPINN mean prediction
        at test points, with ±1 std error bars and a perfect-fit diagonal.
        """
        v_true = data["sol_ex"][1][:, 0]       # (N_test,) true values
        v_pred = functions["sol_NN"][:, 0]     # (N_test,) predicted mean
        v_std  = functions["sol_std"][:, 0]    # (N_test,) predicted std

        lim_lo = float(min(v_true.min(), v_pred.min())) * 0.95
        lim_hi = float(max(v_true.max(), v_pred.max())) * 1.05

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.errorbar(v_true, v_pred, yerr=v_std,
                    fmt='o', alpha=0.65, markersize=4,
                    elinewidth=0.8, capsize=2,
                    color='steelblue', ecolor='lightsteelblue',
                    label='Prediction ± std')
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi],
                'r--', lw=1.5, label='y = x  (perfect fit)')
        ax.set_xlim(lim_lo, lim_hi)
        ax.set_ylim(lim_lo, lim_hi)
        ax.set_xlabel('True V')
        ax.set_ylabel('Predicted V  (BPINN mean)')
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.set_aspect('equal')

    def __plot_3d_surface(self, data, functions, title):
        """
        3-D surface of the BPINNs mean prediction V(m, t) with actual
        market training data shown as red scatter points.

        Surface  : BPINNs predicted mean, interpolated on a dense (m, t) grid.
        Red dots : market training data points (physical option prices).
        """
        # ── data ───────────────────────────────────────────────────────────
        dom_test  = data["sol_ex"][0]          # (N_test, 2): [moneyness, t]
        v_pred    = functions["sol_NN"][:, 0]  # (N_test,)   predicted V

        dom_train, v_train = data["sol_ns"]    # (N_train,2), (N_train,1)

        # ── dense grid for the surface ─────────────────────────────────────
        m_all = np.concatenate([dom_test[:, 0], dom_train[:, 0]])
        t_all = np.concatenate([dom_test[:, 1], dom_train[:, 1]])
        m_grid = np.linspace(m_all.min(), m_all.max(), 50)
        t_grid = np.linspace(t_all.min(), t_all.max(), 50)
        M, T   = np.meshgrid(m_grid, t_grid)

        # interpolate predictions onto the dense grid
        V_surf = griddata(dom_test, v_pred, (M, T),
                          method='cubic', fill_value=np.nan)

        # payoff surface: max(m-1, 0)
        K = 1.0
        V_payoff = np.maximum(M - K, 0.0)

        # Clip the interpolated surface to V >= payoff.
        # griddata cubic can oscillate below the payoff plane in sparse regions;
        # this is a visualisation artefact — the actual network output always
        # satisfies the hard constraint.
        V_surf = np.where(np.isnan(V_surf), np.nan, np.maximum(V_surf, V_payoff))

        # ── figure ─────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(10, 7))
        ax  = fig.add_subplot(111, projection='3d')

        surf = ax.plot_surface(M, T, V_surf,
                               cmap='viridis', alpha=0.85,
                               linewidth=0.2, edgecolor='none',
                               antialiased=True)
        ax.plot_surface(M, T, V_payoff,
                        color='coral', alpha=0.45,
                        linewidth=0, edgecolor='none')

        # market data: red dots placed at their true V height
        ax.scatter(dom_train[:, 0], dom_train[:, 1], v_train[:, 0],
                   c='red', s=25, depthshade=True, zorder=5,
                   label='Market data')

        ax.set_xlabel('Moneyness  m = S/K', labelpad=10)
        ax.set_ylabel('Calendar time  t',   labelpad=10)
        ax.set_zlabel('V',                  labelpad=8)
        ax.set_title(title)
        ax.view_init(elev=25, azim=-60)

        cbar = fig.colorbar(surf, ax=ax, shrink=0.45, aspect=12, pad=0.1)
        cbar.set_label('Option price V')
        ax.legend(loc='upper left', fontsize=9)

    def __plot_error_heatmap(self, data, functions, title):
        """
        2-panel heatmap of absolute and relative prediction error at test points,
        interpolated onto a dense (moneyness, t) grid.
        Black dots mark test-point locations so sparse regions are visible.
        """
        dom_test = data["sol_ex"][0]          # (N_test, 2)
        v_true   = data["sol_ex"][1][:, 0]   # (N_test,)
        v_pred   = functions["sol_NN"][:, 0] # (N_test,)

        abs_err = np.abs(v_pred - v_true)
        rel_err = abs_err / np.maximum(np.abs(v_true), 0.02) * 100  # percent

        m_grid = np.linspace(dom_test[:, 0].min(), dom_test[:, 0].max(), 40)
        t_grid = np.linspace(dom_test[:, 1].min(), dom_test[:, 1].max(), 40)
        M, T = np.meshgrid(m_grid, t_grid)

        Z_abs = griddata(dom_test, abs_err, (M, T), method='nearest', fill_value=np.nan)
        Z_rel = griddata(dom_test, rel_err, (M, T), method='nearest', fill_value=np.nan)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle(title)
        for ax, Z, label, cmap in [
            (axes[0], Z_abs, '|V_pred − V_true|',  'Reds'),
            (axes[1], Z_rel, 'Relative error  (%)', 'Oranges'),
        ]:
            p = ax.pcolor(M, T, Z, cmap=cmap, shading='auto')
            fig.colorbar(p, ax=ax, label=label)
            ax.scatter(dom_test[:, 0], dom_test[:, 1],
                       s=10, c='black', alpha=0.6, zorder=5)
            ax.set_xlabel('Moneyness  m = S/K')
            ax.set_ylabel('Calendar time  t')
            ax.set_title(label)
        fig.tight_layout()

    def __plot_uncertainty_heatmap(self, data, functions, title):
        """
        Heatmap of posterior std(V) in (moneyness, t) space.
        Primarily informative for HMC/SVGD.  For ADAM the std reflects the
        Laplace-approximation noise level and may be negligible; annotated if so.
        """
        dom_test = data["sol_ex"][0]           # (N_test, 2)
        v_std    = functions["sol_std"][:, 0]  # (N_test,)

        m_grid = np.linspace(dom_test[:, 0].min(), dom_test[:, 0].max(), 40)
        t_grid = np.linspace(dom_test[:, 1].min(), dom_test[:, 1].max(), 40)
        M, T = np.meshgrid(m_grid, t_grid)
        Z_std = griddata(dom_test, v_std, (M, T), method='linear', fill_value=np.nan)

        fig, ax = plt.subplots(figsize=(7, 5))
        if np.nanmax(np.abs(Z_std)) < 1e-8:
            ax.text(0.5, 0.5, 'Uncertainty ≈ 0\n(deterministic solver)',
                    ha='center', va='center', transform=ax.transAxes, fontsize=12,
                    color='gray')
        else:
            p = ax.pcolor(M, T, Z_std, cmap='YlOrRd', shading='auto')
            fig.colorbar(p, ax=ax, label='Posterior std  σ(V)')
            ax.scatter(dom_test[:, 0], dom_test[:, 1],
                       s=10, c='black', alpha=0.6, zorder=5)
        ax.set_xlabel('Moneyness  m = S/K')
        ax.set_ylabel('Calendar time  t')
        ax.set_title(title)
        fig.tight_layout()

    def plot_confidence(self, data, functions):
        """ Plots mean and standard deviation of solution and parametric field samples """
        if data["sol_ex"][0].shape[1] == 1:
            x = (data["sol_ex"][0][:,0], data["par_ex"][0][:,0])
            u = (data["sol_ex"][1], functions['sol_NN'], functions['sol_std'])
            f = (data["par_ex"][1], functions['par_NN'], functions['par_std'])

            self.__plot_confidence_1D(x[0], u, 'Confidence interval for u(x)', label = ('x','u'), fit = data["sol_ns"])
            self.__save_plot(self.path_plot, 'u_confidence.png')
            if self.only_sol: return
            self.__plot_confidence_1D(x[1], f, 'Confidence interval for f(x)', label = ('x','f'), fit = data["par_ns"])
            self.__save_plot(self.path_plot, 'f_confidence.png')

        elif data["sol_ex"][0].shape[1] == 2:
            x = (data["sol_ex"][0], data["par_ex"][0])
            u = (data["sol_ex"][1], functions['sol_NN'], functions['sol_std'])
            f = (data["par_ex"][1], functions['par_NN'], functions['par_std'])

            if self.only_sol:
                # BlackScholes / BlackScholesAmerican:
                # "Exact solution" is just griddata interpolation of market data →
                # the two-panel pcolor heatmap is misleading.  Use domain-aware plots.
                self.__plot_scatter_2D(data, 'Training & boundary data scatter')
                self.__save_plot(self.path_plot, 'data_scatter.png')
                self.__plot_true_vs_pred(data, functions, 'True vs Predicted V')
                self.__save_plot(self.path_plot, 'true_vs_pred.png')
                self.__plot_error_heatmap(data, functions, 'Prediction Error')
                self.__save_plot(self.path_plot, 'error_heatmap.png')
                self.__plot_uncertainty_heatmap(data, functions, 'Prediction Uncertainty (std)')
                self.__save_plot(self.path_plot, 'uncertainty_heatmap.png')
                self.__plot_3d_surface(data, functions, 'Black-Scholes Solution')
                self.__save_plot(self.path_plot, '3d_surface.png')
            else:
                # General 2D problems with a known reference solution
                self.__plot_confidence_2D(x[0], u, 'u(x)', label=('x', 'u'), fit=data["sol_ns"])
                self.__save_plot(self.path_plot, 'u_confidence.png')
                self.__plot_confidence_2D(x[1], f, 'f(x)', label=('x', 'f'), fit=data["par_ns"])
                self.__save_plot(self.path_plot, 'f_confidence.png')

    def plot_nn_samples(self, data, functions):
        """ Plots all the samples of solution and parametric field """
        if data["sol_ex"][0].shape[1] == 1 :
            x = (data["sol_ex"][0][:,0], data["par_ex"][0][:,0])
            u = (data["sol_ex"][1], functions['sol_samples'])
            f = (data["par_ex"][1], functions['par_samples'])

            self.__plot_nn_samples_1D(x[0], u, label = ('x','u'), fit = data["sol_ns"])
            self.__save_plot(self.path_plot, 'u_nn_samples.png')
            if self.only_sol: return
            self.__plot_nn_samples_1D(x[1], f, label = ('x','f'), fit = data["par_ns"])
            self.__save_plot(self.path_plot, 'f_nn_samples.png')
        else: 
            pass 

    def plot_losses(self, losses):
        """ Generates the plots of MSE and log-likelihood """
        self.__plot_train(losses[0], "Loss.png",    "Mean Squared Error")
        self.__plot_train(losses[1], "LogLoss.png", "Loss (Log-Likelihood)")

    def __wait_input(self, key):
        """ Start a loop that will run until the user enters key """
        key_input = ''
        while key_input != key:
            key_input = input("Input Q to quit: ").upper()

    def show_plot(self):
        """ Shows the plots """
        plt.show(block = False)
        self.__wait_input('Q')
