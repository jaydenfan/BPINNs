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
            lines = file_params.readlines()
        problem = lines[2][10:].strip()
        self.only_sol = problem in ["Regression", "Oscillator", "BlackScholes", "BlackScholesAmerican",
                                    "TwoAssetAmerican"]

        # Parse INIT section to get pre-training epochs for split loss plots
        self.split_epoch = None
        in_init = False
        for line in lines:
            stripped = line.strip()
            if stripped == "INIT":
                in_init = True
                continue
            if in_init and stripped.startswith("epochs:"):
                self.split_epoch = int(stripped.split(":")[1].strip())
                break
            if in_init and stripped and not stripped.startswith("\t") and ":" not in stripped:
                break  # left INIT section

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
        """ Plots exact, predicted mean, and posterior std of func (2D case) """

        func_ex = func[0]
        func_nn = func[1]
        func_std = func[2]

        xx = np.unique(x[:,0])
        xx, _ = self.__order_inputs(xx)
        yy = np.unique(x[:,1])
        yy, _ = self.__order_inputs(yy)

        X, Y = np.meshgrid(xx, yy)
        grid_shape = (len(yy), len(xx))

        # Check if data lies on a regular grid
        if len(xx) * len(yy) == len(func_ex):
            Z_ex  = np.reshape(func_ex, grid_shape)
            Z_nn  = np.reshape(func_nn, grid_shape)
            Z_std = np.reshape(func_std, grid_shape)
        else:
            # Irregular scattered data: interpolate onto grid
            Z_ex  = griddata(x, func_ex.ravel(),  (X, Y), method='cubic', fill_value=np.nan)
            Z_nn  = griddata(x, func_nn.ravel(),  (X, Y), method='cubic', fill_value=np.nan)
            Z_std = griddata(x, func_std.ravel(), (X, Y), method='cubic', fill_value=np.nan)

        # Shared color limits for Exact and Predicted
        vmin = np.nanmin([np.nanmin(Z_ex), np.nanmin(Z_nn)])
        vmax = np.nanmax([np.nanmax(Z_ex), np.nanmax(Z_nn)])

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))

        # Panel 1: Exact
        ax1.set_box_aspect(1)
        p1 = ax1.pcolor(X, Y, Z_ex, cmap=matplotlib.cm.RdBu, vmin=vmin, vmax=vmax)
        fig.colorbar(p1, ax=ax1)
        ax1.set_title(f"Exact {title}")

        # Panel 2: Predicted Mean (same colorbar range)
        ax2.set_box_aspect(1)
        p2 = ax2.pcolor(X, Y, Z_nn, cmap=matplotlib.cm.RdBu, vmin=vmin, vmax=vmax)
        fig.colorbar(p2, ax=ax2)
        ax2.set_title(f"Mean predicted {title}")

        # Panel 3: Posterior Std (independent colorbar)
        ax3.set_box_aspect(1)
        p3 = ax3.pcolor(X, Y, Z_std, cmap='YlOrRd')
        fig.colorbar(p3, ax=ax3, label='Posterior std')
        ax3.set_title(f"Posterior std of {title}")

        fig.tight_layout()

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

    def __plot_posterior_slices_2D(self, x, func_ex, func_samples, func_confidence,
                                   title, label, n_slices=4, slice_dim=1):
        """
        Posterior sample slice plots for 2D problems.
        Fixes one dimension at several values and plots slices along the other.

        Args:
            x: (N, 2) test domain
            func_ex: (N, 1) exact values
            func_samples: list of (N, n_out) sample arrays
            func_confidence: (mean (N,1), std (N,1)) tuple
            title: plot title
            label: (xlabel, ylabel) tuple
            n_slices: number of slices
            slice_dim: dimension to fix (0 or 1)
        """
        free_dim = 1 - slice_dim
        unique_vals = np.unique(x[:, slice_dim])

        dim_names = [label[0].split(',')[0].strip() if ',' in label[0] else 'dim0',
                     label[0].split(',')[1].strip() if ',' in label[0] else 'dim1']

        func_mean, func_std = func_confidence

        # Pre-filter: find all unique values with enough data points
        tol = (unique_vals[-1] - unique_vals[0]) / (2 * max(len(unique_vals) - 1, 1))
        valid_all = []
        for sv in unique_vals:
            mask = np.abs(x[:, slice_dim] - sv) <= tol
            if mask.sum() >= 2:
                valid_all.append(sv)
        valid_all = np.array(valid_all)

        # Pick n_slices evenly spaced from valid values
        if len(valid_all) <= n_slices:
            slice_vals = valid_all
        else:
            indices = np.linspace(0, len(valid_all) - 1, n_slices, dtype=int)
            slice_vals = valid_all[indices]

        if len(slice_vals) == 0:
            return

        n_actual = len(slice_vals)
        n_cols = min(n_actual, 4)
        n_rows = (n_actual + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 4 * n_rows), squeeze=False)

        for idx, sv in enumerate(slice_vals):
            ax = axes[idx // n_cols][idx % n_cols]

            mask = np.abs(x[:, slice_dim] - sv) <= tol

            x_free = x[mask, free_dim]
            sort_idx = np.argsort(x_free)
            x_free = x_free[sort_idx]

            # Exact
            y_ex = func_ex[mask, 0][sort_idx]
            ax.plot(x_free, y_ex, 'r-', lw=2.0, label='Exact', zorder=5)

            # Posterior samples
            blurring = min(0.4, 2.0 / max(len(func_samples), 1))
            for sample in func_samples:
                y_s = sample[mask, 0][sort_idx]
                ax.plot(x_free, y_s, 'b-', alpha=blurring, lw=0.5)

            # Mean ± std shading
            y_mean = func_mean[mask, 0][sort_idx]
            y_std = func_std[mask, 0][sort_idx]
            ax.plot(x_free, y_mean, 'b-', lw=1.5, label='Mean')
            ax.fill_between(x_free, y_mean - y_std, y_mean + y_std,
                            color='steelblue', alpha=0.25, label='±1 std')

            ax.set_title(f'{dim_names[slice_dim]} = {sv:.3f}')
            ax.set_xlabel(dim_names[free_dim])
            ax.set_ylabel(label[1])
            if idx == 0:
                ax.legend(prop={'size': 8})

        # Hide unused subplots
        for idx in range(len(slice_vals), n_rows * n_cols):
            axes[idx // n_cols][idx % n_cols].set_visible(False)

        fig.suptitle(title, fontsize=13)
        fig.tight_layout()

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

    def __plot_train_split(self, losses, name, title, split_epoch):
        """ Plots loss history with ADAM and HMC in separate panels """
        total = losses['Total']
        n_total = len(total)

        # Split data
        adam_range = min(split_epoch, n_total)
        hmc_range = n_total - adam_range

        if hmc_range <= 0:
            self.__plot_train(losses, name, title)
            return

        fig, (ax_adam, ax_hmc) = plt.subplots(1, 2, figsize=(14, 5),
                                               gridspec_kw={'width_ratios': [2, 1]})
        fig.suptitle(f"History of {title}", fontsize=13)

        for ax, x_range, data_slice, xlabel, is_adam in [
            (ax_adam, range(1, adam_range + 1), slice(0, adam_range), 'ADAM Epoch', True),
            (ax_hmc,  range(1, hmc_range + 1),  slice(adam_range, n_total), 'HMC Step', False),
        ]:
            x = list(x_range)
            for key, value in losses.items():
                vals = value[data_slice]
                style = 'k--' if key == "Total" else None
                lw = 2.0 if key == "Total" else 1.0
                alpha = 1.0 if key == "Total" else 0.7
                if style:
                    ax.plot(x, vals, style, lw=lw, alpha=alpha, label=key)
                else:
                    ax.plot(x, vals, lw=lw, alpha=alpha, label=key)

            # ADAM panel: log x-axis; HMC panel: linear x-axis
            if is_adam:
                ax.set_xscale('log')
            # Use log y-scale only if there are finite positive values
            all_vals = np.concatenate([np.asarray(v[data_slice]).ravel()
                                       for v in losses.values()])
            finite_pos = all_vals[np.isfinite(all_vals) & (all_vals > 0)]
            if len(finite_pos) > 0:
                ax.set_yscale('log')
            ax.set_xlabel(xlabel)
            ax.set_ylabel(title)
            ax.legend(prop={'size': 8})
            ax.set_title('ADAM Pre-training' if is_adam else 'HMC Sampling')

        fig.tight_layout()
        self.__save_plot(self.path_plot, title)

    def __plot_3d_surface_with_ci(self, x, func_ex, func_mean, func_std, title,
                                     zlabel='σ', cmap='viridis'):
        """
        3D surface of mean prediction with ±1 std confidence band as
        semi-transparent upper/lower surfaces.
        """
        m_grid = np.linspace(x[:, 0].min(), x[:, 0].max(), 40)
        t_grid = np.linspace(x[:, 1].min(), x[:, 1].max(), 40)
        M, T = np.meshgrid(m_grid, t_grid)

        Z_ex   = griddata(x, func_ex.ravel(),   (M, T), method='cubic', fill_value=np.nan)
        Z_mean = griddata(x, func_mean.ravel(), (M, T), method='cubic', fill_value=np.nan)
        Z_std  = griddata(x, func_std.ravel(),  (M, T), method='cubic', fill_value=np.nan)
        Z_upper = Z_mean + Z_std
        Z_lower = Z_mean - Z_std

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')

        # Exact surface (red, semi-transparent)
        ax.plot_surface(M, T, Z_ex, color='red', alpha=0.35,
                        linewidth=0, edgecolor='none', label='_Exact')
        # Mean surface
        surf = ax.plot_surface(M, T, Z_mean, cmap=cmap, alpha=0.85,
                               linewidth=0.2, edgecolor='none', antialiased=True)
        # Upper/lower confidence bands
        ax.plot_surface(M, T, Z_upper, color='steelblue', alpha=0.15,
                        linewidth=0, edgecolor='none')
        ax.plot_surface(M, T, Z_lower, color='steelblue', alpha=0.15,
                        linewidth=0, edgecolor='none')

        ax.set_xlabel('Moneyness  m = S/K', labelpad=10)
        ax.set_ylabel('Calendar time  t', labelpad=10)
        ax.set_zlabel(zlabel, labelpad=8)
        ax.set_title(title)
        ax.view_init(elev=25, azim=-60)

        cbar = fig.colorbar(surf, ax=ax, shrink=0.45, aspect=12, pad=0.1)
        cbar.set_label(f'Mean {zlabel}')

        # Manual legend (plot_surface doesn't support label)
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='red', alpha=0.35, label='Exact'),
            Patch(facecolor='steelblue', alpha=0.5, label='Mean (colormap)'),
            Patch(facecolor='steelblue', alpha=0.15, label='±1 std band'),
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=8)

    def __plot_posterior_histograms(self, x, func_ex, func_samples, func_mean, func_std,
                                    title, ylabel='σ', n_points=6):
        """
        Posterior distribution histograms at selected (S, t) points.
        Shows how HMC samples distribute at specific locations.
        """
        n_test = len(func_ex)
        # Select points evenly spaced across the test set
        indices = np.linspace(0, n_test - 1, n_points, dtype=int)

        n_cols = min(n_points, 3)
        n_rows = (n_points + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows), squeeze=False)

        for i, pt_idx in enumerate(indices):
            ax = axes[i // n_cols][i % n_cols]
            # Collect this point's value from each HMC sample
            sample_vals = [s[pt_idx, 0] for s in func_samples]

            ax.hist(sample_vals, bins=20, density=True, color='steelblue',
                    alpha=0.7, edgecolor='white', linewidth=0.5)

            # Mark exact, mean, and ±std
            ex_val = func_ex[pt_idx, 0]
            mean_val = func_mean[pt_idx, 0]
            std_val = func_std[pt_idx, 0]

            ax.axvline(ex_val, color='red', lw=2, linestyle='-', label='Exact')
            ax.axvline(mean_val, color='blue', lw=2, linestyle='--', label='Mean')
            ax.axvspan(mean_val - std_val, mean_val + std_val,
                       color='steelblue', alpha=0.15, label='±1 std')

            m_val, t_val = x[pt_idx, 0], x[pt_idx, 1]
            ax.set_title(f'm={m_val:.3f}, t={t_val:.3f}', fontsize=10)
            ax.set_xlabel(ylabel)
            ax.set_ylabel('Density')
            if i == 0:
                ax.legend(prop={'size': 7})

        # Hide unused subplots
        for i in range(n_points, n_rows * n_cols):
            axes[i // n_cols][i % n_cols].set_visible(False)

        fig.suptitle(title, fontsize=13)
        fig.tight_layout()

    def __plot_pred_vs_exact_scatter(self, x, func_ex, func_mean, func_std,
                                      title, ylabel='σ'):
        """
        Predicted vs Exact scatter plot with ±1 std error bars
        and a y=x perfect-fit diagonal.
        """
        y_true = func_ex[:, 0]
        y_pred = func_mean[:, 0]
        y_std = func_std[:, 0]

        lim_lo = float(min(y_true.min(), y_pred.min())) * 0.95 - 0.01
        lim_hi = float(max(y_true.max(), y_pred.max())) * 1.05 + 0.01

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.errorbar(y_true, y_pred, yerr=y_std,
                    fmt='o', alpha=0.65, markersize=4,
                    elinewidth=0.8, capsize=2,
                    color='steelblue', ecolor='lightsteelblue',
                    label='Prediction ± std')
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi],
                'r--', lw=1.5, label='y = x  (perfect fit)')
        ax.set_xlim(lim_lo, lim_hi)
        ax.set_ylim(lim_lo, lim_hi)
        ax.set_xlabel(f'Exact {ylabel}')
        ax.set_ylabel(f'Predicted {ylabel}  (BPINN mean)')
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.set_aspect('equal')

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

    # ===================================================================
    #  3D inverse problem (two-asset) — specialised visualisations
    # ===================================================================

    def __plot_par_recovery_scatter(self, x, par_ex, par_nn, par_std, channel, label):
        """Two-panel plot for parameter recovery: prediction band + histogram."""
        y_true = par_ex[:, channel]
        y_pred = par_nn[:, channel]
        y_err  = par_std[:, channel]
        rel_err = np.mean((y_true - y_pred)**2) / np.mean(y_true**2) * 100
        true_mean = float(np.mean(y_true))
        pred_mean = float(np.mean(y_pred))
        pred_std  = float(np.std(y_pred))

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        # Left panel: prediction ± std band along sorted test points
        ax = axes[0]
        sort_idx = np.argsort(y_true)
        xs = np.arange(len(y_true))
        y_t = y_true[sort_idx]
        y_p = y_pred[sort_idx]
        y_e = y_err[sort_idx]

        ax.fill_between(xs, y_p - y_e, y_p + y_e,
                        color='steelblue', alpha=0.25, label='Pred ± std')
        ax.plot(xs, y_p, 'b-', lw=0.8, alpha=0.7, label=f'Predicted (mean={pred_mean:.4f})')
        ax.plot(xs, y_t, 'r-', lw=1.5, label=f'True (mean={true_mean:.4f})')
        ax.set_xlabel('Test point index (sorted)')
        ax.set_ylabel(label)
        ax.set_title(f'{label}: Prediction vs True  (rel. error {rel_err:.2f}%)')
        ax.legend(fontsize=8)

        # Right panel: prediction distribution histogram
        ax2 = axes[1]
        ax2.hist(y_pred, bins=30, density=False, color='steelblue',
                 alpha=0.7, edgecolor='white', linewidth=0.5, label='BPINN predictions')
        ax2.axvline(true_mean, color='red', lw=2.5, label=f'True mean={true_mean:.4f}')
        ax2.axvline(pred_mean, color='blue', lw=2, linestyle='--', label=f'Pred mean={pred_mean:.4f}')
        ax2.axvspan(pred_mean - pred_std, pred_mean + pred_std,
                    color='steelblue', alpha=0.15, label=f'±1 std ({pred_std:.4f})')
        ax2.set_xlabel(label); ax2.set_ylabel('Count')
        ax2.set_title(f'{label} Distribution')
        ax2.legend(fontsize=8)

        fig.suptitle(f'{label}: Parameter Recovery', fontsize=13)
        fig.tight_layout()

    def __plot_par_global_histogram(self, par_ex, par_nn, par_std, labels, true_vals):
        """
        Global posterior histogram for each parameter channel.
        Shows distribution of predicted values across all test points
        vs the true constant value.
        """
        n_ch = par_nn.shape[1]
        fig, axes = plt.subplots(1, n_ch, figsize=(6 * n_ch, 4.5))
        if n_ch == 1: axes = [axes]
        for ch in range(n_ch):
            ax = axes[ch]
            vals = par_nn[:, ch]
            stds = par_std[:, ch]
            ax.hist(vals, bins=30, density=True, color='steelblue',
                    alpha=0.7, edgecolor='white', linewidth=0.5, label='BPINN predictions')
            ax.axvline(true_vals[ch], color='red', lw=2.5, linestyle='-', label=f'True {labels[ch]}={true_vals[ch]:.3f}')
            mean_val = np.mean(vals)
            ax.axvline(mean_val, color='blue', lw=2, linestyle='--', label=f'Mean={mean_val:.4f}')
            ax.axvspan(mean_val - np.mean(stds), mean_val + np.mean(stds),
                       color='steelblue', alpha=0.15, label='Mean ±1 std')
            ax.set_xlabel(labels[ch]); ax.set_ylabel('Density')
            ax.set_title(f'Posterior of {labels[ch]}')
            ax.legend(fontsize=8)
        fig.suptitle('Parameter Recovery: Posterior Distribution', fontsize=13)
        fig.tight_layout()

    def __plot_par_heatmap_slices(self, x, par_ex, par_nn, par_std, channel, label,
                                   n_slices=4):
        """
        For 3D input (S1, S2, t): fix t at several values, show 2D heatmaps
        of Exact | Predicted | Error for one parameter channel.
        Uses binning to handle scattered (non-grid) data.
        """
        t_all = x[:, 2]
        t_min, t_max = t_all.min(), t_all.max()

        # Pick n_slices evenly spaced t centres
        t_centres = np.linspace(t_min, t_max, n_slices + 2)[1:-1]  # avoid edges
        # Bin half-width: each bin captures ~1/n_slices of the t range
        t_hw = (t_max - t_min) / (2.0 * n_slices)

        n = len(t_centres)
        fig, axes = plt.subplots(n, 3, figsize=(15, 4 * n), squeeze=False)
        fig.suptitle(f'{label} at Fixed Time Slices', fontsize=14, y=1.01)

        for i, t_c in enumerate(t_centres):
            mask = np.abs(t_all - t_c) <= t_hw
            if mask.sum() < 10:
                # Widen bin if too few points
                mask = np.abs(t_all - t_c) <= t_hw * 3
            if mask.sum() < 4:
                for j in range(3):
                    axes[i][j].text(0.5, 0.5, 'Insufficient data', ha='center', va='center',
                                    transform=axes[i][j].transAxes)
                continue

            s1 = x[mask, 0]; s2 = x[mask, 1]
            z_ex   = par_ex[mask, channel]
            z_pred = par_nn[mask, channel]
            z_err  = np.abs(z_pred - z_ex)

            s1g = np.linspace(s1.min(), s1.max(), 30)
            s2g = np.linspace(s2.min(), s2.max(), 30)
            S1G, S2G = np.meshgrid(s1g, s2g)
            pts = np.column_stack([s1, s2])

            vmin = min(z_ex.min(), z_pred.min()); vmax = max(z_ex.max(), z_pred.max())

            for j, (z, ttl, cm) in enumerate([
                (z_ex,   f'Exact {label}',     'RdBu'),
                (z_pred, f'Predicted {label}',  'RdBu'),
                (z_err,  f'|Error|',            'Reds')
            ]):
                ax = axes[i][j]
                Z = griddata(pts, z, (S1G, S2G), method='linear', fill_value=np.nan)
                if j < 2:
                    p = ax.pcolormesh(S1G, S2G, Z, cmap=cm, vmin=vmin, vmax=vmax, shading='auto')
                else:
                    p = ax.pcolormesh(S1G, S2G, Z, cmap=cm, shading='auto')
                fig.colorbar(p, ax=ax)
                ax.set_title(f'{ttl}  (t≈{t_c:.2f})')
                ax.set_xlabel('S₁'); ax.set_ylabel('S₂')
                ax.set_aspect('equal')

        fig.tight_layout()

    def __plot_sol_scatter_3d(self, sol_ex, sol_nn, sol_std):
        """Predicted-vs-Exact scatter for V with error bars."""
        y_true = sol_ex[:, 0]; y_pred = sol_nn[:, 0]; y_err = sol_std[:, 0]
        lo = float(min(y_true.min(), y_pred.min())) * 0.95 - 0.005
        hi = float(max(y_true.max(), y_pred.max())) * 1.05 + 0.005

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.errorbar(y_true, y_pred, yerr=y_err,
                    fmt='o', alpha=0.55, markersize=3, elinewidth=0.6, capsize=1.5,
                    color='steelblue', ecolor='lightsteelblue', label='Prediction ± std')
        ax.plot([lo, hi], [lo, hi], 'r--', lw=1.5, label='y = x')
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel('True V'); ax.set_ylabel('Predicted V')
        rel_err = np.mean((y_true - y_pred)**2) / np.mean(y_true**2) * 100
        ax.set_title(f'Option Price: Predicted vs Exact  (rel. MSE {rel_err:.2f}%)')
        ax.legend(); ax.set_aspect('equal')

    def __plot_par_sample_histograms_3d(self, x, par_ex, par_samples, par_nn, par_std,
                                         channel, label, n_points=6):
        """Posterior histograms at selected test points for one parameter channel."""
        n_test = len(par_ex)
        indices = np.linspace(0, n_test - 1, n_points, dtype=int)

        n_cols = min(n_points, 3)
        n_rows = (n_points + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows), squeeze=False)

        for i, pt_idx in enumerate(indices):
            ax = axes[i // n_cols][i % n_cols]
            sample_vals = np.array([s[pt_idx, channel] for s in par_samples])

            # Auto-select bin count; use counts (not density) for readability
            n_bins = max(10, min(30, len(sample_vals) // 3))
            ax.hist(sample_vals, bins=n_bins, density=False, color='steelblue',
                    alpha=0.7, edgecolor='white', linewidth=0.5)

            ex_val = par_ex[pt_idx, channel]
            mean_val = par_nn[pt_idx, channel]
            std_val = par_std[pt_idx, channel]
            ax.axvline(ex_val, color='red', lw=2, label=f'True={ex_val:.4f}')
            ax.axvline(mean_val, color='blue', lw=2, linestyle='--', label=f'Mean={mean_val:.4f}')
            ax.axvspan(mean_val - std_val, mean_val + std_val,
                       color='steelblue', alpha=0.15, label='±1 std')

            # Widen x-axis to show true value in context
            all_vals = np.concatenate([sample_vals, [ex_val]])
            margin = max(np.ptp(all_vals) * 0.3, std_val * 3, 0.005)
            ax.set_xlim(all_vals.min() - margin, all_vals.max() + margin)

            s1, s2, t = x[pt_idx, 0], x[pt_idx, 1], x[pt_idx, 2]
            ax.set_title(f'S₁={s1:.2f}, S₂={s2:.2f}, t={t:.2f}', fontsize=9)
            ax.set_xlabel(label); ax.set_ylabel('Count')
            if i == 0: ax.legend(fontsize=7)

        for i in range(n_points, n_rows * n_cols):
            axes[i // n_cols][i % n_cols].set_visible(False)
        fig.suptitle(f'Posterior of {label} at Selected Points', fontsize=13)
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

        elif data["sol_ex"][0].shape[1] == 3:
            # ── 3D input (S1, S2, t) — two-asset problems ──
            x_sol = data["sol_ex"][0]       # (N, 3)
            x_par = data["par_ex"][0]       # (N, 3)
            sol_ex = data["sol_ex"][1]      # (N, 1)
            par_ex = data["par_ex"][1]      # (N, n_out_par)
            sol_nn = functions['sol_NN']
            sol_std = functions['sol_std']
            par_nn = functions['par_NN']
            par_std = functions['par_std']

            # 1. V: predicted vs exact scatter
            self.__plot_sol_scatter_3d(sol_ex, sol_nn, sol_std)
            self.__save_plot(self.path_plot, 'v_pred_vs_exact.png')

            if self.only_sol:
                return

            # 2. σ₁, σ₂: predicted vs exact scatter (per channel)
            n_par = par_nn.shape[1]
            par_labels = [f'σ{i+1}' for i in range(n_par)]
            for ch in range(n_par):
                self.__plot_par_recovery_scatter(x_par, par_ex, par_nn, par_std, ch, par_labels[ch])
                self.__save_plot(self.path_plot, f'par{ch+1}_pred_vs_exact.png')

            # 3. Global posterior histograms for σ₁, σ₂
            # Read true values from physics config if available, else use data mean
            true_vals = [float(np.mean(par_ex[:, ch])) for ch in range(n_par)]
            self.__plot_par_global_histogram(par_ex, par_nn, par_std, par_labels, true_vals)
            self.__save_plot(self.path_plot, 'par_global_histograms.png')

            # 4. σ heatmaps at fixed time slices (per channel)
            for ch in range(n_par):
                self.__plot_par_heatmap_slices(x_par, par_ex, par_nn, par_std, ch, par_labels[ch])
                self.__save_plot(self.path_plot, f'par{ch+1}_heatmap_slices.png')

    def plot_nn_samples(self, data, functions, confidence=None):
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
        elif data["sol_ex"][0].shape[1] == 2:
            x_sol = data["sol_ex"][0]
            x_par = data["par_ex"][0]

            # Resolve mean/std from confidence dict
            if confidence is not None:
                sol_conf = (confidence['sol_NN'], confidence['sol_std'])
                par_conf = (confidence['par_NN'], confidence['par_std'])
            else:
                sol_conf = None
                par_conf = None

            # --- V posterior slices (fixed t) ---
            if len(functions['sol_samples']) > 0 and sol_conf is not None:
                self.__plot_posterior_slices_2D(
                    x_sol, data["sol_ex"][1], functions['sol_samples'], sol_conf,
                    title='V posterior samples (fixed t)',
                    label=('moneyness, t', 'V'),
                    n_slices=4, slice_dim=1)
                self.__save_plot(self.path_plot, 'v_posterior_slices_fixedT.png')

            if self.only_sol:
                return

            # --- IV posterior slices (fixed t) ---
            if len(functions['par_samples']) > 0 and par_conf is not None:
                self.__plot_posterior_slices_2D(
                    x_par, data["par_ex"][1], functions['par_samples'], par_conf,
                    title='IV posterior samples (fixed t)',
                    label=('moneyness, t', 'σ'),
                    n_slices=4, slice_dim=1)
                self.__save_plot(self.path_plot, 'iv_posterior_slices_fixedT.png')

                # --- IV posterior slices (fixed S) ---
                self.__plot_posterior_slices_2D(
                    x_par, data["par_ex"][1], functions['par_samples'], par_conf,
                    title='IV posterior samples (fixed S)',
                    label=('moneyness, t', 'σ'),
                    n_slices=4, slice_dim=0)
                self.__save_plot(self.path_plot, 'iv_posterior_slices_fixedS.png')

                # --- V posterior slices (fixed t) for inverse problems ---
                if sol_conf is not None and len(functions['sol_samples']) > 0:
                    self.__plot_posterior_slices_2D(
                        x_sol, data["sol_ex"][1], functions['sol_samples'], sol_conf,
                        title='V posterior samples (fixed t)',
                        label=('moneyness, t', 'V'),
                        n_slices=4, slice_dim=1)
                    self.__save_plot(self.path_plot, 'v_posterior_slices_fixedT.png')

                # --- New: 3D IV surface with confidence band ---
                self.__plot_3d_surface_with_ci(
                    x_par, data["par_ex"][1], par_conf[0], par_conf[1],
                    title='IV Volatility Surface with Confidence Band',
                    zlabel='σ', cmap='coolwarm')
                self.__save_plot(self.path_plot, 'iv_3d_surface_ci.png')

                # --- New: 3D V surface with confidence band ---
                if sol_conf is not None:
                    self.__plot_3d_surface_with_ci(
                        x_sol, data["sol_ex"][1], sol_conf[0], sol_conf[1],
                        title='Option Price Surface with Confidence Band',
                        zlabel='V', cmap='viridis')
                    self.__save_plot(self.path_plot, 'v_3d_surface_ci.png')

                # --- New: IV posterior histograms ---
                self.__plot_posterior_histograms(
                    x_par, data["par_ex"][1], functions['par_samples'],
                    par_conf[0], par_conf[1],
                    title='IV Posterior Distribution at Selected Points',
                    ylabel='σ', n_points=6)
                self.__save_plot(self.path_plot, 'iv_posterior_histograms.png')

                # --- New: IV predicted vs exact scatter ---
                self.__plot_pred_vs_exact_scatter(
                    x_par, data["par_ex"][1], par_conf[0], par_conf[1],
                    title='IV: Predicted vs Exact', ylabel='σ')
                self.__save_plot(self.path_plot, 'iv_pred_vs_exact.png')

                # --- New: V predicted vs exact scatter ---
                if sol_conf is not None:
                    self.__plot_pred_vs_exact_scatter(
                        x_sol, data["sol_ex"][1], sol_conf[0], sol_conf[1],
                        title='V: Predicted vs Exact', ylabel='V')
                    self.__save_plot(self.path_plot, 'v_pred_vs_exact.png')

        elif data["sol_ex"][0].shape[1] == 3:
            # ── 3D input (S1, S2, t) — two-asset posterior samples ──
            x_par = data["par_ex"][0]
            par_ex = data["par_ex"][1]
            par_samples = functions['par_samples']

            if self.only_sol or len(par_samples) == 0 or confidence is None:
                return

            par_nn  = confidence['par_NN']
            par_std = confidence['par_std']
            n_par = par_nn.shape[1]
            par_labels = [f'σ{i+1}' for i in range(n_par)]

            # Posterior histograms at selected points (per channel)
            for ch in range(n_par):
                self.__plot_par_sample_histograms_3d(
                    x_par, par_ex, par_samples, par_nn, par_std,
                    ch, par_labels[ch], n_points=6)
                self.__save_plot(self.path_plot, f'par{ch+1}_posterior_histograms.png')

    def plot_losses(self, losses):
        """ Generates the plots of MSE and log-likelihood """
        if self.split_epoch is not None and self.split_epoch < len(losses[0].get('Total', [])):
            self.__plot_train_split(losses[0], "Loss.png",    "Mean Squared Error", self.split_epoch)
            self.__plot_train_split(losses[1], "LogLoss.png", "Loss (Log-Likelihood)", self.split_epoch)
        else:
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
