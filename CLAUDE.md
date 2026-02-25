# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

BPINNs is a comprehensive library for Physics-Informed Deep Learning under uncertainty. It implements Bayesian Physics-Informed Neural Networks (B-PINNs) for solving forward and inverse PDE problems with noisy data.

## Environment Setup

Python 3.10.* required with TensorFlow 2.9.1 (CPU).

```bash
# Windows
py -m venv .\my_env_name
my_env_name\scripts\activate
pip install -r requirements.txt

# Mac/Linux
virtualenv .\my_env_name
source my_env_name\bin\activate
pip install -r requirements.txt
```

## Running Experiments

### Main execution script
```bash
python src/main.py
```

The main script (src/main.py:21) selects the configuration via `switch_configuration()`. Edit this function call to change which configuration is used (default: "HMC_lap_sin").

### Generate new datasets
```bash
python src/main_data.py
```

Generates dataset files in the `data/` directory. Edit src/main_data.py:6 to specify problem type and case name.

### Load and visualize existing results
```bash
python src/main_loader.py
```

Interactive script to browse and plot results from the `outs/` directory.

## Configuration System

All experiment parameters are specified in JSON files in `config/best_models/`. Each configuration file defines:

- **general**: problem type, case name, initialization method, training method
- **num_points**: number of solution/parameter/boundary/PDE collocation points
- **uncertainty**: noise levels for each data type
- **architecture**: activation function, number of layers and neurons
- **losses**: which loss terms to enable (data_u, data_f, data_b, pde, prior)
- **metrics**: which metrics to track
- **utils**: random seed, debug/save/generation flags
- **method-specific params**: e.g., HMC parameters (epochs, burn_in, HMC_skip, HMC_L, HMC_dt, HMC_eta)

## Architecture Overview

### Training Pipeline (main.py)

1. **Parameter Setup**: Load configuration from JSON, parse command-line args, combine into `Param` object
2. **Dataset Creation**: Generate or load dataset files (.npy arrays) via `DataGenerator` and `Dataset` classes
3. **Model Building**: Initialize `BayesNN` with equation-specific constraints
4. **Training**: `Trainer` manages pre-training (optional, typically ADAM) and main training (ADAM/HMC/SVGD/VI)
5. **Evaluation**: Compute mean/std predictions, draw samples, calculate errors
6. **Saving**: Store parameters, errors, predictions, network weights in `outs/` directory structure
7. **Plotting**: Generate and display loss history and prediction plots

### Network Hierarchy

The Bayesian Neural Network uses multiple inheritance:

```
CoreNN (basic fully-connected network)
  ├── LossNN (loss computation with equation constraints)
  └── PredNN (predictions and post-processing)
      └── BayesNN (combines both, manages history)
```

- **CoreNN** (networks/CoreNN.py): Builds TensorFlow Sequential model, handles forward pass, manages network parameters via `Theta` class
- **LossNN** (networks/LossNN.py): Computes physics-informed losses using equation residuals
- **PredNN** (networks/PredNN.py): Generates predictions, computes mean/std, draws posterior samples
- **BayesNN** (networks/BayesNN.py): Top-level class combining loss and prediction functionality, tracks training history

### Training Algorithms

Located in `src/algorithms/`, each implements its own training loop:

- **ADAM**: Adaptive Moment Estimation (deterministic optimization)
- **HMC**: Hamiltonian Monte Carlo (MCMC sampling)
- **SVGD**: Stein Variational Gradient Descent (particle-based variational inference)
- **VI**: Variational Inference (parametric distribution approximation)

The `Trainer` class (algorithms/Trainer.py) manages pre-training and main training phases, switching between algorithms via pattern matching.

### Equation System

Each problem type (Laplace, Oscillator, Regression) has:

- **Equation class** (equations/): Defines `comp_residual()` method computing PDE residual using automatic differentiation
- **Dataset config** (datasets/config/): Specifies functions, domains, mesh resolution
- **Dataset template** (datasets/template/): Defines physical/computational domains, input/output dimensions

The `Operators.py` module provides differential operators (gradient, divergence, etc.) using TensorFlow's GradientTape.

### Data Organization

- **data/**: Raw .npy arrays organized by problem type
  - `dom_bnd.npy`, `sol_bnd.npy`: Boundary coordinates and values
  - `dom_pde.npy`: Collocation points for PDE residual
  - `dom_sol.npy`, `sol_train.npy`: Solution fitting data
  - `dom_par.npy`, `par_train.npy`: Parametric field data
  - `dom_test.npy`, `sol_test.npy`, `par_test.npy`: Test data

- **outs/**: Results organized as `{problem}/{case}/{test_name}/`
  - `log/`: parameters.txt, errors.txt, keys.txt
  - `plot/`: generated figures
  - `thetas/`: network parameters
  - `values/`: network predictions

### Utility Modules

- **utility/switcher.py**: Maps problem names to dataset configs, equations, and configuration files
- **utility/directories.py**: Creates output directory structure
- **setup/param.py**: Parses and combines JSON config with command-line arguments
- **postprocessing/Storage.py**: Saves/loads results, parameters, network weights
- **postprocessing/Plotter.py**: Generates loss history and prediction plots

## Key Design Patterns

1. **Physical vs Computational Domains**: The code distinguishes between physical problem dimensions (phys_dim, phys_dom) and computational/neural network dimensions (comp_dim, comp_dom). This allows flexibility in how problems are represented internally.

2. **Theta Class**: Network parameters (weights/biases) are wrapped in a `Theta` class (networks/Theta.py) with overloaded operators for easier manipulation during MCMC and variational inference.

3. **Configuration Switching**: The `utility/switcher.py` module maps string identifiers to appropriate dataset configs, equation classes, and configuration files using dictionary lookups.

4. **Loss Dictionary Structure**: Losses are tracked as tuple of two dictionaries: `(pst, llk)` for posterior and log-likelihood components, with keys for each loss term plus "Total".

5. **Command-Line Override**: JSON config parameters can be overridden via command-line arguments, allowing quick experimentation without editing config files.
