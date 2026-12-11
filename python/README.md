# Multi-Scale Bayesian Optimization (Python)

A framework for simultaneous process and material co-design using bi-level Bayesian optimization. Instead of running BO over all variables (curse of dimensionality), this approach uses BO only for the black-box (material) variables while solving the white-box (process) optimization with an NLP or global solver at each BO iteration.

Code repository: <https://github.com/Baldea-Group/HybridBayesianOptimization> (this folder is `python/`).

This code extends the MATLAB implementation in [`../matlab/`](../matlab/) to a 13-problem benchmark suite. For the original CSTR case study and published paper, see [Baldea (2026)](https://doi.org/10.1002/aic.70228).

## Setup

Requires Python >= 3.9. All commands below are run from this `python/` folder.

```bash
conda activate bo
pip install -r requirements.txt
```

Dependencies: NumPy, SciPy (>= 1.7 for `scipy.stats.qmc`), scikit-learn, Matplotlib.

## Quick Start

```bash
# Run the comparison on all benchmark problems
python run_comparison.py --problems all --acq ei --n_iter 50 --n_reps 5

# Run the minimization subset only
python run_comparison.py --problems cobalt --n_iter 100 --n_init 12

# Sweep over hyperparameters
python run_comparison.py --acq ei --n_init_sweep 1 5 20 50 --n_iter 200 --n_reps 10 \
    --xi_sweep 0.001 0.01 0.05 0.1 0.2 0.5 1.0

# Validate test problems
python functions.py
```

## Repository Structure

```text
.
|-- functions.py                       # BiLevelProblem dataclass and the 13 test problems
|-- solvers.py                         # Multi-start SLSQP, Basin-Hopping, black-box BO, bi-level BO
|-- run_comparison.py                  # Experiment runner with results caching
|-- run_single_job.py                  # One (problem, n_init, xi, rep) job, used for TACC runs
|-- plotting.py                        # Plotting functions (regret, timing, comparisons)
|-- generate_sfr_figures.py            # Small-Feasible-Region search figures for the paper
|-- utils.py                           # Shared paths and utility functions
|-- _benchmark_solvers.py              # Inner-loop / full-space solver benchmark (SI tables)
|-- _tune_basinhopping.py, _tune_bh*.py  # Basin-Hopping tuning scripts
|
|-- tacc_generate_launcher_commands.py # Writes tacc_launcher_commands.txt (one job per line)
|-- tacc_launcher_commands.txt         # The 2,730 jobs of the submitted sweep
|-- tacc_launch.slurm                  # SLURM script (Lonestar6, pylauncher)
|
|-- results_parallel/                  # Per-job result pickles + solver benchmark JSON
|-- Notebooks/                         # Analysis notebooks (analyze_results.ipynb makes paper figures)
|-- figures/                           # Quick-reference regret plots (PNG)
|-- _archive/                          # Archived results
`-- presentation.mplstyle              # Matplotlib style for presentations
```

The LaTeX manuscript is not part of this repository. `generate_sfr_figures.py` and
`Notebooks/analyze_results.ipynb` save publication figures to `utils.REPORT_FIGS_DIR`,
which is the `Report/figs/` folder next to the clone when it exists (else `python/Report/figs/`).

## Method

**Bi-level structure:**

- **Outer loop** (BO over x_bb): `min J(x_wb*, y)` where `y = f_bb(x_bb)`
- **Inner loop** (NLP over x_wb): `x_wb* = argmin { J(x_wb, y) | g(x_wb, y) <= 0 }`

The black-box function `f_bb` maps black-box (material) variables to intermediate outputs `y`. The white-box objective `J` and constraints `g` are solved by the inner solver (multi-start SLSQP or Basin-Hopping) at each BO iteration. Inner solutions are checked for feasibility, and reported incumbents are always feasible; global optimality of each inner solve is not certified.

## Benchmark Problems

| Problem                 | Dims (x_wb + x_bb) | Constraints | Type |
|-------------------------|--------------------|-------------|------|
| Small-Feasible-Region   | 1 + 1              | 1           | min  |
| Small-Feasible-Region-2 | 1 + 1              | 1           | min  |
| Rastrigin               | 2 + 1              | 0           | min  |
| Toy-Hydrology           | 1 + 1              | 2           | min  |
| Rosen-Suzuki            | 2 + 2              | 3           | min  |
| CSTR                    | 3 + 2              | 2           | max  |
| Heat-Exchanger          | 3 + 2              | 2           | min  |
| PSA                     | 3 + 2              | 2           | min  |
| Batch-Reactor           | 3 + 2              | 2           | min  |
| Distillation            | 3 + 2              | 3           | min  |
| Evaporator              | 3 + 2              | 2           | min  |
| Membrane                | 3 + 2              | 2           | min  |
| Williams-Otto           | 3 + 2              | 2           | max  |

## Acquisition Functions

| Name       | Description                                  |
|------------|----------------------------------------------|
| `ei`       | Expected Improvement (default)               |
| `pi`       | Probability of Improvement                   |
| `lcb`      | Lower Confidence Bound                       |
| `mwb2`     | Modified Watson-Barnes 2 (from COBALT paper) |
| `thompson` | Thompson Sampling                            |

## Running on TACC

```bash
# Write tacc_launcher_commands.txt (13 problems x 3 n_init x 7 xi x n_reps)
python tacc_generate_launcher_commands.py --n_iter 200 --n_reps 10 --acq ei --outdir results_parallel

# Submit to Lonestar6 (allocation, wall time and conda env are set in the script)
sbatch tacc_launch.slurm
```

Each job writes one pickle, `results_parallel/<problem>_ninit<n>_xi<xi>_it<rep>.pkl`, holding the settings and the results of all solvers for that repetition. Jobs whose pickle already exists with matching settings are skipped.

## Reproducing the submitted results (AIChE J.)

The code and results used for the AIChE Journal submission are tagged `aiche-submission` (commit `3ddc3a7`):

```bash
git checkout aiche-submission
```

At that tag the files sit at the repository root; they were moved into `python/` later without content changes. As-run settings, which are also stored in each pickle's `settings` dict:

- n_iter = 200; n_init in {5, 25, 50}; xi in {0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0}; 10 reps with seeds 42-51; EI acquisition.
- Inner multi-start SLSQP: 20 uniform-random starts. Inner Basin-Hopping: 200 iterations.
- Full-space baselines: 20-start SLSQP and 1,000-iteration Basin-Hopping.

The revision code is developed on branch `AIChE-rev-1` and will be tagged on release.
