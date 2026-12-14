"""
solvers_botorch.py - BoTorch-based baselines for AIChE J. revision 1.

Requires torch + botorch (see requirements-botorch.txt); the rest of the
package does not import this module.

solve_blackbox_cei  (reviewer comment 1)
    Full-space BO over [x^{WB}, x^{BB}] with constrained Expected Improvement
    (Gardner et al., 2014) in its log form (LogCEI, Ament et al., 2023).
    Independent GPs model the objective and each constraint g_k (g_k <= 0
    feasible). Until a feasible point is observed, the acquisition is the log
    probability of feasibility. The initial design is identical to
    solvers.solve_blackbox_bo for the same seed, so runs are paired.

solve_bilevel_logei  (control for reviewer comment 1)
    The bilevel method of solvers.solve_bilevel_bo with only the outer
    surrogate/acquisition replaced by a BoTorch GP + LogEI. Inner solver,
    adaptive penalty for infeasible inner problems, and initial design are
    identical to solve_bilevel_bo, so comparing it with solve_blackbox_cei
    isolates the decomposition with the GP library and acquisition held fixed.

GP model (both): botorch SingleTaskGP defaults (RBF-ARD kernel with
dimension-scaled lognormal length-scale prior, Standardize outcome
transform), inputs scaled to [0,1]^d, fitted with fit_gpytorch_mll.
Acquisition optimization: optimize_acqf(q=1, num_restarts, raw_samples).
"""

import time

import numpy as np
import torch
from scipy.stats.qmc import LatinHypercube

from botorch.acquisition.analytic import (
    LogConstrainedExpectedImprovement,
    LogExpectedImprovement,
    LogProbabilityOfFeasibility,
)
from botorch.fit import fit_gpytorch_mll
from botorch.models import ModelListGP, SingleTaskGP
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

from functions import BiLevelProblem
from solvers import _adaptive_penalty_scale, _constraint_penalty

FEAS_TOL = 1e-6  # same tolerance as solvers.py
DTYPE = torch.double


def _finite(col: np.ndarray) -> np.ndarray:
    """Replace non-finite entries with a value just beyond the finite range."""
    col = np.asarray(col, dtype=float).copy()
    ok = np.isfinite(col)
    if not ok.all():
        hi = col[ok].max() if ok.any() else 0.0
        span = np.ptp(col[ok]) if ok.sum() > 1 else 1.0
        col[~ok] = hi + max(span, 1.0)
    return col


def _fit_gp(X: torch.Tensor, y: np.ndarray) -> SingleTaskGP:
    """Fit a botorch SingleTaskGP (default priors, Standardize) to one output."""
    Y = torch.as_tensor(_finite(y), dtype=DTYPE).unsqueeze(-1)
    model = SingleTaskGP(X, Y)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def _next_point(acq, n_dim: int, num_restarts: int, raw_samples: int) -> np.ndarray:
    bounds = torch.stack([torch.zeros(n_dim, dtype=DTYPE),
                          torch.ones(n_dim, dtype=DTYPE)])
    cand, _ = optimize_acqf(acq, bounds=bounds, q=1,
                            num_restarts=num_restarts, raw_samples=raw_samples)
    return cand.detach().numpy().reshape(-1)


def _best_index(Y_true: np.ndarray, feasible: np.ndarray,
                G: np.ndarray | None, maximize: bool) -> int:
    """Best feasible observation; else least-violating (as in solvers.py)."""
    if G is None:
        return int(np.argmax(Y_true) if maximize else np.argmin(Y_true))
    if np.any(feasible):
        cand = np.where(feasible, Y_true, -np.inf if maximize else np.inf)
        return int(np.argmax(cand) if maximize else np.argmin(cand))
    return int(np.argmin(np.max(G, axis=1)))


# =============================================================================
# Full-space constrained EI
# =============================================================================

def solve_blackbox_cei(
    problem: BiLevelProblem,
    n_iterations: int = 200,
    n_initial: int = 50,
    seed: int = 42,
    num_restarts: int = 10,
    raw_samples: int = 512,
    verbose: bool = False,
    return_history: bool = True,
) -> dict:
    """Full-space BO with LogCEI. Same initial design as solve_blackbox_bo.

    Returns a dict with the same keys as solvers.solve_blackbox_bo, plus
    'acq_type' (per BO iteration: 'logcei', 'logpof', 'logei' or 'random').
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    problem.reset_counters()

    x_lower, x_upper = problem.get_full_bounds()
    n_x = problem.n_x_wb + problem.n_x_bb
    has_constraints = problem.g is not None and problem.n_g > 0
    maximize = problem.maximize
    sign = -1.0 if maximize else 1.0  # GP models sign * J, minimized

    # Initial design: identical to solve_blackbox_bo
    X_lhs = LatinHypercube(d=n_x, seed=seed).random(n=n_initial)
    X_sample = list(x_lower + X_lhs * (x_upper - x_lower))
    Y_true, G_sample = [], []
    for x in X_sample:
        J_val, g_val = problem.evaluate_blackbox_with_constraints(x)
        Y_true.append(J_val)
        G_sample.append(g_val if has_constraints else np.array([]))

    iter_times, acq_types = [], []
    for i in range(n_iterations):
        t0 = time.perf_counter()
        X_arr = np.asarray(X_sample)
        X_t = torch.as_tensor((X_arr - x_lower) / (x_upper - x_lower), dtype=DTYPE)
        obj = sign * np.asarray(Y_true, dtype=float)
        try:
            if has_constraints:
                G_arr = np.asarray(G_sample)
                feas = np.all(G_arr <= FEAS_TOL, axis=1)
                models = [_fit_gp(X_t, obj)] + [_fit_gp(X_t, G_arr[:, k])
                                                 for k in range(problem.n_g)]
                model = ModelListGP(*models)
                cons = {k + 1: (None, 0.0) for k in range(problem.n_g)}
                if np.any(feas):
                    acq = LogConstrainedExpectedImprovement(
                        model, best_f=float(obj[feas].min()), objective_index=0,
                        constraints=cons, maximize=False)
                    acq_types.append('logcei')
                else:
                    acq = LogProbabilityOfFeasibility(model, constraints=cons)
                    acq_types.append('logpof')
            else:
                model = _fit_gp(X_t, obj)
                acq = LogExpectedImprovement(model, best_f=float(obj.min()),
                                             maximize=False)
                acq_types.append('logei')
            x_unit = _next_point(acq, n_x, num_restarts, raw_samples)
        except Exception as e:  # numerical failure: random point, as in solvers.py
            if verbose:
                print(f"    iteration {i + 1}: {type(e).__name__}: {e}; random point")
            x_unit = rng.uniform(size=n_x)
            acq_types.append('random')

        x_next = x_lower + np.clip(x_unit, 0.0, 1.0) * (x_upper - x_lower)
        J_next, g_next = problem.evaluate_blackbox_with_constraints(x_next)
        X_sample.append(x_next)
        Y_true.append(J_next)
        G_sample.append(g_next if has_constraints else np.array([]))
        iter_times.append(time.perf_counter() - t0)

    X_arr = np.asarray(X_sample)
    Y_arr = np.asarray(Y_true, dtype=float)
    G_arr = np.asarray(G_sample) if has_constraints else None
    feas = (np.all(G_arr <= FEAS_TOL, axis=1) if has_constraints
            else np.ones(len(Y_arr), dtype=bool))
    best_idx = _best_index(Y_arr, feas, G_arr, maximize)
    best_x_wb, best_x_bb = problem.split_x(X_arr[best_idx])

    results = {
        'best_x': X_arr[best_idx],
        'best_x_wb': best_x_wb,
        'best_x_bb': best_x_bb,
        'best_J': Y_arr[best_idx],
        'n_fbb_evals': problem.n_fbb_evals,
        'acq_type': acq_types,
    }
    if has_constraints:
        results['best_g'] = G_arr[best_idx]
        results['is_feasible'] = bool(feas[best_idx])
    if return_history:
        results['X_history'] = X_arr
        results['Y_history'] = Y_arr
        results['iter_times'] = np.asarray(iter_times)
        if has_constraints:
            results['G_history'] = G_arr

    if verbose:
        print(f"BB-cEI on {problem.name}: best J = {results['best_J']:.6g} "
              f"(optimal {problem.J_optimal}), feasible = {results.get('is_feasible', True)}")
    return results


# =============================================================================
# Bilevel BO with BoTorch LogEI outer loop (control)
# =============================================================================

def solve_bilevel_logei(
    problem: BiLevelProblem,
    n_iterations: int = 200,
    n_initial: int = 50,
    seed: int = 42,
    n_inner_starts: int = 20,
    inner_solver: str = 'multistart',
    num_restarts: int = 10,
    raw_samples: int = 512,
    verbose: bool = False,
    return_history: bool = True,
) -> dict:
    """solve_bilevel_bo with a BoTorch GP + LogEI outer loop.

    Initial design, inner solves (including RNG use), feasibility check and
    adaptive penalty are the same as solvers.solve_bilevel_bo, so the first
    n_initial evaluations are identical for the same seed.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    problem.reset_counters()
    has_constraints = problem.g is not None and problem.n_g > 0
    maximize = problem.maximize
    sign = -1.0 if maximize else 1.0
    lo, hi = problem.x_bb_lower, problem.x_bb_upper

    X_bb, X_wb, Y_true, G_sample, feas, Y_feas_gp = [], [], [], [], [], []

    def evaluate(x_bb):
        J_val, x_wb = problem.evaluate_bilevel(
            x_bb, n_starts=n_inner_starts, rng=rng, return_x_wb=True,
            inner_solver=inner_solver)
        if has_constraints:
            g_val = problem.g(x_wb, problem.fbb(x_bb))
            ok = bool(np.all(g_val <= FEAS_TOL))
        else:
            g_val, ok = np.array([]), True
        X_bb.append(x_bb)
        X_wb.append(x_wb)
        Y_true.append(J_val)
        G_sample.append(g_val)
        feas.append(ok)
        if ok:
            Y_feas_gp.append(sign * J_val)

    # Penalized GP targets, with exactly the bookkeeping of solve_bilevel_bo:
    # initial points use the scale computed after the initial design; each
    # later point uses the scale current when it is observed (not recomputed).
    X_lhs = LatinHypercube(d=problem.n_x_bb, seed=seed).random(n=n_initial)
    for x_bb in lo + X_lhs * (hi - lo):
        evaluate(x_bb)
    scale = _adaptive_penalty_scale(np.asarray(Y_feas_gp), sign)
    y_gp = [sign * J + _constraint_penalty(g, scale)
            for J, g in zip(Y_true, G_sample)]

    iter_times = []
    for i in range(n_iterations):
        t0 = time.perf_counter()
        X_t = torch.as_tensor((np.asarray(X_bb) - lo) / (hi - lo), dtype=DTYPE)
        y_arr = np.asarray(y_gp)
        try:
            model = _fit_gp(X_t, y_arr)
            acq = LogExpectedImprovement(model, best_f=float(y_arr.min()),
                                         maximize=False)
            x_unit = _next_point(acq, problem.n_x_bb, num_restarts, raw_samples)
        except Exception as e:
            if verbose:
                print(f"    iteration {i + 1}: {type(e).__name__}: {e}; random point")
            x_unit = rng.uniform(size=problem.n_x_bb)
        evaluate(lo + np.clip(x_unit, 0.0, 1.0) * (hi - lo))
        if feas[-1]:
            scale = _adaptive_penalty_scale(np.asarray(Y_feas_gp), sign)
        y_gp.append(sign * Y_true[-1] + _constraint_penalty(G_sample[-1], scale))
        iter_times.append(time.perf_counter() - t0)

    Y_arr = np.asarray(Y_true, dtype=float)
    feas = np.asarray(feas)
    G_arr = np.asarray(G_sample) if has_constraints else None
    best_idx = _best_index(Y_arr, feas, G_arr, maximize)

    results = {
        'best_x_bb': np.asarray(X_bb)[best_idx],
        'best_x_wb': X_wb[best_idx],
        'best_J': Y_arr[best_idx],
        'n_fbb_evals': problem.n_fbb_evals,
    }
    if has_constraints:
        results['best_g'] = G_arr[best_idx]
        results['is_feasible'] = bool(feas[best_idx])
    if return_history:
        results['X_bb_history'] = np.asarray(X_bb)
        results['X_wb_history'] = X_wb
        results['Y_history'] = Y_arr
        results['iter_times'] = np.asarray(iter_times)
        if has_constraints:
            results['G_history'] = G_arr
            results['Feasible_history'] = feas

    if verbose:
        print(f"Bi-BO-LogEI on {problem.name}: best J = {results['best_J']:.6g} "
              f"(optimal {problem.J_optimal})")
    return results
