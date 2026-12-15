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

solve_bilevel_cei  (matched pair of solve_blackbox_cei)
    The bilevel method with the outer loop using exactly the LogCEI
    machinery of solve_blackbox_cei: one GP for the objective J and one per
    constraint g_k, all evaluated at the inner solver's returned x^{WB}.
    Infeasible x^{BB} are therefore learned by the constraint GPs instead of
    a penalty.

solve_blackbox_logei  (matched pair of solve_bilevel_logei)
    Full-space BO with a BoTorch GP + LogEI on the adaptively penalized
    objective, with the penalty bookkeeping of solvers.solve_blackbox_bo.

solve_bilevel_logei  (matched pair of solve_blackbox_logei)
    The bilevel method of solvers.solve_bilevel_bo with only the outer
    surrogate/acquisition replaced by a BoTorch GP + LogEI. Inner solver,
    adaptive penalty for infeasible inner problems, and initial design are
    identical to solve_bilevel_bo.

Matched pairs: each full-space / bilevel pair uses the same surrogate,
acquisition, acquisition optimizer and constraint handling, so comparing
the two isolates the decomposition. Full-space solvers use the initial
design of solvers.solve_blackbox_bo, bilevel solvers that of
solvers.solve_bilevel_bo (same seed).

GP model (all): botorch SingleTaskGP (RBF-ARD kernel with dimension-scaled
lognormal length-scale prior, LogNormal(-4, 1) noise prior, Standardize
outcome transform), inputs scaled to [0,1]^d, fitted with fit_gpytorch_mll.
The likelihood noise is bounded to [1e-4, NOISE_MAX] (standardized units).
BoTorch's default has no upper bound; with penalized outliers the fitted
noise can then grow so large that re-sampling a point never reduces its
uncertainty, and the acquisition proposes the same point repeatedly. The
sklearn GP of solvers.py bounds its noise to <= 0.1 for the same reason, and
the objectives here are deterministic.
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
from gpytorch.constraints import Interval
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import LogNormalPrior

from functions import BiLevelProblem
from solvers import _adaptive_penalty_scale, _constraint_penalty

FEAS_TOL = 1e-6  # same tolerance as solvers.py
DTYPE = torch.double
NOISE_MIN = 1e-4   # botorch's MIN_INFERRED_NOISE_LEVEL
NOISE_MAX = 1e-1   # same upper bound as the sklearn WhiteKernel in solvers.py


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
    prior = LogNormalPrior(loc=-4.0, scale=1.0)  # botorch default noise prior
    lik = GaussianLikelihood(noise_prior=prior, noise_constraint=Interval(
        NOISE_MIN, NOISE_MAX, initial_value=prior.mode))
    model = SingleTaskGP(X, Y, likelihood=lik)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def _next_point(acq, n_dim: int, num_restarts: int, raw_samples: int) -> np.ndarray:
    bounds = torch.stack([torch.zeros(n_dim, dtype=DTYPE),
                          torch.ones(n_dim, dtype=DTYPE)])
    cand, _ = optimize_acqf(acq, bounds=bounds, q=1,
                            num_restarts=num_restarts, raw_samples=raw_samples)
    return cand.detach().numpy().reshape(-1)


def _cei_acquisition(X_t: torch.Tensor, obj: np.ndarray, G_arr, n_g: int):
    """LogCEI (or LogPoF before any feasible point, LogEI if unconstrained).

    Shared by solve_blackbox_cei and solve_bilevel_cei so the pair uses the
    same technique. obj is the GP-space objective (minimized); G_arr holds
    g_k for every observation (g_k <= 0 feasible). Returns (acq, acq_type).
    """
    if n_g == 0:
        model = _fit_gp(X_t, obj)
        return LogExpectedImprovement(model, best_f=float(obj.min()), maximize=False), 'logei'
    feas = np.all(G_arr <= FEAS_TOL, axis=1)
    model = ModelListGP(_fit_gp(X_t, obj), *[_fit_gp(X_t, G_arr[:, k]) for k in range(n_g)])
    cons = {k + 1: (None, 0.0) for k in range(n_g)}
    if np.any(feas):
        return LogConstrainedExpectedImprovement(
            model, best_f=float(obj[feas].min()), objective_index=0,
            constraints=cons, maximize=False), 'logcei'
    return LogProbabilityOfFeasibility(model, constraints=cons), 'logpof'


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
            acq, kind = _cei_acquisition(
                X_t, obj, np.asarray(G_sample) if has_constraints else None,
                problem.n_g if has_constraints else 0)
            acq_types.append(kind)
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


# =============================================================================
# Matched pairs: full-space LogEI + penalty, bilevel LogCEI
# =============================================================================

def solve_blackbox_logei(
    problem: BiLevelProblem,
    n_iterations: int = 200,
    n_initial: int = 50,
    seed: int = 42,
    num_restarts: int = 10,
    raw_samples: int = 512,
    verbose: bool = False,
    return_history: bool = True,
) -> dict:
    """Full-space BO with a BoTorch GP + LogEI on the adaptively penalized objective.

    Matched pair of solve_bilevel_logei. Initial design and penalty bookkeeping
    are those of solvers.solve_blackbox_bo: initial points are penalized with
    the scale computed after the design, later points with the scale current
    when they are observed.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    problem.reset_counters()

    x_lower, x_upper = problem.get_full_bounds()
    n_x = problem.n_x_wb + problem.n_x_bb
    has_constraints = problem.g is not None and problem.n_g > 0
    maximize = problem.maximize
    sign = -1.0 if maximize else 1.0

    X_sample, Y_true, G_sample, feas, Y_feas_gp = [], [], [], [], []

    def evaluate(x):
        J_val, g_val = problem.evaluate_blackbox_with_constraints(x)
        g_val = g_val if has_constraints else np.array([])
        ok = (not has_constraints) or bool(np.all(g_val <= FEAS_TOL))
        X_sample.append(x)
        Y_true.append(J_val)
        G_sample.append(g_val)
        feas.append(ok)
        if ok:
            Y_feas_gp.append(sign * J_val)

    X_lhs = LatinHypercube(d=n_x, seed=seed).random(n=n_initial)
    for x in x_lower + X_lhs * (x_upper - x_lower):
        evaluate(x)
    scale = _adaptive_penalty_scale(np.asarray(Y_feas_gp), sign)
    y_gp = [sign * J + _constraint_penalty(g, scale) for J, g in zip(Y_true, G_sample)]

    iter_times, acq_types = [], []
    for i in range(n_iterations):
        t0 = time.perf_counter()
        X_t = torch.as_tensor((np.asarray(X_sample) - x_lower) / (x_upper - x_lower), dtype=DTYPE)
        y_arr = np.asarray(y_gp)
        try:
            model = _fit_gp(X_t, y_arr)
            acq = LogExpectedImprovement(model, best_f=float(y_arr.min()), maximize=False)
            x_unit = _next_point(acq, n_x, num_restarts, raw_samples)
            acq_types.append('logei')
        except Exception as e:
            if verbose:
                print(f"    iteration {i + 1}: {type(e).__name__}: {e}; random point")
            x_unit = rng.uniform(size=n_x)
            acq_types.append('random')
        evaluate(x_lower + np.clip(x_unit, 0.0, 1.0) * (x_upper - x_lower))
        if feas[-1]:
            scale = _adaptive_penalty_scale(np.asarray(Y_feas_gp), sign)
        y_gp.append(sign * Y_true[-1] + _constraint_penalty(G_sample[-1], scale))
        iter_times.append(time.perf_counter() - t0)

    X_arr = np.asarray(X_sample)
    Y_arr = np.asarray(Y_true, dtype=float)
    feas = np.asarray(feas)
    G_arr = np.asarray(G_sample) if has_constraints else None
    best_idx = _best_index(Y_arr, feas, G_arr, maximize)
    best_x_wb, best_x_bb = problem.split_x(X_arr[best_idx])
    results = {
        'best_x': X_arr[best_idx], 'best_x_wb': best_x_wb, 'best_x_bb': best_x_bb,
        'best_J': Y_arr[best_idx], 'n_fbb_evals': problem.n_fbb_evals, 'acq_type': acq_types,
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
    return results


def solve_bilevel_cei(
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
    """Bilevel BO with the LogCEI outer loop of solve_blackbox_cei (matched pair).

    The objective GP models sign * J and one GP per constraint models g_k, all
    at the inner solver's returned x^{WB} (for an infeasible x^{BB} that is the
    inner solver's lowest-objective point, as in solve_bilevel_bo). No penalty
    is used. Initial design and inner solves are those of solve_bilevel_bo.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    problem.reset_counters()
    has_constraints = problem.g is not None and problem.n_g > 0
    maximize = problem.maximize
    sign = -1.0 if maximize else 1.0
    lo, hi = problem.x_bb_lower, problem.x_bb_upper

    X_bb, X_wb, Y_true, G_sample, feas = [], [], [], [], []

    def evaluate(x_bb):
        J_val, x_wb = problem.evaluate_bilevel(
            x_bb, n_starts=n_inner_starts, rng=rng, return_x_wb=True,
            inner_solver=inner_solver)
        if has_constraints:
            g_val = np.atleast_1d(problem.g(x_wb, problem.fbb(x_bb)))
            ok = bool(np.all(g_val <= FEAS_TOL))
        else:
            g_val, ok = np.array([]), True
        X_bb.append(x_bb)
        X_wb.append(x_wb)
        Y_true.append(J_val)
        G_sample.append(g_val)
        feas.append(ok)

    X_lhs = LatinHypercube(d=problem.n_x_bb, seed=seed).random(n=n_initial)
    for x_bb in lo + X_lhs * (hi - lo):
        evaluate(x_bb)

    iter_times, acq_types = [], []
    for i in range(n_iterations):
        t0 = time.perf_counter()
        X_t = torch.as_tensor((np.asarray(X_bb) - lo) / (hi - lo), dtype=DTYPE)
        obj = sign * np.asarray(Y_true, dtype=float)
        try:
            acq, kind = _cei_acquisition(
                X_t, obj, np.asarray(G_sample) if has_constraints else None,
                problem.n_g if has_constraints else 0)
            acq_types.append(kind)
            x_unit = _next_point(acq, problem.n_x_bb, num_restarts, raw_samples)
        except Exception as e:
            if verbose:
                print(f"    iteration {i + 1}: {type(e).__name__}: {e}; random point")
            x_unit = rng.uniform(size=problem.n_x_bb)
            acq_types.append('random')
        evaluate(lo + np.clip(x_unit, 0.0, 1.0) * (hi - lo))
        iter_times.append(time.perf_counter() - t0)

    Y_arr = np.asarray(Y_true, dtype=float)
    feas = np.asarray(feas)
    G_arr = np.asarray(G_sample) if has_constraints else None
    best_idx = _best_index(Y_arr, feas, G_arr, maximize)
    results = {
        'best_x_bb': np.asarray(X_bb)[best_idx], 'best_x_wb': X_wb[best_idx],
        'best_J': Y_arr[best_idx], 'n_fbb_evals': problem.n_fbb_evals, 'acq_type': acq_types,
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
    return results
