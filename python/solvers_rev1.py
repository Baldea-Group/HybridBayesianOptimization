"""
solvers_rev1.py - Baselines added for AIChE J. revision 1 (no torch dependency).

solve_bilevel_sobol:
    Space-filling baseline for the bilevel decomposition (reviewer comment 2).
    Evaluates a scrambled Sobol sequence over x^{BB} and solves the same inner
    problem as solve_bilevel_bo at each point. Same inner solvers, settings,
    feasibility tolerance and output format as solve_bilevel_bo, so results
    are directly comparable and compute_regret works unchanged.
"""

import time

import numpy as np
from scipy.stats.qmc import Sobol

from functions import BiLevelProblem

FEAS_TOL = 1e-6  # same tolerance as solvers.solve_bilevel_bo


def solve_bilevel_sobol(
    problem: BiLevelProblem,
    n_eval: int = 250,
    seed: int = 42,
    inner_solver: str = 'multistart',
    n_inner_starts: int = 20,
    verbose: bool = False,
    return_history: bool = True,
) -> dict:
    """Sobol sampling over x^{BB} followed by the inner white-box solve.

    Args:
        problem: BiLevelProblem instance
        n_eval: Number of x^{BB} points (= f^{BB} evaluations). The first
            n_eval points of a scrambled Sobol sequence of length 2^m >= n_eval.
        seed: Seeds both the Sobol scrambling and the inner-solver RNG.
        inner_solver: 'multistart' (SLSQP) or 'global' (Basin-Hopping),
            as in solve_bilevel_bo.
        n_inner_starts: Multistart count for the 'multistart' inner solver.
        verbose: Print a summary.
        return_history: Include per-evaluation histories.

    Returns:
        Dictionary with the same keys as solve_bilevel_bo.
    """
    rng = np.random.default_rng(seed)
    problem.reset_counters()
    has_constraints = problem.g is not None and problem.n_g > 0
    maximize = problem.maximize

    m = int(np.ceil(np.log2(max(n_eval, 2))))
    unit = Sobol(d=problem.n_x_bb, scramble=True, seed=seed).random_base2(m=m)[:n_eval]
    X_bb = problem.x_bb_lower + unit * (problem.x_bb_upper - problem.x_bb_lower)

    X_wb, Y, G, feas, eval_times = [], [], [], [], []
    for x_bb in X_bb:
        t0 = time.perf_counter()
        J_val, x_wb = problem.evaluate_bilevel(
            x_bb, n_starts=n_inner_starts, rng=rng, return_x_wb=True,
            inner_solver=inner_solver)
        eval_times.append(time.perf_counter() - t0)
        if has_constraints:
            g_val = problem.g(x_wb, problem.fbb(x_bb))
            G.append(g_val)
            feas.append(bool(np.all(g_val <= FEAS_TOL)))
        else:
            feas.append(True)
        X_wb.append(x_wb)
        Y.append(J_val)

    Y = np.asarray(Y, dtype=float)
    feas = np.asarray(feas)
    G = np.asarray(G) if has_constraints else None

    if np.any(feas):
        cand = np.where(feas, Y, -np.inf if maximize else np.inf)
        best_idx = int(np.argmax(cand) if maximize else np.argmin(cand))
    else:
        best_idx = int(np.argmin(np.max(G, axis=1)))

    results = {
        'best_x_bb': X_bb[best_idx],
        'best_x_wb': X_wb[best_idx],
        'best_J': Y[best_idx],
        'n_fbb_evals': problem.n_fbb_evals,
    }
    if has_constraints:
        results['best_g'] = G[best_idx]
        results['is_feasible'] = bool(feas[best_idx])
    if return_history:
        results['X_bb_history'] = X_bb
        results['X_wb_history'] = X_wb
        results['Y_history'] = Y
        results['iter_times'] = np.asarray(eval_times)
        if has_constraints:
            results['G_history'] = G
            results['Feasible_history'] = feas

    if verbose:
        print(f"Sobol bilevel ({inner_solver}) on {problem.name}: "
              f"best J = {results['best_J']:.6g} (optimal {problem.J_optimal}), "
              f"feasible fraction = {feas.mean():.2f}")
    return results
