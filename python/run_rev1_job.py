"""
run_rev1_job.py - Run one (problem, arm, rep) job for AIChE J. revision 1.

Arms (n_init + n_iter = 250 f^{BB} evaluations for all):
  sobol_slsqp  Sobol over x^{BB} + inner multistart SLSQP       (comment 2)
  sobol_bh     Sobol over x^{BB} + inner Basin-Hopping           (comment 2)
  bb_cei       full-space BO, BoTorch LogCEI                     (comment 1)
  bi_logei     bilevel BO, BoTorch LogEI outer, SLSQP inner      (comment 1 control)
  bb_logei     full-space BO, BoTorch LogEI + adaptive penalty   (matched pair of bi_logei)
  bi_cei       bilevel BO, BoTorch LogCEI outer, SLSQP inner     (matched pair of bb_cei)
  bb_ei_diag   existing black-box BO (EI), seeded, with EI diagnostics
  bi_ei_diag   existing bilevel BO (EI, SLSQP inner), seeded, with EI diagnostics

Writes <outdir>/<problem>_<arm>_ninit<n_init>_it<rep>.pkl with the same
per-method fields as run_single_job.py ('regrets', 'best_Js', 'n_fbb_evals',
'wall_times', 'iter_times', histories) plus 'G_history', run settings,
package versions and the git commit. Existing files are skipped unless --force.

Unlike run_single_job.py, every job seeds numpy's global RNG (used by
scikit-learn's GP hyperparameter restarts) and torch, so jobs are reproducible.
"""

import argparse
import os
import pickle
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

# Windows only: conda MKL and pip torch both ship an OpenMP runtime.
if os.name == 'nt':
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402

warnings.filterwarnings('ignore')

from functions import get_all_problems  # noqa: E402
from solvers import compute_regret, solve_bilevel_bo, solve_blackbox_bo  # noqa: E402
from solvers_rev1 import solve_bilevel_sobol  # noqa: E402

ARMS = ['sobol_slsqp', 'sobol_bh', 'bb_cei', 'bi_logei', 'bb_ei_diag', 'bi_ei_diag',
        'bb_logei', 'bi_cei']
TORCH_ARMS = {'bb_cei', 'bi_logei', 'bb_logei', 'bi_cei'}


def _git_commit() -> str:
    if os.environ.get('BO_GIT_COMMIT'):  # set by tacc_launch_rev1.slurm (runs from a /tmp copy)
        return os.environ['BO_GIT_COMMIT']
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=here,
                             capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', '--no-optional-locks', 'status', '--porcelain',
                                '--untracked-files=no', '--', '.'], cwd=here,
                               capture_output=True, text=True).stdout.strip()
        return sha + ('-dirty' if dirty else '')
    except OSError:
        return 'unknown'


def _versions() -> dict:
    import scipy
    import sklearn
    v = {'python': platform.python_version(), 'numpy': np.__version__,
         'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
         'platform': platform.platform()}
    try:
        import botorch
        import gpytorch
        import torch
        v.update(torch=torch.__version__, botorch=botorch.__version__,
                 gpytorch=gpytorch.__version__)
    except ImportError:
        pass
    return v


def run_arm(problem, arm, n_init, n_iter, seed, xi, n_inner_starts):
    """Dispatch one arm. Returns the solver's result dict."""
    if arm == 'sobol_slsqp':
        return solve_bilevel_sobol(problem, n_eval=n_init + n_iter, seed=seed,
                                   inner_solver='multistart',
                                   n_inner_starts=n_inner_starts)
    if arm == 'sobol_bh':
        return solve_bilevel_sobol(problem, n_eval=n_init + n_iter, seed=seed,
                                   inner_solver='global')
    if arm == 'bb_ei_diag':
        return solve_blackbox_bo(problem, n_iterations=n_iter, n_initial=n_init,
                                 acquisition='ei', seed=seed, verbose=False,
                                 return_history=True, xi=xi, acq_diagnostics=True)
    if arm == 'bi_ei_diag':
        return solve_bilevel_bo(problem, n_iterations=n_iter, n_initial=n_init,
                                n_inner_starts=n_inner_starts, acquisition='ei',
                                seed=seed, verbose=False, return_history=True,
                                xi=xi, inner_solver='multistart',
                                acq_diagnostics=True)
    from solvers_botorch import (solve_bilevel_cei, solve_bilevel_logei,
                                 solve_blackbox_cei, solve_blackbox_logei)
    if arm == 'bb_logei':
        return solve_blackbox_logei(problem, n_iterations=n_iter, n_initial=n_init,
                                    seed=seed)
    if arm == 'bi_cei':
        return solve_bilevel_cei(problem, n_iterations=n_iter, n_initial=n_init,
                                 seed=seed, n_inner_starts=n_inner_starts,
                                 inner_solver='multistart')
    if arm == 'bb_cei':
        return solve_blackbox_cei(problem, n_iterations=n_iter, n_initial=n_init,
                                  seed=seed)
    if arm == 'bi_logei':
        return solve_bilevel_logei(problem, n_iterations=n_iter, n_initial=n_init,
                                   seed=seed, n_inner_starts=n_inner_starts,
                                   inner_solver='multistart')
    raise ValueError(f"Unknown arm {arm}; choose from {ARMS}")


def run_job(problem_name, arm, rep, n_init=50, n_iter=200, base_seed=42,
            xi=0.01, n_inner_starts=20, outdir='results_rev1', force=False):
    out = Path(outdir)
    fname = out / f"{problem_name}_{arm}_ninit{n_init}_it{rep}.pkl"
    if fname.exists() and not force:
        print(f"Skipping -- {fname} exists (use --force to overwrite)", flush=True)
        return fname

    seed = base_seed + rep
    np.random.seed(seed)  # sklearn GP restarts draw from the global RNG
    if arm in TORCH_ARMS:
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(1)

    problems = get_all_problems()
    if problem_name not in problems:
        raise ValueError(f"Unknown problem {problem_name}; available: {list(problems)}")
    problem = problems[problem_name]

    print(f"problem={problem_name} arm={arm} rep={rep} seed={seed} "
          f"n_init={n_init} n_iter={n_iter}", flush=True)
    t0 = time.perf_counter()
    res = run_arm(problem, arm, n_init, n_iter, seed, xi, n_inner_starts)
    wall = time.perf_counter() - t0

    G = res.get('G_history')
    regret = compute_regret(res['Y_history'], problem.J_optimal, G, problem.maximize)
    entry = {
        'regrets': [regret],
        'best_Js': [res['best_J']],
        'n_fbb_evals': [res['n_fbb_evals']],
        'wall_times': [wall],
        'iter_times': [res.get('iter_times', np.array([]))],
        'Y_history': [res['Y_history']],
        'G_history': [G],
    }
    for k in ('X_history', 'X_bb_history', 'X_wb_history', 'Feasible_history',
              'acq_diagnostics', 'acq_type'):
        if k in res:
            entry[k] = [res[k]]

    settings = {
        'arm': arm, 'n_iterations': n_iter, 'n_initial': n_init,
        'n_eval_total': n_init + n_iter, 'rep_index': rep, 'base_seed': base_seed,
        'seed': seed, 'xi': xi if arm in ('bb_ei_diag', 'bi_ei_diag') else None,
        'n_inner_starts': n_inner_starts, 'git_commit': _git_commit(),
        'versions': _versions(), 'argv': sys.argv,
    }
    if arm in TORCH_ARMS:
        import solvers_botorch
        settings['gp_noise_bounds'] = (solvers_botorch.NOISE_MIN, solvers_botorch.NOISE_MAX)
    payload = {'settings': settings,
               'results': {problem_name: {'problem': problem_name,
                                          'J_optimal': problem.J_optimal,
                                          'maximize': problem.maximize,
                                          arm: entry}}}
    out.mkdir(parents=True, exist_ok=True)
    with open(fname, 'wb') as f:
        pickle.dump(payload, f)
    print(f"  final regret {regret[-1]:.4g}  wall {wall:.1f}s  -> {fname}", flush=True)
    return fname


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--problem', required=True)
    p.add_argument('--arm', required=True, choices=ARMS)
    p.add_argument('--rep', type=int, required=True, help='0-based repetition index')
    p.add_argument('--n_init', type=int, default=50)
    p.add_argument('--n_iter', type=int, default=200)
    p.add_argument('--seed', type=int, default=42, help='base seed; job seed = seed + rep')
    p.add_argument('--xi', type=float, default=0.01, help='EI xi for the *_ei_diag arms')
    p.add_argument('--n_inner_starts', type=int, default=20)
    p.add_argument('--outdir', default='results_rev1')
    p.add_argument('--force', action='store_true')
    a = p.parse_args()
    run_job(a.problem, a.arm, a.rep, a.n_init, a.n_iter, a.seed, a.xi,
            a.n_inner_starts, a.outdir, a.force)
