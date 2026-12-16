"""
Validation tests for the revision-1 code (run from python/):

    python rev1/test_rev1.py

1. EI diagnostics do not change the optimization (seeded, bitwise).
2. Seeding numpy's global RNG makes the existing BO solvers bit-reproducible.
3. Paired designs: for the submitted runs (results_parallel, n_init=50,
   xi=0.01, rep 0) the first 50 evaluations are reproduced exactly by
   solve_blackbox_bo / solve_bilevel_bo (both inner solvers) and by the new
   solve_blackbox_cei / solve_bilevel_logei.
4. Sobol baseline: evaluation count, design, and incumbent bookkeeping.
5. Incumbent bookkeeping of the BoTorch arms agrees with compute_regret.
6. run_rev1_job.py runs every arm end to end and writes the expected fields.
"""

import os
import pickle
import sys
import tempfile
import warnings
from pathlib import Path

if os.name == 'nt':
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('OMP_NUM_THREADS', '1')

HERE = Path(__file__).resolve().parent
PY = HERE.parent
sys.path.insert(0, str(PY))
os.chdir(PY)
warnings.filterwarnings('ignore')

import numpy as np  # noqa: E402

from functions import get_all_problems  # noqa: E402
from solvers import compute_regret, solve_bilevel_bo, solve_blackbox_bo  # noqa: E402
from solvers_rev1 import solve_bilevel_sobol  # noqa: E402

PROBS = get_all_problems()
RESULTS = PY / 'results_parallel'
FAILED = []


def check(name, cond, detail=''):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ''),
          flush=True)
    if not cond:
        FAILED.append(name)


def load_existing(problem, n_init=50, xi=0.01, rep=0):
    with open(RESULTS / f"{problem}_ninit{n_init}_xi{xi}_it{rep}.pkl", 'rb') as f:
        return pickle.load(f)['results'][problem]


# Inner solves are SLSQP runs; across machines/BLAS builds they stop at
# slightly different iterates, so compare J relative to SLSQP's default
# stopping tolerance (ftol = 1e-6) rather than bitwise.
INNER_RTOL = 1e-6


def _rel_dy(y_new, y_old):
    y_new, y_old = np.asarray(y_new, float), np.asarray(y_old, float)
    return float(np.max(np.abs(y_new - y_old) / np.maximum(1.0, np.abs(y_old))))


def regret_of(res, P):
    return compute_regret(res['Y_history'], P.J_optimal, res.get('G_history'),
                          P.maximize)


# ---------------------------------------------------------------- 1 and 2
def test_diagnostics_and_seeding():
    P = PROBS['Small-Feasible-Region-2']
    for label, fn, kw, xkey in [
        ('BB-BO', solve_blackbox_bo, {}, 'X_history'),
        ('Bi-BO SLSQP', solve_bilevel_bo, {'inner_solver': 'multistart'}, 'X_bb_history'),
    ]:
        runs = []
        for diag in (False, True, True):
            np.random.seed(123)
            runs.append(fn(P, n_iterations=8, n_initial=5, seed=7, verbose=False,
                           return_history=True, xi=0.01, acq_diagnostics=diag, **kw))
        off, on, on2 = runs
        check(f"{label}: diagnostics off/on give identical histories",
              np.array_equal(off[xkey], on[xkey]) and
              np.array_equal(off['Y_history'], on['Y_history']))
        check(f"{label}: seeded rerun is bit-identical",
              np.array_equal(on[xkey], on2[xkey]))
        d = on['acq_diagnostics']
        check(f"{label}: one diagnostic record per BO iteration", len(d) == 8,
              f"{len(d)} records")
        check(f"{label}: no diagnostics key when off", 'acq_diagnostics' not in off)


# ---------------------------------------------------------------- 3
def test_paired_designs():
    from solvers_botorch import (solve_bilevel_cei, solve_bilevel_logei,
                                 solve_blackbox_cei, solve_blackbox_logei)
    seed = 42  # rep 0
    for name in ['Small-Feasible-Region', 'Rastrigin', 'Distillation', 'Williams-Otto']:
        P = PROBS[name]
        ex = load_existing(name)
        Xbb_ex = ex['blackbox_bo_ei']['X_history'][0][:50]
        Ybb_ex = ex['blackbox_bo_ei']['Y_history'][0][:50]

        r = solve_blackbox_bo(P, n_iterations=0, n_initial=50, seed=seed,
                              verbose=False, return_history=True)
        check(f"{name}: BB-BO reproduces submitted initial design",
              np.allclose(r['X_history'], Xbb_ex, rtol=0, atol=1e-12) and
              np.allclose(r['Y_history'], Ybb_ex, rtol=1e-12, atol=1e-12))
        r = solve_blackbox_cei(P, n_iterations=0, n_initial=50, seed=seed)
        check(f"{name}: BB-cEI initial design == submitted BB-BO",
              np.allclose(r['X_history'], Xbb_ex, rtol=0, atol=1e-12) and
              np.allclose(r['Y_history'], Ybb_ex, rtol=1e-12, atol=1e-12))
        r = solve_blackbox_logei(P, n_iterations=0, n_initial=50, seed=seed)
        check(f"{name}: BB-LogEI initial design == submitted BB-BO",
              np.allclose(r['X_history'], Xbb_ex, rtol=0, atol=1e-12) and
              np.allclose(r['Y_history'], Ybb_ex, rtol=1e-12, atol=1e-12))

        for key, solver in [('bilevel_bo_ei_multistart', 'multistart'),
                            ('bilevel_bo_ei_global', 'global')]:
            Xe = ex[key]['X_bb_history'][0][:50]
            Ye = ex[key]['Y_history'][0][:50]
            r = solve_bilevel_bo(P, n_iterations=0, n_initial=50, seed=seed,
                                 n_inner_starts=20, verbose=False,
                                 return_history=True, inner_solver=solver)
            dy = _rel_dy(r['Y_history'], Ye)
            check(f"{name}: Bi-BO ({solver}) reproduces submitted initial design",
                  np.allclose(r['X_bb_history'], Xe, rtol=0, atol=1e-12) and dy < INNER_RTOL,
                  f"x_BB exact; max rel |dJ| = {dy:.1e}")
        Xe = ex['bilevel_bo_ei_multistart']['X_bb_history'][0][:50]
        Ye = ex['bilevel_bo_ei_multistart']['Y_history'][0][:50]
        r = solve_bilevel_logei(P, n_iterations=0, n_initial=50, seed=seed)
        dy = _rel_dy(r['Y_history'], Ye)
        check(f"{name}: Bi-BO-LogEI initial design == submitted Bi-BO (SLSQP)",
              np.allclose(r['X_bb_history'], Xe, rtol=0, atol=1e-12) and dy < INNER_RTOL,
              f"x_BB exact; max rel |dJ| = {dy:.1e}")
        r = solve_bilevel_cei(P, n_iterations=0, n_initial=50, seed=seed)
        dy = _rel_dy(r['Y_history'], Ye)
        check(f"{name}: Bi-cEI initial design == submitted Bi-BO (SLSQP)",
              np.allclose(r['X_bb_history'], Xe, rtol=0, atol=1e-12) and dy < INNER_RTOL,
              f"x_BB exact; max rel |dJ| = {dy:.1e}")


# ---------------------------------------------------------------- 4
def test_sobol():
    P = PROBS['Small-Feasible-Region']
    r = solve_bilevel_sobol(P, n_eval=40, seed=3, inner_solver='multistart')
    check("Sobol: one f_BB evaluation per point", r['n_fbb_evals'] == 40,
          f"{r['n_fbb_evals']}")
    lo, hi = P.x_bb_lower, P.x_bb_upper
    inside = np.all((r['X_bb_history'] >= lo) & (r['X_bb_history'] <= hi))
    check("Sobol: design inside bounds, all points distinct",
          inside and len(np.unique(r['X_bb_history'], axis=0)) == 40)
    reg = regret_of(r, P)
    if r['is_feasible']:
        check("Sobol: incumbent matches compute_regret",
              np.isclose(reg[-1], abs(r['best_J'] - P.J_optimal)))
    r2 = solve_bilevel_sobol(P, n_eval=40, seed=3, inner_solver='multistart')
    check("Sobol: same seed -> identical run",
          np.array_equal(r['Y_history'], r2['Y_history']))


# ---------------------------------------------------------------- 5
def test_botorch_bookkeeping():
    import torch
    from solvers_botorch import (solve_bilevel_cei, solve_bilevel_logei,
                                 solve_blackbox_cei, solve_blackbox_logei)
    torch.set_num_threads(1)
    for name, fn in [('Small-Feasible-Region', solve_blackbox_cei),
                     ('Rastrigin', solve_blackbox_cei),
                     ('Williams-Otto', solve_blackbox_cei),
                     ('Distillation', solve_bilevel_logei),
                     ('Small-Feasible-Region', solve_bilevel_cei),
                     ('Evaporator', solve_bilevel_cei),
                     ('Rastrigin', solve_bilevel_cei),
                     ('Batch-Reactor', solve_blackbox_logei)]:
        P = PROBS[name]
        r = fn(P, n_iterations=5, n_initial=10, seed=1)
        reg = regret_of(r, P)
        n = len(r['Y_history'])
        ok = n == 15 and r['n_fbb_evals'] == 15
        if r.get('is_feasible', True):
            ok &= bool(np.isclose(reg[-1], abs(r['best_J'] - P.J_optimal)))
        extra = f"acq={sorted(set(r['acq_type']))}" if 'acq_type' in r else ''
        check(f"{name}: {fn.__name__} bookkeeping and eval count", ok, extra)
        if 'acq_type' in r:
            check(f"{name}: no numerical fallbacks to random points",
                  'random' not in r['acq_type'])


# ---------------------------------------------------------------- 7
def test_scaling_family():
    """Scalable-WB<n>: verified optimum, analytic inner problem, n-independent outer problem."""
    from scaling_problems import _jstar_bb, get_scaling_problems
    from solvers import solve_multistart_slsqp
    probs = get_scaling_problems()
    rng = np.random.default_rng(0)
    xs = [rng.uniform([-5, 0], [10, 15]) for _ in range(10)]
    ref = None
    for name, P in probs.items():
        y = P.fbb(P.x_bb_optimal)
        check(f"{name}: J(x*) == J* and constraint active",
              np.isclose(P.J(P.x_wb_optimal, y), P.J_optimal, atol=1e-12) and
              abs(P.g(P.x_wb_optimal, y)[0]) < 1e-12)
        vals = np.array([P.evaluate_bilevel(x, n_starts=5, rng=rng, inner_solver='multistart') for x in xs])
        check(f"{name}: inner solver == analytic J*(x_BB)",
              np.allclose(vals, [_jstar_bb(x) for x in xs], atol=1e-9))
        ref = vals if ref is None else ref
        check(f"{name}: outer problem identical to Scalable-WB1", np.allclose(vals, ref, atol=1e-9))
    r = solve_multistart_slsqp(probs['Scalable-WB4'], n_starts=50, seed=1, verbose=False)
    check("Scalable-WB4: full-space multistart NLP reaches J*",
          abs(r['best_J'] - probs['Scalable-WB4'].J_optimal) < 1e-6)


# ---------------------------------------------------------------- 6
def test_runner():
    from run_rev1_job import ARMS, run_job
    with tempfile.TemporaryDirectory() as tmp:
        for arm in ARMS:
            f = run_job('Small-Feasible-Region-2', arm, rep=0, n_init=5, n_iter=3,
                        outdir=tmp)
            with open(f, 'rb') as fh:
                d = pickle.load(fh)
            e = d['results']['Small-Feasible-Region-2'][arm]
            ok = (len(e['regrets'][0]) == 8 and e['n_fbb_evals'][0] == 8 and
                  d['settings']['seed'] == 42 and 'git_commit' in d['settings'])
            if arm.endswith('_diag'):
                ok &= len(e['acq_diagnostics'][0]) == 3
            check(f"runner: arm {arm} writes a complete pickle", ok)


if __name__ == '__main__':
    test_diagnostics_and_seeding()
    test_sobol()
    test_paired_designs()
    test_botorch_bookkeeping()
    test_runner()
    test_scaling_family()
    print(f"\n{len(FAILED)} failed" + (f": {FAILED}" if FAILED else ''))
    sys.exit(1 if FAILED else 0)
