"""
Local validation of the revision-1 runs before submitting to TACC (run from python/):

    python rev1/local_pilot.py run     [--workers 24] [--reps 1]
    python rev1/local_pilot.py compare

'run' executes, in parallel subprocesses:
  (a) the submitted pipeline, run_single_job.py (unchanged), for all 13
      problems at n_init=50, xi=0.01, rep 0 -> rev1/pilot/reproduce/
  (b) every revision-1 arm (run_rev1_job.py) for all 13 problems, rep 0
      -> rev1/pilot/rev1/

'compare' checks (a) against the stored submission results in results_parallel/
(multistart-SLSQP and Basin-Hopping baselines must match exactly; the BO solvers'
first 50 evaluations must match exactly, their final regret is compared on a
log10 scale because GP restarts were unseeded in the submitted runs), and
tabulates (b) next to the submitted BB-BO / Bi-BO results, with timings.
"""

import argparse
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY = HERE.parent
OUT = HERE / 'pilot'
PROBLEMS = [
    'Small-Feasible-Region', 'Small-Feasible-Region-2', 'Rastrigin',
    'Toy-Hydrology', 'Rosen-Suzuki', 'CSTR', 'Heat-Exchanger', 'PSA',
    'Batch-Reactor', 'Distillation', 'Evaporator', 'Membrane', 'Williams-Otto',
]
ARMS = ['sobol_slsqp', 'sobol_bh', 'bb_cei', 'bi_logei', 'bb_ei_diag', 'bi_ei_diag']


def _run(cmd, log):
    t0 = time.perf_counter()
    with open(log, 'w') as fh:
        rc = subprocess.run(cmd, cwd=PY, stdout=fh, stderr=subprocess.STDOUT).returncode
    return cmd, rc, time.perf_counter() - t0


def run(workers, reps):
    env_py = sys.executable
    (OUT / 'reproduce').mkdir(parents=True, exist_ok=True)
    (OUT / 'rev1').mkdir(parents=True, exist_ok=True)
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    jobs = []
    for p in PROBLEMS:
        jobs.append(([env_py, '-u', 'run_single_job.py', '--problem', p, '--n_init', '50',
                      '--xi', '0.01', '--rep', '0', '--n_iter', '200', '--acq', 'ei',
                      '--outdir', str(OUT / 'reproduce')],
                     OUT / 'logs' / f'reproduce_{p}.log'))
        for arm in ARMS:
            for rep in range(reps):
                jobs.append(([env_py, '-u', 'run_rev1_job.py', '--problem', p,
                              '--arm', arm, '--rep', str(rep),
                              '--outdir', str(OUT / 'rev1')],
                             OUT / 'logs' / f'{p}_{arm}_{rep}.log'))
    # longest first
    jobs.sort(key=lambda j: (0 if 'Williams-Otto' in j[0] else 1,
                             0 if 'run_single_job.py' in j[0] else 1))
    print(f"{len(jobs)} jobs on {workers} workers", flush=True)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for cmd, rc, dt in ex.map(lambda j: _run(*j), jobs):
            tag = ' '.join(c for c in cmd[2:] if not c.startswith(str(OUT)))
            print(f"rc={rc} {dt:7.1f}s  {tag}", flush=True)
    print(f"total {time.perf_counter() - t0:.0f}s", flush=True)


def _load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def compare():
    print("=== (a) Reproduction of the submitted pipeline (n_init=50, xi=0.01, rep 0) ===")
    print(f"{'problem':24s} {'NLP':>9s} {'BH-full':>9s} {'init50':>7s} "
          f"{'BB log10 old/new':>18s} {'BiSL log10 old/new':>19s} {'BiBH log10 old/new':>19s}")
    for p in PROBLEMS:
        new_f = OUT / 'reproduce' / f'{p}_ninit50_xi0.01_it0.pkl'
        if not new_f.exists():
            print(f"{p:24s} missing")
            continue
        new = _load(new_f)['results'][p]
        old = _load(PY / 'results_parallel' / f'{p}_ninit50_xi0.01_it0.pkl')['results'][p]
        nlp_ok = np.isclose(new['multistart_slsqp']['best_Js'][0],
                            old['multistart_slsqp']['best_Js'][0], rtol=1e-10, atol=1e-12)
        bh_ok = np.isclose(new['basin_hopping']['best_Js'][0],
                           old['basin_hopping']['best_Js'][0], rtol=1e-10, atol=1e-12)
        init_ok = True
        cols = []
        for k, xk in [('blackbox_bo_ei', 'X_history'),
                      ('bilevel_bo_ei_multistart', 'X_bb_history'),
                      ('bilevel_bo_ei_global', 'X_bb_history')]:
            init_ok &= np.allclose(new[k][xk][0][:50], old[k][xk][0][:50], atol=1e-12)
            # inner SLSQP solves differ across machines at the ftol (1e-6) level
            yn, yo = new[k]['Y_history'][0][:50], old[k]['Y_history'][0][:50]
            init_ok &= bool(np.all(np.abs(yn - yo) <= 1e-6 * np.maximum(1.0, np.abs(yo))))
            ro = abs(old[k]['regrets'][0][-1])
            rn = abs(new[k]['regrets'][0][-1])
            cols.append(f"{np.log10(max(ro, 1e-12)):7.2f}/{np.log10(max(rn, 1e-12)):7.2f}")
        print(f"{p:24s} {str(nlp_ok):>9s} {str(bh_ok):>9s} {str(init_ok):>7s} "
              f"{cols[0]:>18s} {cols[1]:>19s} {cols[2]:>19s}")

    print("\n=== (b) Revision-1 arms, rep 0: final |regret| and wall time (s) ===")
    print("submitted (10-rep mean, xi=0.01): BB-BO / Bi-BO SLSQP")
    hdr = f"{'problem':24s} {'BB sub':>9s} {'BiSL sub':>9s}" + ''.join(
        f" {a:>18s}" for a in ARMS)
    print(hdr)
    for p in PROBLEMS:
        sub_bb, sub_bi = [], []
        for r in range(10):
            o = _load(PY / 'results_parallel' / f'{p}_ninit50_xi0.01_it{r}.pkl')['results'][p]
            sub_bb.append(abs(o['blackbox_bo_ei']['regrets'][0][-1]))
            sub_bi.append(abs(o['bilevel_bo_ei_multistart']['regrets'][0][-1]))
        row = f"{p:24s} {np.mean(sub_bb):9.2e} {np.mean(sub_bi):9.2e}"
        for arm in ARMS:
            f = OUT / 'rev1' / f'{p}_{arm}_ninit50_it0.pkl'
            if not f.exists():
                row += f" {'missing':>18s}"
                continue
            e = _load(f)['results'][p][arm]
            row += f" {abs(e['regrets'][0][-1]):9.2e} {e['wall_times'][0]:7.0f}s"
        print(row)

    print("\n=== (c) EI diagnostics (diag arms, rep 0): iterations with EI == 0 on all "
          "4,096 candidates ===")
    for p in PROBLEMS:
        row = f"{p:24s}"
        for arm in ('bb_ei_diag', 'bi_ei_diag'):
            f = OUT / 'rev1' / f'{p}_{arm}_ninit50_it0.pkl'
            if not f.exists():
                row += f" {arm}: missing"
                continue
            d = _load(f)['results'][p][arm]['acq_diagnostics'][0]
            allzero = sum(x['max_acq'] == 0.0 for x in d)
            fz = np.mean([x['frac_zero'] for x in d])
            row += f"  {arm}: all-zero {allzero:3d}/{len(d)}, mean zero-frac {fz:.2f}"
        print(row)

    print("\n=== (d) BB-cEI acquisition types (rep 0) ===")
    for p in PROBLEMS:
        f = OUT / 'rev1' / f'{p}_bb_cei_ninit50_it0.pkl'
        if f.exists():
            t = _load(f)['results'][p]['bb_cei']['acq_type'][0]
            print(f"{p:24s} " + ', '.join(f"{k}={t.count(k)}" for k in sorted(set(t))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['run', 'compare'])
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--reps', type=int, default=1)
    a = ap.parse_args()
    os.chdir(PY)
    run(a.workers, a.reps) if a.mode == 'run' else compare()
