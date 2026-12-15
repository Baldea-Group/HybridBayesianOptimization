"""
tacc_generate_rev1_commands.py - Write the pylauncher command file for the
AIChE J. revision-1 runs (see run_rev1_job.py) and create logs/.

Default: 13 problems x 6 arms x 10 reps = 780 jobs, n_init=50, n_iter=200.
Longest jobs (Williams-Otto with Basin-Hopping inner) are listed first so
they do not form the tail of the allocation.

Usage (from python/):
    python tacc_generate_rev1_commands.py
    sbatch tacc_launch_rev1.slurm
"""

import argparse
from pathlib import Path

from run_rev1_job import ARMS

PROBLEMS = [
    'Small-Feasible-Region', 'Small-Feasible-Region-2',
    'Rastrigin', 'Toy-Hydrology', 'Rosen-Suzuki',
    'CSTR', 'Heat-Exchanger', 'PSA', 'Batch-Reactor',
    'Distillation', 'Evaporator', 'Membrane', 'Williams-Otto',
]


def _priority(problem, arm):
    """Smaller = earlier. Long jobs first."""
    if problem == 'Williams-Otto' and arm == 'sobol_bh':
        return 0
    if arm in ('bb_cei', 'bi_cei', 'bb_logei', 'bb_ei_diag', 'bi_logei', 'bi_ei_diag'):
        return 1
    if arm == 'sobol_bh':
        return 2
    return 3


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arms', nargs='+', default=ARMS, choices=ARMS)
    p.add_argument('--problems', nargs='+', default=PROBLEMS)
    p.add_argument('--n_reps', type=int, default=10)
    p.add_argument('--n_init', type=int, nargs='+', default=[50])
    p.add_argument('--n_iter', type=int, default=200)
    p.add_argument('--outdir', default='results_rev1')
    p.add_argument('--cmdfile', default='tacc_rev1_commands.txt')
    a = p.parse_args()

    here = Path(__file__).resolve().parent
    jobs = [(pr, arm, rep, ni) for ni in a.n_init for pr in a.problems
            for arm in a.arms for rep in range(a.n_reps)]
    jobs.sort(key=lambda j: _priority(j[0], j[1]))
    cmds = [f"python -u run_rev1_job.py --problem {pr} --arm {arm} --rep {rep} "
            f"--n_init {ni} --n_iter {a.n_iter} --outdir {a.outdir}"
            for pr, arm, rep, ni in jobs]
    (here / a.cmdfile).write_text('\n'.join(cmds) + '\n')
    (here / 'logs').mkdir(exist_ok=True)
    (here / a.outdir).mkdir(exist_ok=True)
    print(f"Wrote {len(cmds)} commands to {a.cmdfile}; created logs/ and {a.outdir}/")
    print("Submit with: sbatch tacc_launch_rev1.slurm")


if __name__ == '__main__':
    main()
