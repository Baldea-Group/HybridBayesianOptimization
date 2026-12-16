"""
Generate the round-3 command files for the AIChE J. revision-1 runs
(run from python/):

    python tacc_generate_rev1_round3.py

tacc_rev1_round3_a.txt (5,440 jobs; n_init + 200 f_BB evaluations, as in the
  submitted sweep and results_rev1_pairs/; scaling runs: 10 + 240 = 250)
  A1  noise floor 1e-8, matched BoTorch pairs (bb_cei, bi_cei, bb_logei,
      bi_logei) x 13 problems x n_init {5, 25, 50} x reps 0-19
      -> results_rev1_pairs_nf8/                                     3,120
  A2  noise floor 1e-4 (default), same pairs, reps 10-19 (reps 0-9 exist)
      -> results_rev1_pairs/                                         1,560
  C   dimension scaling: Scalable-WB{1,2,4,8,16} x reps 0-9, n_init 10,
      T1 pair (bb_ei_diag, bi_ei_diag, xi 0.01) and the BoTorch pairs at
      both noise floors -> results_rev1_scaling/, results_rev1_scaling_nf8/  500
  D   acquisition-optimizer effort: bb_cei, bi_cei with 20 restarts / 1,024
      raw samples x 13 problems x n_init 5 x reps 0-9
      -> results_rev1_acqopt/                                          260

tacc_rev1_round3_b.txt (1,300 jobs, 1,000 f_BB evaluations each)
  B   long budget: n_init 5, n_iter 995, reps 0-9, 13 problems; T1 pair and
      the BoTorch pairs at both noise floors
      -> results_rev1_long/, results_rev1_long_nf8/

Jobs are ordered longest first. Finished jobs are skipped on resubmission.
"""

from pathlib import Path

from tacc_generate_rev1_commands import PROBLEMS

SCALING = [f"Scalable-WB{n}" for n in (1, 2, 4, 8, 16)]
BOTORCH = ['bb_cei', 'bi_cei', 'bb_logei', 'bi_logei']
T1 = ['bb_ei_diag', 'bi_ei_diag']
NF8 = '--noise_min 1e-08'


def cmd(problem, arm, rep, n_init, n_iter, outdir, extra=''):
    return (f"python -u run_rev1_job.py --problem {problem} --arm {arm} --rep {rep} "
            f"--n_init {n_init} --n_iter {n_iter} --outdir {outdir}" + (f" {extra}" if extra else ''))


def cost(c):
    """Rough relative cost, for longest-first ordering."""
    f = c.split()
    arm, n_iter, prob = f[6], int(f[12]), f[4]
    w = n_iter ** 2
    if arm.startswith('bb_'):
        w *= 3
    if prob.startswith('Scalable-WB16') or prob.startswith('Scalable-WB8'):
        w *= 2
    if prob == 'Williams-Otto':
        w *= 2
    return -w


def main():
    a, b = [], []
    for ni in (5, 25, 50):
        for p in PROBLEMS:
            for arm in BOTORCH:
                for r in range(20):
                    a.append(cmd(p, arm, r, ni, 200, 'results_rev1_pairs_nf8', NF8))
                for r in range(10, 20):
                    a.append(cmd(p, arm, r, ni, 200, 'results_rev1_pairs'))
    for p in SCALING:
        for r in range(10):
            for arm in T1 + BOTORCH:
                a.append(cmd(p, arm, r, 10, 240, 'results_rev1_scaling'))
            for arm in BOTORCH:
                a.append(cmd(p, arm, r, 10, 240, 'results_rev1_scaling_nf8', NF8))
    for p in PROBLEMS:
        for arm in ('bb_cei', 'bi_cei'):
            for r in range(10):
                a.append(cmd(p, arm, r, 5, 200, 'results_rev1_acqopt',
                             '--num_restarts 20 --raw_samples 1024'))
        for r in range(10):
            for arm in T1 + BOTORCH:
                b.append(cmd(p, arm, r, 5, 995, 'results_rev1_long'))
            for arm in BOTORCH:
                b.append(cmd(p, arm, r, 5, 995, 'results_rev1_long_nf8', NF8))
    here = Path(__file__).resolve().parent
    for name, cmds in (('tacc_rev1_round3_a.txt', a), ('tacc_rev1_round3_b.txt', b)):
        cmds.sort(key=cost)
        (here / name).write_text('\n'.join(cmds) + '\n')
        print(f"{name}: {len(cmds)} jobs")
    (here / 'logs').mkdir(exist_ok=True)


if __name__ == '__main__':
    main()
