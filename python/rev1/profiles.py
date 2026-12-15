"""
Matched-pairs comparison with held-out hyperparameter tuning, evaluations to
tolerance, and data profiles (run from python/ after rev1/paper_numbers.py
has built its cache):

    python rev1/profiles.py              # writes rev1/profiles.md and rev1/figures/

Techniques (each run in full space and in the bilevel loop):
  T1  sklearn GP + EI + adaptive penalty, Sobol-grid acquisition
      (submitted sweep, results_parallel/): configs (n_init, xi), 3 x 7
  T2  BoTorch GP + LogEI + adaptive penalty           (results_rev1_pairs/)
  T3  BoTorch GP + LogCEI, one GP per constraint      (results_rev1_pairs/)
      T2/T3 configs: n_init in {5, 25, 50} (no xi)

Hyperparameter protocols (selection on tuning seeds 42-46 = reps 0-4,
everything reported on test seeds 47-51 = reps 5-9):
  default  n_init = 50 (and xi = 0.01 for T1), fixed in advance
  global   one config for all 13 problems, minimizing the mean over problems
           of the mean log10 final regret on the tuning seeds
  per-prob one config per problem, same criterion (optimistic upper bound)

Speed metrics (test seeds, the selected config):
  relative regret  rho_t = |J_best(t) - J*| / max(|J*|, 1)
  evals-to-tau     first t (f_BB evaluations, 1-based, incl. the initial
                   design) with rho_t <= tau; censored at the budget
  data profile     fraction of the 13 x 5 (problem, seed) runs with
                   evals-to-tau <= k, for k = 1..budget (More & Wild, 2009)
"""

import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest, wilcoxon  # noqa: E402

HERE = Path(__file__).resolve().parent
PY = HERE.parent
sys.path.insert(0, str(PY))
os.chdir(PY)
from functions import get_all_problems  # noqa: E402

CACHE = HERE / '_cache' / 'summary.pkl'
PAIRS = PY / 'results_rev1_pairs'
OUT = HERE / 'profiles.md'
FIGS = HERE / 'figures'
PROBLEMS = ['Small-Feasible-Region', 'Small-Feasible-Region-2', 'Rastrigin',
            'Toy-Hydrology', 'Rosen-Suzuki', 'CSTR', 'Heat-Exchanger', 'PSA',
            'Batch-Reactor', 'Distillation', 'Evaporator', 'Membrane',
            'Williams-Otto']
SHORT = dict(zip(PROBLEMS, ['SFR-1', 'SFR-2', 'Rast', 'Hydro', 'R-S', 'CSTR', 'HEN',
                            'PSA', 'Batch', 'Distill', 'Evap', 'Memb', 'W-O']))
TUNE, TEST = range(0, 5), range(5, 10)
TAUS = [1e-1, 1e-2, 1e-3, 1e-4]
NINITS = [5, 25, 50]
XIS = [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
PROBS = get_all_problems()
SCALE = {p: max(abs(PROBS[p].J_optimal), 1.0) for p in PROBLEMS}


class Method:
    def __init__(self, name, configs, default, curve):
        self.name, self.configs, self.default, self._curve = name, configs, default, curve
        self._cache = {}

    def curve(self, p, cfg, r):
        k = (p, cfg, r)
        if k not in self._cache:
            self._cache[k] = np.abs(np.asarray(self._curve(p, cfg, r), float))
        return self._cache[k]

    def final(self, p, cfg, r):
        return self.curve(p, cfg, r)[-1]


def _score(m, p, cfg, reps):
    return np.mean([np.log10(max(m.final(p, cfg, r), 1e-12)) for r in reps])


def select(m, protocol):
    if protocol == 'default':
        return {p: m.default for p in PROBLEMS}
    if protocol == 'global':
        best = min(m.configs, key=lambda c: np.mean([_score(m, p, c, TUNE) for p in PROBLEMS]))
        return {p: best for p in PROBLEMS}
    return {p: min(m.configs, key=lambda c: _score(m, p, c, TUNE)) for p in PROBLEMS}


def evals_to(curve, p, tau):
    idx = np.where(curve / SCALE[p] <= tau)[0]
    return idx[0] + 1 if idx.size else np.inf


def build_methods():
    with open(CACHE, 'rb') as fh:
        S = pickle.load(fh)
    pairs = []
    t1 = [(ni, xi) for ni in NINITS for xi in XIS]
    pairs.append(('T1 EI+penalty (sklearn)',
                  Method('BB-BO', t1, (50, 0.01),
                         lambda p, c, r: S['reg'][(p, c[0], c[1], 'blackbox_bo_ei', r)]),
                  Method('Bi-BO', t1, (50, 0.01),
                         lambda p, c, r: S['reg'][(p, c[0], c[1], 'bilevel_bo_ei_multistart', r)])))

    def loader(arm):
        def f(p, ni, r):
            with open(PAIRS / f"{p}_{arm}_ninit{ni}_it{r}.pkl", 'rb') as fh:
                return pickle.load(fh)['results'][p][arm]['regrets'][0]
        return f

    for tag, bb, bi in (('T2 LogEI+penalty (BoTorch)', 'bb_logei', 'bi_logei'),
                        ('T3 LogCEI, constraint GPs (BoTorch)', 'bb_cei', 'bi_cei')):
        files = [PAIRS / f"{p}_{a}_ninit{ni}_it{r}.pkl" for p in PROBLEMS for a in (bb, bi)
                 for ni in NINITS for r in range(10)]
        have = sum(f.exists() for f in files)
        if have < len(files):
            pairs.append((tag, None, f"{have} of {len(files)} result files in results_rev1_pairs/"))
            continue
        fb, fi = loader(bb), loader(bi)
        pairs.append((tag, Method(f'BB-{bb[3:]}', NINITS, 50, lambda p, c, r, f=fb: f(p, c, r)),
                      Method(f'Bi-{bi[3:]}', NINITS, 50, lambda p, c, r, f=fi: f(p, c, r))))
    return pairs


def holm(p):
    p = np.asarray(p, float)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, p[i] * (len(p) - rank)))
        adj[i] = run
    return adj


def gmean(x):
    return float(np.exp(np.mean(np.log(np.asarray(x, float)))))


def compare(out, tag, mf, mb, protocol):
    """Final-regret comparison on test seeds under one tuning protocol."""
    cf, cb = select(mf, protocol), select(mb, protocol)
    rat, pw = [], []
    for p in PROBLEMS:
        a = np.array([mf.final(p, cf[p], r) for r in TEST])
        b = np.array([mb.final(p, cb[p], r) for r in TEST])
        rat.append(max(a.mean(), 1e-15) / max(b.mean(), 1e-15))
        pw.append(wilcoxon(a, b).pvalue if not np.allclose(a, b) else 1.0)
    rat, padj = np.array(rat), holm(pw)
    w = int(np.sum(rat > 1))
    cfgs = '' if protocol == 'per-prob' else f" (configs: full {cf[PROBLEMS[0]]}, bilevel {cb[PROBLEMS[0]]})"
    out.append(f"- {protocol}{cfgs}: bilevel better on {w}/13 "
               f"(sign p = {binomtest(max(w, 13 - w), 13, 0.5).pvalue:.3g}), gmean ratio {gmean(rat):.3g}x; "
               f"per problem " + ', '.join(f"{SHORT[p]} {x:.2g}" for p, x in zip(PROBLEMS, rat)) + ".")
    return cf, cb


def speed(out, tag, mf, mb, cf, cb, budget_note):
    out.append(f"\nEvaluations to relative regret <= tau ({tag}, test seeds, 'global' configs; "
               f"median over 5 seeds, '>B' = not reached within the budget B; in brackets: seeds reaching it):\n")
    out.append("| Problem | " + " | ".join(f"tau={t:g} full | tau={t:g} bilevel" for t in TAUS) + " |")
    out.append("|---|" + "---|" * (2 * len(TAUS)))
    for p in PROBLEMS:
        cells = []
        for t in TAUS:
            for m, c in ((mf, cf[p]), (mb, cb[p])):
                h = np.array([evals_to(m.curve(p, c, r), p, t) for r in TEST])
                B = len(m.curve(p, c, TEST[0]))
                med = np.median(h)
                n = int(np.sum(np.isfinite(h)))
                cells.append((f"{med:g}" if np.isfinite(med) else f">{B}") + (f" [{n}]" if n < 5 else ""))
        out.append(f"| {p} | " + " | ".join(cells) + " |")
    # solved fractions within the budget, per tau
    for t in TAUS:
        sf = np.mean([np.isfinite(evals_to(mf.curve(p, cf[p], r), p, t)) for p in PROBLEMS for r in TEST])
        sb = np.mean([np.isfinite(evals_to(mb.curve(p, cb[p], r), p, t)) for p in PROBLEMS for r in TEST])
        both = [(evals_to(mf.curve(p, cf[p], r), p, t), evals_to(mb.curve(p, cb[p], r), p, t))
                for p in PROBLEMS for r in TEST]
        sp = [a / b for a, b in both if np.isfinite(a) and np.isfinite(b)]
        out.append(f"- tau={t:g}: runs solved within the budget: full {sf:.0%}, bilevel {sb:.0%}; "
                   f"among runs both solve ({len(sp)}), median speedup full/bilevel "
                   f"{np.median(sp) if sp else float('nan'):.3g}x.")
    out.append(budget_note)


def data_profiles(pairs_ok):
    FIGS.mkdir(exist_ok=True)
    fig, axes = plt.subplots(len(pairs_ok), len(TAUS), figsize=(2.2 * len(TAUS), 2.0 * len(pairs_ok)),
                             sharex=True, sharey=True, squeeze=False)
    for i, (tag, mf, mb, cf, cb) in enumerate(pairs_ok):
        for j, t in enumerate(TAUS):
            ax = axes[i, j]
            for m, c, col, ls in ((mf, cf, '#0C5DA5', '--'), (mb, cb, '#FF2C00', '-')):
                h = np.array([evals_to(m.curve(p, c[p], r), p, t) for p in PROBLEMS for r in TEST])
                k = np.arange(1, 251)
                ax.step(k, [(h <= kk).mean() for kk in k], where='post', color=col, ls=ls, lw=1,
                        label=('full space' if m is mf else 'bilevel'))
            ax.set_ylim(0, 1)
            if i == 0:
                ax.set_title(rf'$\tau = 10^{{{int(np.log10(t))}}}$', fontsize=8)
            if j == 0:
                ax.set_ylabel(tag.split(' ')[0] + '\nfraction solved', fontsize=7)
            if i == len(pairs_ok) - 1:
                ax.set_xlabel('black-box evaluations', fontsize=7)
            ax.tick_params(labelsize=6)
    axes[0, 0].legend(fontsize=6, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(FIGS / 'data_profiles.pdf')
    fig.savefig(FIGS / 'data_profiles.png', dpi=110)
    plt.close(fig)


def main():
    pairs = build_methods()
    out = ["# Matched pairs: tuning, evaluations to tolerance, data profiles", "",
           "Generated by `python rev1/profiles.py`; definitions in the script docstring. "
           "Tuning on seeds 42-46, all numbers on seeds 47-51.", ""]
    ok = []
    for tag, mf, mb in pairs:
        out.append(f"## {tag}\n")
        if mf is None:
            out.append(f"- not available yet: {mb}.\n")
            continue
        out.append("Final regret, full-space / bilevel mean (> 1: bilevel better), test seeds. With 5 test "
                   "seeds the smallest exact two-sided Wilcoxon p is 0.0625, so per-problem significance "
                   "tests use all 10 seeds at the default config (rev1/evaluate_rev1.py).\n")
        for prot in ('default', 'global', 'per-prob'):
            cf, cb = compare(out, tag, mf, mb, prot)
            if prot == 'global':
                sel = (cf, cb)
        speed(out, tag, mf, mb, *sel, "")
        ok.append((tag, mf, mb, *sel))
        out.append("")
    if ok:
        data_profiles(ok)
        out.append(f"Data profiles: `rev1/figures/data_profiles.pdf` ({len(ok)} technique(s)).")
    OUT.write_text('\n'.join(out) + '\n', encoding='ascii', errors='replace')
    print(f"wrote {OUT}")


if __name__ == '__main__':
    main()
