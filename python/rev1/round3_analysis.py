"""
Analysis of the round-3 runs (run from python/ in the bo-botorch env):

    python rev1/round3_analysis.py      # writes rev1/round3.md and rev1/figures/

B  long budget (results_rev1_long[_nf8]/; n_init 5, 1,000 f_BB evaluations):
   evaluations to relative regret tau, uncensored up to 1,000; data profiles.
C  dimension scaling (results_rev1_scaling[_nf8]/; Scalable-WB<n>, n = 1..16,
   n_init 10, 250 evaluations): final regret and evaluations to tau versus
   the number of white-box variables. The bilevel problem is identical for
   every n (scaling_problems.py), so any change with n is the full-space
   method paying for the known variables.
D  acquisition-optimizer effort (results_rev1_acqopt/; 20 restarts / 1,024
   raw samples) against the default 10 / 512 (results_rev1_pairs/, n_init 5).

Relative regret rho_t = |J_best(t) - J*| / max(|J*|, 1); evaluations are
counted from 1 and include the initial design. Missing files are reported and
the affected section is skipped.
"""

import os
import pickle
import sys
from pathlib import Path

if os.name == 'nt':
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

HERE = Path(__file__).resolve().parent
PY = HERE.parent
sys.path.insert(0, str(PY))
os.chdir(PY)
from functions import get_all_problems  # noqa: E402
from scaling_problems import SIZES, get_scaling_problems  # noqa: E402

OUT = HERE / 'round3.md'
FIGS = HERE / 'figures'
PROBLEMS = ['Small-Feasible-Region', 'Small-Feasible-Region-2', 'Rastrigin',
            'Toy-Hydrology', 'Rosen-Suzuki', 'CSTR', 'Heat-Exchanger', 'PSA',
            'Batch-Reactor', 'Distillation', 'Evaporator', 'Membrane',
            'Williams-Otto']
SHORT = dict(zip(PROBLEMS, ['SFR-1', 'SFR-2', 'Rast', 'Hydro', 'R-S', 'CSTR', 'HEN',
                            'PSA', 'Batch', 'Distill', 'Evap', 'Memb', 'W-O']))
TAUS = [1e-1, 1e-2, 1e-3, 1e-4]
REPS = range(10)
ALLP = {**get_all_problems(), **get_scaling_problems()}
SCALE = {p: max(abs(P.J_optimal), 1.0) for p, P in ALLP.items()}
# (label, full-space arm, bilevel arm, folder suffix)
PAIRS = [('T1 EI+penalty (sklearn)', 'bb_ei_diag', 'bi_ei_diag', ''),
         ('T2 LogEI+penalty, floor 1e-4', 'bb_logei', 'bi_logei', ''),
         ('T2 LogEI+penalty, floor 1e-8', 'bb_logei', 'bi_logei', '_nf8'),
         ('T3 LogCEI, floor 1e-4', 'bb_cei', 'bi_cei', ''),
         ('T3 LogCEI, floor 1e-8', 'bb_cei', 'bi_cei', '_nf8')]


def load(folder, p, arm, ni, r):
    f = PY / folder / f"{p}_{arm}_ninit{ni}_it{r}.pkl"
    if not f.exists():
        return None
    with open(f, 'rb') as fh:
        return np.abs(np.asarray(pickle.load(fh)['results'][p][arm]['regrets'][0], float))


def curves(folder, probs, arm, ni):
    c = {(p, r): load(folder, p, arm, ni, r) for p in probs for r in REPS}
    missing = sum(v is None for v in c.values())
    return c, missing


def evals_to(curve, p, tau):
    idx = np.where(curve / SCALE[p] <= tau)[0]
    return idx[0] + 1 if idx.size else np.inf


def gmean(x):
    return float(np.exp(np.mean(np.log(np.asarray(x, float)))))


def fmt(x, B):
    return f"{x:g}" if np.isfinite(x) else f">{B}"


# ---------------------------------------------------------------- B
def long_budget(out):
    out.append("## B. Long budget: 1,000 black-box evaluations, n_init = 5, 10 seeds\n")
    done = []
    for tag, bb, bi, sfx in PAIRS:
        folder = 'results_rev1_long' + sfx
        cf, mf = curves(folder, PROBLEMS, bb, 5)
        cb, mb = curves(folder, PROBLEMS, bi, 5)
        keep = [k for k in cf if cf[k] is not None and cb[k] is not None]
        if len(keep) < 0.95 * len(cf):  # allow a few runs still in progress
            out.append(f"- {tag}: {2 * 130 - mf - mb} of 260 files in {folder}/; skipped.")
            continue
        gap = [k for k in cf if k not in keep]
        cf, cb = {k: cf[k] for k in keep}, {k: cb[k] for k in keep}
        reps_of = {p: [r for (q, r) in keep if q == p] for p in PROBLEMS}
        B = len(cf[keep[0]])
        if gap:
            out.append(f"- {tag}: left out (problem, seed) without both runs: "
                       + ', '.join(f"{SHORT[p]} rep {r}" for p, r in gap))
        out.append(f"\n### {tag}\n")
        out.append("| tau | full solved | bilevel solved | median evals full / bilevel (both solve) | "
                   "median speedup (both solve) | bilevel solves, full does not |")
        out.append("|---|---|---|---|---|---|")
        for t in TAUS:
            ef = np.array([evals_to(cf[k], k[0], t) for k in cf])
            eb = np.array([evals_to(cb[k], k[0], t) for k in cf])
            both = np.isfinite(ef) & np.isfinite(eb)
            only_b = np.isfinite(eb) & ~np.isfinite(ef)
            out.append(f"| {t:g} | {np.isfinite(ef).mean():.0%} | {np.isfinite(eb).mean():.0%} | "
                       f"{np.median(ef[both]) if both.any() else np.nan:.0f} / "
                       f"{np.median(eb[both]) if both.any() else np.nan:.0f} | "
                       f"{np.median(ef[both] / eb[both]) if both.any() else np.nan:.3g}x | {only_b.mean():.0%} |")
        out.append(f"\nPer problem, median evaluations to tau = 1e-3 (full / bilevel, budget {B}):\n")
        out.append("| " + " | ".join(SHORT[p] for p in PROBLEMS) + " |")
        out.append("|" + "---|" * len(PROBLEMS))
        out.append("| " + " | ".join(
            f"{fmt(np.median([evals_to(cf[(p, r)], p, 1e-3) for r in reps_of[p]]), B)} / "
            f"{fmt(np.median([evals_to(cb[(p, r)], p, 1e-3) for r in reps_of[p]]), B)}" for p in PROBLEMS) + " |")
        rat = [max(np.mean([cf[(p, r)][-1] for r in reps_of[p]]), 1e-15) /
               max(np.mean([cb[(p, r)][-1] for r in reps_of[p]]), 1e-15) for p in PROBLEMS]
        out.append(f"\n- Final regret at {B} evaluations, full / bilevel: bilevel better on "
                   f"{sum(x > 1 for x in rat)}/13, gmean {gmean(rat):.3g}x.")
        done.append((tag, cf, cb, B))
    if done:
        FIGS.mkdir(exist_ok=True)
        fig, axes = plt.subplots(len(done), len(TAUS), figsize=(2.2 * len(TAUS), 1.9 * len(done)),
                                 sharex=True, sharey=True, squeeze=False)
        for i, (tag, cf, cb, B) in enumerate(done):
            k = np.arange(1, B + 1)
            for j, t in enumerate(TAUS):
                ax = axes[i, j]
                for c, col, ls, lab in ((cf, '#0C5DA5', '--', 'full space'), (cb, '#FF2C00', '-', 'bilevel')):
                    h = np.array([evals_to(c[kk], kk[0], t) for kk in c])
                    ax.step(k, [(h <= x).mean() for x in k], where='post', color=col, ls=ls, lw=1, label=lab)
                ax.set_xscale('log')
                ax.set_ylim(0, 1)
                if i == 0:
                    ax.set_title(rf'$\tau = 10^{{{int(np.log10(t))}}}$', fontsize=8)
                if j == 0:
                    ax.set_ylabel(tag.replace(', ', '\n'), fontsize=6)
                if i == len(done) - 1:
                    ax.set_xlabel('black-box evaluations', fontsize=7)
                ax.tick_params(labelsize=6)
        axes[0, 0].legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(FIGS / 'long_profiles.pdf')
        fig.savefig(FIGS / 'long_profiles.png', dpi=110)
        plt.close(fig)
        out.append("\nData profiles (log x-axis): `rev1/figures/long_profiles.pdf`.")
    out.append("")


# ---------------------------------------------------------------- C
def scaling(out):
    out.append("## C. Dimension scaling: Scalable-WB<n>, 2 black-box + n white-box variables, "
               "n_init 10, 250 evaluations, 10 seeds\n")
    probs = [f"Scalable-WB{n}" for n in SIZES]
    done = []
    for tag, bb, bi, sfx in PAIRS:
        folder = 'results_rev1_scaling' + sfx
        cf, mf = curves(folder, probs, bb, 10)
        cb, mb = curves(folder, probs, bi, 10)
        if mf or mb:
            out.append(f"- {tag}: {100 - mf - mb} of 100 files in {folder}/; skipped.")
            continue
        out.append(f"\n### {tag}\n")
        out.append("| n_WB | full-space dim | mean final regret full | bilevel | ratio | Wilcoxon p | "
                   "median evals to 1e-2 full / bilevel | to 1e-3 full / bilevel |")
        out.append("|---|---|---|---|---|---|---|---|")
        row = []
        for n, p in zip(SIZES, probs):
            a = np.array([cf[(p, r)][-1] for r in REPS])
            b = np.array([cb[(p, r)][-1] for r in REPS])
            pw = wilcoxon(a, b).pvalue if not np.allclose(a, b) else 1.0
            e2 = [np.median([evals_to(c[(p, r)], p, t) for r in REPS]) for c in (cf, cb) for t in (1e-2, 1e-3)]
            out.append(f"| {n} | {n + 2} | {a.mean():.2e} | {b.mean():.2e} | "
                       f"{max(a.mean(), 1e-15) / max(b.mean(), 1e-15):.3g} | {pw:.3g} | "
                       f"{fmt(e2[0], 250)} / {fmt(e2[2], 250)} | {fmt(e2[1], 250)} / {fmt(e2[3], 250)} |")
            row.append((a, b))
        done.append((tag, row))
    if done:
        FIGS.mkdir(exist_ok=True)
        fig, axes = plt.subplots(1, len(done), figsize=(2.4 * len(done), 2.4), sharey=True, squeeze=False)
        x = np.array(SIZES) + 2
        for ax, (tag, row) in zip(axes[0], done):
            for idx, col, ls, lab in ((0, '#0C5DA5', '--', 'full space'), (1, '#FF2C00', '-', 'bilevel')):
                L = np.array([np.log10(np.clip(rr[idx], 1e-12, None)) for rr in row])
                ax.errorbar(x, L.mean(1), yerr=L.std(1), color=col, ls=ls, marker='o', ms=3, lw=1,
                            capsize=2, label=lab)
            ax.set_xscale('log', base=2)
            ax.set_xticks(x)
            ax.set_xticklabels([str(v) for v in x])
            ax.set_title(tag, fontsize=7)
            ax.set_xlabel('full-space dimension $n_{WB}+2$', fontsize=7)
            ax.tick_params(labelsize=6)
        axes[0, 0].set_ylabel(r'final $\log_{10}$ regret', fontsize=7)
        axes[0, 0].legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fig.savefig(FIGS / 'scaling.pdf')
        fig.savefig(FIGS / 'scaling.png', dpi=110)
        plt.close(fig)
        out.append("\nFigure: `rev1/figures/scaling.pdf` (mean +/- std of log10 final regret over 10 seeds).")
    out.append("")


# ---------------------------------------------------------------- D
def acqopt(out):
    out.append("## D. Acquisition-optimizer effort, T3 pair (n_init 5, floor 1e-4, 10 seeds): "
               "20 restarts / 1,024 raw samples vs 10 / 512\n")
    res = {}
    for arm in ('bb_cei', 'bi_cei'):
        hi, m1 = curves('results_rev1_acqopt', PROBLEMS, arm, 5)
        lo, m2 = curves('results_rev1_pairs', PROBLEMS, arm, 5)
        if m1 or m2:
            out.append(f"- {arm}: files missing ({m1} in results_rev1_acqopt/, {m2} in results_rev1_pairs/); skipped.\n")
            return
        res[arm] = (lo, hi)
    out.append("| Problem | BB-cEI default | BB-cEI more effort | Bi-cEI default | Bi-cEI more effort | "
               "pair ratio default | pair ratio more effort |")
    out.append("|---|---|---|---|---|---|---|")
    pr = {0: [], 1: []}
    for p in PROBLEMS:
        m = {(a, e): max(np.mean([res[a][e][(p, r)][-1] for r in REPS]), 1e-15)
             for a in res for e in (0, 1)}
        for e in (0, 1):
            pr[e].append(m[('bb_cei', e)] / m[('bi_cei', e)])
        out.append(f"| {p} | {m[('bb_cei', 0)]:.2e} | {m[('bb_cei', 1)]:.2e} | {m[('bi_cei', 0)]:.2e} | "
                   f"{m[('bi_cei', 1)]:.2e} | {pr[0][-1]:.3g} | {pr[1][-1]:.3g} |")
    gain = [np.mean([res['bb_cei'][0][(p, r)][-1] for r in REPS]) /
            max(np.mean([res['bb_cei'][1][(p, r)][-1] for r in REPS]), 1e-15) for p in PROBLEMS]
    out.append(f"\n- More acquisition effort changes BB-cEI's mean final regret by a gmean factor "
               f"{gmean(np.maximum(gain, 1e-15)):.3g} (>1: better with more effort).")
    out.append(f"- Pair ratio full/bilevel: default gmean {gmean(pr[0]):.3g}x, more effort {gmean(pr[1]):.3g}x; "
               f"bilevel better on {sum(x > 1 for x in pr[0])}/13 and {sum(x > 1 for x in pr[1])}/13.\n")


def main():
    out = ["# Round-3 analysis: long budget, dimension scaling, acquisition effort", "",
           "Generated by `python rev1/round3_analysis.py`; definitions in the script docstring.", ""]
    long_budget(out)
    scaling(out)
    acqopt(out)
    OUT.write_text('\n'.join(out) + '\n', encoding='ascii', errors='replace')
    print(f"wrote {OUT}")


if __name__ == '__main__':
    main()
