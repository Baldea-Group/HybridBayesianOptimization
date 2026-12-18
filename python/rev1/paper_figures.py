"""
Regenerate the regret-based manuscript figures at the fixed-xi protocol
(run from python/ after rev1/paper_numbers.py has built its cache):

    python rev1/paper_figures.py [--outdir DIR]

Figures (same file names as the submitted manuscript):
  sfr_convergence.pdf    - SFR-1/SFR-2 regret curves      (n_init=50, xi=0.01)
  convergence_grid.pdf   - the other 11 problems          (n_init=50, xi=0.01)
  feasibility_rates.pdf  - feasible fraction of evaluations (n_init=50, xi=0.01)
  sample_crossover.pdf   - evaluations for Bi-BO to reach BB-BO's final regret
                           (xi=0.01; Bi-BO n_init=50 and n_init=5)
Curves: mean and +/-1 std of log10 regret over the 10 reps, x-axis = f_BB
evaluations (1-based, including the initial design).
"""

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / '_cache' / 'summary.pkl'
DEFAULT_OUT = HERE.parents[2] / 'Report' / '02_AIChE' / '2026-12-10_rev1'

PROBLEMS = ['Small-Feasible-Region', 'Small-Feasible-Region-2', 'Rastrigin',
            'Toy-Hydrology', 'Rosen-Suzuki', 'CSTR', 'Heat-Exchanger', 'PSA',
            'Batch-Reactor', 'Distillation', 'Evaporator', 'Membrane',
            'Williams-Otto']
SHORT = dict(zip(PROBLEMS, ['SFR-1', 'SFR-2', 'Rast.', 'Hydro.', 'R-S', 'CSTR',
                            'HEN', 'PSA', 'Batch', 'Distill.', 'Evap.', 'Memb.',
                            'W-O']))
BB, SL, BH = 'blackbox_bo_ei', 'bilevel_bo_ei_multistart', 'bilevel_bo_ei_global'
XI = 0.01
REPS = range(10)
C = {BB: '#0C5DA5', SL: '#FF2C00', BH: '#FF9500'}
LBL = {BB: 'Black-box BO', SL: 'Bilevel BO (SLSQP)', BH: 'Bilevel BO (BH)'}

matplotlib.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'lines.linewidth': 1.0, 'axes.linewidth': 0.6,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.pad_inches': 0.02,
})


def curve(ax, S, p, ni, k, ls='-'):
    R = np.stack([np.abs(S['reg'][(p, ni, XI, k, r)]) for r in REPS])
    R = np.where(np.isfinite(R), R, np.nan)
    L = np.log10(np.clip(R, 1e-12, None))
    with np.errstate(all='ignore'):
        m, s = np.nanmean(L, 0), np.nanstd(L, 0)
    x = np.arange(1, len(m) + 1)
    ok = ~np.isnan(m)
    ax.plot(x[ok], m[ok], color=C[k], ls=ls, lw=0.8)
    ax.fill_between(x, m - s, m + s, where=ok, color=C[k], alpha=0.15, lw=0)


def panel(ax, S, p, ni=50):
    curve(ax, S, p, ni, BB, ls='--')
    curve(ax, S, p, ni, SL)
    curve(ax, S, p, ni, BH, ls=':')
    ax.axvline(ni, color='0.6', ls=':', lw=0.5)
    ax.set_title(p, pad=3)


def legend(fig, **kw):
    h = [Line2D([0], [0], color=C[SL], ls='-', label=LBL[SL]),
         Line2D([0], [0], color=C[BH], ls=':', label=LBL[BH]),
         Line2D([0], [0], color=C[BB], ls='--', label=LBL[BB])]
    fig.legend(handles=h, frameon=False, **kw)


def fig_sfr(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, p in zip(axes, PROBLEMS[:2]):
        panel(ax, S, p)
        ax.set_xlabel('Black-box evaluations')
        ax.set_ylabel(r'$\log_{10}$ regret')
    legend(fig, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.savefig(out / 'sfr_convergence.pdf')
    plt.close(fig)


def fig_grid(S, out):
    probs = PROBLEMS[2:]
    fig, axes = plt.subplots(3, 4, figsize=(8.0, 5.2))
    for i, p in enumerate(probs):
        ax = axes.flat[i]
        panel(ax, S, p)
        if i >= 8:
            ax.set_xlabel('Black-box evaluations')
        if i % 4 == 0:
            ax.set_ylabel(r'$\log_{10}$ regret')
    axes.flat[-1].axis('off')
    legend(fig, loc='center', bbox_to_anchor=(0.88, 0.18), ncol=1)
    fig.subplots_adjust(hspace=0.45, wspace=0.3)
    fig.savefig(out / 'convergence_grid.pdf')
    plt.close(fig)


def fig_feas(S, out, n_g):
    probs = [p for p in PROBLEMS if n_g[p] > 0]
    x = np.arange(len(probs))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    for j, k in enumerate((BB, SL, BH)):
        v = [[S['feas'][(p, 50, XI, k, r)].mean() for r in REPS] for p in probs]
        ax.bar(x + (j - 1) * w, [np.mean(a) for a in v], w, yerr=[np.std(a) for a in v],
               color=C[k], label=LBL[k], error_kw={'elinewidth': 0.6, 'capsize': 1.5, 'ecolor': '0.2'})
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[p] for p in probs])
    ax.set_ylabel('Feasible fraction of evaluations')
    ax.set_ylim(0, 1.08)
    ax.axhline(1.0, color='0.7', lw=0.5, ls=':')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    fig.savefig(out / 'feasibility_rates.pdf')
    plt.close(fig)


def _reach(c, t):
    idx = np.where(np.abs(c) <= t)[0]
    return idx[0] + 1 if idx.size else np.nan


def fig_cross(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    x = np.arange(len(PROBLEMS))
    w = 0.38
    for ax, ni in zip(axes, (50, 5)):
        for j, k in enumerate((SL, BH)):
            med, lo, hi = [], [], []
            for p in PROBLEMS:
                t = np.mean([abs(S['reg'][(p, 50, XI, BB, r)][-1]) for r in REPS])
                h = np.array([_reach(S['reg'][(p, ni, XI, k, r)], t) for r in REPS], float)
                h = np.where(np.isnan(h), ni + 200 + 1, h)  # not reached -> beyond budget
                med.append(np.median(h))
                lo.append(np.median(h) - np.percentile(h, 25))
                hi.append(np.percentile(h, 75) - np.median(h))
            ax.bar(x + (j - 0.5) * w, med, w, yerr=[lo, hi], color=C[k], label=LBL[k],
                   error_kw={'elinewidth': 0.6, 'capsize': 1.5, 'ecolor': '0.2'})
        ax.axhline(ni, color='0.4', ls=':', lw=0.7)
        ax.text(len(PROBLEMS) - 0.5, ni, f'$n_{{init}}={ni}$', ha='right', va='bottom', fontsize=6, color='0.3')
        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[p] for p in PROBLEMS], rotation=60, ha='right')
        ax.set_title(f'Bilevel BO with $n_{{init}}={ni}$')
    axes[0].set_ylabel('Evaluations to reach\nblack-box BO final regret')
    axes[0].legend(loc='lower center', bbox_to_anchor=(1.05, 1.08), ncol=2, frameon=False)
    fig.savefig(out / 'sample_crossover.pdf')
    plt.close(fig)


def main(outdir):
    import sys
    import os
    sys.path.insert(0, str(HERE.parent))
    os.chdir(HERE.parent)
    from functions import get_all_problems
    n_g = {p: P.n_g for p, P in get_all_problems().items()}
    with open(CACHE, 'rb') as fh:
        S = pickle.load(fh)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    fig_sfr(S, out)
    fig_grid(S, out)
    fig_feas(S, out, n_g)
    fig_cross(S, out)
    print(f"wrote 4 figures to {out}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default=str(DEFAULT_OUT))
    main(ap.parse_args().outdir)
