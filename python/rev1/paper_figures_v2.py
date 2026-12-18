"""
Figures for the revised manuscript (run from python/ in the bo-botorch env,
after rev1/paper_stats.py):

    python rev1/paper_figures_v2.py [--outdir DIR] [--floor 1e-8]

fig_pairs_advantage.pdf  per-problem bilevel advantage (decades of mean log10
                         final regret, full - bilevel) for the three matched
                         pairs, best-vs-best (rev1/paper_stats.json, section 1);
                         filled = significant (Holm), open = tie
fig_scaling.pdf          Scalable-WB<n>: mean log10 final regret (+/- 1 std)
                         and median evaluations to relative regret 1e-3, full
                         space vs bilevel, versus full-space dimension n_WB + 2
fig_speed_profiles.pdf   data profiles from the long-budget runs (n_init 5,
                         1,000 evaluations, 10 seeds): fraction of the 13 x 10
                         (problem, seed) runs that reach relative regret tau
                         within k evaluations
BoTorch arms (T2, T3) use the GP noise floor given by --floor (default 1e-8).
PNG copies go to rev1/figures/ for quick viewing.
"""

import argparse
import json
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

HERE = Path(__file__).resolve().parent
PY = HERE.parent
sys.path.insert(0, str(PY))
os.chdir(PY)
from functions import get_all_problems  # noqa: E402
from scaling_problems import SIZES, get_scaling_problems  # noqa: E402

DEFAULT_OUT = HERE.parents[2] / 'Report' / '02_AIChE' / '2026-12-10_rev1'
PNG = HERE / 'figures'
PROBLEMS = ['Small-Feasible-Region', 'Small-Feasible-Region-2', 'Rastrigin',
            'Toy-Hydrology', 'Rosen-Suzuki', 'CSTR', 'Heat-Exchanger', 'PSA',
            'Batch-Reactor', 'Distillation', 'Evaporator', 'Membrane',
            'Williams-Otto']
SHORT = dict(zip(PROBLEMS, ['SFR-1', 'SFR-2', 'Rast.', 'Hydro.', 'R-S', 'CSTR', 'HEN',
                            'PSA', 'Batch', 'Distill.', 'Evap.', 'Memb.', 'W-O']))
ALLP = {**get_all_problems(), **get_scaling_problems()}
SCALE = {p: max(abs(P.J_optimal), 1.0) for p, P in ALLP.items()}
TECH = {'T1': ('EI + penalty (sklearn)', '#4D4D4D', 'o'),
        'T2': ('LogEI + penalty (BoTorch)', '#0C5DA5', 's'),
        'T3': ('constrained EI (BoTorch)', '#FF2C00', 'D')}
C_FULL, C_BI = '#0C5DA5', '#FF2C00'

matplotlib.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
    'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.pad_inches': 0.02,
})


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    PNG.mkdir(exist_ok=True)
    fig.savefig(PNG / f"{name}.png", dpi=120)
    plt.close(fig)


def _load(path, p, arm):
    with open(path, 'rb') as fh:
        return np.abs(np.asarray(pickle.load(fh)['results'][p][arm]['regrets'][0], float))


def evals_to(c, p, tau):
    idx = np.where(c / SCALE[p] <= tau)[0]
    return idx[0] + 1 if idx.size else np.inf


# ---------------------------------------------------------------- figure: pairs
def fig_pairs(stats, out):
    order = sorted(PROBLEMS, key=lambda p: (ALLP[p].n_x_wb + ALLP[p].n_x_bb, PROBLEMS.index(p)))
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    ax.axhline(0, color='0.5', lw=0.6)
    for j, (t, (lab, col, mk)) in enumerate(TECH.items()):
        rows = {r['problem']: r for r in stats['best_vs_best'][t]['rows']}
        sm = stats['best_vs_best'][t]['summary']
        for i, p in enumerate(order):
            r = rows[p]
            filled = r['verdict'] != 'tie'
            ax.plot(i + (j - 1) * 0.22, r['adv'], mk, ms=4.5, color=col, mfc=col if filled else 'white', mew=0.9)
        ax.plot([], [], mk, color=col, ms=4.5,
                label=f"{t}: {lab} ({sm['wins']} wins, {sm['ties']} ties, {sm['losses']} losses)")
    dims = [ALLP[p].n_x_wb + ALLP[p].n_x_bb for p in order]
    for i in range(1, len(order)):
        if dims[i] != dims[i - 1]:
            ax.axvline(i - 0.5, color='0.85', lw=0.6, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{SHORT[p]}\n{d}D" for p, d in zip(order, dims)])
    ax.set_ylabel('bilevel advantage\n(decades of final regret)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=1)
    ax.set_xlim(-0.6, len(order) - 0.4)
    save(fig, out, 'fig_pairs_advantage')


# ---------------------------------------------------------------- figure: scaling
def fig_scaling(out, floor):
    sfx = '' if floor == '1e-4' else '_nf8'
    sets = [('T1', 'bb_ei_diag', 'bi_ei_diag', ''), ('T2', 'bb_logei', 'bi_logei', sfx),
            ('T3', 'bb_cei', 'bi_cei', sfx)]
    dims = np.array(SIZES) + 2
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.0), sharex=True)
    for j, (t, bb, bi, s) in enumerate(sets):
        d = PY / f"results_rev1_scaling{s}"
        for arm, col, ls, lab in ((bb, C_FULL, '--', 'full space'), (bi, C_BI, '-', 'bilevel')):
            L, E = [], []
            for n in SIZES:
                p = f"Scalable-WB{n}"
                cs = [_load(d / f"{p}_{arm}_ninit10_it{r}.pkl", p, arm) for r in range(10)]
                L.append([np.log10(max(c[-1], 1e-12)) for c in cs])
                E.append(np.median([evals_to(c, p, 1e-3) for c in cs]))
            L = np.array(L)
            axes[0, j].errorbar(dims, L.mean(1), yerr=L.std(1), color=col, ls=ls, marker='o', ms=3,
                                lw=1, capsize=2, label=lab)
            E = np.array(E, float)
            ok = np.isfinite(E)
            axes[1, j].plot(dims[ok], E[ok], color=col, ls=ls, marker='o', ms=3, lw=1)
            axes[1, j].plot(dims[~ok], np.full((~ok).sum(), 260), color=col, ls='none', marker='^', ms=4,
                            mfc='white')
        axes[0, j].set_title(f"{t}: {TECH[t][0]}" + ('' if t == 'T1' else f", floor {floor}"), fontsize=7)
        axes[1, j].axhline(250, color='0.7', lw=0.5, ls=':')
        axes[1, j].set_ylim(0, 275)
        axes[1, j].set_xlabel(r'full-space dimension $n_{WB}+2$')
        axes[1, j].set_xscale('log', base=2)
        axes[1, j].set_xticks(dims)
        axes[1, j].set_xticklabels([str(v) for v in dims])
    axes[0, 0].set_ylabel(r'final $\log_{10}$ regret')
    axes[1, 0].set_ylabel('evaluations to\nrelative regret $10^{-3}$')
    axes[0, 0].legend(frameon=False)
    axes[1, 2].text(0.98, 0.02, 'open triangles: not reached\nwithin 250 evaluations', transform=axes[1, 2].transAxes,
                    ha='right', va='bottom', fontsize=6, color='0.4')
    fig.tight_layout()
    save(fig, out, 'fig_scaling')


# ---------------------------------------------------------------- figure: speed
def fig_speed(out, floor):
    sfx = '' if floor == '1e-4' else '_nf8'
    sets = [('T1', 'bb_ei_diag', 'bi_ei_diag', ''), ('T2', 'bb_logei', 'bi_logei', sfx),
            ('T3', 'bb_cei', 'bi_cei', sfx)]
    taus = [1e-2, 1e-3, 1e-4]
    k = np.arange(1, 1001)
    fig, axes = plt.subplots(len(sets), len(taus), figsize=(7.0, 5.0), sharex=True, sharey=True)
    for i, (t, bb, bi, s) in enumerate(sets):
        d = PY / f"results_rev1_long{s}"
        pairs = []
        for p in PROBLEMS:
            for r in range(10):
                fb, fi = d / f"{p}_{bb}_ninit5_it{r}.pkl", d / f"{p}_{bi}_ninit5_it{r}.pkl"
                if fb.exists() and fi.exists():
                    pairs.append((p, _load(fb, p, bb), _load(fi, p, bi)))
        for j, tau in enumerate(taus):
            ax = axes[i, j]
            for idx, col, ls, lab in ((1, C_FULL, '--', 'full space'), (2, C_BI, '-', 'bilevel')):
                h = np.array([evals_to(q[idx], q[0], tau) for q in pairs])
                ax.step(k, [(h <= kk).mean() for kk in k], where='post', color=col, ls=ls, lw=1, label=lab)
            ax.set_xscale('log')
            ax.set_ylim(0, 1.02)
            if i == 0:
                ax.set_title(rf'relative regret $\leq 10^{{{int(np.log10(tau))}}}$')
            if j == 0:
                ax.set_ylabel(f"{t}\nfraction of runs")
            if i == len(sets) - 1:
                ax.set_xlabel('black-box evaluations')
            ax.text(0.97, 0.05, f"n = {len(pairs)}", transform=ax.transAxes, ha='right', fontsize=6, color='0.5')
    axes[0, 0].legend(frameon=False, loc='upper left')
    fig.tight_layout()
    save(fig, out, 'fig_speed_profiles')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default=str(DEFAULT_OUT))
    ap.add_argument('--floor', default='1e-8', choices=['1e-4', '1e-8'])
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    stats = json.loads((HERE / 'paper_stats.json').read_text())
    fig_pairs(stats, out)
    fig_scaling(out, a.floor)
    fig_speed(out, a.floor)
    print(f"wrote fig_pairs_advantage, fig_scaling, fig_speed_profiles to {out} (PNG copies in {PNG})")


if __name__ == '__main__':
    main()
