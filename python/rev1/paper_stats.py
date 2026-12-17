"""
Statistics cited in the revised manuscript (run from python/ in the
bo-botorch env, after rev1/paper_numbers.py has built its cache):

    python rev1/paper_stats.py     # writes rev1/paper_stats.md and rev1/paper_stats.json

1. Best-vs-best comparison of each matched pair on the 13 benchmarks.
   For each problem and each arm, the configuration with the lowest mean
   log10 final regret over all seeds is used:
     T1 (sklearn EI + penalty; results_parallel): configs n_init x xi
        (3 x 7), 10 seeds (42-51)
     T2 (BoTorch LogEI + penalty), T3 (BoTorch LogCEI): configs n_init x GP
        noise floor (3 x 2; results_rev1_pairs, results_rev1_pairs_nf8),
        20 seeds (42-61)
   Both arms get the same selection advantage. Regret is clipped at 1e-12
   (the numerical floor), so two arms that both reach it tie. Per problem:
   advantage = mean log10 regret (full) - mean log10 regret (bilevel), in
   decades (> 0: bilevel better); two-sided Wilcoxon signed-rank test on the
   seed-paired log10 regrets, Holm correction over the 13 problems;
   verdict win / tie / loss at adjusted p < 0.05; robustness = fraction of
   all (bilevel config, full config) pairings in which the bilevel mean log10
   regret is lower.
2. Speed at equal initial design (n_init = 5 for both arms), for each GP
   noise floor separately:
     benchmark budget  T1 205 evaluations, 10 seeds; T2/T3 205, 20 seeds
     long budget       1,000 evaluations, 10 seeds (results_rev1_long[_nf8])
   relative regret rho = |J_best - J*| / max(|J*|, 1); evaluations counted
   from 1 including the initial design; per tau: fraction of (problem, seed)
   runs reaching it, median evaluations and median paired ratio over runs
   where both arms reach it, and the fraction reached by bilevel only.
3. Dimension scaling (Scalable-WB<n>; results_rev1_scaling[_nf8]): ratio of
   mean final regret full / bilevel and median evaluations to 1e-3, per n.

Seeds that lack either arm's file are left out pairwise and listed.
"""

import json
import os
import pickle
import sys
from pathlib import Path

if os.name == 'nt':
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
PY = HERE.parent
sys.path.insert(0, str(PY))
os.chdir(PY)
from functions import get_all_problems  # noqa: E402
from scaling_problems import SIZES, get_scaling_problems  # noqa: E402

CACHE = HERE / '_cache' / 'summary.pkl'
OUT_MD, OUT_JSON = HERE / 'paper_stats.md', HERE / 'paper_stats.json'
PROBLEMS = ['Small-Feasible-Region', 'Small-Feasible-Region-2', 'Rastrigin',
            'Toy-Hydrology', 'Rosen-Suzuki', 'CSTR', 'Heat-Exchanger', 'PSA',
            'Batch-Reactor', 'Distillation', 'Evaporator', 'Membrane',
            'Williams-Otto']
SHORT = dict(zip(PROBLEMS, ['SFR-1', 'SFR-2', 'Rast', 'Hydro', 'R-S', 'CSTR', 'HEN',
                            'PSA', 'Batch', 'Distill', 'Evap', 'Memb', 'W-O']))
ALLP = {**get_all_problems(), **get_scaling_problems()}
SCALE = {p: max(abs(P.J_optimal), 1.0) for p, P in ALLP.items()}
DIM = {p: P.n_x_wb + P.n_x_bb for p, P in ALLP.items()}
FLOOR = 1e-12
TAUS = [1e-1, 1e-2, 1e-3, 1e-4]
FLOORS = {'1e-4': '', '1e-8': '_nf8'}
TECH = {'T2': ('bb_logei', 'bi_logei'), 'T3': ('bb_cei', 'bi_cei')}
T1_ARMS = ('blackbox_bo_ei', 'bilevel_bo_ei_multistart')


def _load(path, p, arm):
    if not path.exists():
        return None
    with open(path, 'rb') as fh:
        return np.abs(np.asarray(pickle.load(fh)['results'][p][arm]['regrets'][0], float))


def log_final(c):
    return np.log10(max(c[-1], FLOOR))


def holm(p):
    p = np.asarray(p, float)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, p[i] * (len(p) - rank)))
        adj[i] = run
    return adj


def evals_to(c, p, tau):
    idx = np.where(c / SCALE[p] <= tau)[0]
    return idx[0] + 1 if idx.size else np.inf


# ---------------------------------------------------------------- data access
class Source:
    """curve(arm_side, problem, config, rep) -> regret curve (None if missing)."""

    def __init__(self, name, configs, reps, curve):
        self.name, self.configs, self.reps, self.curve = name, configs, reps, curve


def sources():
    with open(CACHE, 'rb') as fh:
        S = pickle.load(fh)
    out = {'T1': Source('T1 sklearn EI + penalty',
                        [(ni, xi) for ni in (5, 25, 50) for xi in (0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0)],
                        range(10), lambda side, p, c, r: S['reg'].get((p, c[0], c[1], T1_ARMS[side], r)))}
    for t, arms in TECH.items():
        def cur(side, p, c, r, arms=arms):
            return _load(PY / f"results_rev1_pairs{FLOORS[c[1]]}" / f"{p}_{arms[side]}_ninit{c[0]}_it{r}.pkl",
                         p, arms[side])
        out[t] = Source({'T2': 'T2 BoTorch LogEI + penalty', 'T3': 'T3 BoTorch LogCEI'}[t],
                        [(ni, nf) for nf in FLOORS for ni in (5, 25, 50)], range(20), cur)
    return out


# ---------------------------------------------------------------- 1
def best_vs_best(src):
    rows = []
    for p in PROBLEMS:
        L = {}
        for side in (0, 1):
            for c in src.configs:
                v = [src.curve(side, p, c, r) for r in src.reps]
                if any(x is None for x in v):
                    raise FileNotFoundError(f"{src.name}: missing runs for {p} {c}")
                L[(side, c)] = np.array([log_final(x) for x in v])
        cf = min(src.configs, key=lambda c: L[(0, c)].mean())
        cb = min(src.configs, key=lambda c: L[(1, c)].mean())
        a, b = L[(0, cf)], L[(1, cb)]
        pv = wilcoxon(a, b).pvalue if not np.allclose(a, b) else 1.0
        robust = np.mean([L[(1, x)].mean() < L[(0, y)].mean() for x in src.configs for y in src.configs])
        rows.append(dict(problem=p, dim=DIM[p], cfg_full=cf, cfg_bi=cb, full=a.mean(), bi=b.mean(),
                         adv=a.mean() - b.mean(), p=pv, robust=robust))
    adj = holm([r['p'] for r in rows])
    for r, q in zip(rows, adj):
        r['p_holm'] = q
        r['verdict'] = ('win' if r['adv'] > 0 else 'loss') if q < 0.05 else 'tie'
    return rows


def summarize_bvb(rows):
    adv = np.array([r['adv'] for r in rows])
    lo = np.array([r['dim'] <= 4 for r in rows])
    return dict(wins=sum(r['verdict'] == 'win' for r in rows), ties=sum(r['verdict'] == 'tie' for r in rows),
                losses=sum(r['verdict'] == 'loss' for r in rows), better=int(np.sum(adv > 0)),
                mean_adv=float(adv.mean()), mean_adv_2to4D=float(adv[lo].mean()),
                mean_adv_5D=float(adv[~lo].mean()),
                robust_all_wins=float(np.mean([r['robust'] for r in rows if r['verdict'] == 'win']))
                if any(r['verdict'] == 'win' for r in rows) else None)


# ---------------------------------------------------------------- 2
def speed(curve_pairs):
    """curve_pairs: dict (problem, rep) -> (full curve, bilevel curve)."""
    res = {}
    for t in TAUS:
        ef = np.array([evals_to(f, k[0], t) for k, (f, b) in curve_pairs.items()])
        eb = np.array([evals_to(b, k[0], t) for k, (f, b) in curve_pairs.items()])
        both = np.isfinite(ef) & np.isfinite(eb)
        res[f"{t:g}"] = dict(
            solved_full=float(np.isfinite(ef).mean()), solved_bi=float(np.isfinite(eb).mean()),
            median_full=float(np.median(ef[both])) if both.any() else None,
            median_bi=float(np.median(eb[both])) if both.any() else None,
            median_ratio=float(np.median(ef[both] / eb[both])) if both.any() else None,
            bi_only=float((np.isfinite(eb) & ~np.isfinite(ef)).mean()), n=int(len(ef)), n_both=int(both.sum()))
    return res


def pair_curves(load_full, load_bi, probs, reps):
    pairs, gaps = {}, []
    for p in probs:
        for r in reps:
            f, b = load_full(p, r), load_bi(p, r)
            if f is None or b is None:
                gaps.append(f"{SHORT.get(p, p)} rep {r}")
            else:
                pairs[(p, r)] = (f, b)
    return pairs, gaps


def speed_sets(srcs):
    out = {}
    s1 = srcs['T1']
    pairs, gaps = pair_curves(lambda p, r: s1.curve(0, p, (5, 0.01), r),
                              lambda p, r: s1.curve(1, p, (5, 0.01), r), PROBLEMS, range(10))
    out['T1, benchmark budget (xi 0.01)'] = (speed(pairs), gaps)
    for t, (bb, bi) in TECH.items():
        for nf, sfx in FLOORS.items():
            src = srcs[t]
            pairs, gaps = pair_curves(lambda p, r: src.curve(0, p, (5, nf), r),
                                      lambda p, r: src.curve(1, p, (5, nf), r), PROBLEMS, range(20))
            out[f"{t}, benchmark budget, floor {nf}"] = (speed(pairs), gaps)
    long_arms = {'T1': ('bb_ei_diag', 'bi_ei_diag', {'-': ''}), 'T2': ('bb_logei', 'bi_logei', FLOORS),
                 'T3': ('bb_cei', 'bi_cei', FLOORS)}
    for t, (bb, bi, fl) in long_arms.items():
        for nf, sfx in fl.items():
            d = PY / f"results_rev1_long{sfx}"
            pairs, gaps = pair_curves(lambda p, r: _load(d / f"{p}_{bb}_ninit5_it{r}.pkl", p, bb),
                                      lambda p, r: _load(d / f"{p}_{bi}_ninit5_it{r}.pkl", p, bi),
                                      PROBLEMS, range(10))
            out[f"{t}, long budget" + ('' if nf == '-' else f", floor {nf}")] = (speed(pairs), gaps)
    return out


# ---------------------------------------------------------------- 3
def scaling():
    probs = [f"Scalable-WB{n}" for n in SIZES]
    sets = {'T1': ('bb_ei_diag', 'bi_ei_diag', {'-': ''}), 'T2': ('bb_logei', 'bi_logei', FLOORS),
            'T3': ('bb_cei', 'bi_cei', FLOORS)}
    out = {}
    for t, (bb, bi, fl) in sets.items():
        for nf, sfx in fl.items():
            d = PY / f"results_rev1_scaling{sfx}"
            rows = []
            for n, p in zip(SIZES, probs):
                f = [_load(d / f"{p}_{bb}_ninit10_it{r}.pkl", p, bb) for r in range(10)]
                b = [_load(d / f"{p}_{bi}_ninit10_it{r}.pkl", p, bi) for r in range(10)]
                if any(x is None for x in f + b):
                    rows = None
                    break
                mf, mb = np.mean([x[-1] for x in f]), np.mean([x[-1] for x in b])
                rows.append(dict(n_wb=n, dim=n + 2, full=float(mf), bi=float(mb),
                                 ratio=float(max(mf, 1e-15) / max(mb, 1e-15)),
                                 adv_decades=float(np.mean([log_final(x) for x in f]) -
                                                   np.mean([log_final(x) for x in b])),
                                 evals_1e3_full=float(np.median([evals_to(x, p, 1e-3) for x in f])),
                                 evals_1e3_bi=float(np.median([evals_to(x, p, 1e-3) for x in b]))))
            out[t + ('' if nf == '-' else f", floor {nf}")] = rows
    return out


# ---------------------------------------------------------------- output
def fnum(x, nd=3):
    if x is None:
        return '-'
    if isinstance(x, float) and not np.isfinite(x):
        return 'inf'
    return f"{x:.{nd}g}"


def main():
    srcs = sources()
    md = ["# Paper statistics", "", "Generated by `python rev1/paper_stats.py`; definitions in the script docstring.", ""]
    js = {'best_vs_best': {}, 'speed': {}, 'scaling': {}}

    md.append("## 1. Best-vs-best matched pairs (13 benchmarks)\n")
    for t in ('T1', 'T2', 'T3'):
        rows = best_vs_best(srcs[t])
        sm = summarize_bvb(rows)
        js['best_vs_best'][t] = dict(summary=sm, rows=[{**r, 'cfg_full': str(r['cfg_full']),
                                                        'cfg_bi': str(r['cfg_bi'])} for r in rows])
        md.append(f"### {srcs[t].name} ({len(srcs[t].reps)} seeds, configs {len(srcs[t].configs)} per arm)\n")
        md.append("| Problem | dim | best config full | best config bilevel | mean log10 regret full | bilevel | "
                  "advantage (decades) | p (Holm) | verdict | robustness |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            md.append(f"| {r['problem']} | {r['dim']} | {r['cfg_full']} | {r['cfg_bi']} | {r['full']:.2f} | "
                      f"{r['bi']:.2f} | {r['adv']:+.2f} | {r['p_holm']:.3g} | {r['verdict']} | {r['robust']:.0%} |")
        md.append(f"\n- Wins / ties / losses: {sm['wins']} / {sm['ties']} / {sm['losses']}; bilevel lower mean on "
                  f"{sm['better']}/13; mean advantage {sm['mean_adv']:.2f} decades "
                  f"(2-4D {sm['mean_adv_2to4D']:.2f}, 5D {sm['mean_adv_5D']:.2f}); mean robustness of the wins "
                  f"{fnum(sm['robust_all_wins'])}.\n")

    md.append("## 2. Speed at equal initial design (n_init = 5)\n")
    for name, (res, gaps) in speed_sets(srcs).items():
        js['speed'][name] = dict(by_tau=res, left_out=gaps)
        md.append(f"### {name}" + (f" (left out: {', '.join(gaps)})" if gaps else '') + "\n")
        md.append("| tau | runs | reached full | reached bilevel | bilevel only | median evals full / bilevel "
                  "(both reach) | median paired ratio |")
        md.append("|---|---|---|---|---|---|---|")
        for t, v in res.items():
            md.append(f"| {t} | {v['n']} | {v['solved_full']:.0%} | {v['solved_bi']:.0%} | {v['bi_only']:.0%} | "
                      f"{fnum(v['median_full'])} / {fnum(v['median_bi'])} | {fnum(v['median_ratio'])} |")
        md.append("")

    md.append("## 3. Dimension scaling (Scalable-WB<n>, n_init 10, 250 evaluations, 10 seeds)\n")
    for name, rows in scaling().items():
        js['scaling'][name] = rows
        md.append(f"### {name}\n")
        if rows is None:
            md.append("- incomplete; skipped.\n")
            continue
        md.append("| n_WB | dim | mean regret full | bilevel | ratio | advantage (decades) | median evals to 1e-3 full / bilevel |")
        md.append("|---|---|---|---|---|---|---|")
        for r in rows:
            md.append(f"| {r['n_wb']} | {r['dim']} | {r['full']:.2e} | {r['bi']:.2e} | {fnum(r['ratio'])} | "
                      f"{r['adv_decades']:+.2f} | {fnum(r['evals_1e3_full'])} / {fnum(r['evals_1e3_bi'])} |")
        md.append("")

    OUT_MD.write_text('\n'.join(md) + '\n', encoding='ascii', errors='replace')
    OUT_JSON.write_text(json.dumps(js, indent=1, default=lambda o: None if o is None else
                                   (None if isinstance(o, float) and not np.isfinite(o) else float(o))),
                        encoding='ascii')
    print(f"wrote {OUT_MD} and {OUT_JSON}")


if __name__ == '__main__':
    main()
