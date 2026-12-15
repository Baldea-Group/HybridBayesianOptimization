"""
Recompute every number the manuscript and SI quote from the stored results
(run from python/):

    python rev1/paper_numbers.py            # writes rev1/paper_numbers.md
    python rev1/paper_numbers.py --rebuild  # re-read all 2,730 pickles

Sources: results_parallel/*.pkl (the submitted 2,730-job sweep, commit
3ddc3a7, tag aiche-submission) and results_parallel/{solver,bh}_benchmark.json.
No optimization is rerun here.

Definitions (used consistently in the revised manuscript):
  * regret r_t = |J_best(t) - J*|, best over feasible evaluations (g <= 1e-6)
    among the first t f_BB evaluations (compute_regret in solvers.py);
    "final" = after n_init + 200 evaluations.
  * mean final regret = mean over the 10 reps (seeds 42-51) of |r_final|.
  * ratio = mean BB-BO / mean Bi-BO;  geometric means are over problems.
  * evaluations are counted 1-based and include the initial design.
"""

import argparse
import json
import os
import pickle
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, friedmanchisquare, rankdata, wilcoxon

HERE = Path(__file__).resolve().parent
PY = HERE.parent
sys.path.insert(0, str(PY))
os.chdir(PY)
warnings.filterwarnings('ignore')

from functions import get_all_problems  # noqa: E402

RES = PY / 'results_parallel'
CACHE = HERE / '_cache' / 'summary.pkl'
OUT = HERE / 'paper_numbers.md'

PROBLEMS = ['Small-Feasible-Region', 'Small-Feasible-Region-2', 'Rastrigin',
            'Toy-Hydrology', 'Rosen-Suzuki', 'CSTR', 'Heat-Exchanger', 'PSA',
            'Batch-Reactor', 'Distillation', 'Evaporator', 'Membrane',
            'Williams-Otto']
SHORT = dict(zip(PROBLEMS, ['SFR-1', 'SFR-2', 'Rast', 'Hydro', 'R-S', 'CSTR',
                            'HEN', 'PSA', 'Batch', 'Distill', 'Evap', 'Memb',
                            'W-O']))
NINITS = [5, 25, 50]
XIS = [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
REPS = range(10)
BB, SL, BH = 'blackbox_bo_ei', 'bilevel_bo_ei_multistart', 'bilevel_bo_ei_global'
BO_KEYS = [BB, SL, BH]
LABEL = {BB: 'BB-BO', SL: 'Bi-BO (SLSQP)', BH: 'Bi-BO (BH)'}
FEAS_TOL = 1e-6
FIXED_XI = 0.01

PATTERN = re.compile(r'^(.+)_ninit(\d+)_xi([\d.]+)_it(\d+)\.pkl$')
PROBS = get_all_problems()


# ---------------------------------------------------------------- loading
def _feas_bb(P, X):
    out = []
    for x in X:
        _, g = P.evaluate_blackbox_with_constraints(x, count_eval=False)
        out.append(g.size == 0 or np.max(g) <= FEAS_TOL)
    return np.array(out)


def _feas_bi(P, Xbb, Xwb):
    out = []
    for xb, xw in zip(Xbb, Xwb):
        if P.g is None or P.n_g == 0:
            out.append(True)
            continue
        g = np.atleast_1d(P.g(np.asarray(xw), P.fbb(np.asarray(xb))))
        out.append(np.max(g) <= FEAS_TOL)
    return np.array(out)


def build_summary():
    """One pass over the pickles; keeps regret curves, times, feasibility."""
    S = {'reg': {}, 'wall': {}, 'nfbb': {}, 'iter': {}, 'feas': {},
         'nlp': defaultdict(list), 'bhfull': defaultdict(list)}
    files = sorted(RES.glob('*_it*.pkl'))
    for i, f in enumerate(files):
        m = PATTERN.match(f.name)
        p, ni, xi, rep = m.group(1), int(m.group(2)), float(m.group(3)), int(m.group(4))
        with open(f, 'rb') as fh:
            d = pickle.load(fh)
        r = d['results'][p]
        P = PROBS[p]
        for k in BO_KEYS:
            e = r[k]
            key = (p, ni, xi, k, rep)
            S['reg'][key] = np.asarray(e['regrets'][0], float)
            S['wall'][key] = float(e['wall_times'][0])
            S['nfbb'][key] = int(e['n_fbb_evals'][0])
            S['iter'][key] = np.asarray(e['iter_times'][0], float)
            # feasibility of every evaluation (n_init = 50, all xi)
            if ni == 50 and P.n_g > 0:
                if k == BB:
                    S['feas'][key] = _feas_bb(P, np.asarray(e['X_history'][0]))
                else:
                    S['feas'][key] = _feas_bi(P, np.asarray(e['X_bb_history'][0]),
                                              e['X_wb_history'][0])
        n = r['multistart_slsqp']
        S['nlp'][(p, rep)].append((float(n['best_Js'][0]), float(n['final_regrets'][0]),
                                   int(n['n_fbb_evals'][0]), float(n['wall_times'][0])))
        b = r['basin_hopping']
        S['bhfull'][(p, rep)].append((float(b['best_Js'][0]), float(b['final_regrets'][0]),
                                      int(b['n_fbb_evals'][0]), float(b['wall_times'][0]),
                                      len(b['Y_history'][0])))
        if i % 200 == 0:
            print(f"  {i}/{len(files)}", flush=True)
    S['nlp'], S['bhfull'] = dict(S['nlp']), dict(S['bhfull'])
    S['n_files'] = len(files)
    CACHE.parent.mkdir(exist_ok=True)
    with open(CACHE, 'wb') as fh:
        pickle.dump(S, fh)
    return S


# ---------------------------------------------------------------- helpers
def finals(S, p, ni, xi, k):
    return np.array([abs(S['reg'][(p, ni, xi, k, r)][-1]) for r in REPS])


def mean_final(S, p, ni, xi, k):
    v = finals(S, p, ni, xi, k)
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if len(v) else np.inf


def best_xi(S, p, ni, k):
    return min(XIS, key=lambda xi: mean_final(S, p, ni, xi, k))


def xi_for(S, p, ni, k, proto):
    return best_xi(S, p, ni, k) if proto == 'best' else proto


def gmean(x):
    x = np.asarray(x, float)
    return float(np.exp(np.mean(np.log(x))))


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, p[i] * (m - rank)))
        adj[i] = run
    return adj


def e(x, nd=2):
    if not np.isfinite(x):
        return 'inf'
    return f"{x:.{nd}e}"


def first_reach(curve, target):
    """1-based evaluation count at which |regret| first <= target, or None."""
    idx = np.where(np.abs(curve) <= target)[0]
    return int(idx[0]) + 1 if idx.size else None


# ---------------------------------------------------------------- sections
def sec_setup(S, out):
    out.append("## 1. Problems, budgets, run counts\n")
    out.append("| Problem | n_WB | n_BB | n_y (code, incl. x_BB pass-through) | n_g | type | J* (functions.py) |")
    out.append("|---|---|---|---|---|---|---|")
    for p in PROBLEMS:
        P = PROBS[p]
        out.append(f"| {p} | {P.n_x_wb} | {P.n_x_bb} | {P.n_y} | {P.n_g} | "
                   f"{'max' if P.maximize else 'min'} | {P.J_optimal:.10g} |")
    # NLP and full-space BH do not depend on (n_init, xi): check
    same_nlp = all(len({round(t[0], 12) for t in v}) == 1 for v in S['nlp'].values())
    same_bh = all(len({round(t[0], 12) for t in v}) == 1 for v in S['bhfull'].values())
    nf = sorted({S['nfbb'][k] for k in S['nfbb']})
    out.append(f"\n- Result files: {S['n_files']} (13 problems x 3 n_init x 7 xi x 10 reps = 2,730).")
    out.append(f"- BO runs: {S['n_files']} x 3 = {3 * S['n_files']:,}. f_BB evaluations per BO run: {nf} (= n_init + 200).")
    out.append(f"- NLP (20-start SLSQP) and full-space BH (1,000 iterations) are rerun in every file with seed 42+rep; "
               f"identical across the 21 (n_init, xi) files of each (problem, rep): NLP {same_nlp}, BH {same_bh}. "
               f"Distinct runs: {len(S['nlp'])} NLP + {len(S['bhfull'])} BH.")
    out.append(f"- Distinct runs total: {3 * S['n_files'] + len(S['nlp']) + len(S['bhfull']):,}.\n")


def table_main(S, out, proto, ni=50):
    tag = f"xi = {proto}" if proto != 'best' else "best xi per method per (problem, n_init)"
    out.append(f"### Final regret and wall time, n_init = {ni}, {tag}\n")
    out.append("| Problem | dim | BB-BO regret | time (s) | Bi-SL regret | time (s) | Bi-BH regret | time (s) | BB/Bi-SL | BB/Bi-BH | xi (BB, SL, BH) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    rows = {}
    for p in PROBLEMS:
        P = PROBS[p]
        xs = {k: xi_for(S, p, ni, k, proto) for k in BO_KEYS}
        mr = {k: mean_final(S, p, ni, xs[k], k) for k in BO_KEYS}
        wt = {k: float(np.mean([S['wall'][(p, ni, xs[k], k, r)] for r in REPS])) for k in BO_KEYS}
        rows[p] = (mr, wt, xs)
        out.append(f"| {p} | {P.n_x_wb + P.n_x_bb} | {e(mr[BB], 3)} | {wt[BB]:.0f} | {e(mr[SL], 3)} | "
                   f"{wt[SL]:.0f} | {e(mr[BH], 3)} | {wt[BH]:.0f} | {mr[BB] / mr[SL]:.3g} | "
                   f"{mr[BB] / mr[BH]:.3g} | {xs[BB]}, {xs[SL]}, {xs[BH]} |")
    for k in (SL, BH):
        rat = np.array([rows[p][0][BB] / rows[p][0][k] for p in PROBLEMS])
        wins = int(np.sum(rat > 1))
        imin, imax = int(np.argmin(rat)), int(np.argmax(rat))
        tw = sum(rows[p][1][k] <= rows[p][1][BB] for p in PROBLEMS)
        t_ratio = [rows[p][1][k] / rows[p][1][BB] for p in PROBLEMS]
        out.append(f"\n- {LABEL[k]}: wins {wins}/13; ratio gmean {gmean(rat):.4g}x, "
                   f"min {rat[imin]:.3g}x ({SHORT[PROBLEMS[imin]]}), max {rat[imax]:.3g}x ({SHORT[PROBLEMS[imax]]}); "
                   f"sign test p = {binomtest(max(wins, 13 - wins), 13, 0.5).pvalue:.3g}; "
                   f"wall time <= BB-BO on {tw}/13 (time ratio vs BB gmean {gmean(t_ratio):.3g}, "
                   f"max {max(t_ratio):.3g} on {SHORT[PROBLEMS[int(np.argmax(t_ratio))]]}).")
        if k == SL:
            gm_2d = gmean([rows[p][0][BB] / rows[p][0][SL] for p in PROBLEMS
                           if PROBS[p].n_x_wb + PROBS[p].n_x_bb <= 3])
            gm_5d = gmean([rows[p][0][BB] / rows[p][0][SL] for p in PROBLEMS
                           if PROBS[p].n_x_wb + PROBS[p].n_x_bb == 5])
            out.append(f"  - gmean ratio, 2-4D problems (first 5): {gm_2d:.4g}x; 5D problems: {gm_5d:.4g}x.")
    # Wilcoxon per problem with Holm, per variant
    for k in (SL, BH):
        praw = []
        for p in PROBLEMS:
            a, b = finals(S, p, ni, rows[p][2][BB], BB), finals(S, p, ni, rows[p][2][k], k)
            ok = np.isfinite(a) & np.isfinite(b)
            praw.append(wilcoxon(a[ok], b[ok]).pvalue if ok.sum() >= 5 and not np.allclose(a[ok], b[ok]) else 1.0)
        padj = holm(praw)
        sig = [SHORT[p] for p, q, rt in zip(PROBLEMS, padj, [rows[p][0][BB] / rows[p][0][k] for p in PROBLEMS])
               if q < 0.05 and rt > 1]
        out.append(f"- Wilcoxon signed-rank (two-sided, 10 paired reps) + Holm over 13, {LABEL[k]} better and "
                   f"p_adj < 0.05 on {len(sig)}/13: {', '.join(sig)}; "
                   f"min raw p = {min(praw):.3g} (exact floor 2/2^10 = 0.00195).")
    # SLSQP vs BH inner solver
    sl = np.array([rows[p][0][SL] for p in PROBLEMS])
    bh = np.array([rows[p][0][BH] for p in PROBLEMS])
    tsl = np.array([rows[p][1][SL] for p in PROBLEMS])
    tbh = np.array([rows[p][1][BH] for p in PROBLEMS])
    nsl = int(np.sum(sl < bh))
    out.append(f"- Inner solver: SLSQP lower mean regret on {nsl}/13, BH on {13 - nsl}/13 "
               f"(sign test p = {binomtest(max(nsl, 13 - nsl), 13, 0.5).pvalue:.3g}); "
               f"gmean of SL/BH regret = {gmean(sl / bh):.3g}; BH/SL wall time gmean {gmean(tbh / tsl):.3g}, "
               f"per problem: " + ', '.join(f"{SHORT[p]} {b / s:.2g}" for p, s, b in zip(PROBLEMS, tsl, tbh)) + ".")
    # Friedman over NLP, BB, Bi-SL, Bi-BH (mean regrets)
    nlp = np.array([np.mean([abs(S['nlp'][(p, r)][0][1]) for r in REPS]) for p in PROBLEMS])
    mat = np.column_stack([nlp, [rows[p][0][BB] for p in PROBLEMS], sl, bh])
    ranks = np.array([rankdata(row) for row in mat])
    chi, pf = friedmanchisquare(*mat.T)
    cd = 2.569 * np.sqrt(4 * 5 / (6 * 13))
    out.append(f"- Friedman over (NLP, BB-BO, Bi-SL, Bi-BH) mean regrets: chi2 = {chi:.2f}, p = {pf:.2g}; "
               f"mean ranks {np.round(ranks.mean(0), 2).tolist()}; Nemenyi CD (alpha 0.05, k = 4, N = 13) = {cd:.2f}.\n")
    return rows


def sec_robustness(S, out):
    out.append("## 3. Robustness over (n_init, xi)\n")
    out.append("Geometric-mean ratio BB-BO / Bi-BO (SLSQP) over the 13 problems, per (n_init, xi):\n")
    out.append("| xi | " + " | ".join(f"n_init={n}" for n in NINITS) + " |")
    out.append("|---|" + "---|" * len(NINITS))
    allg = []
    for xi in XIS:
        cells = []
        for ni in NINITS:
            g = gmean([mean_final(S, p, ni, xi, BB) / mean_final(S, p, ni, xi, SL) for p in PROBLEMS])
            allg.append(g)
            cells.append(f"{g:.3g}")
        out.append(f"| {xi} | " + " | ".join(cells) + " |")
    out.append(f"\n- Range over the 21 settings: {min(allg):.3g}x to {max(allg):.3g}x.")
    # per-config scatter (medians, as in Figure 5)
    below, tot, worst = 0, 0, []
    for ni in NINITS:
        for xi in XIS:
            for p in PROBLEMS:
                bbm = max(np.median(finals(S, p, ni, xi, BB)), 1e-10)
                bim = max(np.median(finals(S, p, ni, xi, SL)), 1e-10)
                tot += 1
                below += bim < bbm
                worst.append(bbm / bim)
    out.append(f"- Scatter (median final regret per (problem, n_init, xi), floor 1e-10): Bi-SL below BB-BO in "
               f"{below}/{tot}; smallest median ratio {min(worst):.3g}x, largest {max(worst):.3g}x.")
    # worst Bi-SL xi vs best BB xi, per n_init
    for ni in NINITS:
        w = sum(max(mean_final(S, p, ni, xi, SL) for xi in XIS) < min(mean_final(S, p, ni, xi, BB) for xi in XIS)
                for p in PROBLEMS)
        out.append(f"- n_init={ni}: Bi-SL at its worst xi beats BB-BO at its best xi on {w}/13.")
    # n_init sensitivity table (Table S16)
    for proto in ('best', FIXED_XI):
        out.append(f"\nBi-BO (SLSQP) mean final regret by n_init ({'best xi per n_init' if proto == 'best' else f'xi = {proto}'}):\n")
        out.append("| Problem | n_init=5 | n_init=25 | n_init=50 |")
        out.append("|---|---|---|---|")
        for p in PROBLEMS:
            out.append(f"| {p} | " + " | ".join(
                e(mean_final(S, p, ni, xi_for(S, p, ni, SL, proto), SL), 2) for ni in NINITS) + " |")
    out.append("\nBest xi per method and n_init (criterion: lowest mean final regret over the same 10 reps):\n")
    out.append("| Problem | " + " | ".join(f"{LABEL[k]} n={n}" for k in BO_KEYS for n in NINITS) + " |")
    out.append("|---|" + "---|" * 9)
    for p in PROBLEMS:
        out.append(f"| {p} | " + " | ".join(str(best_xi(S, p, n, k)) for k in BO_KEYS for n in NINITS) + " |")
    out.append("")


def sec_nlp(S, out, rows):
    out.append("## 4. Full-space baselines (NLP = 20-start SLSQP; BH = 1,000-iteration Basin-Hopping)\n")
    out.append("| Problem | NLP mean regret | NLP f_BB evals | NLP time (s) | BH regret at 250th local min | "
               "BH best-J regret | BH f_BB evals | BH time (s) | Bi-SL (xi=0.01) | Bi-SL f_BB |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for p in PROBLEMS:
        P = PROBS[p]
        nl = [S['nlp'][(p, r)][0] for r in REPS]
        bh = [S['bhfull'][(p, r)][0] for r in REPS]
        bh_best = [abs(t[0] - P.J_optimal) for t in bh]
        out.append(f"| {p} | {e(np.mean([abs(t[1]) for t in nl]))} | {np.mean([t[2] for t in nl]):.0f} | "
                   f"{np.mean([t[3] for t in nl]):.1f} | {e(np.mean([abs(t[1]) for t in bh]))} | "
                   f"{e(np.mean(bh_best))} | {np.mean([t[2] for t in bh]):.0f} | {np.mean([t[3] for t in bh]):.0f} | "
                   f"{e(rows[p][0][SL])} | 250 |")
    out.append("\n- NLP regret is the best SLSQP objective without a feasibility check (solve_multistart_slsqp). "
               "BH 'regret at 250th local min' is the value run_single_job.py stores as final_regrets.\n")


def sec_feas(S, out):
    out.append("## 5. Feasibility of evaluations (n_init = 50; constrained problems)\n")
    for proto in (FIXED_XI, 'best', 'pooled'):
        out.append(f"\n{'xi = ' + str(proto) if proto != 'pooled' else 'pooled over all 7 xi'} "
                   f"(fraction of the 250 evaluations with max g <= 1e-6; mean over reps; "
                   f"'LHS' = first 50):\n")
        out.append("| Problem | BB-BO | Bi-SL | Bi-BH | Bi-SL LHS | Bi-BH LHS |")
        out.append("|---|---|---|---|---|---|")
        for p in PROBLEMS:
            if PROBS[p].n_g == 0:
                continue
            cells = []
            for k in BO_KEYS:
                xs = XIS if proto == 'pooled' else [xi_for(S, p, 50, k, proto)]
                cells.append(np.mean([S['feas'][(p, 50, xi, k, r)].mean() for xi in xs for r in REPS]))
            lhs = [np.mean([S['feas'][(p, 50, FIXED_XI, k, r)][:50].mean() for r in REPS]) for k in (SL, BH)]
            out.append(f"| {p} | " + " | ".join(f"{c:.1%}" for c in cells + lhs) + " |")
    # SFR-1 analytic feasible fraction of X_BB
    xb = np.linspace(0, 6, 600001)
    frac = np.mean(np.abs(np.sin(xb)) >= 0.95)
    out.append(f"\n- SFR-1: inner problem feasible iff |sin(x_BB)| >= 0.95 -> {frac:.1%} of X_BB = [0, 6] "
               f"(x_BB* = 1.2532 sits on the boundary, sin = {np.sin(1.2532359):.4f}).\n")


def sec_crossover(S, out):
    out.append("## 6. Sample efficiency (one definition)\n")
    out.append("Evaluations (1-based, including the initial design) until Bi-BO's regret first reaches BB-BO's mean "
               "final regret at n_init = 50 and the same xi; median over 10 reps (reps that never reach it count as "
               "not reached). Reverse: BB-BO evaluations to reach Bi-BO's mean final regret.\n")
    for proto in (FIXED_XI, 'best'):
        for ni in (50, 5):
            out.append(f"\n{'xi = ' + str(proto) if proto != 'best' else 'best xi'}, Bi-BO n_init = {ni} "
                       f"(target: BB-BO n_init = 50 mean final regret):\n")
            out.append("| Problem | target | Bi-SL median evals | reps reached | Bi-BH median evals | reps reached | BB reaches Bi-SL final |")
            out.append("|---|---|---|---|---|---|---|")
            within_init, within25, meds = 0, 0, {}
            for p in PROBLEMS:
                xbb = xi_for(S, p, 50, BB, proto)
                target = mean_final(S, p, 50, xbb, BB)
                cells = []
                for k in (SL, BH):
                    xk = xi_for(S, p, ni, k, proto)
                    hits = [first_reach(S['reg'][(p, ni, xk, k, r)], target) for r in REPS]
                    got = [h for h in hits if h is not None]
                    med = float(np.median([h if h is not None else np.inf for h in hits]))
                    cells += [f"{med:g}" if np.isfinite(med) else ">" + str(ni + 200), f"{len(got)}/10"]
                    if k == SL:
                        meds[p] = med
                tgt_bi = mean_final(S, p, ni, xi_for(S, p, ni, SL, proto), SL)
                bbh = [first_reach(S['reg'][(p, 50, xbb, BB, r)], tgt_bi) for r in REPS]
                nb = sum(h is not None for h in bbh)
                cells.append(f"{nb}/10 reps")
                out.append(f"| {p} | {e(target)} | " + " | ".join(cells) + " |")
                within_init += meds[p] <= ni
                within25 += meds[p] <= 25
            out.append(f"\n- Bi-SL median within the initial design (<= {ni} evals): {within_init}/13; "
                       f"within 25 evals (10% of 250): {within25}/13; "
                       f"within 12 evals: {sum(v <= 12 for v in meds.values())}/13.")
    out.append("")


def sec_convspeed(S, out):
    out.append("## 7. Convergence speed (Table S14 replacement)\n")
    out.append("BO iterations after the initial design until regret <= 1% of the regret at the end of the initial "
               "design (n_init = 50, xi = 0.01; median over reps; '>200' if the median rep never gets there; "
               "'0 floor' if regret at the end of the design is already 0):\n")
    out.append("| Problem | BB-BO | Bi-SL | Bi-BH |")
    out.append("|---|---|---|---|")
    for p in PROBLEMS:
        cells = []
        for k in BO_KEYS:
            its = []
            for r in REPS:
                c = np.abs(S['reg'][(p, 50, FIXED_XI, k, r)])
                r0 = c[49]
                if not np.isfinite(r0):
                    its.append(np.inf)
                    continue
                idx = np.where(c[50:] <= 0.01 * r0)[0]
                its.append(idx[0] + 1 if idx.size else np.inf)
            med = np.median(its)
            cells.append(f"{med:g}" if np.isfinite(med) else ">200")
        out.append(f"| {p} | " + " | ".join(cells) + " |")
    out.append("")


def sec_timing(S, out):
    out.append("## 8. Per-iteration times (n_init = 50, xi = 0.01; s)\n")
    out.append("| Problem | BB-BO mean iter | Bi-SL mean iter | Bi-BH mean iter |")
    out.append("|---|---|---|---|")
    for p in PROBLEMS:
        vals = [np.mean(np.concatenate([S['iter'][(p, 50, FIXED_XI, k, r)] for r in REPS])) for k in BO_KEYS]
        out.append(f"| {p} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    out.append("\n- BB-BO iteration time = GP fit (10 restarts) + EI on 4,096 Sobol points + one evaluation; "
               "Bi-BO adds the inner solve.\n")


def sec_benchmark(out):
    out.append("## 9. Solver benchmark (SI Tables S11-S14), absolute regret |J - J*|\n")
    b = json.load(open(RES / 'solver_benchmark.json'))
    h = json.load(open(RES / 'bh_benchmark.json'))
    out.append(f"- Settings stored in the JSON: inner {json.dumps(b['hyperparameters']['inner'])}")
    out.append(f"- full-space {json.dumps(b['hyperparameters']['full_space'])}; timeout {b['timeout_s']} s")
    out.append(f"- BH-1000: {json.dumps(h['config'])}; timeout {h['timeout_s']} s\n")
    for ctx, key in (('Inner problem at x_BB*', 'inner_results'), ('Full space', 'full_space_results')):
        solvers = list(next(iter(b[key].values())).keys()) + ['BH-1000']
        out.append(f"\n{ctx}: absolute regret (--- = infeasible or timed out) and time (s)\n")
        out.append("| Problem | " + " | ".join(solvers) + " |")
        out.append("|---|" + "---|" * len(solvers))
        feas = defaultdict(int)
        regs = defaultdict(list)
        times = defaultdict(list)
        for p in b['problems']:
            cells = []
            for s in solvers:
                r = h[key][p] if s == 'BH-1000' else b[key][p][s]
                times[s].append(r['time_s'])
                if r['feasible'] and r['J'] is not None:
                    a = abs(r['J'] - r['J_optimal'])
                    feas[s] += 1
                    regs[s].append(a)
                    cells.append(f"{a:.1e} ({r['time_s']:.2f})")
                else:
                    cells.append(f"--- ({r['time_s']:.2f}{', timeout' if r.get('timed_out') else ''})")
            out.append(f"| {p} | " + " | ".join(cells) + " |")
        out.append("| Feasible | " + " | ".join(f"{feas[s]}/13" for s in solvers) + " |")
        out.append("| Median abs. regret (feasible) | " + " | ".join(
            f"{np.median(regs[s]):.1e}" if regs[s] else '---' for s in solvers) + " |")
        out.append("| Median time | " + " | ".join(f"{np.median(times[s]):.3f}" for s in solvers) + " |")
    out.append("")


def sec_optima(out):
    out.append("## 10. Optima stored in functions.py\n")
    out.append("| Problem | J* | x_WB* | x_BB* | J(x*) recomputed | max g(x*) |")
    out.append("|---|---|---|---|---|---|")
    for p in PROBLEMS:
        P = PROBS[p]
        y = P.fbb(P.x_bb_optimal)
        J = P.J(P.x_wb_optimal, y)
        g = np.atleast_1d(P.g(P.x_wb_optimal, y)) if P.g is not None and P.n_g else np.array([0.0])
        out.append(f"| {p} | {P.J_optimal:.6g} | {np.round(P.x_wb_optimal, 4).tolist()} | "
                   f"{np.round(P.x_bb_optimal, 4).tolist()} | {J:.6g} | {np.max(g):.2e} |")
    out.append("")


# ---------------------------------------------------------------- LaTeX rows
def _sci(x, nd=1):
    """LaTeX scientific number, e.g. $4.8\\times10^{-3}$; 0 -> $0$."""
    if not np.isfinite(x):
        return '---'
    if x == 0:
        return '$0$'
    m, ex = f"{x:.{nd}e}".split('e')
    ex = int(ex)
    if -1 <= ex <= 2:
        return f"${x:.{max(0, nd - ex)}f}$"
    return f"${m}\\times10^{{{ex}}}$"


TEX_NAME = {'Small-Feasible-Region': 'Small-Feasible-Region'}


def tex_tables(S):
    """Write rev1/paper_tables_si.tex: the body rows of the regenerated SI tables."""
    T = []

    def block(title, rows):
        T.append(f"%% ---- {title}")
        T.extend(rows)
        T.append("")

    # best-xi version of main Table 3
    rows = []
    for i, p in enumerate(PROBLEMS):
        P = PROBS[p]
        xs = {k: best_xi(S, p, 50, k) for k in BO_KEYS}
        mr = {k: mean_final(S, p, 50, xs[k], k) for k in BO_KEYS}
        wt = {k: np.mean([S['wall'][(p, 50, xs[k], k, r)] for r in REPS]) for k in BO_KEYS}
        rows.append(f"{p} & {P.n_x_wb + P.n_x_bb} & " + " & ".join(
            f"{_sci(mr[k])} & {wt[k]:.0f} & {xs[k]:g}" for k in BO_KEYS) + r" \\")
        if i == 4:
            rows.append(r"\midrule")
    block("Table: final regret at best xi (n_init = 50)", rows)

    # robustness pivot
    rows = []
    for xi in XIS:
        rows.append(f"{xi:g} & " + " & ".join(
            f"{gmean([mean_final(S, p, ni, xi, BB) / mean_final(S, p, ni, xi, SL) for p in PROBLEMS]):,.0f}"
            .replace(',', '{,}') for ni in NINITS) + r" \\")
    block("Table: gmean ratio BB/Bi-SL per (xi, n_init)", rows)

    # n_init sensitivity at xi = 0.01 (and best xi in parentheses-free second block)
    for proto in (FIXED_XI, 'best'):
        rows = []
        for i, p in enumerate(PROBLEMS):
            rows.append(f"{p} & " + " & ".join(
                _sci(mean_final(S, p, ni, xi_for(S, p, ni, SL, proto), SL)) for ni in NINITS) + r" \\")
            if i == 4:
                rows.append(r"\midrule")
        block(f"Table: Bi-SL mean final regret by n_init, xi = {proto}", rows)

    # best xi per method and n_init
    rows = []
    for i, p in enumerate(PROBLEMS):
        rows.append(f"{p} & " + " & ".join(f"{best_xi(S, p, n, k):g}" for k in BO_KEYS for n in NINITS) + r" \\")
        if i == 4:
            rows.append(r"\midrule")
    block("Table: best xi per method (BB, SL, BH) x n_init (5, 25, 50)", rows)

    # crossover table, xi = 0.01: Bi-SL and Bi-BH, n_init = 50 and 5
    rows = []
    for i, p in enumerate(PROBLEMS):
        target = mean_final(S, p, 50, FIXED_XI, BB)
        cells = [_sci(target, 1)]
        for ni in (50, 5):
            for k in (SL, BH):
                hits = [first_reach(S['reg'][(p, ni, FIXED_XI, k, r)], target) for r in REPS]
                med = float(np.median([h if h is not None else np.inf for h in hits]))
                n = sum(h is not None for h in hits)
                c = f"{med:g}" if np.isfinite(med) else f"$>${ni + 200}"
                cells.append(c + (f" ({n}/10)" if n < 10 else ""))
        tgt = mean_final(S, p, 50, FIXED_XI, SL)
        nb = sum(first_reach(S['reg'][(p, 50, FIXED_XI, BB, r)], tgt) is not None for r in REPS)
        cells.append(f"{nb}/10")
        rows.append(f"{p} & " + " & ".join(cells) + r" \\")
        if i == 4:
            rows.append(r"\midrule")
    block("Table: crossover evaluations, xi = 0.01", rows)

    # convergence speed (iterations after the initial design to 1% of the regret at its end)
    rows = []
    for i, p in enumerate(PROBLEMS):
        cells = []
        for k in BO_KEYS:
            its = []
            for r in REPS:
                c = np.abs(S['reg'][(p, 50, FIXED_XI, k, r)])
                r0 = c[49]
                idx = np.where(c[50:] <= 0.01 * r0)[0] if np.isfinite(r0) else np.array([])
                its.append(idx[0] + 1 if idx.size else np.inf)
            med = np.median(its)
            cells.append(f"{med:g}" if np.isfinite(med) else "$>$200")
        rows.append(f"{p} & " + " & ".join(cells) + r" \\")
        if i == 4:
            rows.append(r"\midrule")
    block("Table: convergence speed, xi = 0.01", rows)

    # solver benchmark (absolute regret)
    b = json.load(open(RES / 'solver_benchmark.json'))
    h = json.load(open(RES / 'bh_benchmark.json'))
    for key in ('inner_results', 'full_space_results'):
        solvers = list(next(iter(b[key].values())).keys())
        rows, feas, regs = [], defaultdict(int), defaultdict(list)
        for i, p in enumerate(b['problems']):
            cells = []
            for s in solvers + ['BH-1000']:
                r = h[key][p] if s == 'BH-1000' else b[key][p][s]
                if r['feasible'] and r['J'] is not None:
                    a = abs(r['J'] - r['J_optimal'])
                    feas[s] += 1
                    regs[s].append(a)
                    cells.append('0' if a == 0 else f"{a:.1e}")
                else:
                    cells.append('---')
            rows.append(f"{p.replace('Small-Feasible-Region', 'Small-Feas.-Region')} & " + " & ".join(cells) + r" \\")
            if i == 4:
                rows.append(r"\midrule")
        rows.append(r"\midrule")
        rows.append("Feasible & " + " & ".join(f"{feas[s]}/13" for s in solvers + ['BH-1000']) + r" \\")
        rows.append("Median (feasible) & " + " & ".join(
            ('0' if np.median(regs[s]) == 0 else f"{np.median(regs[s]):.1e}") for s in solvers + ['BH-1000']) + r" \\")
        times = {s: np.median([(h[key][p] if s == 'BH-1000' else b[key][p][s])['time_s'] for p in b['problems']])
                 for s in solvers + ['BH-1000']}
        rows.append("Median time (s) & " + " & ".join(f"{times[s]:.2f}" for s in solvers + ['BH-1000']) + r" \\")
        block(f"Table: solver benchmark {key} absolute regret; columns {solvers + ['BH-1000']}", rows)

    path = HERE / 'paper_tables_si.tex'
    path.write_text('\n'.join(T) + '\n', encoding='ascii')
    print(f"wrote {path}")


def main(rebuild):
    if rebuild or not CACHE.exists():
        print("reading result pickles ...", flush=True)
        S = build_summary()
    else:
        with open(CACHE, 'rb') as fh:
            S = pickle.load(fh)
    out = ["# Manuscript numbers recomputed from the stored results",
           "", "Generated by `python rev1/paper_numbers.py` from `results_parallel/` "
           "(tag `aiche-submission`). Definitions are in the script docstring.", ""]
    sec_setup(S, out)
    out.append("## 2. Main comparison (n_init = 50)\n")
    rows = table_main(S, out, FIXED_XI)
    table_main(S, out, 'best')
    for ni in (5, 25):
        table_main(S, out, FIXED_XI, ni=ni)
    sec_robustness(S, out)
    sec_nlp(S, out, rows)
    sec_feas(S, out)
    sec_crossover(S, out)
    sec_convspeed(S, out)
    sec_timing(S, out)
    sec_benchmark(out)
    sec_optima(out)
    OUT.write_text('\n'.join(out) + '\n', encoding='ascii', errors='replace')
    print(f"wrote {OUT}")
    tex_tables(S)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rebuild', action='store_true')
    main(ap.parse_args().rebuild)
