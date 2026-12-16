# Round 3 against the paper's conclusions

Written 2026-12-16 from the round-3 batch A reports (`rev1/round3.md`,
`rev1/profiles.md`, `rev1/rev1_results.md`, commit `ef3cced`) and the partial
batch B results (`9982d74`, 159/1300 long-budget runs). It checks each claim of
the working summary of conclusions against these numbers.

**Bottom line:** round 3 strongly supports the mechanism (claim 2) and shows
the full-space baseline is fair. It weakens three specific claims, all about T3
(constrained EI): "no significant losses", Evaporator as the example of the
fix, and the reach rate at tight tolerances. The geometric means are also
inflated by one problem. The long-budget batch can't be judged yet.

## What supports the conclusions

### 1. The scaling family confirms claim 2 (strongest result)

Scalable-WB<n>: 2 black-box + n_WB white-box variables; T3 with noise floor 1e-8.

| n_WB | Full-space regret | Bilevel regret | Ratio (full / bilevel) | Median evals to 1e-3, full / bilevel |
|---|---|---|---|---|
| 1 | 6.4e-6 | 1.3e-5 | 0.5 | 56 / 56 |
| 2 | 2.1e-5 | 7.0e-6 | 2.95 | 87 / 56 |
| 4 | 2.9e-4 | 1.1e-5 | 26 | 116 / 58 |
| 8 | 3.4e-4 | 1.8e-5 | 19 | 167 / 57 |
| 16 | 2.6e-2 | 1.7e-5 | 1,570 | 245 / 51 |

- Full-space regret rises steadily with n_WB; bilevel stays flat in both final
  regret and evaluations needed. This is the candidate central figure
  (`rev1/figures/scaling.pdf`).
- At n_WB = 1 constrained BO ties bilevel, consistent with the stated
  limitation that problems where the split removes few variables gain little.
- For T1 and T2, full space fails at every n_WB (regret ~0.1-1.8) and the ratio
  grows from ~1e3 to ~3e5.

### 2. The full-space T3 baseline is not under-optimized

Doubling the acquisition-optimizer effort (20 restarts / 1,024 raw samples vs
10 / 512) improved full-space T3 by only 1.2x (gmean). This answers the obvious
follow-up to C1.

### 3. The penalty pairs (T1, T2) hold with 20 seeds and held-out tuning

Bilevel is better on 13/13 and significantly better on 9-13 (depending on the
configuration); full space is never significantly better.

## What contradicts the conclusions or needs rewording

### 1. T3 no longer has zero significant losses (claim 1, C1 response)

With 20 seeds, evaluated on held-out test seeds:

- **Default settings:** bilevel better on 8/13 (not 10/13), sign test p = 0.58,
  gmean 10.6x; full space significantly better on 2 problems.
- **Tuned ("global"):** gmean 35.8x, but split: large wins (CSTR 8e4x, W-O
  1,100x, Memb 460x) and clear losses (Toy-Hydrology 0.0026, Rosen-Suzuki
  0.007, Evaporator 0.018, SFR-2 0.15; < 1 means full space did better).
- The response letter can't say "no significant losses". Defensible: large
  wins on most problems, real losses on a named subset.

### 2. The noise floor affected bilevel more than full space

The working summary expected noise-floor tuning to shrink T3's gain on the
2-4D problems. The opposite happened:

- At floor 1e-4, bilevel stalls near 4e-3 on the scaling family, which is why
  full space wins at n_WB = 1 and 2. At 1e-8 bilevel reaches ~1.5e-5.
- Lowering the floor made the wins larger and the losses deeper.
- The losses now include SFR-2 and Evaporator, not only problems where the
  split removes 1-2 variables. The limitations paragraph must name the losing
  problems and explain them; "low-dimensional problems gain little" no longer
  covers them.

### 3. Evaporator is a weak example for claim 5

- Bilevel loses on Evaporator under both tuned settings (0.018 global, 0.012
  per-problem).
- With more acquisition effort its bilevel regret got worse (1.7e-5 -> 9.9e-4).
- The point that the outer loop must model the inner-feasible set stands, but
  needs a sturdier example, or Evaporator shown with its variance.

### 4. The speed claim (claim 3) needs recomputing on a fair basis

- At tolerance 1e-4, full space now reaches the target in 74% of runs vs 78%
  for bilevel (pre-round-3: 28% vs 74%). The reach-rate gap has mostly closed.
- The median speedup is still 5.6-10x, but the tuned settings give full space
  n_init = 50 and bilevel n_init = 5, so full space cannot register before
  evaluation 51; many full-space entries are exactly 51. Part of the speedup is
  an artifact.
- Recompute from the same 5-point design for both sides (the basis of the
  "11 vs 40" comparison), with the 20-seed runs and batch B.

### 5. One problem inflates the geometric means

Heat-Exchanger's bilevel regret is floored at 1e-15, giving ratios of 3e9-1e11.
These drive the 35.8x figure and the 39.7x in the acquisition-effort test.
Report win counts plus a median ratio, or cap regret at ~1e-8, so one problem
doesn't set the headline.

## Still open

- **Long budget (batch B):** 159/1300 runs, only 6 T3 files; the "not reached
  within 250" entries can't be replaced yet. Rerun of the missing 1,141:
  jobs 3687358-3687361.
- **n_BB <= 2:** the scaling family fixes the black-box side at 2 variables, so
  this ceiling is still unaddressed.

## Suggested headline

"The bilevel advantage grows with the number of known variables removed from
the surrogate: 1,570x at n_WB = 16 against constrained EI, a tie at n_WB = 1.
Against constrained EI it wins clearly on most benchmarks and loses on a small,
characterized subset."
