"""
scaling_problems.py - a grey-box problem family with a variable number of
white-box variables, for the dimension-scaling test of AIChE J. revision 1.

Problem "Scalable-WB<n>" (n white-box variables, 2 black-box variables):

    x_BB in [-5, 10] x [0, 15]   (Branin domain),  x_WB in [-4, 4]^n
    y = f_BB(x_BB) = [h, a, u]:
        h = branin(x_BB) / 10
        a = 1.2 + 0.5 sin(x_BB,1)
        u = 0.5 + 0.05 x_BB,2
    J(x_WB, y) = h + (1/n) sum_i (x_WB,i - a - d_i)^2       (minimize)
    g(x_WB, y) = (1/n) sum_i x_WB,i - u <= 0
    with fixed offsets d_i (zero mean; d = 0 for n = 1).

For fixed x_BB the inner problem is a projection onto a half-space, so its
solution is analytic: with delta = max(0, a - u), x_WB,i* = a + d_i - delta
(inside the box for every x_BB) and

    J*(x_BB) = h + delta^2,

which does not depend on n. The bilevel (outer) problem is therefore the
same 2-D problem for every n, while the full-space problem has n + 2
variables. The constraint is active at the global optimum. J* and x* are
computed once by a dense grid plus local refinement of the analytic J*(x_BB)
(see _optimum) and checked in rev1/test_rev1.py.
"""

from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from functions import BiLevelProblem

SIZES = [1, 2, 4, 8, 16]
BB_LO, BB_HI = np.array([-5.0, 0.0]), np.array([10.0, 15.0])
WB_BOUND = 4.0


def _branin(x1, x2):
    b, c, r, s, t = 5.1 / (4 * np.pi ** 2), 5 / np.pi, 6.0, 10.0, 1 / (8 * np.pi)
    return (x2 - b * x1 ** 2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s


def _fbb(x_bb):
    x1, x2 = x_bb[0], x_bb[1]
    return np.array([_branin(x1, x2) / 10.0, 1.2 + 0.5 * np.sin(x1), 0.5 + 0.05 * x2])


def _offsets(n):
    if n == 1:
        return np.zeros(1)
    d = 1.5 * np.sin(1.7 * np.arange(1, n + 1) + 0.3)
    return d - d.mean()


def _jstar_bb(x_bb):
    h, a, u = _fbb(x_bb)
    return h + max(0.0, a - u) ** 2


@lru_cache(maxsize=None)
def _optimum():
    """Global minimum of the (n-independent) outer value function J*(x_BB)."""
    g1, g2 = np.meshgrid(np.linspace(BB_LO[0], BB_HI[0], 601), np.linspace(BB_LO[1], BB_HI[1], 601))
    h = _branin(g1, g2) / 10.0
    delta = np.maximum(0.0, 1.2 + 0.5 * np.sin(g1) - (0.5 + 0.05 * g2))
    vals = h + delta ** 2
    order = np.argsort(vals.ravel())[:20]
    best = None
    for k in order:
        x0 = np.array([g1.ravel()[k], g2.ravel()[k]])
        res = minimize(_jstar_bb, x0, method='L-BFGS-B', bounds=list(zip(BB_LO, BB_HI)),
                       options={'ftol': 1e-15, 'gtol': 1e-12})
        if best is None or res.fun < best.fun:
            best = res
    return float(best.fun), tuple(best.x)


def create_scalable(n: int) -> BiLevelProblem:
    d = _offsets(n)

    def J(x_wb, y):
        return float(y[0] + np.mean((np.asarray(x_wb) - y[1] - d) ** 2))

    def J_grad(x_wb, y):
        return 2.0 * (np.asarray(x_wb) - y[1] - d) / n

    def g(x_wb, y):
        return np.array([np.mean(x_wb) - y[2]])

    def g_grad(x_wb, y):
        return np.full((1, n), 1.0 / n)

    J_opt, x_bb_opt = _optimum()
    x_bb_opt = np.array(x_bb_opt)
    _, a, u = _fbb(x_bb_opt)
    x_wb_opt = a + d - max(0.0, a - u)
    return BiLevelProblem(
        name=f"Scalable-WB{n}", n_x_wb=n, n_x_bb=2, n_y=3, n_g=1,
        x_wb_lower=np.full(n, -WB_BOUND), x_wb_upper=np.full(n, WB_BOUND),
        x_bb_lower=BB_LO.copy(), x_bb_upper=BB_HI.copy(),
        fbb=_fbb, J=J, g=g, J_grad_x_wb=J_grad, g_grad_x_wb=g_grad,
        x_wb_optimal=x_wb_opt, x_bb_optimal=x_bb_opt, J_optimal=J_opt,
        maximize=False,
    )


def get_scaling_problems() -> dict:
    return {f"Scalable-WB{n}": create_scalable(n) for n in SIZES}


if __name__ == '__main__':
    J_opt, x = _optimum()
    print(f"J* = {J_opt:.10f} at x_BB* = {np.round(x, 6)}")
    for name, P in get_scaling_problems().items():
        y = P.fbb(P.x_bb_optimal)
        print(name, P.n_x_wb + P.n_x_bb, 'D: J(x*) =', round(P.J(P.x_wb_optimal, y), 10),
              ' g(x*) =', P.g(P.x_wb_optimal, y), ' x_WB* in box:',
              bool(np.all(np.abs(P.x_wb_optimal) <= WB_BOUND)))
