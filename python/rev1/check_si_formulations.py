"""
Check the SI problem formulations against functions.py (run from python/):

    python rev1/check_si_formulations.py

Each problem's objective and constraints are re-typed from the SI equations
(Report/.../mainv2_SI.tex, Section S2) and compared with the code at 2,000
random points (x_WB, x_BB) inside the bounds. Prints the max relative
difference of J and of g. Williams-Otto is skipped (its white-box model is an
implicit mass balance solved numerically in the code).
"""

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.chdir(HERE.parent)
from functions import get_all_problems  # noqa: E402

pi, exp, sin, cos, log = np.pi, np.exp, np.sin, np.cos, np.log


def sfr1(w, b):
    x1, y = w[0], b[0]
    return sin(x1) + y, [sin(x1) * sin(y) + 0.95]


def sfr2(w, b):
    x1 = w[0]
    y = (b[0] - 5.5) / 2 * exp(b[0] / 2)
    return cos(2 * x1) * cos(y) + sin(x1), [cos(x1) * cos(y) - sin(x1) * sin(y) - 0.5]


def rast(w, b):
    x1, x2, x3 = w[0], w[1], b[0]
    y = x3 ** 2 - 10 * cos(2 * pi * x3)
    return 30 + x1 ** 2 - 10 * cos(2 * pi * x1) + x2 ** 2 - 10 * cos(2 * pi * x2) + y, []


def hydro(w, b):
    x1, x2 = b[0], w[0]
    y = 2 * pi * x1 ** 2
    return x1 + x2, [1.5 - x1 - 2 * x2 - 0.5 * sin(-4 * pi * x2 + y), x1 ** 2 + x2 ** 2 - 1.5]


def rosen(w, b):
    x1, x2, x3, x4 = w[0], w[1], b[0], b[1]
    y1 = 2 * x3 ** 2 - 21 * x3 + 7 * x4
    y2 = x3 ** 2 + 2 * x4 ** 2
    J = x1 ** 2 + x2 ** 2 + x4 ** 2 - 5 * x1 - 5 * x2 + y1
    g = [-(8 - x1 ** 2 - x2 ** 2 - x3 ** 2 - x4 ** 2 - x1 + x2 - x3 + x4),
         -(10 - x1 ** 2 - 2 * x2 ** 2 - y2 + x1 + x4),
         -(5 - 2 * x1 ** 2 - x2 ** 2 - x3 ** 2 - 2 * x1 + x2 + x4)]
    return J, g


def cstr(w, b):
    T, P, tau = w
    Eb, dEa = b
    R, Pref, A1, A2, K0, kap, Ebs, sig = 8.314, 8.0, 1e7, 3e6, 0.06, 3.0, -1.0, 0.40
    v = exp(-0.5 * ((Eb - Ebs) / sig) ** 2)
    Ea1, Ea2 = 80000 - 20000 * dEa, 95000 + 5000 * dEa
    K = K0 * exp(kap * (Eb - Ebs))
    k1 = A1 * v * exp(-Ea1 / (R * T)) * (P / Pref) ** 1.0 / (1 + K * P) ** 2
    k2 = A2 * (1 - 0.6 * v) * exp(-Ea2 / (R * T)) * (P / Pref) ** 0.35 / (1 + K * P) ** 2  # (1 - alpha v): in code, missing from submitted SI
    YB = k1 * tau / ((1 + k1 * tau) * (1 + k2 * tau))
    XA = k1 * tau / (1 + k1 * tau)
    YC = XA - YB
    Tmin, Tmax, Pmax = 450, 700, 20
    return 100 * YB, [YC - 0.25, P / Pmax - (T - Tmin) / (Tmax - Tmin) - 0.3]


def hen(w, b):
    A, m, dT = w
    m1, m2 = b
    y1 = 2.0 + 0.5 * sin(pi * m1 / 50) + 0.3 * m2
    y2 = 0.001 * exp((m1 - 100) / 50) * (1 + 0.5 * m2)
    y3 = 0.1 + 0.05 * (1 - ((m1 - 125) / 75) ** 2) + 0.02 * m2
    U = y3 / (0.01 + 0.001 / y1)
    J = 1000 * A ** 0.6 + 500 * m ** 3 * y2 / A
    return J, [100 - U * A * dT, 4000 - 4 * m / (pi * 0.05 * y2)]


def psa(w, b):
    PH, PL, t = w
    s, e = b
    y1 = 5.0 * exp(-(s - 6) ** 2 / 4) * (1 + 0.1 * e)
    y2 = 0.5 * exp((e - 10) / 5) * (1 - 0.05 * (s - 5) ** 2)
    y3 = 0.1 * exp((e - 15) / 8) * (1 + 0.03 * (s - 7) ** 2)
    a = y2 / y3
    dq = y1 * (y2 * PH / (1 + y2 * PH) - y2 * PL / (1 + y2 * PL))
    return -dq / t + 0.1 * log(PH / PL), [3 - a, 0.95 - a * PH / (1 + a * PH)]


def batch(w, b):
    T, tf, CA0 = w
    Eb, d = b
    y1 = 10 * d * exp(-(Eb + 1) ** 2 / 0.25)
    y2 = 0.5 * d * exp(-(Eb + 0.5) ** 2 / 0.5)
    k1, k2 = y1 * exp(-2000 / T), y2 * exp(-2400 / T)
    CA = CA0 * exp(-k1 * tf)
    CB = CA0 * k1 / (k2 - k1) * (exp(-k1 * tf) - exp(-k2 * tf))
    return -CB + 0.001 * T * tf, [0.8 - (1 - CA / CA0), 0.7 - CB / (CA0 - CA)]


def distill(w, b):
    R, N, SF = w
    dH, dP = b
    xD, xF, xB = 0.99, 0.5, 0.01
    y1 = 2.5 + 1.0 * sin(pi * (dH - 10) / 20) * cos(pi * (dP - 10) / 15)
    y2 = 800 + 50 * dH - 20 * dP
    y3 = 0.5 + 0.1 * dH + 0.05 * dP ** 2 / 100
    Rmin = 1 / (y1 - 1) * (xD / xF - y1 * (1 - xD) / (1 - xF))
    Nmin = log(xD * (1 - xB) / (xB * (1 - xD))) / log(y1)
    J = 1000 * N + 500 * R + 200 * SF * y3
    return J, [1.2 * Rmin - R, 1.5 * Nmin - N, SF * y2 - 5000]


def evap(w, b):
    n, mH, dT = w
    Tm, lam = b
    y1 = 150 * lam * (1 + 0.2 * sin(pi * Tm / 100))
    y2 = 2.0 + 0.5 * lam - 0.002 * Tm
    y3 = Tm + 10 * sin(pi * lam / 2)
    Q = mH * (y1 + y2 * 10)
    me = Q * n * 0.9 ** (n - 1) / 2260
    return -me + 0.1 * n ** 2 + 0.01 * mH ** 2, [100 + n * dT - y3, 5 - me]


def memb(w, b):
    Am, dl, dp = w
    F, ds = b
    y1 = 1000 * exp((F - 0.15) / 0.05) * (1 + 0.1 * ds)
    y2 = 50 * exp(-(F - 0.15) / 0.1) * exp(-(ds - 5) ** 2 / 4)
    y3 = 100 * (0.4 - F) * (10 - ds)
    JA = y1 * dp / dl * 1e-10
    FA = JA * Am
    return -FA * y2 + 0.1 * Am + 10 * dp, [1e-6 - JA, dp * Am / y3 - 100]


SI = {'Small-Feasible-Region': sfr1, 'Small-Feasible-Region-2': sfr2, 'Rastrigin': rast,
      'Toy-Hydrology': hydro, 'Rosen-Suzuki': rosen, 'CSTR': cstr, 'Heat-Exchanger': hen,
      'PSA': psa, 'Batch-Reactor': batch, 'Distillation': distill, 'Evaporator': evap,
      'Membrane': memb}


def rel(a, b):
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    if a.shape != b.shape:
        return np.inf
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))


def main():
    rng = np.random.default_rng(0)
    probs = get_all_problems()
    for name, f in SI.items():
        P = probs[name]
        dJ = dg = 0.0
        for _ in range(2000):
            w = rng.uniform(P.x_wb_lower, P.x_wb_upper)
            b = rng.uniform(P.x_bb_lower, P.x_bb_upper)
            y = P.fbb(b)
            Jc = P.J(w, y)
            gc = np.atleast_1d(P.g(w, y)) if P.g is not None and P.n_g else np.array([])
            Js, gs = f(w, b)
            if not (np.isfinite(Jc) and np.isfinite(Js)):
                continue
            dJ = max(dJ, rel(Js, Jc))
            if len(gs) or gc.size:
                ok = np.isfinite(gc).all() and np.isfinite(gs).all()
                dg = max(dg, rel(gs, gc) if ok else 0.0)
        flag = '' if dJ < 1e-9 and dg < 1e-9 else '   <-- differs'
        print(f"{name:24s} max rel dJ = {dJ:.2e}   max rel dg = {dg:.2e}{flag}")


if __name__ == '__main__':
    main()
