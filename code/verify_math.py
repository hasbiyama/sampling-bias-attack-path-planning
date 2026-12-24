"""Machine checks for the algebraic claims in the paper.

Symbolic identities are checked with SymPy; the DRO formula is checked against
a linear program on random instances (including cases where the simple
E[J]-eta*(Jmax-Jmin) form does not apply).
"""
import sympy as sp
import numpy as np
from scipy.optimize import linprog


def check_symbolic():
    B, m, n, j = sp.symbols("B m n j", positive=True)
    x = (B - j * m) / (n - j)
    dx = sp.diff(x, j)
    assert sp.simplify(dx - (B - m * n) / (n - j) ** 2) == 0
    print("ok: dx_j/dj = (B-mn)/(n-j)^2")

    q1, xr, W, G = sp.symbols("q1 x W G", positive=True)
    q = 1 - (1 - q1) ** xr
    d2 = sp.diff(q, xr, 2)
    expected = -(1 - q1) ** xr * sp.log(1 - q1) ** 2
    assert sp.simplify(d2 - expected) == 0
    print("ok: q''(x) = -(1-q1)^x (log(1-q1))^2 <= 0 (concave)")

    Gstar = W / ((1 - q1) ** (-xr) - 1)
    assert sp.simplify(q * (W + Gstar) - W) == 0
    print("ok: q(x)(W+Gamma)-W = 0 at Gamma = Gamma*(x)")


def lp_min(J, q, eta):
    m = len(J)
    c = np.concatenate([J, np.zeros(m)])
    A, b = [], []
    Aeq = [np.concatenate([np.ones(m), np.zeros(m)])]
    beq = [1.0]
    A.append(np.concatenate([np.zeros(m), np.ones(m)]))
    b.append(2 * eta)
    for i in range(m):
        r1 = np.zeros(2 * m); r1[i] = 1; r1[m + i] = -1
        A.append(r1); b.append(q[i])
        r2 = np.zeros(2 * m); r2[i] = -1; r2[m + i] = -1
        A.append(r2); b.append(-q[i])
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b),
                  A_eq=np.array(Aeq), b_eq=np.array(beq),
                  bounds=[(0, None)] * (2 * m), method="highs")
    return res.fun


def formula(J, q, eta):
    order = np.argsort(-J)
    Js, qs = J[order], q[order]
    C = np.cumsum(qs)
    if eta <= 0:
        return float(J @ q)
    if eta >= C[-1]:
        return float(J.min())
    k = int(np.searchsorted(C, eta, side="left"))
    prev = C[k - 1] if k > 0 else 0.0
    val = J @ q
    val -= float(np.sum(qs[:k] * (Js[:k] - J.min())))
    val -= (eta - prev) * (Js[k] - J.min())
    return float(val)


def check_dro():
    rng = np.random.default_rng(12345)
    worst = 0.0
    for _ in range(300):
        m = int(rng.integers(2, 6))
        J = rng.normal(size=m) * 10
        q = rng.dirichlet(np.ones(m))
        eta = float(rng.uniform(0.01, 0.9))
        a = lp_min(J, q, eta)
        b = formula(J, q, eta)
        worst = max(worst, abs(a - b))
        assert abs(a - b) < 1e-6, (J, q, eta, a, b)
    print(f"ok: DRO formula matches LP on 300 random instances (max gap {worst:.2e})")


def check_bias():
    rng = np.random.default_rng(7)
    s, M = 0.6, 4
    L, gamma, g, d = 2.5, 5.0, 1.0, 0.75
    b = L - gamma * g * d  # net contribution of a dropped type (loss - intelligence)
    formula = (1 - s) ** M * b
    N = 200000
    survive = rng.random((N, M)) < s
    drop = ~survive.any(axis=1)  # no sampled route survives
    mc = drop.mean() * b
    print("ok: sampled-path bias formula %.4f vs MC %.4f (drop rate %.4f)"
          % (formula, mc, drop.mean()))
    assert abs(formula - mc) < 0.005


def check_ev_bias():
    from segdec import core as C
    import numpy as np
    I = C.gen(60, 1)
    prm_on = C.P(); prm_off = C.P(fallback=False)
    ps_small = C.paths(I, C.TYPES, 10, 1001)
    # cut every edge on type-0's sampled routes so type 0 is dropped at M=10,
    # while a real route to a jewel still exists (so the fallback can fire)
    edges0 = set()
    for k in ps_small["tidx"][0]:
        edges0.update(ps_small["nodes"][k][1])
    S = np.zeros(I.m(), bool); S[list(edges0)] = True
    D = np.zeros(I.n, int)
    alive = np.asarray(ps_small["EI"] @ S.astype(float)).ravel() == 0
    dropped = sum(1 for ti in range(len(C.TYPES))
                  if len(ps_small["tidx"][ti][alive[ps_small["tidx"][ti]]]) == 0)
    Bseg = float(I.ec[S].sum())
    J_on = C.ev(I, ps_small, S, D, prm_on, C.TYPES)
    J_off = C.ev(I, ps_small, S, D, prm_off, C.TYPES)
    ps_big = C.paths(I, C.TYPES, 200, 1001)
    J_big = C.ev(I, ps_big, S, D, prm_on, C.TYPES)
    print("ok: ev M=10 fallback-on %.3f / off %.3f / M=200 %.3f (B_seg=%.1f, dropped=%d/%d)"
          % (J_on, J_off, J_big, Bseg, dropped, len(C.TYPES)))
    assert dropped > 0, "no type dropped; the check cannot detect the bias"
    assert J_on < J_off - 1e-6, "fallback should lower J when a type is dropped"


if __name__ == "__main__":
    check_symbolic()
    check_dro()
    check_bias()
    check_ev_bias()
    print("all checks passed")
