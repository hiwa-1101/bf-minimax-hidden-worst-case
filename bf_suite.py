"""
Bi-fidelity min-max benchmark suite  (BF-MM suite)

Base functions: f2, f4, f5, f6, f8, f11 of Miyagi et al. (ACM TELO 2023, Table 1),
with B = I, X = [-3, 3]^d, Y = [-3, 3]^d.
  * f9, f10 skipped (formulas not reliably recoverable from the extracted text);
    f1, f3 skipped (non-unique / special optimum structure); f7 skipped (non-separable worst case).
  * NO CENTRE BIAS: the design optimum is shifted to a random o in [-1, 1]^d (x_o = x - o).
  * The algorithms work with y in [-1, 1]^d; y_o = 3 y.

Worst cases of the base functions are known in closed form (separable, z = x_o):
  f2  = 1/2|z|^2 + z.y                      y_i = 3 sign(z_i)
  f4  = 1/2|z|^2 + z.y + 1/2|y|^2           y_i = 3 sign(z_i)
  f5  = 1/2|z|^2 + z.y - 1/2|y|^2           y_i = clip(z_i, -3, 3)
  f6  = 1/2|z|^2 + |z|_1 + z.y - |y|_1 - 1/2|y|^2   y_i = sign(z_i) clip(|z_i| - 1, 0, 3)
  f8  = |z|_1 + z.y - |y|_1                 y_i = 3 sign(z_i) if |z_i| > 1 else 0
  f11 = sum 1/2 z_i^2 + c_i z_i y_i - e_i/2 y_i^2,  c_i = 10^(-3i/d), e_i = 10^(-6i/d)
                                            y_i = clip(c_i z_i / e_i, -3, 3)
  min-max solution x* = o for all of them.

LF error types (what the cheap model gets wrong):
  E1 value      : f_LF = 0.6 f + 1 + 0.5 sum_i sin(1.5 x_i + phi_i) / sqrt(d)   (worst-case location correct)
  E2 displaced  : f_LF = 0.6 f_R + 1, the interaction z.y replaced by z.(R y), R a random rotation
                  (pi/4 in d/2 random planes) -> the LF worst case sits at the wrong corner/point
  E3 hidden     : f_HF = f + h(x) exp(-|y - p|^2 / (2 0.3^2)),  f_LF = 0.6 f + 1
                  p = 0.8 away (internal units) from the base worst case at x*,
                  h(x) = H / (1 + exp(-3 v.(x - o))),  H = 2 (drop_at_opt + 2)
                  so at x* the hidden worst case exceeds the visible one by 2.
For E1/E2 the HF model is the base function: F* = F(o) exactly.
For E3 F_HF is computed by multistart L-BFGS-B (lower-bounded by the closed form);
the reference optimum comes from a long DE run (cached).
"""
import numpy as np
from scipy.optimize import minimize

FUNCS = ["f2", "f4", "f5", "f6", "f8", "f11"]
ERRORS = ["E1", "E2", "E3"]
BY = 3.0


def _cvec(d):
    i = np.arange(1, d + 1)
    return 10.0 ** (-3 * i / d), 10.0 ** (-6 * i / d)


def base_f(name, Z, Yo, R=None):
    """Z = x - o (n,d), Yo = original-scale scenario (n,d); R optional rotation for the interaction."""
    inter = np.sum(Z * (Yo if R is None else Yo @ R.T), axis=-1)
    if name == "f2":
        return 0.5 * np.sum(Z ** 2, -1) + inter
    if name == "f4":
        return 0.5 * np.sum(Z ** 2, -1) + inter + 0.5 * np.sum(Yo ** 2, -1)
    if name == "f5":
        return 0.5 * np.sum(Z ** 2, -1) + inter - 0.5 * np.sum(Yo ** 2, -1)
    if name == "f6":
        return (0.5 * np.sum(Z ** 2, -1) + np.sum(np.abs(Z), -1) + inter
                - np.sum(np.abs(Yo), -1) - 0.5 * np.sum(Yo ** 2, -1))
    if name == "f8":
        return np.sum(np.abs(Z), -1) + inter - np.sum(np.abs(Yo), -1)
    if name == "f11":
        d = Z.shape[-1]; c, e = _cvec(d)
        Yr = Yo if R is None else Yo @ R.T
        return np.sum(0.5 * Z ** 2 + c * Z * Yr - 0.5 * e * Yo ** 2, -1)
    raise ValueError(name)


def base_worst_y(name, Z):
    """closed-form worst case (original scale) of the base function."""
    if name in ("f2", "f4"):
        return BY * np.where(Z >= 0, 1.0, -1.0)
    if name == "f5":
        return np.clip(Z, -BY, BY)
    if name == "f6":
        return np.sign(Z) * np.clip(np.abs(Z) - 1, 0, BY)
    if name == "f8":
        return np.where(np.abs(Z) > 1, BY * np.sign(Z), 0.0)
    if name == "f11":
        c, e = _cvec(Z.shape[-1])
        return np.clip(c * Z / e, -BY, BY)
    raise ValueError(name)


def _rotation(d, rng, angle=np.pi / 4):
    R = np.eye(d)
    perm = rng.permutation(d)
    for k in range(d // 2):
        i, j = perm[2 * k], perm[2 * k + 1]
        G = np.eye(d)
        G[i, i] = G[j, j] = np.cos(angle); G[i, j] = -np.sin(angle); G[j, i] = np.sin(angle)
        R = G @ R
    return R


class SuiteProblem:
    """Interface used by all methods: d, xlim, f_hf, f_lf, F_hf_true, F_star (y in [-1,1]^d)."""

    def __init__(self, func, err, d, seed, F_ref=None, w=0.3):
        rng = np.random.default_rng(seed)
        self.func, self.err, self.d, self.xlim, self.w = func, err, d, 3.0, w
        self.o = rng.uniform(-1, 1, d)
        self.phi = rng.uniform(0, 2 * np.pi, d)
        self.R = _rotation(d, rng)
        v = rng.normal(size=d); self.v = v / np.linalg.norm(v)
        u = rng.normal(size=d); u /= np.linalg.norm(u)
        y0 = base_worst_y(func, np.zeros((1, d)))[0] / BY            # internal units
        self.p = np.clip(y0 + 0.8 * u, -1, 1)
        drop = float(base_f(func, np.zeros((1, d)), base_worst_y(func, np.zeros((1, d))))[0]
                     - base_f(func, np.zeros((1, d)), BY * self.p[None])[0])
        self.H = 2 * (max(drop, 0.0) + 2) if err == "E3" else 0.0
        self.F_star = self.F_base(self.o[None])[0] if err in ("E1", "E2") else F_ref

    # ---------------- models ----------------
    def _Z(self, X):
        return np.atleast_2d(X) - self.o

    def h(self, X):
        return self.H / (1 + np.exp(-3 * (self._Z(X) @ self.v)))

    def f_hf(self, X, Y):
        X, Y = np.atleast_2d(X), np.atleast_2d(Y)
        val = base_f(self.func, self._Z(X), BY * Y)
        if self.err == "E3":
            val = val + self.h(X) * np.exp(-np.sum((Y - self.p) ** 2, -1) / (2 * self.w ** 2))
        return val

    def f_lf(self, X, Y):
        X, Y = np.atleast_2d(X), np.atleast_2d(Y)
        Z = self._Z(X)
        if self.err == "E1":
            return 0.6 * base_f(self.func, Z, BY * Y) + 1 + 0.5 * np.sum(np.sin(1.5 * X + self.phi), -1) / np.sqrt(self.d)
        if self.err == "E2":
            return 0.6 * base_f(self.func, Z, BY * Y, R=self.R) + 1
        return 0.6 * base_f(self.func, Z, BY * Y) + 1

    # ---------------- ground truth ----------------
    def F_base(self, X):
        Z = self._Z(X)
        return base_f(self.func, Z, base_worst_y(self.func, Z))

    def _neg_f_and_grad(self, y, x):
        """-f_HF(x, y) and its gradient in internal y units (analytic; subgradient at kinks)."""
        z = x - self.o
        yo = BY * y
        f, d = self.func, self.d
        if f == "f2":   g = z
        elif f == "f4": g = z + yo
        elif f == "f5": g = z - yo
        elif f == "f6": g = z - np.sign(yo) - yo
        elif f == "f8": g = z - np.sign(yo)
        else:
            c, e = _cvec(d); g = c * z - e * yo
        g = BY * g
        val = base_f(f, z[None], yo[None])[0]
        if self.err == "E3":
            hx = self.H / (1 + np.exp(-3 * (z @ self.v)))
            ex = np.exp(-np.sum((y - self.p) ** 2) / (2 * self.w ** 2))
            val += hx * ex
            g = g - hx * ex * (y - self.p) / self.w ** 2
        return -val, -g

    def F_hf_true(self, X):
        X = np.atleast_2d(X)
        Fb = self.F_base(X)
        if self.err != "E3":
            return Fb
        out = np.empty(len(X))
        for k, x in enumerate(X):
            yb = base_worst_y(self.func, self._Z(x[None]))[0] / BY
            best = Fb[k]
            for y0 in (yb, self.p):          # the maximum is near the visible worst case or near the peak
                r = minimize(self._neg_f_and_grad, y0, args=(x,), jac=True, method="L-BFGS-B",
                             bounds=[(-1, 1)] * self.d)
                best = max(best, -r.fun)
            out[k] = best
        return out


def config_list(dims=(5, 10)):
    return [(f, e, d) for d in dims for e in ERRORS for f in FUNCS]


def instance_seed(cfg_index, r):
    return 50_000 + 1_000 * cfg_index + r


def reference_optimum_suite(args):
    """long DE on the exact worst case (E3 only), + Nelder-Mead polish."""
    func, err, d, seed, gens = args
    prob = SuiteProblem(func, err, d, seed)
    rng = np.random.default_rng(seed + 7)
    pop = 30
    X = rng.uniform(-3, 3, (pop, d)); X[0] = prob.o            # include the base optimum
    Fx = prob.F_hf_true(X)
    for _ in range(gens):
        for i in range(pop):
            a, b, c = rng.choice([j for j in range(pop) if j != i], 3, replace=False)
            vv = np.clip(X[a] + 0.5 * (X[b] - X[c]), -3, 3)
            mask = rng.random(d) < 0.9; mask[rng.integers(d)] = True
            u = np.where(mask, vv, X[i])
            fu = prob.F_hf_true(u)[0]
            if fu <= Fx[i]:
                X[i], Fx[i] = u, fu
    k = int(np.argmin(Fx))
    r = minimize(lambda x: prob.F_hf_true(np.clip(x, -3, 3))[0], X[k], method="Nelder-Mead",
                 options={"maxiter": 800, "xatol": 1e-6, "fatol": 1e-9})
    return float(min(Fx[k], r.fun))
