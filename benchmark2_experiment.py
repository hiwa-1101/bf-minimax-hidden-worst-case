"""
Experiment 3: does SCENARIO TRANSFER matter?  ("hidden worst case" benchmark)

Why a new benchmark
-------------------
In experiment 2 the LF error was a constant shift of the worst case, so the value
correction (a*F_LF + b + GP) could absorb it and scenario transfer added little.
Transfer should matter when the LF model MISSES the true worst case entirely, so
HF verifications started at the LF worst case return WRONG (too optimistic)
labels and the value correction learns from wrong data.

Benchmark ("hidden peak")
-------------------------
x in [-3,3]^d, y in [-1,1]^d
f_HF(x,y) = base(x) + alpha x.y - beta ||y - s||^2  +  h(x) * exp(-||y - p||^2 / (2 w^2))
f_LF(x,y) = 0.6 * (base(x) + alpha x.y - beta ||y - s||^2) + 1        (no peak)
h(x) = H / (1 + exp(-3 v.(x-c))): the hidden worst case is strong in half of the
                                  design space (direction v) and absent in the other half.
H = 0 -> LF is a pure affine transform of HF (control case).
The true worst case F_HF(x) is computed by multistart L-BFGS-B over y (from the
broad maximiser, from p and from random points); the reference optimum F_ref is
found by a long DE on the exact F_HF (cached in ref_cache_b2.json).

Variants (ablation of the in-loop method)
-----------------------------------------
IL-BF (proposed)          : correction + displacement transfer + scenario archive
IL-BF w/o transfer        : no learned displacement
IL-BF w/o archive         : no shared archive of verified worst cases
IL-BF w/o transfer+archive: HF search starts only at the LF worst case
IL-BF w/o correction      : ranking by LF only, HF used only for verification
plus Naive-BF(40), GlobalResolve-BF, Oracle post-hoc bound.
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu

from bf_minimax_feasibility import holm, m_global_resolve_bf, m_naive_bf
from inloop_experiment import m_inloop, oracle_pool

warnings.filterwarnings("ignore")


class Problem2:
    def __init__(self, d, H, seed, alpha=2.0, beta=1.0, A=1.0, xlim=3.0, w=0.3,
                 lf_scale=0.6, lf_offset=1.0, F_ref=None):
        rng = np.random.default_rng(20_000 + seed)
        self.d, self.H, self.alpha, self.beta, self.A, self.xlim, self.w = d, H, alpha, beta, A, xlim, w
        self.c = rng.uniform(-1, 1, d)
        self.s = rng.uniform(-0.5, 0.5, d)
        v = rng.normal(size=d)
        self.v = v / np.linalg.norm(v)
        # hidden peak: at distance 0.8 from the broad worst case (outside the LF trust region)
        u2 = rng.normal(size=d)
        self.p = np.clip(self.s + 0.8 * u2 / np.linalg.norm(u2), -1, 1)
        self.lf_scale, self.lf_offset = lf_scale, lf_offset
        self.F_star = F_ref  # set from the reference cache

    def _quad(self, X, Y):
        base = np.sum((X - self.c) ** 2 + self.A * (1 - np.cos(2 * np.pi * X)), axis=-1)
        return base + np.sum(self.alpha * X * Y - self.beta * (Y - self.s) ** 2, axis=-1)

    def h(self, X):
        # centred at c (the region of good designs): h = H/2 there
        return self.H / (1 + np.exp(-3 * ((np.atleast_2d(X) - self.c) @ self.v)))

    def f_hf(self, X, Y):
        X, Y = np.atleast_2d(X), np.atleast_2d(Y)
        peak = self.h(X) * np.exp(-np.sum((Y - self.p) ** 2, axis=-1) / (2 * self.w ** 2))
        return self._quad(X, Y) + peak

    def f_lf(self, X, Y):
        return self.lf_scale * self._quad(np.atleast_2d(X), np.atleast_2d(Y)) + self.lf_offset

    def _F_one(self, x, rng):
        starts = [np.clip(self.s + self.alpha * x / (2 * self.beta), -1, 1), self.p]
        starts += list(rng.uniform(-1, 1, (2, self.d)))
        best = -np.inf
        fun = lambda y: -self.f_hf(x[None], y[None])[0]
        for y0 in starts:
            r = minimize(fun, y0, method="L-BFGS-B", bounds=[(-1, 1)] * self.d)
            best = max(best, -r.fun)
        return best

    def F_hf_true(self, X):
        X = np.atleast_2d(X)
        rng = np.random.default_rng(0)
        return np.array([self._F_one(x, rng) for x in X])


def reference_optimum(d, H, seed, gens=250, pop=30):
    """Long DE on the exact worst-case function + Nelder-Mead polish."""
    prob = Problem2(d, H, seed)
    rng = np.random.default_rng(99 + seed)
    X = rng.uniform(-prob.xlim, prob.xlim, (pop, d))
    Fx = prob.F_hf_true(X)
    for _ in range(gens):
        for i in range(pop):
            a, b, c = rng.choice([j for j in range(pop) if j != i], 3, replace=False)
            v = np.clip(X[a] + 0.5 * (X[b] - X[c]), -prob.xlim, prob.xlim)
            mask = rng.random(d) < 0.9; mask[rng.integers(d)] = True
            u = np.where(mask, v, X[i])
            fu = prob.F_hf_true(u)[0]
            if fu <= Fx[i]:
                X[i], Fx[i] = u, fu
    k = int(np.argmin(Fx))
    r = minimize(lambda x: prob.F_hf_true(np.clip(x, -prob.xlim, prob.xlim))[0], X[k],
                 method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-9})
    return float(min(Fx[k], r.fun))


METHODS = {
    "Naive-BF(40)": lambda p, B, r, g: m_naive_bf(p, B, r, g, n_cand=40),
    "GlobalResolve-BF": m_global_resolve_bf,
    "Oracle post-hoc (bound)": oracle_pool,
    "IL-BF w/o correction": lambda p, B, r, g: m_inloop(p, B, r, g, use_correction=False),
    "IL-BF w/o transfer+archive": lambda p, B, r, g: m_inloop(p, B, r, g, use_transfer=False, use_archive=False),
    "IL-BF w/o archive": lambda p, B, r, g: m_inloop(p, B, r, g, use_archive=False),
    "IL-BF w/o transfer": lambda p, B, r, g: m_inloop(p, B, r, g, use_transfer=False),
    "IL-BF (proposed)": m_inloop,
}


def run_one(job):
    H, r, d, budget, ratio, Fref = job
    prob = Problem2(d, H, seed=r, F_ref=Fref)
    out = {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        rng = np.random.default_rng(9000 + 1000 * r + mi)
        x, bud = fn(prob, budget, ratio, rng)
        assert bud.used <= budget + 41, (name, bud.used)
        out[name] = float(prob.F_hf_true(x)[0])   # raw worst-case value
    return out


def ref_job(a):
    return reference_optimum(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--budget", type=float, default=3000)
    ap.add_argument("--ratio", type=float, default=50)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--H", type=str, default="0,2,4,8")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=str, default="results_b2.json")
    ap.add_argument("--ref_gens", type=int, default=250)
    a = ap.parse_args()
    Hs = [float(t) for t in a.H.split(",")]

    # 1) reference optima (cached)
    cache_f = f"ref_cache_b2_d{a.d}_g{a.ref_gens}.json"
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    need = [(a.d, H, r, a.ref_gens) for H in Hs for r in range(a.runs) if f"{H}_{r}" not in cache]
    t0 = time.time()
    if need:
        print(f"computing {len(need)} reference optima ...", flush=True)
        with Pool(a.workers) as pl:
            vals = pl.map(ref_job, need)
        for (_, H, r, _g), v in zip(need, vals):
            cache[f"{H}_{r}"] = v
        json.dump(cache, open(cache_f, "w"), indent=1)
        print(f"  done ({time.time() - t0:.0f}s)", flush=True)

    # 2) methods
    jobs = [(H, r, a.d, a.budget, a.ratio, cache[f"{H}_{r}"]) for H in Hs for r in range(a.runs)]
    t1 = time.time()
    with Pool(a.workers) as pl:
        outs = pl.map(run_one, jobs)
    print(f"methods done ({time.time() - t1:.0f}s)")
    # regret w.r.t. the best known value: min(reference DE, best design found by any method)
    res = {H: {m: [] for m in METHODS} for H in Hs}
    for (H, r, *_rest), o in zip(jobs, outs):
        best_known = min(cache[f"{H}_{r}"], min(o.values()))
        for k, v in o.items():
            res[H][k].append(v - best_known)

    ref = "IL-BF (proposed)"
    for H in Hs:
        others = [m for m in METHODS if m != ref]
        p = [mannwhitneyu(res[H][ref], res[H][m], alternative="two-sided").pvalue for m in others]
        padj = holm(np.array(p))
        print(f"\n=== hidden-peak height H = {H} ===")
        print(f"{'method':<28}{'median':>10}{'IQR':>24}{'p_Holm vs IL-BF':>18}")
        for m in METHODS:
            v = np.array(res[H][m]); q1, med, q3 = np.percentile(v, [25, 50, 75])
            s = ""
            if m != ref:
                k = others.index(m)
                s = f"{padj[k]:.1e}" + (" (+)" if np.median(res[H][ref]) < med else " (-)")
            print(f"{m:<28}{med:>10.4f}   [{q1:.4f}, {q3:.4f}]{s:>18}")
    print("\n(+) = IL-BF better (lower median). Regret = F_HF(x) - best known value "
          "(min of a long-DE reference and all methods on that instance).")
    json.dump({"config": vars(a), "raw": {str(k): v for k, v in res.items()}}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
