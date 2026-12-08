"""
Feasibility study: bi-fidelity min-max evolutionary optimisation.

Hypothesis
----------
When the low-fidelity (LF) model only distorts objective *values* (rank-preserving),
naive bi-fidelity min-max works.  When the LF model *shifts the location of the
worst-case scenario* (argmax_y), naive bi-fidelity selection suffers from
"worst-case misidentification": HF is evaluated at the LF worst case, which
underestimates the true HF worst case, and the selected design is not robust.
A trust-region HF re-search of the worst case around the LF argmax (plus a shared
archive of verified worst cases) should repair this at small HF cost.

Benchmark (separable, so the true worst-case value and the optimum are exact)
---------------------------------------------------------------------------
x in [-3,3]^d (design), y in [-1,1]^d (uncertain scenario)
f_HF(x,y) = sum_i (x_i-c_i)^2 + A(1-cos(2 pi x_i)) + alpha x_i y_i - beta (y_i - s_i)^2
f_LF(x,y) = a * f_HF(x,y; s -> s + delta*u) + b        (u random unit vector)
delta = 0  -> LF is an affine (rank-preserving) transform of HF: value bias only.
delta > 0  -> LF argmax over y is displaced: worst-case location bias.
True worst case: y*_i = clip(s_i + alpha x_i / (2 beta), -1, 1).

Cost model: one HF evaluation = 1 unit, one LF evaluation = 1/RATIO units.
Every method gets the same total budget B in HF-equivalent units.
"""
import argparse
import json
import time

import numpy as np
from scipy.stats import mannwhitneyu


# ----------------------------------------------------------------------------
# Benchmark
# ----------------------------------------------------------------------------
class Problem:
    def __init__(self, d, delta, seed, alpha=2.0, beta=1.0, A=1.0, xlim=3.0,
                 lf_scale=0.6, lf_offset=1.0):
        rng = np.random.default_rng(10_000 + seed)
        self.d, self.alpha, self.beta, self.A, self.xlim = d, alpha, beta, A, xlim
        self.c = rng.uniform(-1, 1, d)
        self.s = rng.uniform(-0.5, 0.5, d)
        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
        self.s_lf = self.s + delta * u
        self.lf_scale, self.lf_offset = lf_scale, lf_offset
        self.F_star = self._true_optimum()

    def _base(self, X):
        return np.sum((X - self.c) ** 2 + self.A * (1 - np.cos(2 * np.pi * X)), axis=-1)

    def _inter(self, X, Y, s):
        return np.sum(self.alpha * X * Y - self.beta * (Y - s) ** 2, axis=-1)

    def f_hf(self, X, Y):
        return self._base(X) + self._inter(X, Y, self.s)

    def f_lf(self, X, Y):
        return self.lf_scale * (self._base(X) + self._inter(X, Y, self.s_lf)) + self.lf_offset

    def y_star_hf(self, X):
        return np.clip(self.s + self.alpha * X / (2 * self.beta), -1, 1)

    def F_hf_true(self, X):
        X = np.atleast_2d(X)
        return self.f_hf(X, self.y_star_hf(X))

    def _true_optimum(self):
        # separable -> exact 1-D minimisation per coordinate on a fine grid + refinement
        g = np.linspace(-self.xlim, self.xlim, 200_001)
        tot = 0.0
        for i in range(self.d):
            y = np.clip(self.s[i] + self.alpha * g / (2 * self.beta), -1, 1)
            v = ((g - self.c[i]) ** 2 + self.A * (1 - np.cos(2 * np.pi * g))
                 + self.alpha * g * y - self.beta * (y - self.s[i]) ** 2)
            tot += v.min()
        return tot


# ----------------------------------------------------------------------------
# Budget accounting
# ----------------------------------------------------------------------------
class Budget:
    def __init__(self, total, ratio):
        self.total, self.ratio, self.used = total, ratio, 0.0
        self.n_hf = 0
        self.n_lf = 0

    def charge(self, n, fidelity):
        if fidelity == "hf":
            self.used += n
            self.n_hf += n
        else:
            self.used += n / self.ratio
            self.n_lf += n

    def left(self):
        return self.total - self.used


def make_eval(prob, budget, fidelity):
    f = prob.f_hf if fidelity == "hf" else prob.f_lf

    def ev(X, Y):
        X, Y = np.atleast_2d(X), np.atleast_2d(Y)
        budget.charge(len(Y), fidelity)
        return f(np.broadcast_to(X, Y.shape), Y)
    return ev


# ----------------------------------------------------------------------------
# Inner maximisation (identical solver for every method)
# ----------------------------------------------------------------------------
def inner_max(ev, x, rng, d, y0=None, n_rand=10, lam=5, steps=4, sigma=0.3,
              center=None, rho=None):
    """Maximise ev(x, y) over y in [-1,1]^d (or a trust region) with
    random sampling + a short (1+lambda)-ES. Returns (y_best, f_best)."""
    if rho is None:
        Y = rng.uniform(-1, 1, (n_rand, d))
        if y0 is not None:
            Y[0] = y0
    else:
        Y = np.clip(center + rng.uniform(-rho, rho, (n_rand, d)), -1, 1)
        Y[0] = center
    v = ev(x, Y)
    k = int(np.argmax(v))
    yb, fb = Y[k].copy(), v[k]
    sig = sigma if rho is None else 0.5 * rho
    for _ in range(steps):
        C = np.clip(yb + sig * rng.normal(size=(lam, d)), -1, 1)
        if rho is not None:
            C = np.clip(C, center - rho, center + rho)
        vc = ev(x, C)
        j = int(np.argmax(vc))
        if vc[j] > fb:
            yb, fb = C[j].copy(), vc[j]
        else:
            sig *= 0.6
    return yb, fb


# ----------------------------------------------------------------------------
# Outer DE for min_x max_y on a given fidelity
# ----------------------------------------------------------------------------
def minimax_de(prob, budget, fidelity, rng, stop_at, pop=20, F=0.5, CR=0.9):
    """DE/rand/1/bin on x; fitness = inner-max estimate on `fidelity`.
    Runs until budget.used >= stop_at. Returns archive of (x, F_est, y_hat)."""
    d, lim = prob.d, prob.xlim
    ev = make_eval(prob, budget, fidelity)
    X = rng.uniform(-lim, lim, (pop, d))
    Yh = np.zeros((pop, d))
    Fx = np.zeros(pop)
    archive = []
    for i in range(pop):
        Yh[i], Fx[i] = inner_max(ev, X[i], rng, d)
        archive.append((X[i].copy(), Fx[i], Yh[i].copy()))
    while budget.used < stop_at:
        for i in range(pop):
            if budget.used >= stop_at:
                break
            a, b, c = rng.choice([j for j in range(pop) if j != i], 3, replace=False)
            v = np.clip(X[a] + F * (X[b] - X[c]), -lim, lim)
            mask = rng.random(d) < CR
            mask[rng.integers(d)] = True
            u = np.where(mask, v, X[i])
            yu, fu = inner_max(ev, u, rng, d, y0=Yh[i])  # warm start from parent
            archive.append((u.copy(), fu, yu.copy()))
            if fu <= Fx[i]:
                X[i], Fx[i], Yh[i] = u, fu, yu
    return archive


def top_unique(archive, n, tol=1e-6):
    out = []
    for x, f, y in sorted(archive, key=lambda t: t[1]):
        if all(np.max(np.abs(x - z[0])) > tol for z in out):
            out.append((x, f, y))
        if len(out) >= n:
            break
    return out


# ----------------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------------
def m_hf_only(prob, B, ratio, rng):
    bud = Budget(B, ratio)
    arch = minimax_de(prob, bud, "hf", rng, stop_at=B)
    return top_unique(arch, 1)[0][0], bud


def m_lf_only(prob, B, ratio, rng):
    bud = Budget(B, ratio)
    arch = minimax_de(prob, bud, "lf", rng, stop_at=B)
    return top_unique(arch, 1)[0][0], bud


def m_naive_bf(prob, B, ratio, rng, frac_lf=0.5, n_cand=None):
    """LF min-max search, then HF evaluated once at each candidate's LF worst case."""
    bud = Budget(B, ratio)
    arch = minimax_de(prob, bud, "lf", rng, stop_at=frac_lf * B)
    n = int(bud.left()) if n_cand is None else n_cand
    cands = top_unique(arch, n)
    ev = make_eval(prob, bud, "hf")
    best, bestv = None, np.inf
    for x, _, y in cands:
        if bud.left() < 1:
            break
        v = ev(x, y)[0]
        if v < bestv:
            best, bestv = x, v
    return best, bud


def m_tr_bf(prob, B, ratio, rng, frac_lf=0.5, n_arch_probe=3,
            rho0=0.2, rho_min=0.05, rho_max=2.0):
    """Proposed (lite): LF min-max search, then for each candidate (in LF order):
    1) probe HF at its LF worst case + top archived HF worst cases -> lower bound;
       prune if lower bound already >= best verified worst value (mechanism 3);
    2) otherwise HF trust-region re-search of the worst case around the LF argmax,
       with adaptive radius rho (mechanism 1)."""
    bud = Budget(B, ratio)
    arch = minimax_de(prob, bud, "lf", rng, stop_at=frac_lf * B)
    cands = top_unique(arch, len(arch))
    ev = make_eval(prob, bud, "hf")
    d = prob.d
    rho = rho0
    Yarch = []                      # shared archive of HF-verified worst cases
    best, bestv = None, np.inf
    n_pruned = n_full = 0
    for x, _, y_lf in cands:
        if bud.left() < 1 + n_arch_probe + 30:
            break
        probes = [y_lf] + Yarch[:n_arch_probe]
        vp = ev(x, np.array(probes))
        lb = vp.max()
        if lb >= bestv:
            n_pruned += 1
            continue
        start = probes[int(np.argmax(vp))]
        yb, fb = inner_max(ev, x, rng, d, center=start, rho=rho)
        fb = max(fb, lb)
        n_full += 1
        # adapt trust region: worst case found near the TR boundary -> LF unreliable here
        if np.max(np.abs(yb - start)) > 0.8 * rho:
            rho = min(rho * 2.0, rho_max)
        else:
            rho = max(rho * 0.8, rho_min)
        # keep archive sorted by how damaging each scenario is for the current best
        Yarch.insert(0, yb.copy())
        Yarch = Yarch[:10]
        if fb < bestv:
            best, bestv = x, fb
    bud.extra = {"pruned": n_pruned, "full": n_full, "rho_final": rho}
    return best, bud


def m_global_resolve_bf(prob, B, ratio, rng, frac_lf=0.5):
    """Control baseline: same HF spending as TR-BF, but each candidate's worst case
    is re-searched GLOBALLY on HF (warm-started at the LF argmax), no archive/pruning.
    Isolates the value of the trust region + archive from 'just spend HF on the inner max'."""
    bud = Budget(B, ratio)
    arch = minimax_de(prob, bud, "lf", rng, stop_at=frac_lf * B)
    cands = top_unique(arch, len(arch))
    ev = make_eval(prob, bud, "hf")
    best, bestv = None, np.inf
    for x, _, y_lf in cands:
        if bud.left() < 31:
            break
        yb, fb = inner_max(ev, x, rng, prob.d, y0=y_lf)
        if fb < bestv:
            best, bestv = x, fb
    return best, bud


METHODS = {
    "HF-only": m_hf_only,
    "LF-only": m_lf_only,
    "Naive-BF(40)": lambda p, B, r, g: m_naive_bf(p, B, r, g, n_cand=40),
    "Naive-BF(all)": m_naive_bf,
    "GlobalResolve-BF": m_global_resolve_bf,
    "TR-BF w/o archive": lambda p, B, r, g: m_tr_bf(p, B, r, g, n_arch_probe=0),
    "TR-BF (proposed)": m_tr_bf,
}


# ----------------------------------------------------------------------------
# Experiment driver
# ----------------------------------------------------------------------------
def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def run_one(job):
    delta, r, d, budget, ratio = job
    prob = Problem(d, delta, seed=r)
    out = {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        rng = np.random.default_rng(1000 * r + mi)
        x, bud = fn(prob, budget, ratio, rng)
        assert bud.used <= budget + 31, (name, bud.used)
        out[name] = float(prob.F_hf_true(x)[0] - prob.F_star)
    # diagnostic: mean displacement of the worst case caused by the LF model
    Xs = np.random.default_rng(r).uniform(-1, 1, (200, d))
    y_hf = prob.y_star_hf(Xs)
    y_lf = np.clip(prob.s_lf + prob.alpha * Xs / (2 * prob.beta), -1, 1)
    out["_misid"] = float(np.mean(np.linalg.norm(y_hf - y_lf, axis=1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--budget", type=float, default=3000)
    ap.add_argument("--ratio", type=float, default=50)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--deltas", type=str, default="0,0.25,0.5,1.0")
    ap.add_argument("--out", type=str, default="results.json")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    deltas = [float(t) for t in a.deltas.split(",")]

    from multiprocessing import Pool
    t0 = time.time()
    jobs = [(delta, r, a.d, a.budget, a.ratio) for delta in deltas for r in range(a.runs)]
    with Pool(a.workers) as pool:
        outs = pool.map(run_one, jobs)
    res = {delta: {**{m: [] for m in METHODS}, "_misid": []} for delta in deltas}
    for (delta, r, *_), out in zip(jobs, outs):
        for k, v in out.items():
            res[delta][k].append(v)
    print(f"all runs done ({time.time() - t0:.0f}s)", flush=True)

    # summary + statistics (Wilcoxon rank-sum, two-sided, Holm within each delta)
    summary = {}
    for delta in deltas:
        prop = np.array(res[delta]["TR-BF (proposed)"])
        others = [m for m in METHODS if m != "TR-BF (proposed)"]
        p = []
        for m in others:
            p.append(mannwhitneyu(prop, np.array(res[delta][m]), alternative="two-sided").pvalue)
        padj = holm(np.array(p))
        summary[delta] = {
            "misid_mean_dist": float(np.mean(res[delta]["_misid"])),
            "methods": {},
        }
        for m in METHODS:
            v = np.array(res[delta][m])
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            entry = {"median": med, "q1": q1, "q3": q3, "mean": v.mean()}
            if m in others:
                k = others.index(m)
                entry["p_holm_vs_proposed"] = float(padj[k])
                entry["proposed_better"] = bool(np.median(prop) < med)
            summary[delta]["methods"][m] = entry
    json.dump({"config": vars(a), "raw": {str(k): v for k, v in res.items()},
               "summary": {str(k): v for k, v in summary.items()}},
              open(a.out, "w"), indent=1)

    for delta in deltas:
        s = summary[delta]
        print(f"\n=== delta = {delta}  (mean |y*_HF - y*_LF| = {s['misid_mean_dist']:.3f}) ===")
        print(f"{'method':<18}{'median regret':>14}{'IQR':>22}{'p_Holm vs TR-BF':>18}")
        for m, e in s["methods"].items():
            pv = e.get("p_holm_vs_proposed")
            pvs = "" if pv is None else (f"{pv:.2e}" + (" (+)" if e["proposed_better"] else " (-)"))
            print(f"{m:<18}{e['median']:>14.4f}   [{e['q1']:.4f}, {e['q3']:.4f}]{pvs:>18}")


if __name__ == "__main__":
    main()
