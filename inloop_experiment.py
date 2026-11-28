"""
Experiment 2: IN-LOOP bi-fidelity min-max (IL-BF).

Lesson from experiment 1: correcting with HF *after* the LF search cannot help,
because the LF outer search converges to the wrong region (oracle selection from
the LF pool was no better than the methods).  HF information must steer the
outer search itself.

IL-BF (proposed):
  * Outer DE over x. Each trial's LF worst case y_LF and value F_LF are computed
    with the same cheap inner solver as before.
  * Survivor selection uses a CORRECTED fitness
        F~(x) = a * F_LF(x) + b + delta(x)
    (a, b) by least squares on HF-verified points, delta(x) = GP on the residuals.
  * Every G generations, the m best (by F~) not-yet-verified designs are verified
    on HF.  The HF worst-case search is a trust-region search centred at the
    TRANSFERRED scenario  y_LF(x) + D(x),  where D(x) is a k-NN model of the
    worst-case DISPLACEMENT y_HF - y_LF learned from earlier verifications
    (the mechanism targeted at worst-case misidentification).
  * Returns the design with the lowest HF-verified worst-case value.

Ablations: IL-BF w/o transfer (D = 0), IL-BF w/o correction (F~ = F_LF; HF only
used for verification/selection inside the loop).
Baselines re-used from experiment 1: Naive-BF(40), GlobalResolve-BF, plus the
oracle best-in-LF-pool line (best any post-hoc rule could do).
"""
import argparse
import json
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from bf_minimax_feasibility import (Budget, Problem, inner_max, make_eval,
                                    m_global_resolve_bf, m_naive_bf, minimax_de,
                                    top_unique, holm)

warnings.filterwarnings("ignore")


class Corrector:
    def __init__(self, d, use_correction, use_transfer, k=3):
        self.d, self.uc, self.ut, self.k = d, use_correction, use_transfer, k
        self.Xv, self.FLv, self.FHv, self.YLv, self.YHv = [], [], [], [], []
        self.a, self.b, self.gp = 1.0, 0.0, None

    def add(self, x, FL, FH, yL, yH):
        self.Xv.append(x.copy()); self.FLv.append(FL); self.FHv.append(FH)
        self.YLv.append(yL.copy()); self.YHv.append(yH.copy())
        if self.uc and len(self.Xv) >= 3:
            FL_, FH_ = np.array(self.FLv), np.array(self.FHv)
            A = np.c_[FL_, np.ones_like(FL_)]
            self.a, self.b = np.linalg.lstsq(A, FH_, rcond=None)[0]
            r = FH_ - (self.a * FL_ + self.b)
            k = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.ones(self.d), (1e-2, 1e2)) \
                + WhiteKernel(1e-3, (1e-8, 1e0))
            self.gp = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=0)
            self.gp.fit(np.array(self.Xv), r)

    def predict(self, X, FL):
        X, FL = np.atleast_2d(X), np.atleast_1d(FL)
        if not self.uc or self.gp is None:
            return FL.copy()
        return self.a * FL + self.b + self.gp.predict(X)

    def displacement(self, x):
        if not self.ut or not self.Xv:
            return np.zeros(self.d)
        Xv = np.array(self.Xv)
        dist = np.linalg.norm(Xv - x, axis=1)
        idx = np.argsort(dist)[: self.k]
        w = 1.0 / (dist[idx] + 1e-6)
        D = np.array(self.YHv)[idx] - np.array(self.YLv)[idx]
        return (w[:, None] * D).sum(0) / w.sum()


def m_inloop(prob, B, ratio, rng, use_correction=True, use_transfer=True,
             use_archive=True, pop=20, G=4, m=3, F=0.5, CR=0.9, rho0=0.2):
    bud = Budget(B, ratio)
    evL, evH = make_eval(prob, bud, "lf"), make_eval(prob, bud, "hf")
    d, lim = prob.d, prob.xlim
    C = Corrector(d, use_correction, use_transfer)
    X = rng.uniform(-lim, lim, (pop, d))
    YL = np.zeros((pop, d)); FL = np.zeros(pop)
    for i in range(pop):
        YL[i], FL[i] = inner_max(evL, X[i], rng, d)
    rho, Yarch = rho0, []
    best_x, best_v = None, np.inf
    gen = 0
    reserve = 3 * 40  # keep HF budget for one last verification round
    while bud.used < B - reserve:
        Fp = C.predict(X, FL)
        for i in range(pop):
            a, b, c = rng.choice([j for j in range(pop) if j != i], 3, replace=False)
            v = np.clip(X[a] + F * (X[b] - X[c]), -lim, lim)
            mask = rng.random(d) < CR; mask[rng.integers(d)] = True
            u = np.where(mask, v, X[i])
            yu, fu = inner_max(evL, u, rng, d, y0=YL[i])
            if C.predict(u, fu)[0] <= Fp[i]:
                X[i], YL[i], FL[i] = u, yu, fu
                Fp[i] = C.predict(u, fu)[0]
        gen += 1
        if gen % G == 0 or bud.used >= B - reserve:
            order = np.argsort(C.predict(X, FL))
            picked = 0
            for i in order:
                if picked >= m or bud.left() < 40:
                    break
                if C.Xv and np.min(np.linalg.norm(np.array(C.Xv) - X[i], axis=1)) < 1e-3:
                    continue
                x, yL = X[i], YL[i]
                center = np.clip(yL + C.displacement(x), -1, 1)
                probes = [center, yL] + (Yarch[:3] if use_archive else [])
                vp = evH(x, np.array(probes))
                start = probes[int(np.argmax(vp))]
                yH, fH = inner_max(evH, x, rng, d, center=start, rho=rho)
                if vp.max() > fH:
                    yH, fH = probes[int(np.argmax(vp))], vp.max()
                rho = min(rho * 2, 2.0) if np.max(np.abs(yH - start)) > 0.8 * rho else max(rho * 0.8, 0.05)
                Yarch.insert(0, yH.copy()); Yarch = Yarch[:10]
                C.add(x, FL[i], fH, yL, yH)
                picked += 1
                if fH < best_v:
                    best_x, best_v = x.copy(), fH
    if best_x is None:
        best_x = X[int(np.argmin(FL))]
    bud.extra = {"n_verified": len(C.Xv)}
    return best_x, bud


def oracle_pool(prob, B, ratio, rng):
    """Best TRUE F_HF among the top-40 of an LF-only search with half budget
    (the best any post-hoc selection rule could achieve)."""
    bud = Budget(B, ratio)
    arch = minimax_de(prob, bud, "lf", rng, stop_at=0.5 * B)
    c = top_unique(arch, 40)
    vals = [prob.F_hf_true(x)[0] for x, _, _ in c]
    return c[int(np.argmin(vals))][0], bud


METHODS = {
    "Naive-BF(40)": lambda p, B, r, g: m_naive_bf(p, B, r, g, n_cand=40),
    "GlobalResolve-BF": m_global_resolve_bf,
    "Oracle post-hoc (bound)": oracle_pool,
    "IL-BF w/o correction": lambda p, B, r, g: m_inloop(p, B, r, g, use_correction=False),
    "IL-BF w/o transfer": lambda p, B, r, g: m_inloop(p, B, r, g, use_transfer=False),
    "IL-BF (proposed)": m_inloop,
}


def run_one(job):
    delta, r, d, budget, ratio = job
    prob = Problem(d, delta, seed=r)
    out = {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        rng = np.random.default_rng(7000 + 1000 * r + mi)
        x, bud = fn(prob, budget, ratio, rng)
        assert bud.used <= budget + 41, (name, bud.used)
        out[name] = float(prob.F_hf_true(x)[0] - prob.F_star)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--budget", type=float, default=3000)
    ap.add_argument("--ratio", type=float, default=50)
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--deltas", type=str, default="0,0.5,1.0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=str, default="results_inloop.json")
    a = ap.parse_args()
    deltas = [float(t) for t in a.deltas.split(",")]
    jobs = [(dl, r, a.d, a.budget, a.ratio) for dl in deltas for r in range(a.runs)]
    t0 = time.time()
    with Pool(a.workers) as pl:
        outs = pl.map(run_one, jobs)
    res = {dl: {m: [] for m in METHODS} for dl in deltas}
    for (dl, *_), o in zip(jobs, outs):
        for k, v in o.items():
            res[dl][k].append(v)
    print(f"done in {time.time() - t0:.0f}s")
    ref = "IL-BF (proposed)"
    summ = {}
    for dl in deltas:
        others = [m for m in METHODS if m != ref]
        p = [mannwhitneyu(res[dl][ref], res[dl][m], alternative="two-sided").pvalue for m in others]
        padj = holm(np.array(p))
        print(f"\n=== delta = {dl} ===")
        print(f"{'method':<26}{'median':>10}{'IQR':>24}{'p_Holm vs IL-BF':>18}")
        summ[dl] = {}
        for m in METHODS:
            v = np.array(res[dl][m]); q1, med, q3 = np.percentile(v, [25, 50, 75])
            s = ""
            if m != ref:
                k = others.index(m)
                s = f"{padj[k]:.1e}" + (" (+)" if np.median(res[dl][ref]) < med else " (-)")
            summ[dl][m] = {"median": med, "q1": q1, "q3": q3}
            print(f"{m:<26}{med:>10.4f}   [{q1:.4f}, {q3:.4f}]{s:>18}")
    json.dump({"config": vars(a), "raw": {str(k): v for k, v in res.items()},
               "summary": {str(k): v for k, v in summ.items()}}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
