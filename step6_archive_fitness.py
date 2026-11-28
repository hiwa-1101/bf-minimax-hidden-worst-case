"""
Step 6: ARCHIVE-AUGMENTED FITNESS  ->  AA-IL-BF

Diagnosis (step 5): bad runs are not those that never find the hidden worst case;
they are runs whose population stays in the dangerous design region. HF knowledge
reaches the population only through one global GP correction (~50 points in 5-D),
which is too weak to push the population out.

Mechanism (fixed BEFORE running)
--------------------------------
Base = AT-IL-BF without displacement learning (D(x) removed in step 4).
1) Critical scenarios = SCENARIO RANK REVERSAL between fidelities: the HF worst case y_H
   is a critical scenario only if HF ranks it above the LF worst case y_LF while the LF
   model ranks it below:
       f_HF(x,y_H) - f_HF(x,y_LF) > 0.05 (1+|f_HF(x,y_H)|)   and
       f_LF(x,y_LF) - f_LF(x,y_H) > 0.05 (1+|f_LF(x,y_LF)|)   and  ||y_H - y_LF|| > 0.3
   (an imprecise inner search alone cannot trigger it; one extra LF call). Max K = 3, >= 0.3 apart.
   On creation it is evaluated on HF at the last 8 verified designs (bootstrap).
2) Every later HF verification also evaluates each critical scenario at that design.
3) One small zero-mean GP per critical scenario on the DISCREPANCY
       delta_k(x) = f_HF(x, y_k) - base(x)          (needs >= 5 points)
   zero prior mean -> far from data delta_k -> 0 (no penalty without evidence).
4) Fitness used for DE selection and for choosing elites:
       F~(x) = base(x) + max(0, max_k delta_k(x)),  base(x) = a F_LF + b (+ GP residual if
       the adaptive-trust rule has switched the correction on)
   -> designs inside the dangerous region are penalised directly.
   With no critical scenario (benign case) F~ has the same ranking as AT-IL-BF.

Pre-registered criteria (confirmatory: NEW seeds, 50 instances, paired by instance)
----------------------------------------------------------------------------------
C6a  H = 8 : success rate (regret < 0.1) of AA-IL-BF > AT-IL-BF,  exact McNemar p < 0.05
C6b  H = 8 : regret AA-IL-BF < AT-IL-BF,  Wilcoxon signed-rank (paired) p < 0.05
C6c  H = 0 : AA-IL-BF vs IL-BF w/o correction NOT significant (signed-rank p >= 0.05)
Step 6 is accepted only if C6a AND C6b AND C6c pass.

Run:  python step6_archive_fitness.py --runs 50 --workers 31
(re-uses ref_cache_b2_d5_g250.json; computes the missing reference optima once)
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import binomtest, wilcoxon
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from bf_minimax_feasibility import Budget, inner_max, make_eval, m_naive_bf
from inloop_experiment import m_inloop
from benchmark2_experiment import Problem2, ref_job
from step4_adaptive_trust import AdaptiveCorrector, m_at_ilbf

warnings.filterwarnings("ignore")


def _gp0(d):
    """zero-mean GP (normalize_y=False): predictions revert to 0 far from data."""
    k = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.ones(d), (1e-2, 1e2)) + WhiteKernel(1e-3, (1e-8, 1e0))
    return GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=0)


class Critical:
    def __init__(self, y):
        self.y, self.X, self.FL, self.f, self.gp = y.copy(), [], [], [], None

    def add(self, x, FL, f):
        self.X.append(x.copy()); self.FL.append(float(FL)); self.f.append(float(f))

    def refit(self, base_fn, d):
        if len(self.X) >= 5:
            X = np.array(self.X)
            r = np.array(self.f) - base_fn(X, np.array(self.FL))
            self.gp = _gp0(d).fit(X, r)


def m_aa_ilbf(prob, B, ratio, rng, K=3, n_boot=8, sep=0.3, rel_gap=0.05,
              pop=20, G=4, m=3, F=0.5, CR=0.9, rho0=0.2):
    bud = Budget(B, ratio)
    evL, evH = make_eval(prob, bud, "lf"), make_eval(prob, bud, "hf")
    d, lim = prob.d, prob.xlim
    C = AdaptiveCorrector(d, use_transfer=False)
    crit = []

    def base_fn(Xq, FLq):
        Xq, FLq = np.atleast_2d(Xq), np.atleast_1d(FLq)
        if len(C.Xv) < 3 or C.a <= 0:
            return FLq.copy()                       # no HF evidence yet: LF ranking
        return C.predict(Xq, FLq) if C.active else C.a * FLq + C.b

    def fit(Xq, FLq):
        Xq = np.atleast_2d(Xq)
        base = base_fn(Xq, FLq)
        if len(C.Xv) < 3 or C.a <= 0:
            return base
        pen = np.zeros(len(Xq))
        for c in crit:
            if c.gp is not None:
                pen = np.maximum(pen, c.gp.predict(Xq))
        return base + pen

    X = rng.uniform(-lim, lim, (pop, d))
    YL = np.zeros((pop, d)); FLp = np.zeros(pop)
    for i in range(pop):
        YL[i], FLp[i] = inner_max(evL, X[i], rng, d)
    rho, Yarch = rho0, []
    best_x, best_v = None, np.inf
    gen, reserve = 0, 3 * 40 + K * 3 + n_boot
    while bud.used < B - reserve:
        Fp = fit(X, FLp)
        for i in range(pop):
            a, b, c = rng.choice([j for j in range(pop) if j != i], 3, replace=False)
            v = np.clip(X[a] + F * (X[b] - X[c]), -lim, lim)
            mask = rng.random(d) < CR; mask[rng.integers(d)] = True
            u = np.where(mask, v, X[i])
            yu, fu = inner_max(evL, u, rng, d, y0=YL[i])
            pu = fit(u, fu)[0]
            if pu <= Fp[i]:
                X[i], YL[i], FLp[i], Fp[i] = u, yu, fu, pu
        gen += 1
        if gen % G == 0 or bud.used >= B - reserve:
            order = np.argsort(fit(X, FLp))
            picked = 0
            for i in order:
                if picked >= m or bud.left() < 40 + K + n_boot:
                    break
                if C.Xv and np.min(np.linalg.norm(np.array(C.Xv) - X[i], axis=1)) < 1e-3:
                    continue
                x, yL = X[i], YL[i]
                probes = [yL] + Yarch[:3] + [c.y for c in crit]
                vp = evH(x, np.array(probes))
                for c, val in zip(crit, vp[len(vp) - len(crit):]):
                    c.add(x, FLp[i], val)           # step 2: data for existing critical scenarios
                start = probes[int(np.argmax(vp))]
                yH, fH = inner_max(evH, x, rng, d, center=start, rho=rho)
                if vp.max() > fH:
                    yH, fH = probes[int(np.argmax(vp))], vp.max()
                rho = min(rho * 2, 2.0) if np.max(np.abs(yH - start)) > 0.8 * rho else max(rho * 0.8, 0.05)
                Yarch.insert(0, yH.copy()); Yarch = Yarch[:10]
                # step 1: scenario rank reversal between fidelities -> new critical scenario
                f_at_yL = vp[0]
                hidden = False
                if np.linalg.norm(yH - yL) > sep and fH - f_at_yL > rel_gap * (1 + abs(fH)):
                    lf = evL(x, np.array([yL, yH]))          # one extra LF call (cheap)
                    hidden = lf[0] - lf[1] > rel_gap * (1 + abs(lf[0]))
                if hidden and len(crit) < K and all(np.linalg.norm(yH - c.y) > sep for c in crit):
                    nc = Critical(yH)
                    nc.add(x, FLp[i], fH)
                    for xv, flv in zip(C.Xv[-n_boot:], C.FLv[-n_boot:]):   # bootstrap
                        nc.add(xv, flv, evH(xv, yH[None])[0])
                    crit.append(nc)
                C.add(x, FLp[i], fH, yL, yH)
                for c in crit:
                    c.refit(base_fn, d)
                picked += 1
                if fH < best_v:
                    best_x, best_v = x.copy(), fH
    if best_x is None:
        best_x = X[int(np.argmin(FLp))]
    bud.extra = {"n_critical": len(crit)}
    return best_x, bud


REF = "AA-IL-BF (proposed)"
METHODS = {
    "Naive-BF(40)": lambda p, B, r, g: m_naive_bf(p, B, r, g, n_cand=40),
    "IL-BF w/o correction": lambda p, B, r, g: m_inloop(p, B, r, g, use_correction=False),
    "AT-IL-BF (step 4, no D)": lambda p, B, r, g: m_at_ilbf(p, B, r, g, use_transfer=False),
    REF: m_aa_ilbf,
}
SUCCESS = 0.1


def run_one(job):
    H, r, d, budget, ratio, Fref = job
    prob = Problem2(d, H, seed=r, F_ref=Fref)
    out, ncrit = {}, None
    for mi, (name, fn) in enumerate(METHODS.items()):
        rng = np.random.default_rng(17000 + 1000 * r + mi)      # NEW seeds (confirmatory)
        x, bud = fn(prob, budget, ratio, rng)
        assert bud.used <= budget + 41, (name, bud.used)
        out[name] = float(prob.F_hf_true(x)[0])
        if name == REF:
            ncrit = bud.extra["n_critical"]
    return out, ncrit


def mcnemar_exact(a_succ, b_succ):
    """a better than b? two-sided exact McNemar on discordant pairs."""
    n01 = int(np.sum(a_succ & ~b_succ)); n10 = int(np.sum(~a_succ & b_succ))
    if n01 + n10 == 0:
        return 1.0, n01, n10
    return binomtest(n01, n01 + n10, 0.5).pvalue, n01, n10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--budget", type=float, default=3000)
    ap.add_argument("--ratio", type=float, default=50)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--H", type=str, default="0,4,8")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ref_gens", type=int, default=250)
    ap.add_argument("--out", type=str, default="results_step6.json")
    a = ap.parse_args()
    Hs = [float(t) for t in a.H.split(",")]

    cache_f = f"ref_cache_b2_d{a.d}_g{a.ref_gens}.json"
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    need = [(a.d, H, r, a.ref_gens) for H in Hs for r in range(a.runs) if f"{H}_{r}" not in cache]
    if need:
        t0 = time.time()
        print(f"computing {len(need)} new reference optima ...", flush=True)
        with Pool(a.workers) as pl:
            vals = pl.map(ref_job, need)
        for (_, H, r, _g), v in zip(need, vals):
            cache[f"{H}_{r}"] = v
        json.dump(cache, open(cache_f, "w"), indent=1)
        print(f"  done ({time.time() - t0:.0f}s)", flush=True)

    jobs = [(H, r, a.d, a.budget, a.ratio, cache[f"{H}_{r}"]) for H in Hs for r in range(a.runs)]
    t1 = time.time()
    with Pool(a.workers) as pl:
        outs = pl.map(run_one, jobs)
    print(f"methods done ({time.time() - t1:.0f}s)")

    res, nc = {}, {}
    for H in Hs:
        rows = [(r, o, k) for (h, r, *_), (o, k) in zip(jobs, outs) if h == H]
        best_known = {r: min(cache[f"{H}_{r}"], min(o.values())) for r, o, _ in rows}
        res[H] = {m: np.array([o[m] - best_known[r] for r, o, _ in rows]) for m in METHODS}
        nc[H] = [k for *_, k in rows]
        print(f"\n=== H = {H}  ({len(rows)} instances, paired) ===")
        print(f"{'method':<28}{'median':>10}{'IQR':>24}{'success (<0.1)':>16}{'signed-rank p vs AA':>22}")
        for m in METHODS:
            v = res[H][m]; q1, med, q3 = np.percentile(v, [25, 50, 75])
            p = "" if m == REF else f"{wilcoxon(res[H][REF], v).pvalue:.2g}" + (" (+)" if np.median(res[H][REF] - v) < 0 else " (-)")
            print(f"{m:<28}{med:>10.4f}   [{q1:.4f}, {q3:.4f}]{100 * np.mean(v < SUCCESS):>14.0f}%{p:>22}")
        print(f"  critical scenarios created by AA-IL-BF (mean per run): {np.mean(nc[H]):.2f}")

    print("\n=== PRE-REGISTERED CRITERIA (step 6) ===")
    ok = True
    if 8.0 in res:
        aa, at = res[8.0][REF], res[8.0]["AT-IL-BF (step 4, no D)"]
        p_a, n01, n10 = mcnemar_exact(aa < SUCCESS, at < SUCCESS)
        c6a = p_a < 0.05 and n01 > n10
        print(f"C6a H=8 success rate AA {100 * np.mean(aa < SUCCESS):.0f}% vs AT {100 * np.mean(at < SUCCESS):.0f}% "
              f"(AA-only {n01}, AT-only {n10}), McNemar p = {p_a:.3g} -> {'PASS' if c6a else 'FAIL'}")
        p_b = wilcoxon(aa, at).pvalue
        c6b = p_b < 0.05 and np.median(aa - at) < 0
        print(f"C6b H=8 regret AA {np.median(aa):.4f} vs AT {np.median(at):.4f}, signed-rank p = {p_b:.3g} "
              f"-> {'PASS' if c6b else 'FAIL'}")
        ok = ok and c6a and c6b
    if 0.0 in res:
        p_c = wilcoxon(res[0.0][REF], res[0.0]["IL-BF w/o correction"]).pvalue
        c6c = p_c >= 0.05
        print(f"C6c H=0 AA vs w/o correction, signed-rank p = {p_c:.3g} -> {'PASS' if c6c else 'FAIL'}")
        ok = ok and c6c
    print(f"STEP 6 {'ACCEPTED' if ok else 'NOT ACCEPTED'}")
    json.dump({"config": vars(a), "raw": {str(H): {m: v.tolist() for m, v in res[H].items()} for H in Hs},
               "n_critical": {str(H): nc[H] for H in Hs}}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
