"""
Step 4: ADAPTIVE TRUST in the cheap (LF) model  -> AT-IL-BF

Problem found in experiment 3: at H = 0 (LF ranking is already correct) the GP
value correction costs accuracy (median regret 0.021 vs 0.0012 without it).

Mechanism (decided BEFORE running; criteria below)
--------------------------------------------------
After every HF verification we hold n verified designs with (F_LF, F_HF).
  tau_LF  = Kendall tau( F_LF , F_HF )                 -> how good the LF ranking is
  tau_COR = Kendall tau( LOO prediction of a F_LF + b + GP(x) , F_HF )
            (exact leave-one-out of the GP, closed form, no refits)
The correction is used ONLY if it ranks unseen verified designs better than LF:
      tau_COR > tau_LF + margin            (margin = 0.05)
Stability for small samples (requested):
  * n < n_min (= 8): no decision, fallback = trust LF (rank by F_LF only);
  * hysteresis: the state flips only after K (= 2) consecutive identical decisions;
  * Kendall tau with ties handled by scipy (tau-b); NaN (constant input) counts as
    "no evidence" -> keep the current state.
HF verification itself is unchanged (it is what detects a hidden worst case).

Pre-registered success criteria
-------------------------------
C1  H = 0 : AT-IL-BF vs "IL-BF w/o correction"  -> NOT significant (p_Holm >= 0.05)
C2  H = 8 : AT-IL-BF vs Naive-BF(40), GlobalResolve-BF, Oracle post-hoc -> all p_Holm < 0.05,
            AT-IL-BF better
C3  displacement learning D(x) is kept only if, at H = 8, AT-IL-BF vs
    "AT-IL-BF w/o displacement" is significant (p_Holm < 0.05); otherwise it is removed.

Run:  python step4_adaptive_trust.py --runs 30 --workers 31
(re-uses ref_cache_b2_d5_g250.json from experiment 3: no reference recomputation)
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.linalg import cho_solve
from scipy.stats import kendalltau, mannwhitneyu

from bf_minimax_feasibility import Budget, holm, inner_max, make_eval, m_global_resolve_bf, m_naive_bf
from inloop_experiment import Corrector, oracle_pool, m_inloop
from benchmark2_experiment import Problem2, ref_job

warnings.filterwarnings("ignore")


class AdaptiveCorrector(Corrector):
    def __init__(self, d, use_transfer=True, n_min=8, margin=0.05, K=2, k=3):
        super().__init__(d, use_correction=True, use_transfer=use_transfer, k=k)
        self.n_min, self.margin, self.K = n_min, margin, K
        self.active = False          # start by trusting the LF ranking
        self._streak, self._last = 0, None
        self.log = []                # (n, tau_LF, tau_COR, active)

    def _loo_tau(self):
        """Kendall tau of exact GP leave-one-out predictions of F_HF."""
        gp = self.gp
        L = gp.L_
        Kinv = cho_solve((L, True), np.eye(L.shape[0]))
        a_vec = gp.alpha_.ravel()
        loo_norm = gp.y_train_.ravel() - a_vec / np.diag(Kinv)     # normalized residual scale
        loo_r = loo_norm * gp._y_train_std + gp._y_train_mean
        FL, FH = np.array(self.FLv), np.array(self.FHv)
        pred = self.a * FL + self.b + loo_r
        return kendalltau(pred, FH).statistic

    def add(self, x, FL, FH, yL, yH):
        super().add(x, FL, FH, yL, yH)          # refits a, b and the GP
        n = len(self.Xv)
        if n < self.n_min or self.gp is None:
            self.log.append((n, np.nan, np.nan, self.active))
            return
        t_lf = kendalltau(self.FLv, self.FHv).statistic
        try:
            t_cor = self._loo_tau()
        except Exception:
            t_cor = np.nan
        if np.isnan(t_lf) or np.isnan(t_cor):
            self.log.append((n, t_lf, t_cor, self.active))
            return
        want = bool(t_cor > t_lf + self.margin)
        self._streak = self._streak + 1 if want == self._last else 1
        self._last = want
        if self._streak >= self.K:
            self.active = want
        self.log.append((n, float(t_lf), float(t_cor), self.active))

    def predict(self, X, FL):
        X, FL = np.atleast_2d(X), np.atleast_1d(FL)
        if not self.active or self.gp is None:
            return FL.copy()
        return self.a * FL + self.b + self.gp.predict(X)


def m_at_ilbf(prob, B, ratio, rng, use_transfer=True, use_archive=True,
              pop=20, G=4, m=3, F=0.5, CR=0.9, rho0=0.2):
    """Same loop as IL-BF (inloop_experiment.m_inloop) with the adaptive corrector."""
    bud = Budget(B, ratio)
    evL, evH = make_eval(prob, bud, "lf"), make_eval(prob, bud, "hf")
    d, lim = prob.d, prob.xlim
    C = AdaptiveCorrector(d, use_transfer=use_transfer)
    X = rng.uniform(-lim, lim, (pop, d))
    YL = np.zeros((pop, d)); FLp = np.zeros(pop)
    for i in range(pop):
        YL[i], FLp[i] = inner_max(evL, X[i], rng, d)
    rho, Yarch = rho0, []
    best_x, best_v = None, np.inf
    gen, reserve = 0, 3 * 40
    while bud.used < B - reserve:
        Fp = C.predict(X, FLp)
        for i in range(pop):
            a, b, c = rng.choice([j for j in range(pop) if j != i], 3, replace=False)
            v = np.clip(X[a] + F * (X[b] - X[c]), -lim, lim)
            mask = rng.random(d) < CR; mask[rng.integers(d)] = True
            u = np.where(mask, v, X[i])
            yu, fu = inner_max(evL, u, rng, d, y0=YL[i])
            pu = C.predict(u, fu)[0]
            if pu <= Fp[i]:
                X[i], YL[i], FLp[i], Fp[i] = u, yu, fu, pu
        gen += 1
        if gen % G == 0 or bud.used >= B - reserve:
            order = np.argsort(C.predict(X, FLp))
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
                C.add(x, FLp[i], fH, yL, yH)
                picked += 1
                if fH < best_v:
                    best_x, best_v = x.copy(), fH
    if best_x is None:
        best_x = X[int(np.argmin(FLp))]
    acts = [l[3] for l in C.log if l[0] >= C.n_min]
    bud.extra = {"frac_active": float(np.mean(acts)) if acts else 0.0, "final_active": C.active}
    return best_x, bud


REF = "AT-IL-BF (adaptive, proposed)"
METHODS = {
    "Naive-BF(40)": lambda p, B, r, g: m_naive_bf(p, B, r, g, n_cand=40),
    "GlobalResolve-BF": m_global_resolve_bf,
    "Oracle post-hoc (bound)": oracle_pool,
    "IL-BF w/o correction": lambda p, B, r, g: m_inloop(p, B, r, g, use_correction=False),
    "IL-BF (always correct)": m_inloop,
    "AT-IL-BF w/o displacement": lambda p, B, r, g: m_at_ilbf(p, B, r, g, use_transfer=False),
    REF: m_at_ilbf,
}


def run_one(job):
    H, r, d, budget, ratio, Fref = job
    prob = Problem2(d, H, seed=r, F_ref=Fref)
    out, act = {}, {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        rng = np.random.default_rng(13000 + 1000 * r + mi)
        x, bud = fn(prob, budget, ratio, rng)
        assert bud.used <= budget + 41, (name, bud.used)
        out[name] = float(prob.F_hf_true(x)[0])
        if name.startswith("AT-IL-BF"):
            act[name] = getattr(bud, "extra", {}).get("frac_active", np.nan)
    return out, act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--budget", type=float, default=3000)
    ap.add_argument("--ratio", type=float, default=50)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--H", type=str, default="0,2,4,8")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ref_gens", type=int, default=250)
    ap.add_argument("--out", type=str, default="results_step4.json")
    a = ap.parse_args()
    Hs = [float(t) for t in a.H.split(",")]

    cache_f = f"ref_cache_b2_d{a.d}_g{a.ref_gens}.json"
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    need = [(a.d, H, r, a.ref_gens) for H in Hs for r in range(a.runs) if f"{H}_{r}" not in cache]
    if need:
        t0 = time.time()
        print(f"computing {len(need)} reference optima ...", flush=True)
        with Pool(a.workers) as pl:
            vals = pl.map(ref_job, need)
        for (_, H, r, _g), v in zip(need, vals):
            cache[f"{H}_{r}"] = v
        json.dump(cache, open(cache_f, "w"), indent=1)
        print(f"  done ({time.time() - t0:.0f}s)", flush=True)
    else:
        print(f"reference optima loaded from {cache_f}", flush=True)

    jobs = [(H, r, a.d, a.budget, a.ratio, cache[f"{H}_{r}"]) for H in Hs for r in range(a.runs)]
    t1 = time.time()
    with Pool(a.workers) as pl:
        outs = pl.map(run_one, jobs)
    print(f"methods done ({time.time() - t1:.0f}s)")

    res = {H: {m: [] for m in METHODS} for H in Hs}
    act = {H: {m: [] for m in METHODS if m.startswith("AT-IL-BF")} for H in Hs}
    for (H, r, *_), (o, ac) in zip(jobs, outs):
        best_known = min(cache[f"{H}_{r}"], min(o.values()))
        for k, v in o.items():
            res[H][k].append(v - best_known)
        for k, v in ac.items():
            act[H][k].append(v)

    P = {}
    for H in Hs:
        others = [m for m in METHODS if m != REF]
        p = [mannwhitneyu(res[H][REF], res[H][m], alternative="two-sided").pvalue for m in others]
        padj = dict(zip(others, holm(np.array(p))))
        P[H] = padj
        print(f"\n=== hidden-peak height H = {H} ===")
        print(f"{'method':<32}{'median':>10}{'IQR':>24}{'p_Holm vs AT-IL-BF':>21}")
        for m in METHODS:
            v = np.array(res[H][m]); q1, med, q3 = np.percentile(v, [25, 50, 75])
            s = "" if m == REF else f"{padj[m]:.1e}" + (" (+)" if np.median(res[H][REF]) < med else " (-)")
            print(f"{m:<32}{med:>10.4f}   [{q1:.4f}, {q3:.4f}]{s:>21}")
        fa = np.nanmean(act[H][REF])
        print(f"  correction active (share of decisions, AT-IL-BF): {fa:.2f}")

    # pre-registered criteria
    print("\n=== PRE-REGISTERED CRITERIA ===")
    if 0.0 in P:
        p1 = P[0.0]["IL-BF w/o correction"]
        print(f"C1 (H=0, vs w/o correction not significant): p_Holm = {p1:.3g} -> {'PASS' if p1 >= 0.05 else 'FAIL'}")
    if 8.0 in P:
        med_ref = np.median(res[8.0][REF])
        ok = all(P[8.0][m] < 0.05 and med_ref < np.median(res[8.0][m])
                 for m in ["Naive-BF(40)", "GlobalResolve-BF", "Oracle post-hoc (bound)"])
        ps = ", ".join(f"{m}: {P[8.0][m]:.3g}" for m in ["Naive-BF(40)", "GlobalResolve-BF", "Oracle post-hoc (bound)"])
        print(f"C2 (H=8, better than baselines, all p<0.05): {ps} -> {'PASS' if ok else 'FAIL'}")
        p3 = P[8.0]["AT-IL-BF w/o displacement"]
        better = med_ref < np.median(res[8.0]["AT-IL-BF w/o displacement"])
        keep = p3 < 0.05 and better
        print(f"C3 (H=8, displacement learning significant): p_Holm = {p3:.3g} -> {'KEEP D(x)' if keep else 'REMOVE D(x)'}")
    json.dump({"config": vars(a), "raw": {str(k): v for k, v in res.items()},
               "frac_active": {str(k): v for k, v in act.items()},
               "p_holm": {str(k): v for k, v in P.items()}}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
