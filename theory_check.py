"""
EMPIRICAL CHECK OF THE THEORY (Section 4)  -- protocol registered 2026-11-28 BEFORE any run

Prediction of Theorem 1 / Corollary 1: an LF-scenario method (Naive-BF, WRA-LF+V) behaves as on
the peak-free instance unless one of its HF queries enters the hidden region.  Hence its success
should depend on whether it ever queried HF inside B(p, 2w)  (2w = 0.6: peak > e^-2 H there).

Data: Problem 2, H = 8, 50 NEW instances (ids 400-449), seed base 47000, budget 600*d, LF cost 1/50.
  T1  Naive-BF(40):  entered B(p,2w)  x  success (regret < 0.1)   Fisher exact, two-sided
  T2  WRA-LF+V:      same
      Holm over {T1, T2}.  Supported iff p_Holm < 0.05 and odds ratio > 1 (entering -> success).
      If a method (almost) never enters, the test is uninformative; then the prediction is checked
      descriptively: success rate among non-entering runs should be close to the H=8 failure level.
Descriptive (Remark 1): fraction of runs that enter B(p,2w), d = 5 vs d = 10, for all three
      methods incl. AT-IL-BF (d = 10 runs: entry only, no regret, no reference optimum needed).
Also reported: the same tables with radius w (sensitivity, descriptive).

Run:    python theory_check.py --workers 31
Smoke:  python theory_check.py --smoke --n 3 --ref_gens 5      (instances 900+, NOT confirmatory)
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import fisher_exact

from bf_minimax_feasibility import holm, m_naive_bf
from benchmark2_experiment import Problem2, ref_job
from step4_adaptive_trust import m_at_ilbf
from wra_cmaes import m_wra_lfv

warnings.filterwarnings("ignore")

RATIO, H, SUCCESS = 50, 8.0, 0.1
METHODS = {
    "Naive-BF(40)": lambda p, B, r, g: m_naive_bf(p, B, r, g, n_cand=40),
    "WRA-LF+V": m_wra_lfv,
    "AT-IL-BF": lambda p, B, r, g: m_at_ilbf(p, B, r, g, use_transfer=False),
}
LF_SCENARIO = ["Naive-BF(40)", "WRA-LF+V"]


class LoggedProblem(Problem2):
    """Logs every HF-queried scenario's distance to the hidden peak p (not during F_hf_true)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.logging, self.min_dist, self.n_in_2w, self.n_in_w, self.n_hf = True, np.inf, 0, 0, 0

    def f_hf(self, X, Y):
        if self.logging:
            dist = np.linalg.norm(np.atleast_2d(Y) - self.p, axis=1)
            self.min_dist = min(self.min_dist, float(dist.min()))
            self.n_in_2w += int(np.sum(dist <= 2 * self.w))
            self.n_in_w += int(np.sum(dist <= self.w))
            self.n_hf += len(dist)
        return super().f_hf(X, Y)

    def F_hf_true(self, X):
        old, self.logging = self.logging, False
        try:
            return super().F_hf_true(X)
        finally:
            self.logging = old


def run_one(job):
    d, r, Fref = job
    out = {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        prob = LoggedProblem(d, H, seed=r, F_ref=Fref)
        rng = np.random.default_rng(47000 + 1000 * r + 100 * d + mi)
        B = 600 * d
        x, bud = fn(prob, B, RATIO, rng)
        assert bud.used <= B + 41, (name, bud.used)
        prob.logging = False
        rec = dict(min_dist=prob.min_dist, n_in_2w=prob.n_in_2w, n_in_w=prob.n_in_w, n_hf=prob.n_hf,
                   entered_2w=bool(prob.min_dist <= 2 * prob.w), entered_w=bool(prob.min_dist <= prob.w))
        if d == 5:
            rec["F"] = float(prob.F_hf_true(x)[0])
        out[name] = rec
    return out


def table2x2(ent, suc):
    ent, suc = np.asarray(ent, bool), np.asarray(suc, bool)
    t = [[int(np.sum(ent & suc)), int(np.sum(ent & ~suc))],
         [int(np.sum(~ent & suc)), int(np.sum(~ent & ~suc))]]
    if min(sum(t[0]), sum(t[1])) == 0:
        return t, float("nan"), 1.0
    orr, p = fisher_exact(t, alternative="two-sided")
    return t, float(orr), float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=31)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--ref_gens", type=int, default=250)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    inst = list(range(900, 900 + a.n)) if a.smoke else list(range(400, 400 + a.n))
    print(__doc__.split("Run:")[0], flush=True)
    if a.smoke:
        print("SMOKE TEST on instances 900+: code check only, NOT confirmatory", flush=True)
    elif (a.n, a.ref_gens) != (50, 250):
        print("WARNING: settings differ from the registered protocol -> NOT confirmatory", flush=True)

    cache_f = f"ref_cache_b2_d5_g{a.ref_gens}.json"
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    need = [(5, H, r, a.ref_gens) for r in inst if f"{H}_{r}" not in cache]
    if need:
        t0 = time.time(); print(f"computing {len(need)} reference optima ...", flush=True)
        with Pool(a.workers) as pl:
            vals = pl.map(ref_job, need)
        for (_, _, r, _g), v in zip(need, vals):
            cache[f"{H}_{r}"] = v
        json.dump(cache, open(cache_f, "w"), indent=1)
        print(f"  done ({time.time() - t0:.0f}s)", flush=True)

    jobs = [(5, r, cache[f"{H}_{r}"]) for r in inst] + [(10, r, None) for r in inst]
    t1 = time.time()
    with Pool(a.workers) as pl:
        outs = pl.map(run_one, jobs)
    print(f"methods done ({time.time() - t1:.0f}s)", flush=True)
    o5 = [o for (d, _, _), o in zip(jobs, outs) if d == 5]
    o10 = [o for (d, _, _), o in zip(jobs, outs) if d == 10]

    # success at d = 5
    succ = {}
    for i, r in enumerate(inst):
        best = min(cache[f"{H}_{r}"], min(o5[i][m]["F"] for m in METHODS))
        for m in METHODS:
            succ.setdefault(m, []).append(o5[i][m]["F"] - best < SUCCESS)

    res = {"d5": o5, "d10": o10, "tests": {}, "sensitivity_w": {}}
    print("\n================ T1/T2 (d = 5, radius 2w) ================")
    print("Fisher exact, two-sided, Holm over {T1, T2}; rows: entered / not entered, cols: success / failure")
    ps, rows = [], []
    for m in LF_SCENARIO:
        t, orr, p = table2x2([o[m]["entered_2w"] for o in o5], succ[m])
        ps.append(p); rows.append((m, t, orr))
    for (m, t, orr), p, q in zip(rows, ps, holm(np.array(ps))):
        ok = (q < 0.05) and np.isfinite(orr) and orr > 1
        n_ne = t[1][0] + t[1][1]
        sr_ne = t[1][0] / n_ne if n_ne else float("nan")
        v = "SUPPORTED" if ok else ("UNINFORMATIVE (one row empty)" if not np.isfinite(orr) else "NOT SUPPORTED")
        print(f"  {m:<14} entered: {t[0][0]} succ / {t[0][1]} fail   not entered: {t[1][0]} succ / {t[1][1]} fail"
              f"   OR = {orr:.3g}  p = {p:.4g}  p_Holm = {q:.4g}  -> {v}")
        print(f"  {'':<14} success rate among NON-entering runs = {sr_ne:.2f}")
        res["tests"][m] = dict(table=t, odds_ratio=orr, p=p, p_holm=float(q), verdict=v)

    print("\n---- sensitivity: radius w (descriptive) ----")
    for m in LF_SCENARIO + ["AT-IL-BF"]:
        t, orr, p = table2x2([o[m]["entered_w"] for o in o5], succ[m])
        print(f"  {m:<14} table {t}  OR = {orr:.3g}  p = {p:.4g}")
        res["sensitivity_w"][m] = dict(table=t, odds_ratio=orr, p=p)

    print("\n---- AT-IL-BF at d = 5 (descriptive; Prop. 1: entering is necessary, not sufficient) ----")
    t, orr, p = table2x2([o["AT-IL-BF"]["entered_2w"] for o in o5], succ["AT-IL-BF"])
    print(f"  table {t}  OR = {orr:.3g}  p = {p:.4g}")
    res["AT_d5"] = dict(table=t, odds_ratio=orr, p=p)

    print("\n---- Remark 1: fraction of runs entering B(p,2w), and mean # HF queries inside (descriptive) ----")
    print(f"{'method':<16}{'d=5 entered':>13}{'d=10 entered':>14}{'d=5 #in':>10}{'d=10 #in':>10}{'d=5 HF':>9}{'d=10 HF':>9}")
    res["entry"] = {}
    for m in METHODS:
        e5 = np.mean([o[m]["entered_2w"] for o in o5]); e10 = np.mean([o[m]["entered_2w"] for o in o10])
        n5 = np.mean([o[m]["n_in_2w"] for o in o5]); n10 = np.mean([o[m]["n_in_2w"] for o in o10])
        h5 = np.mean([o[m]["n_hf"] for o in o5]); h10 = np.mean([o[m]["n_hf"] for o in o10])
        print(f"{m:<16}{e5:>13.2f}{e10:>14.2f}{n5:>10.1f}{n10:>10.1f}{h5:>9.0f}{h10:>9.0f}")
        res["entry"][m] = dict(d5=float(e5), d10=float(e10), n_in_d5=float(n5), n_in_d10=float(n10),
                               n_hf_d5=float(h5), n_hf_d10=float(h10))
    res["success_rate_d5"] = {m: float(np.mean(s)) for m, s in succ.items()}
    print("\nsuccess rate (d = 5):", {m: round(v, 2) for m, v in res["success_rate_d5"].items()})

    fn = "results_theory_check" + ("_smoke" if a.smoke else "") + ".json"
    json.dump(res, open(fn, "w"), indent=1, default=float)
    print(f"\nsaved {fn}")


if __name__ == "__main__":
    main()
