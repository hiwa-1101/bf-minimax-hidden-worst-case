"""
COMPARISON WITH WRA-CMA-ES  (protocol registered 2026-11-28 BEFORE any run of this file)

Competitors (wra_cmaes.py; deviations D1-D5 documented there):
  WRA-HF    WRA-CMA-ES using HF evaluations only (10 % of budget reserved for final selection)
  WRA-LF+V  WRA-CMA-ES on LF with 50 % of the budget, then HF verification of the LF history
            (same split as Naive-BF)
Reference methods: AT-IL-BF (exactly the confirmatory configuration), Naive-BF(40).
Budget accounting identical for all methods: HF = 1, LF = 1/50; budget = 3000 (Problem 2, d=5)
and 600*d (suite).  Regret = F_HF(x_returned) - best known (reference DE optimum or the best
value any method reached on that instance).

PART P  (confirmatory) Problem 2, d = 5, H = 8, 100 NEW instances (ids 300-399), seed base 37000.
  P1  AT-IL-BF vs WRA-HF
  P2  AT-IL-BF vs WRA-LF+V
  Wilcoxon signed-rank, paired, TWO-SIDED; Holm over {P1, P2}, alpha = 0.05.
  Each claim accepted iff p_Holm < 0.05 AND median(AT - WRA) < 0.
  If median(AT - WRA) > 0 with p_Holm < 0.05 the result is reported as WRA better.
  H = 0 on the same instances: descriptive only.
PART S  (secondary) BF-MM suite, the 24 E2+E3 configurations, 20 NEW instances per configuration
  (r = 20-39), seed base 43000; per-configuration median regret.
  S1 AT-IL-BF vs WRA-HF, S2 AT-IL-BF vs WRA-LF+V; Wilcoxon over the 24 configurations,
  TWO-SIDED, Holm over {S1, S2}.  Friedman + mean ranks: descriptive.

Run:    python wra_comparison.py --part P --workers 31
        python wra_comparison.py --part S --workers 31
Smoke:  python wra_comparison.py --part P --smoke --n 3 --ref_gens 5
        python wra_comparison.py --part S --smoke --n 1 --ref_gens 3     (instances 900+, NOT confirmatory)
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from bf_minimax_feasibility import holm, m_naive_bf
from benchmark2_experiment import Problem2, ref_job
from step4_adaptive_trust import m_at_ilbf
from bf_suite import SuiteProblem, config_list, instance_seed, reference_optimum_suite
from wra_cmaes import m_wra_hf, m_wra_lfv

warnings.filterwarnings("ignore")

RATIO = 50
METHODS = {
    "Naive-BF(40)": lambda p, B, r, g: m_naive_bf(p, B, r, g, n_cand=40),
    "AT-IL-BF": lambda p, B, r, g: m_at_ilbf(p, B, r, g, use_transfer=False),
    "WRA-HF": m_wra_hf,
    "WRA-LF+V": m_wra_lfv,
}
TESTS = [("AT-IL-BF", "WRA-HF"), ("AT-IL-BF", "WRA-LF+V")]


def cfg_name(c):
    return f"{c[0]}-{c[1]}-d{c[2]}"


def _run_methods(prob, B, seed0):
    out, used = {}, {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        rng = np.random.default_rng(seed0 + mi)
        x, bud = fn(prob, B, RATIO, rng)
        assert bud.used <= B + 41, (name, bud.used)
        out[name] = float(prob.F_hf_true(x)[0])
        used[name] = (float(bud.used), int(bud.n_hf), int(bud.n_lf))
    return out, used


def job_P(j):
    H, r, Fref = j
    prob = Problem2(5, H, seed=r, F_ref=Fref)
    return _run_methods(prob, 3000, 37000 + 1000 * r + (0 if H == 8 else 500))


def job_S(j):
    ci, c, r, Fref = j
    func, err, d = c
    prob = SuiteProblem(func, err, d, instance_seed(ci, r), F_ref=Fref)
    return _run_methods(prob, 600 * d, 43000 + 100_000 * ci + 100 * r)


def ref_S(a):
    return reference_optimum_suite(a)


def rank_biserial(diff):
    d = diff[diff != 0]
    if len(d) == 0:
        return 0.0
    rk = rankdata(np.abs(d))
    return float((rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum())


def boot_ci_median(diff, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    meds = np.median(diff[rng.integers(0, len(diff), (n, len(diff)))], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def table(X, names, title):
    ranks = np.mean([rankdata(X[:, j]) for j in range(X.shape[1])], axis=0)
    print(f"\n=== {title} ({X.shape[1]} units) ===")
    print(f"{'method':<16}{'median':>10}{'IQR':>26}{'mean rank':>11}")
    for i, m in enumerate(names):
        q1, med, q3 = np.percentile(X[i], [25, 50, 75])
        print(f"{m:<16}{med:>10.4f}   [{q1:.4f}, {q3:.4f}]{ranks[i]:>11.2f}")
    try:
        print(f"Friedman p = {friedmanchisquare(*X).pvalue:.3g} (descriptive)")
    except ValueError:
        pass


def family(res, label):
    ps, rows = [], []
    for a, b in TESTS:
        A, Bv = np.asarray(res[a]), np.asarray(res[b])
        diff = A - Bv
        p = wilcoxon(A, Bv, alternative="two-sided").pvalue if np.any(diff != 0) else 1.0
        ps.append(p)
        rows.append((a, b, float(np.median(diff)), boot_ci_median(diff), rank_biserial(-diff),
                     int(np.sum(diff < 0)), int(np.sum(diff > 0)), len(diff)))
    ph = holm(np.array(ps))
    print(f"\n================ {label} ================")
    print("Wilcoxon signed-rank, paired, TWO-SIDED, Holm over the family, alpha = 0.05")
    out = []
    for (a, b, med, (lo, hi), rbc, w, l, n), p, q in zip(rows, ps, ph):
        if q < 0.05 and med < 0:
            v = f"ACCEPTED ({a} better)"
        elif q < 0.05 and med > 0:
            v = f"REVERSED ({b} better)"
        else:
            v = "NOT ACCEPTED"
        print(f"  {a} vs {b}: median diff = {med:.4f}  CI95 [{lo:.4f}, {hi:.4f}]  rbc = {rbc:.3f}  "
              f"better/worse = {w}/{l} of {n}  p = {p:.4g}  p_Holm = {q:.4g}  -> {v}")
        out.append(dict(a=a, b=b, median=med, ci=[lo, hi], rbc=rbc, better=w, worse=l, n=n,
                        p=float(p), p_holm=float(q), verdict=v))
    return out


def part_P(a):
    inst = list(range(900, 900 + a.n)) if a.smoke else list(range(300, 300 + a.n))
    Hs = [0.0, 8.0]
    cache_f = f"ref_cache_b2_d5_g{a.ref_gens}.json"
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    need = [(5, H, r, a.ref_gens) for H in Hs for r in inst if f"{H}_{r}" not in cache]
    if need:
        t0 = time.time(); print(f"computing {len(need)} reference optima ...", flush=True)
        with Pool(a.workers) as pl:
            vals = pl.map(ref_job, need)
        for (_, H, r, _g), v in zip(need, vals):
            cache[f"{H}_{r}"] = v
        json.dump(cache, open(cache_f, "w"), indent=1)
        print(f"  done ({time.time() - t0:.0f}s)", flush=True)
    jobs = [(H, r, cache[f"{H}_{r}"]) for H in Hs for r in inst]
    t1 = time.time()
    with Pool(a.workers) as pl:
        outs = pl.map(job_P, jobs)
    print(f"methods done ({time.time() - t1:.0f}s)", flush=True)
    res, used = {}, {}
    for H in Hs:
        rows = [(j, o) for j, o in zip(jobs, outs) if j[0] == H]
        res[H] = {m: [] for m in METHODS}
        for (h, r, Fref), (o, u) in rows:
            bk = min(Fref, min(o.values()))
            for m in METHODS:
                res[H][m].append(o[m] - bk)
        used[H] = {m: np.mean([u[m][0] for _, (o, u) in rows]) for m in METHODS}
        table(np.array([res[H][m] for m in METHODS]), list(METHODS), f"Problem 2, H = {H}")
        print("mean budget used:", {m: round(v, 1) for m, v in used[H].items()})
    fam = family(res[8.0], "PART P  (confirmatory, H = 8)")
    return dict(regret={str(H): res[H] for H in Hs}, budget_used={str(H): used[H] for H in Hs}, tests=fam)


def part_S(a):
    cfgs = [c for c in config_list() if c[1] in ("E2", "E3")]
    allc = config_list()
    inst = list(range(900, 900 + a.n)) if a.smoke else list(range(20, 20 + a.n))
    cache_f = f"ref_cache_suite_g{a.ref_gens}.json"
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    idx = {c: allc.index(c) for c in cfgs}
    need = [(c, r) for c in cfgs if c[1] == "E3" for r in inst if f"{cfg_name(c)}_{r}" not in cache]
    if need:
        t0 = time.time(); print(f"computing {len(need)} reference optima (E3) ...", flush=True)
        with Pool(a.workers) as pl:
            vals = pl.map(ref_S, [(c[0], c[1], c[2], instance_seed(idx[c], r), a.ref_gens) for c, r in need])
        for (c, r), v in zip(need, vals):
            cache[f"{cfg_name(c)}_{r}"] = v
        json.dump(cache, open(cache_f, "w"), indent=1)
        print(f"  done ({time.time() - t0:.0f}s)", flush=True)
    jobs = [(idx[c], c, r, cache.get(f"{cfg_name(c)}_{r}")) for c in cfgs for r in inst]
    t1 = time.time()
    with Pool(a.workers) as pl:
        outs = pl.map(job_S, jobs)
    print(f"methods done ({time.time() - t1:.0f}s)", flush=True)
    reg = {cfg_name(c): {m: [] for m in METHODS} for c in cfgs}
    for (ci, c, r, Fref), (o, u) in zip(jobs, outs):
        func, err, d = c
        best = min(Fref, min(o.values())) if err == "E3" else SuiteProblem(func, err, d, instance_seed(ci, r)).F_star
        for m in METHODS:
            reg[cfg_name(c)][m].append(max(o[m] - best, 0.0))
    med = {k: {m: float(np.median(v[m])) for m in METHODS} for k, v in reg.items()}
    names = list(med)
    print(f"\n{'configuration':<16}" + "".join(f"{m:>14}" for m in METHODS))
    for k in names:
        print(f"{k:<16}" + "".join(f"{med[k][m]:>14.4f}" for m in METHODS))
    X = np.array([[med[k][m] for k in names] for m in METHODS])
    table(X, list(METHODS), "suite E2+E3, per-configuration medians")
    fam = family({m: [med[k][m] for k in names] for m in METHODS}, "PART S  (secondary, 24 configurations)")
    return dict(regret=reg, medians=med, tests=fam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["P", "S"], required=True)
    ap.add_argument("--workers", type=int, default=31)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--ref_gens", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    reg_n, reg_g = (100, 250) if a.part == "P" else (20, 150)
    a.n = a.n or reg_n
    a.ref_gens = a.ref_gens or reg_g
    print(__doc__.split("Run:")[0], flush=True)
    if a.smoke:
        print("SMOKE TEST on instances 900+: code check only, NOT confirmatory", flush=True)
    elif (a.n, a.ref_gens) != (reg_n, reg_g):
        print("WARNING: settings differ from the registered protocol -> NOT confirmatory", flush=True)
    out = part_P(a) if a.part == "P" else part_S(a)
    fn = f"results_wra_{a.part}{'_smoke' if a.smoke else ''}.json"
    json.dump(out, open(fn, "w"), indent=1, default=float)
    print(f"\nsaved {fn}")


if __name__ == "__main__":
    main()
