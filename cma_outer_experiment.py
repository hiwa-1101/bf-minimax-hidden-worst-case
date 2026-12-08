"""
OUTER-OPTIMISER EXPERIMENT: does a CMA-ES outer loop remove the suite deficit of AT-IL-BF?
Protocol registered 2026-12-03, BEFORE any run of this file (smoke and dev runs excluded).

Question (paper, Section 7.4): WRA-LF+V beat AT-IL-BF on the BF-MM suite (18 of 24
configurations). Hypothesis H-CMA: the cause is the DE outer loop, not in-loop verification.

Methods (identical budgets and accounting: HF = 1, LF = 1/50; 600*d on the suite, 3000 on Problem 2)
  Naive-BF(40)   reference
  AT-IL-BF       DE outer loop, exactly the configuration of the confirmatory and WRA studies
  AT-IL-CMA      CMA-ES outer loop, everything else unchanged (at_il_cma.py; settings fixed, not tuned)
  WRA-LF+V       full-budget bi-fidelity WRA-CMA-ES (wra_cmaes.py)

PART S  (primary)  BF-MM suite, the 24 E2+E3 configurations, 20 NEW instances per configuration
        (r = 40-59, never used before), seed base 51000; per-configuration median regret.
  S1 (primary)    AT-IL-CMA vs WRA-LF+V   Wilcoxon signed-rank over the 24 medians, TWO-SIDED, alpha 0.05.
                  Accepted iff p < 0.05 AND median(CMA - WRA) < 0.
                  Reported as REVERSED if p < 0.05 and median > 0; otherwise NOT ACCEPTED.
  S2 (secondary)  AT-IL-CMA vs AT-IL-BF   same test.
PART P  (secondary) Problem 2, d = 5, H = 8, 100 NEW instances (ids 600-699), seed base 61000.
  P1 (secondary)  AT-IL-CMA vs WRA-LF+V   paired Wilcoxon over instances, TWO-SIDED.
  Holm over the secondary family {S2, P1}, alpha 0.05.
Everything else (win counts, d = 5 vs d = 10, E2 vs E3, Friedman ranks) is descriptive.

Interpretation fixed in advance:
  S1 accepted                   -> H-CMA supported: the suite deficit came from the outer optimiser.
  S1 not accepted, S2 accepted  -> CMA-ES helps but does not close the gap to WRA-LF+V.
  S1 and S2 not accepted        -> H-CMA not supported; the explanation is reported as rejected.
  P1 tells whether the hidden-peak advantage survives the change of outer optimiser.

Run order:
  1) python cma_outer_experiment.py --part S --smoke --n 1 --ref_gens 3     (code check, instances 900+)
  2) python cma_outer_experiment.py --part P --smoke --n 3 --ref_gens 5
  3) python cma_outer_experiment.py --part S --workers 31                   (registered run)
  4) python cma_outer_experiment.py --part P --workers 31                   (registered run)
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import wilcoxon

from bf_minimax_feasibility import holm, m_naive_bf
from benchmark2_experiment import Problem2, ref_job
from step4_adaptive_trust import m_at_ilbf
from at_il_cma import m_at_ilcma
from bf_suite import SuiteProblem, config_list, instance_seed, reference_optimum_suite
from wra_cmaes import m_wra_lfv
from wra_comparison import boot_ci_median, cfg_name, rank_biserial, table

warnings.filterwarnings("ignore")

RATIO = 50
METHODS = {
    "Naive-BF(40)": lambda p, B, r, g: m_naive_bf(p, B, r, g, n_cand=40),
    "AT-IL-BF": lambda p, B, r, g: m_at_ilbf(p, B, r, g, use_transfer=False),
    "AT-IL-CMA": m_at_ilcma,
    "WRA-LF+V": m_wra_lfv,
}


def _run_methods(prob, B, seed0):
    out, used, extra = {}, {}, {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        rng = np.random.default_rng(seed0 + mi)
        x, bud = fn(prob, B, RATIO, rng)
        assert bud.used <= B + 41, (name, bud.used)
        out[name] = float(prob.F_hf_true(x)[0])
        used[name] = float(bud.used)
        if name == "AT-IL-CMA":
            extra = getattr(bud, "extra", {})
    return out, used, extra


def job_P(j):
    r, Fref = j
    prob = Problem2(5, 8.0, seed=r, F_ref=Fref)
    return _run_methods(prob, 3000, 61000 + 1000 * r)


def job_S(j):
    ci, c, r, Fref = j
    func, err, d = c
    prob = SuiteProblem(func, err, d, instance_seed(ci, r), F_ref=Fref)
    return _run_methods(prob, 600 * d, 51000 + 100_000 * ci + 100 * r)


def ref_S(a):
    return reference_optimum_suite(a)


def test(A, Bv, a, b):
    A, Bv = np.asarray(A), np.asarray(Bv)
    diff = A - Bv
    p = wilcoxon(A, Bv, alternative="two-sided").pvalue if np.any(diff != 0) else 1.0
    return dict(a=a, b=b, median=float(np.median(diff)), ci=list(boot_ci_median(diff)),
                rbc=rank_biserial(-diff), better=int(np.sum(diff < 0)), worse=int(np.sum(diff > 0)),
                n=len(diff), p=float(p))


def verdict(t, p_used):
    if p_used < 0.05 and t["median"] < 0:
        return f"ACCEPTED ({t['a']} better)"
    if p_used < 0.05 and t["median"] > 0:
        return f"REVERSED ({t['b']} better)"
    return "NOT ACCEPTED"


def show(t, label, p_used):
    t["verdict"] = verdict(t, p_used)
    lo, hi = t["ci"]
    print(f"  {label}: {t['a']} vs {t['b']}: median diff = {t['median']:.4f}  CI95 [{lo:.4f}, {hi:.4f}]  "
          f"rbc = {t['rbc']:.3f}  better/worse = {t['better']}/{t['worse']} of {t['n']}  "
          f"p = {t['p']:.4g}  (decision p = {p_used:.4g})  -> {t['verdict']}")


def part_S(a):
    cfgs = [c for c in config_list() if c[1] in ("E2", "E3")]
    allc = config_list()
    idx = {c: allc.index(c) for c in cfgs}
    inst = list(range(900, 900 + a.n)) if a.smoke else list(range(40, 40 + a.n))
    cache_f = f"ref_cache_suite_g{a.ref_gens}.json"
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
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
    used = {m: [] for m in METHODS}
    restarts = []
    for (ci, c, r, Fref), (o, u, ex) in zip(jobs, outs):
        func, err, d = c
        best = min(Fref, min(o.values())) if err == "E3" else SuiteProblem(func, err, d, instance_seed(ci, r)).F_star
        for m in METHODS:
            reg[cfg_name(c)][m].append(max(o[m] - best, 0.0))
            used[m].append(u[m] / (600 * d))
        restarts.append(ex.get("restarts", 0))
    med = {k: {m: float(np.median(v[m])) for m in METHODS} for k, v in reg.items()}
    names = list(med)
    print(f"\n{'configuration':<16}" + "".join(f"{m:>14}" for m in METHODS))
    for k in names:
        print(f"{k:<16}" + "".join(f"{med[k][m]:>14.4f}" for m in METHODS))
    X = np.array([[med[k][m] for k in names] for m in METHODS])
    table(X, list(METHODS), "suite E2+E3, per-configuration medians")
    print("mean share of budget used:", {m: round(float(np.mean(v)), 3) for m, v in used.items()})
    print(f"AT-IL-CMA restarts per run: mean {np.mean(restarts):.2f}")
    col = lambda m: [med[k][m] for k in names]
    S1 = test(col("AT-IL-CMA"), col("WRA-LF+V"), "AT-IL-CMA", "WRA-LF+V")
    S2 = test(col("AT-IL-CMA"), col("AT-IL-BF"), "AT-IL-CMA", "AT-IL-BF")
    print("\n================ PART S ================")
    print("Wilcoxon signed-rank over the 24 configuration medians, TWO-SIDED")
    show(S1, "S1 (primary, alpha 0.05)", S1["p"])
    show(S2, "S2 (secondary, unadjusted here; Holm with P1 in --part H)", S2["p"])
    for sub, keep in (("d = 5", lambda k: k.endswith("d5")), ("d = 10", lambda k: k.endswith("d10")),
                      ("E2", lambda k: "-E2-" in k), ("E3", lambda k: "-E3-" in k)):
        ks = [k for k in names if keep(k)]
        w = sum(med[k]["AT-IL-CMA"] < med[k]["WRA-LF+V"] for k in ks)
        w2 = sum(med[k]["AT-IL-CMA"] < med[k]["AT-IL-BF"] for k in ks)
        print(f"  descriptive {sub:<7}: AT-IL-CMA better than WRA-LF+V on {w}/{len(ks)}, "
              f"better than AT-IL-BF on {w2}/{len(ks)}")
    return dict(regret=reg, medians=med, tests=dict(S1=S1, S2=S2), budget_share=used, restarts=restarts)


def part_P(a):
    inst = list(range(900, 900 + a.n)) if a.smoke else list(range(600, 600 + a.n))
    cache_f = f"ref_cache_b2_d5_g{a.ref_gens}.json"
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    need = [(5, 8.0, r, a.ref_gens) for r in inst if f"8.0_{r}" not in cache]
    if need:
        t0 = time.time(); print(f"computing {len(need)} reference optima ...", flush=True)
        with Pool(a.workers) as pl:
            vals = pl.map(ref_job, need)
        for (_, H, r, _g), v in zip(need, vals):
            cache[f"{H}_{r}"] = v
        json.dump(cache, open(cache_f, "w"), indent=1)
        print(f"  done ({time.time() - t0:.0f}s)", flush=True)
    jobs = [(r, cache[f"8.0_{r}"]) for r in inst]
    t1 = time.time()
    with Pool(a.workers) as pl:
        outs = pl.map(job_P, jobs)
    print(f"methods done ({time.time() - t1:.0f}s)", flush=True)
    res = {m: [] for m in METHODS}
    for (r, Fref), (o, u, ex) in zip(jobs, outs):
        bk = min(Fref, min(o.values()))
        for m in METHODS:
            res[m].append(o[m] - bk)
    table(np.array([res[m] for m in METHODS]), list(METHODS), "Problem 2, d = 5, H = 8")
    P1 = test(res["AT-IL-CMA"], res["WRA-LF+V"], "AT-IL-CMA", "WRA-LF+V")
    print("\n================ PART P ================")
    show(P1, "P1 (secondary, unadjusted here; Holm with S2 in --part H)", P1["p"])
    d_bf = test(res["AT-IL-CMA"], res["AT-IL-BF"], "AT-IL-CMA", "AT-IL-BF")
    show(d_bf, "descriptive", d_bf["p"])
    return dict(regret=res, tests=dict(P1=P1, CMA_vs_BF_descriptive=d_bf))


def part_H(a):
    """Holm over the secondary family {S2, P1}, read from the two saved result files."""
    S = json.load(open("results_cma_S.json"))["tests"]
    P = json.load(open("results_cma_P.json"))["tests"]
    ph = holm(np.array([S["S2"]["p"], P["P1"]["p"]]))
    print("================ FINAL DECISIONS ================")
    show(S["S1"], "S1 (primary, alpha 0.05)", S["S1"]["p"])
    show(S["S2"], "S2 (secondary, Holm)", float(ph[0]))
    show(P["P1"], "P1 (secondary, Holm)", float(ph[1]))
    return dict(S1=S["S1"], S2=S["S2"], P1=P["P1"], holm_secondary=[float(ph[0]), float(ph[1])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["S", "P", "H"], required=True)
    ap.add_argument("--workers", type=int, default=31)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--ref_gens", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.part == "H":
        out = part_H(a)
        json.dump(out, open("results_cma_final.json", "w"), indent=1, default=float)
        print("\nsaved results_cma_final.json")
        return
    reg_n, reg_g = (20, 150) if a.part == "S" else (100, 250)
    a.n = a.n or reg_n
    a.ref_gens = a.ref_gens or reg_g
    print(__doc__.split("Run order:")[0], flush=True)
    if a.smoke:
        print("SMOKE TEST on instances 900+: code check only, NOT confirmatory", flush=True)
    elif (a.n, a.ref_gens) != (reg_n, reg_g):
        print("WARNING: settings differ from the registered protocol -> NOT confirmatory", flush=True)
    out = part_S(a) if a.part == "S" else part_P(a)
    fn = f"results_cma_{a.part}{'_smoke' if a.smoke else ''}.json"
    json.dump(out, open(fn, "w"), indent=1, default=float)
    print(f"\nsaved {fn}")


if __name__ == "__main__":
    main()
