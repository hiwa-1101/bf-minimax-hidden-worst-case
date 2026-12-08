"""
BUDGET-MATCHED EXPERIMENT: can a stronger LF inner solver be combined with the HF share of AT-IL?
Protocol registered 2026-12-03, BEFORE any run of this file (smoke runs excluded).
FOURTH and LAST experiment of the pre-registered sequence. Whatever the outcome, no further
variant is tested for this paper; all four experiments are reported in the order they were run.

Background (inner_solver_experiment.py): AT-IL-CMA-SI tied WRA-LF+V on the suite (12/12, p = 1)
but lost the hidden-peak advantage (49/51, p = 0.92), while AT-IL-BF kept it.
Hypothesis H-BUDGET: SI lost the advantage because its HF verification is triggered after a fixed
number of inner searches; each SI inner search costs up to ~5x more LF budget, so fewer HF
verification rounds fit into the budget. Triggering verification by LF BUDGET instead
(every 48 LF budget units, the LF spend per round of AT-IL-BF and AT-IL-CMA) restores the HF share.

Methods (identical budgets and accounting: HF = 1, LF = 1/50; 600*d on the suite, 3000 on Problem 2)
  AT-IL-BF        DE outer loop, original configuration (reference)
  AT-IL-CMA-SI    as registered in inner_solver_experiment.py
  AT-IL-CMA-SIB   AT-IL-CMA-SI with the budget-matched trigger (lf_units_per_round = 48); nothing else changed
  WRA-LF+V        full-budget bi-fidelity WRA-CMA-ES
  Number of HF evaluations per run is recorded for every method (mechanism check, descriptive).

PART P  (primary)  Problem 2, d = 5, H = 8, 100 NEW instances (ids 800-899), seed base 101000.
  U1 (primary)    AT-IL-CMA-SIB vs WRA-LF+V   paired Wilcoxon, TWO-SIDED, alpha 0.05.
                  Accepted iff p < 0.05 AND median(SIB - WRA) < 0.
PART S  (secondary) BF-MM suite, 24 E2+E3 configurations, 20 NEW instances each (r = 80-99),
        seed base 91000; per-configuration median regret.
  U2 (secondary)  AT-IL-CMA-SIB vs WRA-LF+V   Wilcoxon over the 24 medians, TWO-SIDED.
  U3 (secondary, Part P) AT-IL-CMA-SIB vs AT-IL-CMA-SI  (effect of the trigger), TWO-SIDED.
  Holm over the secondary family {U2, U3}, alpha 0.05.  Everything else is descriptive.

Interpretation fixed in advance:
  U1 accepted and U2 not REVERSED -> the hidden-peak advantage is kept with no detectable suite
                                    deficit (absence of a detected deficit, not proven equivalence).
  U1 accepted and U2 REVERSED     -> the trade-off persists: the suite deficit returns.
  U1 not accepted                 -> H-BUDGET not supported; the trade-off stands as found.

Run order:
  1) python budget_matched_experiment.py --part P --smoke --n 3 --ref_gens 5
  2) python budget_matched_experiment.py --part S --smoke --n 1 --ref_gens 3
  3) python budget_matched_experiment.py --part P --workers 31          (registered run, primary)
  4) python budget_matched_experiment.py --part S --workers 31          (registered run)
  5) python budget_matched_experiment.py --part H                       (final decisions)
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np

from bf_minimax_feasibility import holm
from benchmark2_experiment import Problem2, ref_job
from step4_adaptive_trust import m_at_ilbf
from at_il_cma import m_at_ilcma, inner_max_strong
from bf_suite import SuiteProblem, config_list, instance_seed, reference_optimum_suite
from wra_cmaes import m_wra_lfv
from wra_comparison import cfg_name, table
from cma_outer_experiment import test, show

warnings.filterwarnings("ignore")

RATIO = 50


def _si(p, B, r, g):
    return m_at_ilcma(p, B, r, g, lf_inner=inner_max_strong)


def _sib(p, B, r, g):
    return m_at_ilcma(p, B, r, g, lf_inner=inner_max_strong, lf_units_per_round=48)


METHODS = {
    "AT-IL-BF": lambda p, B, r, g: m_at_ilbf(p, B, r, g, use_transfer=False),
    "AT-IL-CMA-SI": _si,
    "AT-IL-CMA-SIB": _sib,
    "WRA-LF+V": m_wra_lfv,
}


def _run_methods(prob, B, seed0):
    out, used = {}, {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        rng = np.random.default_rng(seed0 + mi)
        x, bud = fn(prob, B, RATIO, rng)
        assert bud.used <= B + 41, (name, bud.used)
        out[name] = float(prob.F_hf_true(x)[0])
        used[name] = (float(bud.used), int(bud.n_hf))
    return out, used


def job_P(j):
    r, Fref = j
    prob = Problem2(5, 8.0, seed=r, F_ref=Fref)
    return _run_methods(prob, 3000, 101000 + 1000 * r)


def job_S(j):
    ci, c, r, Fref = j
    func, err, d = c
    prob = SuiteProblem(func, err, d, instance_seed(ci, r), F_ref=Fref)
    return _run_methods(prob, 600 * d, 91000 + 100_000 * ci + 100 * r)


def ref_S(a):
    return reference_optimum_suite(a)


def part_S(a):
    cfgs = [c for c in config_list() if c[1] in ("E2", "E3")]
    allc = config_list()
    idx = {c: allc.index(c) for c in cfgs}
    inst = list(range(900, 900 + a.n)) if a.smoke else list(range(80, 80 + a.n))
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
    nhf = {m: [] for m in METHODS}
    for (ci, c, r, Fref), (o, u) in zip(jobs, outs):
        func, err, d = c
        best = min(Fref, min(o.values())) if err == "E3" else SuiteProblem(func, err, d, instance_seed(ci, r)).F_star
        for m in METHODS:
            reg[cfg_name(c)][m].append(max(o[m] - best, 0.0))
            used[m].append(u[m][0] / (600 * d))
            nhf[m].append(u[m][1] / (600 * d))
    med = {k: {m: float(np.median(v[m])) for m in METHODS} for k, v in reg.items()}
    names = list(med)
    print(f"\n{'configuration':<16}" + "".join(f"{m:>15}" for m in METHODS))
    for k in names:
        print(f"{k:<16}" + "".join(f"{med[k][m]:>15.4f}" for m in METHODS))
    X = np.array([[med[k][m] for k in names] for m in METHODS])
    table(X, list(METHODS), "suite E2+E3, per-configuration medians")
    print("mean share of budget used:", {m: round(float(np.mean(v)), 3) for m, v in used.items()})
    print("mean HF share of budget (HF evaluations / budget):", {m: round(float(np.mean(v)), 3) for m, v in nhf.items()})
    col = lambda m: [med[k][m] for k in names]
    U2 = test(col("AT-IL-CMA-SIB"), col("WRA-LF+V"), "AT-IL-CMA-SIB", "WRA-LF+V")
    print("\n================ PART S ================")
    print("Wilcoxon signed-rank over the 24 configuration medians, TWO-SIDED")
    show(U2, "U2 (secondary, unadjusted here; Holm with U3 in --part H)", U2["p"])
    t = test(col("AT-IL-CMA-SIB"), col("AT-IL-CMA-SI"), "AT-IL-CMA-SIB", "AT-IL-CMA-SI")
    show(t, "descriptive", t["p"])
    for sub, keep in (("d = 5", lambda k: k.endswith("d5")), ("d = 10", lambda k: k.endswith("d10")),
                      ("E2", lambda k: "-E2-" in k), ("E3", lambda k: "-E3-" in k)):
        ks = [k for k in names if keep(k)]
        w = sum(med[k]["AT-IL-CMA-SIB"] < med[k]["WRA-LF+V"] for k in ks)
        w2 = sum(med[k]["AT-IL-CMA-SIB"] < med[k]["AT-IL-CMA-SI"] for k in ks)
        print(f"  descriptive {sub:<7}: SIB better than WRA-LF+V on {w}/{len(ks)}, "
              f"better than AT-IL-CMA-SI on {w2}/{len(ks)}")
    return dict(regret=reg, medians=med, tests=dict(U2=U2),
                budget_share_mean={m: float(np.mean(v)) for m, v in used.items()},
                hf_share_mean={m: float(np.mean(v)) for m, v in nhf.items()})


def part_P(a):
    inst = list(range(900, 900 + a.n)) if a.smoke else list(range(800, 800 + a.n))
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
    nhf = {m: [] for m in METHODS}
    for (r, Fref), (o, u) in zip(jobs, outs):
        bk = min(Fref, min(o.values()))
        for m in METHODS:
            res[m].append(o[m] - bk)
            nhf[m].append(u[m][1])
    table(np.array([res[m] for m in METHODS]), list(METHODS), "Problem 2, d = 5, H = 8")
    print("mean number of HF evaluations per run:", {m: round(float(np.mean(v)), 1) for m, v in nhf.items()})
    U1 = test(res["AT-IL-CMA-SIB"], res["WRA-LF+V"], "AT-IL-CMA-SIB", "WRA-LF+V")
    U3 = test(res["AT-IL-CMA-SIB"], res["AT-IL-CMA-SI"], "AT-IL-CMA-SIB", "AT-IL-CMA-SI")
    print("\n================ PART P ================")
    show(U1, "U1 (primary, alpha 0.05)", U1["p"])
    show(U3, "U3 (secondary, unadjusted here; Holm with U2 in --part H)", U3["p"])
    for a_, b_ in (("AT-IL-BF", "WRA-LF+V"), ("AT-IL-CMA-SIB", "AT-IL-BF")):
        t = test(res[a_], res[b_], a_, b_)
        show(t, "descriptive", t["p"])
    return dict(regret=res, tests=dict(U1=U1, U3=U3),
                hf_evals_mean={m: float(np.mean(v)) for m, v in nhf.items()})


def part_H(a):
    S = json.load(open("results_bm_S.json"))["tests"]
    P = json.load(open("results_bm_P.json"))["tests"]
    ph = holm(np.array([S["U2"]["p"], P["U3"]["p"]]))
    print("================ FINAL DECISIONS ================")
    show(P["U1"], "U1 (primary, alpha 0.05)", P["U1"]["p"])
    show(S["U2"], "U2 (secondary, Holm)", float(ph[0]))
    show(P["U3"], "U3 (secondary, Holm)", float(ph[1]))
    return dict(U1=P["U1"], U2=S["U2"], U3=P["U3"], holm_secondary=[float(ph[0]), float(ph[1])])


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
        json.dump(out, open("results_bm_final.json", "w"), indent=1, default=float)
        print("\nsaved results_bm_final.json")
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
    fn = f"results_bm_{a.part}{'_smoke' if a.smoke else ''}.json"
    json.dump(out, open(fn, "w"), indent=1, default=float)
    print(f"\nsaved {fn}")


if __name__ == "__main__":
    main()
