"""
INNER-SOLVER EXPERIMENT: does a stronger LF inner maximisation remove the suite deficit?
Protocol registered 2026-12-03, BEFORE any run of this file (smoke runs excluded).
Third experiment in a pre-registered sequence; the earlier outer-optimiser experiment
(cma_outer_experiment.py) rejected the outer optimiser as the cause of the suite deficit.

Hypothesis H-INNER: WRA-LF+V beats AT-IL on the BF-MM suite because the LF inner
maximisation of AT-IL (inner_max: 30 LF evaluations, a short (1+5)-ES) is too crude, which
makes the outer fitness noisy and limits precision. LF evaluations cost 1/50, so a stronger
inner solver is affordable.

Methods (identical budgets and accounting: HF = 1, LF = 1/50; 600*d on the suite, 3000 on Problem 2)
  AT-IL-BF       DE outer loop, configuration of the confirmatory and WRA studies (reference)
  AT-IL-CMA      CMA-ES outer loop, original inner_max (the registered AT-IL-CMA)
  AT-IL-CMA-SI   AT-IL-CMA with inner_max_strong for the LF inner maximisation only
                 (at most 160 LF evaluations, step-size-adapted (1+6)-ES until sigma < 1e-5);
                 HF verification, archive, trust test, verification frequency unchanged.
                 Settings fixed in at_il_cma.py, not tuned.
  WRA-LF+V       full-budget bi-fidelity WRA-CMA-ES

PART S  (primary)  BF-MM suite, 24 E2+E3 configurations, 20 NEW instances each
        (r = 60-79, never used before), seed base 71000; per-configuration median regret.
  T1 (primary)    AT-IL-CMA-SI vs WRA-LF+V   Wilcoxon signed-rank over the 24 medians, TWO-SIDED, alpha 0.05.
                  Accepted iff p < 0.05 AND median(SI - WRA) < 0; REVERSED if p < 0.05 and median > 0.
  T2 (secondary)  AT-IL-CMA-SI vs AT-IL-CMA  (effect of the inner solver alone), same test.
PART P  (secondary) Problem 2, d = 5, H = 8, 100 NEW instances (ids 700-799), seed base 81000.
  T3 (secondary)  AT-IL-CMA-SI vs WRA-LF+V   paired Wilcoxon over instances, TWO-SIDED.
  Holm over the secondary family {T2, T3}, alpha 0.05.  Everything else is descriptive.

Interpretation fixed in advance:
  T1 accepted                         -> H-INNER supported; AT-IL-CMA-SI is competitive on the suite.
  T1 not accepted, T2 accepted (SI better) -> the inner solver matters but does not close the gap.
  T1 and T2 not accepted              -> H-INNER not supported; reported as rejected.
  T3 tells whether the hidden-peak advantage over WRA-LF+V survives the stronger inner solver.

Run order:
  1) python inner_solver_experiment.py --part S --smoke --n 1 --ref_gens 3
  2) python inner_solver_experiment.py --part P --smoke --n 3 --ref_gens 5
  3) python inner_solver_experiment.py --part S --workers 31          (registered run)
  4) python inner_solver_experiment.py --part P --workers 31          (registered run)
  5) python inner_solver_experiment.py --part H                       (final decisions)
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


METHODS = {
    "AT-IL-BF": lambda p, B, r, g: m_at_ilbf(p, B, r, g, use_transfer=False),
    "AT-IL-CMA": m_at_ilcma,
    "AT-IL-CMA-SI": _si,
    "WRA-LF+V": m_wra_lfv,
}


def _run_methods(prob, B, seed0):
    out, used = {}, {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        rng = np.random.default_rng(seed0 + mi)
        x, bud = fn(prob, B, RATIO, rng)
        assert bud.used <= B + 41, (name, bud.used)
        out[name] = float(prob.F_hf_true(x)[0])
        used[name] = float(bud.used)
    return out, used


def job_P(j):
    r, Fref = j
    prob = Problem2(5, 8.0, seed=r, F_ref=Fref)
    return _run_methods(prob, 3000, 81000 + 1000 * r)


def job_S(j):
    ci, c, r, Fref = j
    func, err, d = c
    prob = SuiteProblem(func, err, d, instance_seed(ci, r), F_ref=Fref)
    return _run_methods(prob, 600 * d, 71000 + 100_000 * ci + 100 * r)


def ref_S(a):
    return reference_optimum_suite(a)


def part_S(a):
    cfgs = [c for c in config_list() if c[1] in ("E2", "E3")]
    allc = config_list()
    idx = {c: allc.index(c) for c in cfgs}
    inst = list(range(900, 900 + a.n)) if a.smoke else list(range(60, 60 + a.n))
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
    for (ci, c, r, Fref), (o, u) in zip(jobs, outs):
        func, err, d = c
        best = min(Fref, min(o.values())) if err == "E3" else SuiteProblem(func, err, d, instance_seed(ci, r)).F_star
        for m in METHODS:
            reg[cfg_name(c)][m].append(max(o[m] - best, 0.0))
            used[m].append(u[m] / (600 * d))
    med = {k: {m: float(np.median(v[m])) for m in METHODS} for k, v in reg.items()}
    names = list(med)
    print(f"\n{'configuration':<16}" + "".join(f"{m:>15}" for m in METHODS))
    for k in names:
        print(f"{k:<16}" + "".join(f"{med[k][m]:>15.4f}" for m in METHODS))
    X = np.array([[med[k][m] for k in names] for m in METHODS])
    table(X, list(METHODS), "suite E2+E3, per-configuration medians")
    print("mean share of budget used:", {m: round(float(np.mean(v)), 3) for m, v in used.items()})
    col = lambda m: [med[k][m] for k in names]
    T1 = test(col("AT-IL-CMA-SI"), col("WRA-LF+V"), "AT-IL-CMA-SI", "WRA-LF+V")
    T2 = test(col("AT-IL-CMA-SI"), col("AT-IL-CMA"), "AT-IL-CMA-SI", "AT-IL-CMA")
    print("\n================ PART S ================")
    print("Wilcoxon signed-rank over the 24 configuration medians, TWO-SIDED")
    show(T1, "T1 (primary, alpha 0.05)", T1["p"])
    show(T2, "T2 (secondary, unadjusted here; Holm with T3 in --part H)", T2["p"])
    for sub, keep in (("d = 5", lambda k: k.endswith("d5")), ("d = 10", lambda k: k.endswith("d10")),
                      ("E2", lambda k: "-E2-" in k), ("E3", lambda k: "-E3-" in k)):
        ks = [k for k in names if keep(k)]
        w = sum(med[k]["AT-IL-CMA-SI"] < med[k]["WRA-LF+V"] for k in ks)
        w2 = sum(med[k]["AT-IL-CMA-SI"] < med[k]["AT-IL-CMA"] for k in ks)
        print(f"  descriptive {sub:<7}: SI better than WRA-LF+V on {w}/{len(ks)}, "
              f"better than AT-IL-CMA on {w2}/{len(ks)}")
    return dict(regret=reg, medians=med, tests=dict(T1=T1, T2=T2),
                budget_share_mean={m: float(np.mean(v)) for m, v in used.items()})


def part_P(a):
    inst = list(range(900, 900 + a.n)) if a.smoke else list(range(700, 700 + a.n))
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
    for (r, Fref), (o, u) in zip(jobs, outs):
        bk = min(Fref, min(o.values()))
        for m in METHODS:
            res[m].append(o[m] - bk)
    table(np.array([res[m] for m in METHODS]), list(METHODS), "Problem 2, d = 5, H = 8")
    T3 = test(res["AT-IL-CMA-SI"], res["WRA-LF+V"], "AT-IL-CMA-SI", "WRA-LF+V")
    print("\n================ PART P ================")
    show(T3, "T3 (secondary, unadjusted here; Holm with T2 in --part H)", T3["p"])
    for other in ("AT-IL-BF", "AT-IL-CMA"):
        t = test(res["AT-IL-CMA-SI"], res[other], "AT-IL-CMA-SI", other)
        show(t, "descriptive", t["p"])
    return dict(regret=res, tests=dict(T3=T3))


def part_H(a):
    S = json.load(open("results_si_S.json"))["tests"]
    P = json.load(open("results_si_P.json"))["tests"]
    ph = holm(np.array([S["T2"]["p"], P["T3"]["p"]]))
    print("================ FINAL DECISIONS ================")
    show(S["T1"], "T1 (primary, alpha 0.05)", S["T1"]["p"])
    show(S["T2"], "T2 (secondary, Holm)", float(ph[0]))
    show(P["T3"], "T3 (secondary, Holm)", float(ph[1]))
    return dict(T1=S["T1"], T2=S["T2"], T3=P["T3"], holm_secondary=[float(ph[0]), float(ph[1])])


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
        json.dump(out, open("results_si_final.json", "w"), indent=1, default=float)
        print("\nsaved results_si_final.json")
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
    fn = f"results_si_{a.part}{'_smoke' if a.smoke else ''}.json"
    json.dump(out, open(fn, "w"), indent=1, default=float)
    print(f"\nsaved {fn}")


if __name__ == "__main__":
    main()
