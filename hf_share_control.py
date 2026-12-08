"""
HF-SHARE CONTROL: is the advantage of AT-IL over WRA-LF+V on a hidden worst case only a matter
of spending more of the budget on HF?
Protocol registered 2026-12-04, BEFORE any run of this file (smoke runs excluded).

Status: a CONTROL on the BASELINE, added after the pre-registered sequence of follow-up
experiments was closed (budget_matched_experiment.py was announced as its last experiment).
No variant of the proposed method is changed or added here. Reported separately in the paper,
whatever the outcome.

Background: on Problem 2 (instances 800-899) AT-IL-CMA-SIB made about 1,954 HF evaluations per run
and WRA-LF+V about 1,488 (same total budget of 3,000 HF-equivalent units). A reviewer may ask
whether SIB wins only because it spends a larger share of the same budget on HF.
WRA-LF+V spends frac_lf = 0.50 of the budget on LF and the rest on HF verification. Setting
frac_lf = 0.35 gives it about 65% HF, the share of SIB. Nothing else in WRA-LF+V is changed.

Hypothesis H-PLACE: where HF is spent matters, not how much. Corollary 1 of the paper predicts
that more HF evaluations at LF-chosen scenarios cannot reveal a hidden region.

Methods (identical budgets and accounting: HF = 1, LF = 1/50; 3000 on Problem 2)
  AT-IL-CMA-SIB     as registered in budget_matched_experiment.py
  WRA-LF+V          as in all earlier experiments (frac_lf = 0.50)
  WRA-LF+V(HF65)    WRA-LF+V with frac_lf = 0.35 (HF share matched to SIB); value fixed, not tuned
  AT-IL-BF          original method (descriptive only)
  Number of HF evaluations per run is recorded for every method.

Problem 2, d = 5, H = 8, 100 NEW instances (ids 1000-1099, never used before; smoke runs use
900-902), seed base 111000.
  V1 (primary)    AT-IL-CMA-SIB vs WRA-LF+V(HF65)   paired Wilcoxon, TWO-SIDED, alpha 0.05.
                  Accepted iff p < 0.05 AND median(SIB - WRA65) < 0.
                  REVERSED if p < 0.05 and median > 0; otherwise NOT ACCEPTED.
  V2 (secondary)  WRA-LF+V(HF65) vs WRA-LF+V       does more HF help the baseline? TWO-SIDED, alpha 0.05
                  (single secondary test, no adjustment needed).
  Everything else is descriptive.

Interpretation fixed in advance:
  V1 accepted                      -> the advantage is not explained by the HF share: with the same
                                      share, SIB still beats the baseline (H-PLACE supported).
  V1 not accepted, V2 accepted (HF65 better) -> part of the advantage came from the HF share;
                                      the claim of the paper is narrowed accordingly.
  V1 not accepted, V2 not accepted -> inconclusive; reported as such.
  V1 REVERSED                      -> the advantage does not survive a matched HF share.

Run order:
  1) python hf_share_control.py --smoke --n 3 --ref_gens 5        (code check, instances 900+)
  2) python hf_share_control.py --workers 31                      (registered run)
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np

from benchmark2_experiment import Problem2, ref_job
from step4_adaptive_trust import m_at_ilbf
from at_il_cma import m_at_ilcma, inner_max_strong
from wra_cmaes import m_wra_lfv
from wra_comparison import table
from cma_outer_experiment import test, show

warnings.filterwarnings("ignore")

RATIO = 50
FRAC_LF_MATCHED = 0.35


def _sib(p, B, r, g):
    return m_at_ilcma(p, B, r, g, lf_inner=inner_max_strong, lf_units_per_round=48)


def _wra65(p, B, r, g):
    return m_wra_lfv(p, B, r, g, frac_lf=FRAC_LF_MATCHED)


METHODS = {
    "AT-IL-CMA-SIB": _sib,
    "WRA-LF+V": m_wra_lfv,
    "WRA-LF+V(HF65)": _wra65,
    "AT-IL-BF": lambda p, B, r, g: m_at_ilbf(p, B, r, g, use_transfer=False),
}


def job_P(j):
    r, Fref = j
    prob = Problem2(5, 8.0, seed=r, F_ref=Fref)
    seed0 = 111000 + 1000 * r
    out, used = {}, {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        rng = np.random.default_rng(seed0 + mi)
        x, bud = fn(prob, 3000, RATIO, rng)
        assert bud.used <= 3000 + 41, (name, bud.used)
        out[name] = float(prob.F_hf_true(x)[0])
        used[name] = (float(bud.used), int(bud.n_hf))
    return out, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=31)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--ref_gens", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    reg_n, reg_g = 100, 250
    a.n = a.n or reg_n
    a.ref_gens = a.ref_gens or reg_g
    print(__doc__.split("Run order:")[0], flush=True)
    if a.smoke:
        print("SMOKE TEST on instances 900+: code check only, NOT confirmatory", flush=True)
    elif (a.n, a.ref_gens) != (reg_n, reg_g):
        print("WARNING: settings differ from the registered protocol -> NOT confirmatory", flush=True)

    inst = list(range(900, 900 + a.n)) if a.smoke else list(range(1000, 1000 + a.n))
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
    used = {m: [] for m in METHODS}
    for (r, Fref), (o, u) in zip(jobs, outs):
        bk = min(Fref, min(o.values()))
        for m in METHODS:
            res[m].append(o[m] - bk)
            used[m].append(u[m][0] / 3000)
            nhf[m].append(u[m][1])
    table(np.array([res[m] for m in METHODS]), list(METHODS), "Problem 2, d = 5, H = 8")
    print("mean number of HF evaluations per run:", {m: round(float(np.mean(v)), 1) for m, v in nhf.items()})
    print("mean share of budget used:", {m: round(float(np.mean(v)), 3) for m, v in used.items()})

    V1 = test(res["AT-IL-CMA-SIB"], res["WRA-LF+V(HF65)"], "AT-IL-CMA-SIB", "WRA-LF+V(HF65)")
    V2 = test(res["WRA-LF+V(HF65)"], res["WRA-LF+V"], "WRA-LF+V(HF65)", "WRA-LF+V")
    print("\n================ DECISIONS ================")
    show(V1, "V1 (primary, alpha 0.05)", V1["p"])
    show(V2, "V2 (secondary, alpha 0.05)", V2["p"])
    for a_, b_ in (("AT-IL-CMA-SIB", "WRA-LF+V"), ("AT-IL-BF", "WRA-LF+V(HF65)"), ("AT-IL-BF", "WRA-LF+V")):
        t = test(res[a_], res[b_], a_, b_)
        show(t, "descriptive", t["p"])

    out = dict(regret=res, tests=dict(V1=V1, V2=V2),
               hf_evals_mean={m: float(np.mean(v)) for m, v in nhf.items()},
               budget_share_mean={m: float(np.mean(v)) for m, v in used.items()},
               frac_lf_matched=FRAC_LF_MATCHED)
    fn = f"results_hfc_P{'_smoke' if a.smoke else ''}.json"
    json.dump(out, open(fn, "w"), indent=1, default=float)
    print(f"\nsaved {fn}")


if __name__ == "__main__":
    main()
