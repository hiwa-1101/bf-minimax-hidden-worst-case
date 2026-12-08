"""
FINAL CONFIRMATORY TEST  (protocol registered on 2026-11-28 BEFORE any run of this file)

PRIMARY HYPOTHESIS (the only confirmatory test, no multiplicity correction)
  On the hidden-peak benchmark with H = 8, the regret of AT-IL-BF (adaptive trust,
  no displacement learning) is LOWER than that of Naive-BF(40).
  Test   : Wilcoxon signed-rank, paired by instance, TWO-SIDED, alpha = 0.05
  Accept : p < 0.05  AND  median paired difference (AT - Naive) < 0
  Effect : median paired difference with 95% bootstrap CI (10,000 resamples)
           + matched-pairs rank-biserial correlation (positive = AT better)
  Data   : 100 NEW instances (ids 200-299, never used before), new algorithm seeds
           (base 23000), budget 3000 HF-equivalent, LF cost 1/50, d = 5.
  Why two-sided: conservative and standard in evolutionary computation; the power
  estimate (~0.96) was computed two-sided. Direction is checked by the sign of the
  median paired difference. No one-sided p-value is reported.

SECONDARY (two-sided, one Holm family of 6, labelled "secondary")
  S1 H=8 AT-IL-BF vs IL-BF w/o correction        (signed-rank)
  S2 H=8 success rate (regret<0.1) AT vs Naive    (exact McNemar)
  S3 H=8 AA-IL-BF (exploratory variant) vs Naive  (signed-rank)
  S4 H=8 AA-IL-BF vs AT-IL-BF                     (signed-rank)
  S5 H=4 AT-IL-BF vs Naive                        (signed-rank)
  S6 H=0 AT-IL-BF vs IL-BF w/o correction         (signed-rank; non-significance is
                                                   NOT claimed as equivalence)
Descriptive: Friedman test + mean ranks per H.

Run:  python confirmatory_final.py --workers 31
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import binomtest, friedmanchisquare, rankdata, wilcoxon

from bf_minimax_feasibility import holm, m_naive_bf
from inloop_experiment import m_inloop
from benchmark2_experiment import Problem2, ref_job
from step4_adaptive_trust import m_at_ilbf
from step6_archive_fitness import m_aa_ilbf

warnings.filterwarnings("ignore")

INSTANCES = list(range(200, 300))
SEED_BASE = 23000
SUCCESS = 0.1
METHODS = {
    "Naive-BF(40)": lambda p, B, r, g: m_naive_bf(p, B, r, g, n_cand=40),
    "IL-BF w/o correction": lambda p, B, r, g: m_inloop(p, B, r, g, use_correction=False),
    "AT-IL-BF": lambda p, B, r, g: m_at_ilbf(p, B, r, g, use_transfer=False),
    "AA-IL-BF (exploratory)": m_aa_ilbf,
}


def run_one(job):
    H, r, d, budget, ratio, Fref = job
    prob = Problem2(d, H, seed=r, F_ref=Fref)
    out = {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        rng = np.random.default_rng(SEED_BASE + 1000 * r + mi)
        x, bud = fn(prob, budget, ratio, rng)
        assert bud.used <= budget + 41, (name, bud.used)
        out[name] = float(prob.F_hf_true(x)[0])
    return out


def rank_biserial(diff):
    """matched-pairs rank-biserial; diff = Naive - AT, positive = AT better."""
    d = diff[diff != 0]
    if len(d) == 0:
        return 0.0
    rk = rankdata(np.abs(d))
    wp, wm = rk[d > 0].sum(), rk[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def boot_ci_median(diff, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    meds = np.median(diff[rng.integers(0, len(diff), (n, len(diff)))], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def mcnemar(a, b):
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    return (1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue), n01, n10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--budget", type=float, default=3000)
    ap.add_argument("--ratio", type=float, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ref_gens", type=int, default=250)
    ap.add_argument("--n", type=int, default=100, help="number of instances (protocol: 100)")
    ap.add_argument("--out", type=str, default="results_confirmatory.json")
    ap.add_argument("--smoke", action="store_true", help="code test on instances 900+ (never confirmatory)")
    a = ap.parse_args()
    inst = list(range(900, 900 + a.n)) if a.smoke else INSTANCES[: a.n]
    Hs = [0.0, 4.0, 8.0]
    print("PROTOCOL: primary = H=8, AT-IL-BF vs Naive-BF(40), Wilcoxon signed-rank, paired, "
          "TWO-SIDED, alpha=0.05,\n          accept iff p<0.05 and median(AT - Naive) < 0;  "
          f"{len(inst)} new instances, seed base {SEED_BASE}", flush=True)
    if a.smoke:
        print("SMOKE TEST on instances 900+: code check only, NOT confirmatory", flush=True)
    elif a.n != 100:
        print(f"WARNING: n = {a.n} differs from the registered protocol (100) -> NOT confirmatory", flush=True)

    cache_f = f"ref_cache_b2_d{a.d}_g{a.ref_gens}.json"
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    need = [(a.d, H, r, a.ref_gens) for H in Hs for r in inst if f"{H}_{r}" not in cache]
    if need:
        t0 = time.time()
        print(f"computing {len(need)} new reference optima ...", flush=True)
        with Pool(a.workers) as pl:
            vals = pl.map(ref_job, need)
        for (_, H, r, _g), v in zip(need, vals):
            cache[f"{H}_{r}"] = v
        json.dump(cache, open(cache_f, "w"), indent=1)
        print(f"  done ({time.time() - t0:.0f}s)", flush=True)

    jobs = [(H, r, a.d, a.budget, a.ratio, cache[f"{H}_{r}"]) for H in Hs for r in inst]
    t1 = time.time()
    with Pool(a.workers) as pl:
        outs = pl.map(run_one, jobs)
    print(f"methods done ({time.time() - t1:.0f}s)")

    res = {}
    for H in Hs:
        rows = [(r, o) for (h, r, *_), o in zip(jobs, outs) if h == H]
        bk = {r: min(cache[f"{H}_{r}"], min(o.values())) for r, o in rows}
        res[H] = {m: np.array([o[m] - bk[r] for r, o in rows]) for m in METHODS}

    # ---------- descriptive ----------
    for H in Hs:
        X = np.array([res[H][m] for m in METHODS])
        ranks = np.mean([rankdata(X[:, j]) for j in range(X.shape[1])], axis=0)
        print(f"\n=== H = {H}  ({X.shape[1]} instances) ===")
        print(f"{'method':<26}{'median':>10}{'IQR':>24}{'success':>10}{'mean rank':>11}")
        for i, m in enumerate(METHODS):
            q1, med, q3 = np.percentile(X[i], [25, 50, 75])
            print(f"{m:<26}{med:>10.4f}   [{q1:.4f}, {q3:.4f}]{100 * np.mean(X[i] < SUCCESS):>9.0f}%{ranks[i]:>11.2f}")
        print(f"Friedman p = {friedmanchisquare(*X).pvalue:.3g} (descriptive)")

    # ---------- primary ----------
    at, nv = res[8.0]["AT-IL-BF"], res[8.0]["Naive-BF(40)"]
    diff = at - nv
    p_prim = wilcoxon(at, nv, alternative="two-sided").pvalue
    med = float(np.median(diff)); lo, hi = boot_ci_median(diff)
    rbc = rank_biserial(nv - at)
    accept = (p_prim < 0.05) and (med < 0)
    print("\n================ PRIMARY (confirmatory) ================")
    print("H=8: AT-IL-BF vs Naive-BF(40), Wilcoxon signed-rank, paired, TWO-SIDED, alpha=0.05")
    print(f"  median paired difference (AT - Naive) = {med:.4f}   95% bootstrap CI [{lo:.4f}, {hi:.4f}]")
    print(f"  AT better on {int(np.sum(diff < 0))}/{len(diff)} instances, ties {int(np.sum(diff == 0))}")
    print(f"  rank-biserial r = {rbc:.3f}  (positive = AT better)")
    print(f"  p (two-sided) = {p_prim:.4g}")
    print(f"  DECISION: {'ACCEPTED' if accept else 'NOT ACCEPTED'}")

    # ---------- secondary ----------
    sec = []
    def sr(H, A, B):
        x, y = res[H][A], res[H][B]
        return wilcoxon(x, y, alternative="two-sided").pvalue, float(np.median(x - y))
    p, m_ = sr(8.0, "AT-IL-BF", "IL-BF w/o correction"); sec.append(("S1 H=8 AT vs IL w/o correction (signed-rank)", p, f"median diff {m_:.4f}"))
    pm, n01, n10 = mcnemar(at < SUCCESS, nv < SUCCESS)
    sec.append(("S2 H=8 success AT vs Naive (McNemar)", pm,
                f"{100 * np.mean(at < SUCCESS):.0f}% vs {100 * np.mean(nv < SUCCESS):.0f}%, AT-only {n01} / Naive-only {n10}"))
    p, m_ = sr(8.0, "AA-IL-BF (exploratory)", "Naive-BF(40)"); sec.append(("S3 H=8 AA vs Naive (signed-rank)", p, f"median diff {m_:.4f}"))
    p, m_ = sr(8.0, "AA-IL-BF (exploratory)", "AT-IL-BF"); sec.append(("S4 H=8 AA vs AT (signed-rank)", p, f"median diff {m_:.4f}"))
    p, m_ = sr(4.0, "AT-IL-BF", "Naive-BF(40)"); sec.append(("S5 H=4 AT vs Naive (signed-rank)", p, f"median diff {m_:.4f}"))
    p, m_ = sr(0.0, "AT-IL-BF", "IL-BF w/o correction"); sec.append(("S6 H=0 AT vs IL w/o correction (signed-rank)", p, f"median diff {m_:.4f}"))
    padj = holm(np.array([s[1] for s in sec]))
    print("\n================ SECONDARY (two-sided, Holm over 6) ================")
    for (name, p, info), pa in zip(sec, padj):
        print(f"  {name:<48} p_raw = {p:<9.3g} p_Holm = {pa:<9.3g} {info}")
    print("  (negative median diff = first method better; S6 non-significance is not a claim of equivalence)")

    json.dump({"protocol": "registered 2026-11-28; primary two-sided Wilcoxon signed-rank H=8 AT vs Naive",
               "config": vars(a), "instances": inst,
               "raw": {str(H): {m: v.tolist() for m, v in res[H].items()} for H in Hs},
               "primary": {"p_two_sided": float(p_prim), "median_diff": med, "ci95": [lo, hi],
                           "rank_biserial": rbc, "accepted": bool(accept)},
               "secondary": [{"test": s[0], "p_raw": float(s[1]), "p_holm": float(pa), "info": s[2]}
                             for s, pa in zip(sec, padj)]}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
