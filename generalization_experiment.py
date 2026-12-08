"""
GENERALIZATION EXPERIMENT on the BF-MM suite (protocol registered 2026-11-28 BEFORE any run)

Suite: f2, f4, f5, f6, f8, f11 (Miyagi et al., ACM TELO 2023; shifted optimum) x
       LF error E1 (value) / E2 (displaced worst case) / E3 (hidden worst case) x d in {5, 10}
       = 36 configurations, 20 random instances each (ids 0-19).
Budget 600*d HF-equivalent evaluations, LF cost 1/50.

PRIMARY: over the 24 E2+E3 configurations, the per-configuration MEDIAN regret of
         AT-IL-BF is lower than that of Naive-BF(40).
         Wilcoxon signed-rank, paired over configurations (n = 24), TWO-SIDED, alpha = 0.05.
         Accept iff p < 0.05 AND median of (AT - Naive) per-configuration medians < 0.
SECONDARY (two-sided, one Holm family of 4):
  S1 same test on the 12 E1 configurations (control)
  S2 AT-IL-BF vs IL-BF w/o correction on the 24 E2+E3 configurations
  S3 primary test restricted to d = 10 (12 configurations)
  S4 primary test restricted to E2 (12 configurations)
DESCRIPTIVE: per-configuration W/T/L (paired Wilcoxon over 20 instances, Holm over 36),
             Friedman test + mean ranks over the 36 configurations.

Run:   python generalization_experiment.py --workers 31
Smoke: python generalization_experiment.py --smoke --n 2 --ref_gens 5   (instances 900+, NOT confirmatory)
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
from inloop_experiment import m_inloop
from step4_adaptive_trust import m_at_ilbf
from bf_suite import SuiteProblem, config_list, instance_seed, reference_optimum_suite

warnings.filterwarnings("ignore")

RATIO = 50
METHODS = {
    "Naive-BF(40)": lambda p, B, r, g: m_naive_bf(p, B, r, g, n_cand=40),
    "IL-BF w/o correction": lambda p, B, r, g: m_inloop(p, B, r, g, use_correction=False),
    "AT-IL-BF": lambda p, B, r, g: m_at_ilbf(p, B, r, g, use_transfer=False),
}
SHORT = {"Naive-BF(40)": "Naive", "IL-BF w/o correction": "IL-noCor", "AT-IL-BF": "AT"}


def cfg_name(c):
    return f"{c[0]}-{c[1]}-d{c[2]}"


def run_one(job):
    ci, cfg, r, Fref = job
    func, err, d = cfg
    prob = SuiteProblem(func, err, d, instance_seed(ci, r), F_ref=Fref)
    B = 600 * d
    out = {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        rng = np.random.default_rng(31000 + 100_000 * ci + 100 * r + mi)
        x, bud = fn(prob, B, RATIO, rng)
        assert bud.used <= B + 41, (name, bud.used)
        out[name] = float(prob.F_hf_true(x)[0])
    return out


def ref_job(a):
    return reference_optimum_suite(a)


def paired_test(a, b):
    a, b = np.asarray(a), np.asarray(b)
    p = wilcoxon(a, b, alternative="two-sided").pvalue if np.any(a != b) else 1.0
    return float(p), float(np.median(a - b)), int(np.sum(a < b)), int(np.sum(a > b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--ref_gens", type=int, default=150)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=str, default="results_generalization.json")
    a = ap.parse_args()
    cfgs = config_list()
    inst = list(range(900, 900 + a.n)) if a.smoke else list(range(a.n))
    print("PROTOCOL: primary = AT-IL-BF vs Naive-BF(40) on per-configuration median regret over the 24 "
          "E2+E3 configurations,\n          Wilcoxon signed-rank, paired, TWO-SIDED, alpha=0.05; "
          "accept iff p<0.05 and median(AT - Naive) < 0", flush=True)
    if a.smoke:
        print("SMOKE TEST on instances 900+: code check only, NOT confirmatory", flush=True)
    elif a.n != 20 or a.ref_gens != 150:
        print("WARNING: settings differ from the registered protocol -> NOT confirmatory", flush=True)

    cache_f = f"ref_cache_suite_g{a.ref_gens}.json"
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    need = [(ci, c, r) for ci, c in enumerate(cfgs) if c[1] == "E3" for r in inst
            if f"{cfg_name(c)}_{r}" not in cache]
    if need:
        t0 = time.time()
        print(f"computing {len(need)} reference optima (E3) ...", flush=True)
        with Pool(a.workers) as pl:
            vals = pl.map(ref_job, [(c[0], c[1], c[2], instance_seed(ci, r), a.ref_gens) for ci, c, r in need])
        for (ci, c, r), v in zip(need, vals):
            cache[f"{cfg_name(c)}_{r}"] = v
        json.dump(cache, open(cache_f, "w"), indent=1)
        print(f"  done ({time.time() - t0:.0f}s)", flush=True)

    jobs = [(ci, c, r, cache.get(f"{cfg_name(c)}_{r}")) for ci, c in enumerate(cfgs) for r in inst]
    t1 = time.time()
    with Pool(a.workers) as pl:
        outs = pl.map(run_one, jobs)
    print(f"methods done ({time.time() - t1:.0f}s)", flush=True)

    # regrets
    reg = {cfg_name(c): {m: [] for m in METHODS} for c in cfgs}
    for (ci, c, r, Fref), o in zip(jobs, outs):
        func, err, d = c
        if err == "E3":
            best = min(Fref, min(o.values()))
        else:
            best = SuiteProblem(func, err, d, instance_seed(ci, r)).F_star
        for m in METHODS:
            reg[cfg_name(c)][m].append(max(o[m] - best, 0.0))
    med = {k: {m: float(np.median(v[m])) for m in METHODS} for k, v in reg.items()}

    # descriptive table
    names = [cfg_name(c) for c in cfgs]
    wtl_p = []
    for k in names:
        wtl_p.append(paired_test(reg[k]["AT-IL-BF"], reg[k]["Naive-BF(40)"])[0])
    wtl_ph = holm(np.array(wtl_p))
    print(f"\n{'configuration':<16}{'Naive':>10}{'IL-noCor':>10}{'AT':>10}   AT vs Naive (p_Holm over 36)")
    W = T = L = 0
    for k, ph in zip(names, wtl_ph):
        dlt = np.median(np.array(reg[k]["AT-IL-BF"]) - np.array(reg[k]["Naive-BF(40)"]))
        mark = "W" if ph < 0.05 and dlt < 0 else ("L" if ph < 0.05 and dlt > 0 else "T")
        W += mark == "W"; T += mark == "T"; L += mark == "L"
        print(f"{k:<16}{med[k]['Naive-BF(40)']:>10.4f}{med[k]['IL-BF w/o correction']:>10.4f}"
              f"{med[k]['AT-IL-BF']:>10.4f}   {mark}  ({ph:.2g})")
    print(f"W/T/L of AT vs Naive (per configuration, Holm over 36): {W}/{T}/{L}")
    Xm = np.array([[med[k][m] for k in names] for m in METHODS])
    ranks = np.mean([rankdata(Xm[:, j]) for j in range(Xm.shape[1])], axis=0)
    print("Friedman over 36 configurations: p = %.3g;  mean ranks: %s" % (
        friedmanchisquare(*Xm).pvalue, ", ".join(f"{SHORT[m]} {rk:.2f}" for m, rk in zip(METHODS, ranks))))

    # primary
    E23 = [cfg_name(c) for c in cfgs if c[1] in ("E2", "E3")]
    at = [med[k]["AT-IL-BF"] for k in E23]; nv = [med[k]["Naive-BF(40)"] for k in E23]
    p, mdiff, nb, nw = paired_test(at, nv)
    accept = p < 0.05 and mdiff < 0
    print("\n================ PRIMARY (confirmatory) ================")
    print("24 E2+E3 configurations, per-configuration median regret, AT-IL-BF vs Naive-BF(40),")
    print("Wilcoxon signed-rank, paired, TWO-SIDED, alpha=0.05")
    print(f"  median difference (AT - Naive) = {mdiff:.4f};  AT better in {nb}/24, worse in {nw}/24")
    print(f"  p (two-sided) = {p:.4g}")
    print(f"  DECISION: {'ACCEPTED' if accept else 'NOT ACCEPTED'}")

    # secondary
    def subset(pred, A, Bm):
        ks = [cfg_name(c) for c in cfgs if pred(c)]
        return paired_test([med[k][A] for k in ks], [med[k][Bm] for k in ks]) + (len(ks),)
    sec = [("S1 E1 configs: AT vs Naive", subset(lambda c: c[1] == "E1", "AT-IL-BF", "Naive-BF(40)")),
           ("S2 E2+E3: AT vs IL w/o correction", subset(lambda c: c[1] != "E1", "AT-IL-BF", "IL-BF w/o correction")),
           ("S3 E2+E3, d=10: AT vs Naive", subset(lambda c: c[1] != "E1" and c[2] == 10, "AT-IL-BF", "Naive-BF(40)")),
           ("S4 E2 only: AT vs Naive", subset(lambda c: c[1] == "E2", "AT-IL-BF", "Naive-BF(40)"))]
    ph = holm(np.array([s[1][0] for s in sec]))
    print("\n================ SECONDARY (two-sided, Holm over 4) ================")
    for (nm, (p_, md, b_, w_, n_)), pa in zip(sec, ph):
        print(f"  {nm:<38} n={n_:<3} p_raw={p_:<9.3g} p_Holm={pa:<9.3g} median diff {md:+.4f}, first better {b_}/{n_}")
    json.dump({"protocol": "registered 2026-11-28", "config": vars(a), "instances": inst,
               "regret": reg, "median": med,
               "primary": {"p_two_sided": p, "median_diff": mdiff, "at_better": nb, "accepted": bool(accept)},
               "secondary": [{"test": s[0], "p_raw": s[1][0], "p_holm": float(pa), "median_diff": s[1][1]}
                             for s, pa in zip(sec, ph)]}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
