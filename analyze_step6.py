"""
Supplementary (EXPLORATORY) analysis of results_step6.json - no re-run needed.
Everything here was NOT pre-registered for step 6 and must be reported as exploratory.

For each H:
  * median, IQR, success rate (regret < 0.1) per method
  * Friedman test across all methods (paired by instance) + mean ranks
  * all pairwise paired comparisons: Wilcoxon signed-rank (regret) and exact McNemar
    (success), Holm-corrected within each H
Run:  python analyze_step6.py results_step6.json
"""
import json
import sys
from itertools import combinations

import numpy as np
from scipy.stats import binomtest, friedmanchisquare, rankdata, wilcoxon

SUCCESS = 0.1


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def mcnemar(a, b):
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    return (1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue), n01, n10


def main(path):
    R = json.load(open(path))["raw"]
    for H in sorted(R, key=float):
        M = list(R[H]); X = np.array([R[H][m] for m in M])          # methods x instances
        n = X.shape[1]
        print(f"\n=== H = {H}  ({n} instances) ===")
        ranks = np.mean([rankdata(X[:, j]) for j in range(n)], axis=0)
        print(f"{'method':<28}{'median':>10}{'IQR':>24}{'success':>10}{'mean rank':>11}")
        for i, m in enumerate(M):
            q1, med, q3 = np.percentile(X[i], [25, 50, 75])
            print(f"{m:<28}{med:>10.4f}   [{q1:.4f}, {q3:.4f}]{100 * np.mean(X[i] < SUCCESS):>9.0f}%{ranks[i]:>11.2f}")
        print(f"Friedman p = {friedmanchisquare(*X).pvalue:.3g}  (lower mean rank = better)")
        pairs = list(combinations(range(len(M)), 2))
        pw = [wilcoxon(X[i], X[j]).pvalue for i, j in pairs]
        pm = [mcnemar(X[i] < SUCCESS, X[j] < SUCCESS) for i, j in pairs]
        pwh, pmh = holm(pw), holm([p[0] for p in pm])
        print(f"{'pair (A vs B)':<58}{'better':>8}{'signed-rank p_Holm':>20}{'McNemar p_Holm':>16}{'A-only/B-only':>15}")
        for k, (i, j) in enumerate(pairs):
            better = M[i] if np.median(X[i] - X[j]) < 0 else M[j]
            short = {"Naive-BF(40)": "Naive", "IL-BF w/o correction": "IL-noCor",
                     "AT-IL-BF (step 4, no D)": "AT", "AA-IL-BF (proposed)": "AA"}.get(better, better[:8])
            print(f"{M[i] + ' vs ' + M[j]:<58}{short:>8}{pwh[k]:>20.3g}{pmh[k]:>16.3g}"
                  f"{str(pm[k][1]) + '/' + str(pm[k][2]):>15}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_step6.json")
