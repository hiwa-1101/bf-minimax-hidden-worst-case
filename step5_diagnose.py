"""
Step 5 (diagnostic): is the high run-to-run variance explained by whether the
method EVER FINDS the hidden worst case?

For every run we log every scenario y evaluated on the HF model and record
  found      = some HF-evaluated y lies within 1 peak-width (0.3) of the hidden peak p
  peak_excess = at the RETURNED design, how much the hidden peak raises the true
                worst case above the worst case the LF model can see
and relate both to the regret.

Same instances (reference cache of experiment 3) and the SAME random seeds as
step 4, so the medians must reproduce the step-4 table (built-in check).

Run:  python step5_diagnose.py --runs 30 --workers 31
"""
import argparse
import json
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import mannwhitneyu, fisher_exact

from bf_minimax_feasibility import m_naive_bf
from inloop_experiment import m_inloop
from benchmark2_experiment import Problem2
from step4_adaptive_trust import m_at_ilbf

warnings.filterwarnings("ignore")

# method name -> (function, method index used for the seed in step 4)
METHODS = {
    "Naive-BF(40)": (lambda p, B, r, g: m_naive_bf(p, B, r, g, n_cand=40), 0),
    "IL-BF w/o correction": (lambda p, B, r, g: m_inloop(p, B, r, g, use_correction=False), 3),
    "IL-BF (always correct)": (m_inloop, 4),
    "AT-IL-BF w/o displacement": (lambda p, B, r, g: m_at_ilbf(p, B, r, g, use_transfer=False), 5),
    "AT-IL-BF (with displacement)": (m_at_ilbf, 6),
}


class LoggedProblem(Problem2):
    """Records the closest HF-evaluated scenario to the hidden peak."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.logging, self.min_dist = True, np.inf

    def f_hf(self, X, Y):
        if self.logging:
            d = np.linalg.norm(np.atleast_2d(Y) - self.p, axis=1)
            self.min_dist = min(self.min_dist, float(d.min()))
        return super().f_hf(X, Y)

    def F_hf_true(self, X):
        old, self.logging = self.logging, False
        try:
            return super().F_hf_true(X)
        finally:
            self.logging = old

    def broad_worst(self, x):
        """Worst case WITHOUT the hidden peak (closed form)."""
        x = np.atleast_2d(x)
        y = np.clip(self.s + self.alpha * x / (2 * self.beta), -1, 1)
        return float(self._quad(x, y)[0])


def run_one(job):
    H, r, d, budget, ratio, Fref = job
    out = {}
    for name, (fn, mi) in METHODS.items():
        prob = LoggedProblem(d, H, seed=r, F_ref=Fref)
        rng = np.random.default_rng(13000 + 1000 * r + mi)
        x, bud = fn(prob, budget, ratio, rng)
        prob.logging = False
        F = float(prob.F_hf_true(x)[0])
        out[name] = {"regret": F - Fref,
                     "found": bool(prob.min_dist <= prob.w),
                     "min_dist": prob.min_dist,
                     "peak_excess": F - prob.broad_worst(x)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--budget", type=float, default=3000)
    ap.add_argument("--ratio", type=float, default=50)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--H", type=str, default="4,8")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ref_gens", type=int, default=250)
    ap.add_argument("--out", type=str, default="results_step5_diag.json")
    a = ap.parse_args()
    Hs = [float(t) for t in a.H.split(",")]
    cache = json.load(open(f"ref_cache_b2_d{a.d}_g{a.ref_gens}.json"))
    jobs = [(H, r, a.d, a.budget, a.ratio, cache[f"{H}_{r}"]) for H in Hs for r in range(a.runs)]
    with Pool(a.workers) as pl:
        outs = pl.map(run_one, jobs)

    allres = {}
    for H in Hs:
        rows = [o for (h, *_), o in zip(jobs, outs) if h == H]
        print(f"\n=== H = {H}  ({len(rows)} runs) ===")
        print(f"{'method':<30}{'found %':>9}{'peak excess':>13}"
              f"{'median regret':>15}{'| found':>10}{'| not found':>13}{'p (found vs not)':>18}")
        allres[H] = {}
        for m in METHODS:
            reg = np.array([o[m]["regret"] for o in rows])
            fnd = np.array([o[m]["found"] for o in rows])
            exc = np.array([o[m]["peak_excess"] for o in rows])
            mf = np.median(reg[fnd]) if fnd.any() else np.nan
            mn = np.median(reg[~fnd]) if (~fnd).any() else np.nan
            p = mannwhitneyu(reg[fnd], reg[~fnd]).pvalue if fnd.any() and (~fnd).any() else np.nan
            print(f"{m:<30}{100 * fnd.mean():>8.0f}%{np.median(exc):>13.3f}"
                  f"{np.median(reg):>15.4f}{mf:>10.4f}{mn:>13.4f}{p:>18.3g}")
            allres[H][m] = {"regret": reg.tolist(), "found": fnd.tolist(), "peak_excess": exc.tolist()}
        # pooled over methods: does finding the peak separate good from bad runs?
        reg_all = np.concatenate([allres[H][m]["regret"] for m in METHODS])
        fnd_all = np.concatenate([allres[H][m]["found"] for m in METHODS]).astype(bool)
        good = reg_all <= np.median(reg_all)
        tab = [[int(np.sum(good & fnd_all)), int(np.sum(good & ~fnd_all))],
               [int(np.sum(~good & fnd_all)), int(np.sum(~good & ~fnd_all))]]
        print(f"  pooled: found-rate in the better half of runs = {tab[0][0] / max(1, sum(tab[0])):.0%}, "
              f"in the worse half = {tab[1][0] / max(1, sum(tab[1])):.0%}  (Fisher p = {fisher_exact(tab).pvalue:.2g})")
    print("\nCheck: medians are regret vs the reference optimum only, so they can differ slightly from the\n"
          "step-4 table (which used the best value found by any method); the ORDER should match.")
    json.dump({"config": vars(a), "results": {str(k): v for k, v in allres.items()}}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
