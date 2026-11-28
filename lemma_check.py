"""
DIRECT CHECK OF LEMMA 1  (protocol registered 2026-11-28 BEFORE any run; designed after T1/T2 of
theory_check.py were not supported -> reported as a separate, later protocol)

Lemma 1: with the same seed, a method whose HF queries on the peak-free instance (H = 0) never
enter the hidden region returns EXACTLY the same design on the instance with the peak (H = 8).

To make the lemma exact, the main test uses a compact-support variant of Problem 2 ("Problem 2c"):
  peak(x, y) = h(x) * (1 - ||y-p||^2 / R^2)^3  for ||y-p|| < R,  0 otherwise,  R = 0.9 (= 3w)
(identical LF, identical HF outside B(p, R); bitwise equal there).

Data: d = 5, 50 NEW instances (ids 500-549), seed base 53000, budget 3000, LF cost 1/50.
Methods: Naive-BF(40), WRA-LF+V, AT-IL-BF (confirmatory configuration).
For each (method, instance): run H = 0 (log whether any HF query enters B(p, R)), then H = 8 with
the same seed; identical := x_hat(H=0) == x_hat(H=8) bitwise.

PRIMARY (deterministic prediction): among runs that do NOT enter B(p, R) at H = 0, the
  identical fraction is exactly 1.0, for every method.  Confirmed iff this holds for all methods
  with >= 5 non-entering runs; a single non-identical non-entering run falsifies the operational
  claim (and is reported with its instance id).
DESCRIPTIVE: identical fraction among entering runs; peak excess F_8(x_hat) - F_0(x_hat) for
  non-entering runs (how much the unseen peak costs); the same identity check on the original
  Gaussian Problem 2 with radius 3w (approximate prediction only).

Run:    python lemma_check.py --workers 31
Smoke:  python lemma_check.py --smoke --n 3          (instances 900+, NOT confirmatory)
"""
import argparse
import json
import time
import warnings
from multiprocessing import Pool

import numpy as np

from bf_minimax_feasibility import m_naive_bf
from benchmark2_experiment import Problem2
from step4_adaptive_trust import m_at_ilbf
from wra_cmaes import m_wra_lfv

warnings.filterwarnings("ignore")

RATIO, BUDGET, D, R = 50, 3000, 5, 0.9
METHODS = {
    "Naive-BF(40)": lambda p, B, r, g: m_naive_bf(p, B, r, g, n_cand=40),
    "WRA-LF+V": m_wra_lfv,
    "AT-IL-BF": lambda p, B, r, g: m_at_ilbf(p, B, r, g, use_transfer=False),
}


class _Log:
    def _init_log(self):
        self.logging, self.min_dist = True, np.inf

    def _log(self, Y):
        if self.logging:
            self.min_dist = min(self.min_dist, float(np.linalg.norm(np.atleast_2d(Y) - self.p, axis=1).min()))

    def F_hf_true(self, X):
        old, self.logging = self.logging, False
        try:
            return super().F_hf_true(X)
        finally:
            self.logging = old


class GaussLogged(_Log, Problem2):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self._init_log()

    def f_hf(self, X, Y):
        self._log(Y)
        return super().f_hf(X, Y)


class CompactLogged(_Log, Problem2):
    """Problem 2c: compact-support peak; exactly equal to the H = 0 model outside B(p, R)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self._init_log()

    def f_hf(self, X, Y):
        X, Y = np.atleast_2d(X), np.atleast_2d(Y)
        self._log(Y)
        t2 = np.sum((Y - self.p) ** 2, axis=-1) / R ** 2
        psi = np.where(t2 < 1.0, (1.0 - np.minimum(t2, 1.0)) ** 3, 0.0)
        return self._quad(X, Y) + self.h(X) * psi


def run_one(job):
    r, variant = job
    cls, rad = (CompactLogged, R) if variant == "compact" else (GaussLogged, 3 * 0.3)
    out = {}
    for mi, (name, fn) in enumerate(METHODS.items()):
        seed = 53000 + 1000 * r + mi
        p0 = cls(D, 0.0, seed=r)
        x0, b0 = fn(p0, BUDGET, RATIO, np.random.default_rng(seed))
        p8 = cls(D, 8.0, seed=r)
        x8, b8 = fn(p8, BUDGET, RATIO, np.random.default_rng(seed))
        assert b0.used <= BUDGET + 41 and b8.used <= BUDGET + 41
        x0, x8 = np.asarray(x0, float), np.asarray(x8, float)
        rec = dict(entered=bool(p0.min_dist < rad), min_dist_H0=p0.min_dist,
                   identical=bool(np.array_equal(x0, x8)), max_abs_dx=float(np.max(np.abs(x0 - x8))))
        p8.logging = False
        F8 = float(p8.F_hf_true(x8)[0])
        F0_at_x8 = float(cls(D, 0.0, seed=r).F_hf_true(x8)[0])
        rec.update(F8=F8, peak_excess=F8 - F0_at_x8)
        out[name] = rec
    return out


def summarize(rows, label):
    print(f"\n---- {label} ----")
    print(f"{'method':<16}{'non-entering':>13}{'identical':>11}{'entering':>10}{'identical':>11}"
          f"{'median peak excess (non-ent.)':>32}")
    res = {}
    for m in METHODS:
        ne = [(r, o[m]) for r, o in rows if not o[m]["entered"]]
        en = [(r, o[m]) for r, o in rows if o[m]["entered"]]
        idn = sum(v["identical"] for _, v in ne); ide = sum(v["identical"] for _, v in en)
        pe = np.median([v["peak_excess"] for _, v in ne]) if ne else float("nan")
        print(f"{m:<16}{len(ne):>13}{idn:>11}{len(en):>10}{ide:>11}{pe:>32.4f}")
        bad = [r for r, v in ne if not v["identical"]]
        if bad:
            print(f"    NON-IDENTICAL non-entering runs at instances {bad}")
        res[m] = dict(n_nonentering=len(ne), identical_nonentering=int(idn), n_entering=len(en),
                      identical_entering=int(ide), median_peak_excess_nonentering=float(pe), violations=bad)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=31)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    inst = list(range(900, 900 + a.n)) if a.smoke else list(range(500, 500 + a.n))
    print(__doc__.split("Run:")[0], flush=True)
    if a.smoke:
        print("SMOKE TEST on instances 900+: code check only, NOT confirmatory", flush=True)
    elif a.n != 50:
        print("WARNING: n differs from the registered protocol -> NOT confirmatory", flush=True)
    jobs = [(r, v) for v in ("compact", "gauss") for r in inst]
    t0 = time.time()
    with Pool(a.workers) as pl:
        outs = pl.map(run_one, jobs)
    print(f"done ({time.time() - t0:.0f}s)", flush=True)
    comp = [(r, o) for (r, v), o in zip(jobs, outs) if v == "compact"]
    gaus = [(r, o) for (r, v), o in zip(jobs, outs) if v == "gauss"]

    res = {"compact": summarize(comp, "PRIMARY: Problem 2c (compact peak, R = 0.9)"),
           "gauss": summarize(gaus, "DESCRIPTIVE: original Gaussian Problem 2, radius 3w (approximate)")}
    informative = [m for m, v in res["compact"].items() if v["n_nonentering"] >= 5]
    viol = any(res["compact"][m]["violations"] for m in METHODS)
    if viol:
        verdict = "FALSIFIED (non-identical non-entering run found)"
    elif not informative:
        verdict = "UNINFORMATIVE (no method has >= 5 non-entering runs)"
    elif len(informative) == len(METHODS):
        verdict = "CONFIRMED (identical in every non-entering run, all methods informative)"
    else:
        verdict = f"CONFIRMED where informative ({informative}); others have < 5 non-entering runs"
    print(f"\nPRIMARY verdict: {verdict}")
    res["verdict"] = verdict
    res["raw"] = {"compact": comp, "gauss": gaus}
    fn = "results_lemma_check" + ("_smoke" if a.smoke else "") + ".json"
    json.dump(res, open(fn, "w"), indent=1, default=float)
    print(f"saved {fn}")


if __name__ == "__main__":
    main()
