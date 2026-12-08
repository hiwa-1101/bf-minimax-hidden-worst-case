"""Diagnostic: is the bottleneck the HF *selection* step or the LF candidate *pool*?
Oracle selection = pick the candidate with the TRUE lowest F_HF from the LF pool.
If oracle regret ~ method regret, no selection rule (TR or otherwise) can help:
the LF outer search itself is biased and HF must act inside the loop."""
import numpy as np
from multiprocessing import Pool
from bf_minimax_feasibility import Problem, Budget, minimax_de, top_unique

def job(a):
    delta, r = a
    p = Problem(5, delta, seed=r)
    bud = Budget(3000, 50)
    arch = minimax_de(p, bud, "lf", np.random.default_rng(1000 * r + 4), stop_at=1500)
    out = {}
    for n in (40, 10**9):
        c = top_unique(arch, n)
        out[n] = float(min(p.F_hf_true(x)[0] for x, _, _ in c) - p.F_star)
    # LF-optimal design vs HF-optimal design distance (outer bias)
    return out

if __name__ == "__main__":
    for delta in (0.0, 0.5, 1.0):
        with Pool(2) as pl:
            o = pl.map(job, [(delta, r) for r in range(30)])
        for n, lab in ((40, "top-40"), (10**9, "all")):
            v = np.array([d[n] for d in o])
            print(f"delta={delta}: oracle best-in-pool ({lab}) median regret = {np.median(v):.4f}  IQR=[{np.percentile(v,25):.4f}, {np.percentile(v,75):.4f}]")
