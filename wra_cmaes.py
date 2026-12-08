"""
WRA-CMA-ES (Miyagi, Akimoto et al., ACM TELO 2023; arXiv:2303.16079) re-implemented for the
bi-fidelity minimax comparison.  All evaluations go through Budget/make_eval, so HF and LF
calls are charged exactly as for every other method (HF = 1, LF = 1/ratio).

Faithful to the paper:
  * outer CMA-ES on x, ranking by WRA approximate worst-case values (comparison-based)
  * N_omega = 3 * lambda_x scenario/configuration triples (y_k, omega_k, p_k)
  * warm start: every candidate is evaluated on all N_omega scenarios, starts from its argmax
  * inner CMA-ES on y with lambda_y = 4 + floor(3 ln d_y), c_max = 1, V_min^y = 1e-4, T_min = 10
  * rounds run in parallel over candidates; early stop when Kendall tau(prev, curr) > 0.7
  * post-processing / refresh: p+ = 0.4, p- = 0.05, p_threshold = 0.1
  * outer termination: max coord std < 1e-12 or Cond > 1e14  -> restart (no inheritance),
    final candidates saved to X*, scenarios to Y*;  output argmin_{X*} max_{Y*} f
  * box constraints by mirroring; initial means uniform in the box, initial std = width/4 (x),
    width/2 (y)

Documented deviations (paper leaves them open or uses tools we do not ship):
  D1 standard CMA-ES (Hansen defaults) instead of dd-CMA-ES; the paper disables diagonal
     acceleration in its test-function experiments, so the difference is small.
  D2 one inner "round" = one CMA-ES iteration (lambda_y f-calls) per active candidate.
  D3 Cond_max^y = 1e14 (no value given); on V_min^y the solver is marked terminated (h = True).
  D4 final selection is charged to the budget: a reserve of 10 % of the budget is kept for
     argmin_{X*} max_{Y*} f (WRA-HF).  WRA-LF+V uses its HF half for this step instead.
  D5 lambda_x = 4 + floor(3 ln d) (CMA default; the paper's lambda_x is implied, not stated).
"""
import copy

import numpy as np
from scipy.stats import kendalltau

from bf_minimax_feasibility import Budget, make_eval


def mirror(X, lo, hi):
    z = (np.asarray(X, float) - lo) / (hi - lo)
    z = np.mod(z, 2.0)
    z = np.where(z > 1.0, 2.0 - z, z)
    return lo + z * (hi - lo)


class CMA:
    """Plain (mu/mu_w, lambda)-CMA-ES, minimisation, mirrored box handling."""

    def __init__(self, mean, sigma, lo, hi, rng, lam=None, max_std=None):
        n = len(mean)
        self.n, self.lo, self.hi, self.rng = n, lo, hi, rng
        self.m = np.array(mean, float)
        self.sigma = float(sigma)
        self.sigma0 = float(sigma)
        self.max_std = max_std
        self.lam = lam or 4 + int(3 * np.log(n))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        me = self.mueff
        self.cc = (4 + me / n) / (n + 4 + 2 * me / n)
        self.cs = (me + 2) / (n + me + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + me)
        self.cmu = min(1 - self.c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me))
        self.damps = 1 + 2 * max(0.0, np.sqrt((me - 1) / (n + 1)) - 1) + self.cs
        self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        self.reset_cov()
        self.it = 0

    def reset_cov(self):
        n = self.n
        self.C = np.eye(n); self.B = np.eye(n); self.D = np.ones(n)
        self.pc = np.zeros(n); self.ps = np.zeros(n)
        self.sigma = self.sigma0

    def ask(self):
        Z = self.rng.standard_normal((self.lam, self.n))
        X = self.m + self.sigma * (Z * self.D) @ self.B.T
        return mirror(X, self.lo, self.hi)

    def tell(self, X, f):
        n = self.n
        idx = np.argsort(f)[: self.mu]
        Y = (X[idx] - self.m) / self.sigma
        yw = self.w @ Y
        self.m = self.m + self.sigma * yw
        invsqrtC = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * invsqrtC @ yw
        hs = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * (self.it + 1))) < (1.4 + 2 / (n + 1)) * self.chiN
        self.pc = (1 - self.cc) * self.pc + hs * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        rank_mu = (Y.T * self.w) @ Y
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc)
                  + (1 - hs) * self.cc * (2 - self.cc) * self.C) + self.cmu * rank_mu)
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))
        self.C = (self.C + self.C.T) / 2
        ev, B = np.linalg.eigh(self.C)
        ev = np.maximum(ev, 1e-300)
        self.B, self.D = B, np.sqrt(ev)
        if self.max_std is not None:            # upper bound on coordinate std (box constraint)
            s = self.stds().max()
            if s > self.max_std:
                self.sigma *= self.max_std / s
        self.it += 1

    def stds(self):
        return self.sigma * np.sqrt(np.diag(self.C))

    def cond(self):
        return (self.D.max() / self.D.min()) ** 2


class _Guard:
    """Budget guard: never let a batch exceed the budget (the harness asserts used <= B + 41)."""

    def __init__(self, bud, fid, limit):
        self.bud, self.fid, self.limit = bud, fid, limit
        self.unit = 1.0 if fid == "hf" else 1.0 / bud.ratio

    def ok(self, n):
        return self.bud.used + n * self.unit <= self.limit + 1e-9


def _new_scenario(dy, rng):
    m = rng.uniform(-1, 1, dy)
    cma = CMA(m, 1.0, -1.0, 1.0, rng, max_std=1.0)   # cov (b_y/2)^2 I with b_y = 2
    y = mirror(m + rng.standard_normal(dy), -1.0, 1.0)
    return {"y": y, "omega": cma, "h": False, "p": 1.0}


def wra_minimax(prob, bud, fid, rng, limit, Vmin_x=1e-12, condmax_x=1e14, tau_thr=0.7,
                cmax=1, Vmin_y=1e-4, Tmin=10, condmax_y=1e14, p_plus=0.4, p_minus=0.05, p_thr=0.1):
    """Runs WRA-CMA-ES on fidelity `fid` until `limit` budget units are used.
    Returns (saved candidates X*, their approximate F, final scenario set Y*, history list)."""
    d, xl = prob.d, prob.xlim
    ev = make_eval(prob, bud, fid)
    G = _Guard(bud, fid, limit)
    lam_x = 4 + int(3 * np.log(d))
    N_om = 3 * lam_x
    Xstar, Fstar, history = [], [], []
    Ystar = None
    while True:
        outer = CMA(rng.uniform(-xl, xl, d), 2 * xl / 4, -xl, xl, rng, lam=lam_x, max_std=2 * xl / 4)
        S = [_new_scenario(d, rng) for _ in range(N_om)]
        lastX, lastF, stop_budget = None, None, False
        while True:
            X = outer.ask()
            # ---------- warm start ----------
            if not G.ok(lam_x * N_om):
                stop_budget = True
                break
            Ys = np.array([s["y"] for s in S])
            V = np.array([ev(X[i], Ys) for i in range(lam_x)])          # (lam_x, N_om)
            ks = V.argmax(1)
            F = V[np.arange(lam_x), ks].copy()
            yhat = Ys[ks].copy()
            solv = [copy.deepcopy(S[k]["omega"]) for k in ks]
            for sv in solv:          # deepcopy would clone the RNG -> identical sample streams
                sv.rng = rng
            hflag = [S[k]["h"] for k in ks]
            cnt = np.zeros(lam_x, int)
            # ---------- inner rounds ----------
            while True:
                active = [i for i in range(lam_x) if cnt[i] < cmax and not hflag[i]]
                if not active:
                    break
                Fprev = F.copy()
                for i in active:
                    sv = solv[i]
                    if not G.ok(sv.lam):
                        stop_budget = True
                        break
                    Yc = sv.ask()
                    fv = ev(X[i], Yc)
                    j = int(np.argmax(fv))
                    if fv[j] > F[i]:
                        F[i], yhat[i] = fv[j], Yc[j]
                        cnt[i] += 1
                    sv.tell(Yc, -fv)
                    if sv.it >= Tmin and sv.stds().max() < Vmin_y:
                        hflag[i] = True                                   # D3
                    if sv.cond() > condmax_y:
                        sv.reset_cov(); hflag[i] = True
                if stop_budget:
                    break
                t = kendalltau(Fprev, F)[0]
                if not np.isfinite(t) or t > tau_thr:
                    break
            # ---------- post-processing / refresh ----------
            sel = set(int(k) for k in ks)
            for k in sel:
                who = [i for i in range(lam_x) if ks[i] == k]
                b = max(who, key=lambda i: F[i])
                S[k]["y"], S[k]["omega"], S[k]["h"] = yhat[b].copy(), solv[b], hflag[b]
            for k in range(N_om):
                S[k]["p"] = min(1.0, S[k]["p"] + p_plus) if k in sel else S[k]["p"] - p_minus
                if S[k]["p"] < p_thr:
                    S[k] = _new_scenario(d, rng)
            history.extend(zip(X.copy(), F.copy()))
            lastX, lastF = X.copy(), F.copy()
            if stop_budget:
                break
            outer.tell(X, F)
            if outer.stds().max() < Vmin_x or outer.cond() > condmax_x:
                break
        if lastX is not None:
            Xstar.extend(lastX); Fstar.extend(lastF)
        Ystar = np.array([s["y"] for s in S])
        if stop_budget:
            break
    return np.array(Xstar), np.array(Fstar), Ystar, history


def _select(prob, bud, X, Y, limit):
    """argmin_{x in X} max_{y in Y} f_HF(x, y), over as many candidates (in the given order) as fit."""
    ev = make_eval(prob, bud, "hf")
    G = _Guard(bud, "hf", limit)
    best, bestv = (X[0] if len(X) else None), np.inf
    for x in X:
        if not G.ok(len(Y)):
            break
        v = ev(x, Y).max()
        if v < bestv:
            best, bestv = x, v
    return best


def _unique_order(X, F, tol=1e-6):
    order = np.argsort(F)
    out = []
    for i in order:
        if all(np.max(np.abs(X[i] - u)) > tol for u in out):
            out.append(X[i])
    return out


def m_wra_hf(prob, B, ratio, rng, reserve=0.10):
    """WRA-CMA-ES on HF only; 10 % of the budget reserved for the final argmin_{X*} max_{Y*}."""
    bud = Budget(B, ratio)
    Xs, Fs, Ys, hist = wra_minimax(prob, bud, "hf", rng, limit=(1 - reserve) * B)
    if len(Xs) == 0:                       # budget too small for one generation
        hx = np.array([h[0] for h in hist]) if hist else rng.uniform(-prob.xlim, prob.xlim, (1, prob.d))
        return hx[0], bud
    cand = _unique_order(Xs, Fs)
    return _select(prob, bud, cand, Ys, B), bud


def m_wra_lfv(prob, B, ratio, rng, frac_lf=0.5):
    """Bi-fidelity adaptation (same split as Naive-BF): WRA-CMA-ES on LF with frac_lf of the
    budget, then HF verification: candidates = unique outer-loop history ranked by LF approximate
    worst case, each scored by its HF max over the final LF scenario set Y*; argmin is returned."""
    bud = Budget(B, ratio)
    Xs, Fs, Ys, hist = wra_minimax(prob, bud, "lf", rng, limit=frac_lf * B)
    HX = np.array([h[0] for h in hist]); HF_ = np.array([h[1] for h in hist])
    cand = _unique_order(HX, HF_)
    return _select(prob, bud, cand, Ys, B), bud
