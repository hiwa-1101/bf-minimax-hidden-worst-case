"""
AT-IL-CMA: AT-IL-BF with a CMA-ES outer loop instead of differential evolution.

Motivation (paper, Section 7.4): on the BF-MM suite WRA-LF+V beat AT-IL-BF, and the most
plausible explanation is the precision of the outer optimiser (CMA-ES in WRA, DE in AT-IL-BF).
This variant changes ONLY the outer search; everything that makes AT-IL-BF in-loop is kept:

  * LF inner maximisation per design: inner_max(...) exactly as in AT-IL-BF
    (warm-started from the worst case of the best design of the previous generation);
  * the CMA-ES ranks designs by the corrected fitness C.predict(x, F_LF);
  * HF verification of m = 3 elites, trust-region inner search, archive probes, adaptive
    trust test: copied unchanged from step4_adaptive_trust.m_at_ilbf (use_transfer=False,
    the configuration used in the confirmatory and WRA comparisons);
  * verification frequency matched to AT-IL-BF: one verification round after every
    80 LF inner searches (DE: population 20 x G = 4 generations = 80);
  * the elites are chosen from all designs LF-evaluated since the last round, plus the
    current CMA-ES mean;
  * same HF reserve (3 x 40) and same output rule (lowest HF-verified worst case).

CMA-ES settings (fixed before any run, not tuned): default population 4 + floor(3 ln d),
random initial mean in the design box, initial step size 0.3 x box width, coordinate std
capped at the box half-width, mirrored box handling, restart with a new random mean when
max std < 1e-9 x box half-width or condition number > 1e14 (archive and corrector are kept).
"""
import numpy as np

from bf_minimax_feasibility import Budget, inner_max, make_eval
from step4_adaptive_trust import AdaptiveCorrector
from wra_cmaes import CMA


def inner_max_strong(ev, x, rng, d, y0=None, n_rand=10, lam=6, max_steps=25, sigma0=0.3,
                     sigma_min=1e-5):
    """Stronger LF inner maximisation (registered 2026-12-03 for inner_solver_experiment.py):
    same random start set as inner_max, then a (1+lambda)-ES with step-size adaptation
    (x1.5 on success, x0.6 on failure) run until the step size falls below sigma_min or
    max_steps generations. At most n_rand + lam * max_steps = 160 LF evaluations
    (inner_max: 30)."""
    Y = rng.uniform(-1, 1, (n_rand, d))
    if y0 is not None:
        Y[0] = y0
    v = ev(x, Y)
    k = int(np.argmax(v))
    yb, fb = Y[k].copy(), v[k]
    sig = sigma0
    for _ in range(max_steps):
        C = np.clip(yb + sig * rng.normal(size=(lam, d)), -1, 1)
        vc = ev(x, C)
        j = int(np.argmax(vc))
        if vc[j] > fb:
            yb, fb = C[j].copy(), vc[j]
            sig = min(sig * 1.5, 1.0)
        else:
            sig *= 0.6
        if sig < sigma_min:
            break
    return yb, fb


def m_at_ilcma(prob, B, ratio, rng, m=3, rho0=0.2, lf_per_round=80, sigma_frac=0.3,
               use_archive=True, lf_inner=None, lf_units_per_round=None):
    """lf_inner=None -> the original inner_max (exactly the registered AT-IL-CMA).
    lf_units_per_round=None -> verify after every lf_per_round LF inner searches (registered
    AT-IL-CMA / AT-IL-CMA-SI). A number -> verify whenever the LF budget spent since the last
    round reaches that many budget units (budget-matched trigger, registered 2026-12-03 for
    budget_matched_experiment.py)."""
    lf_inner = lf_inner or inner_max
    bud = Budget(B, ratio)
    evL, evH = make_eval(prob, bud, "lf"), make_eval(prob, bud, "hf")
    d, lim = prob.d, prob.xlim
    C = AdaptiveCorrector(d, use_transfer=False)

    def new_es():
        return CMA(rng.uniform(-lim, lim, d), sigma_frac * 2 * lim, -lim, lim, rng, max_std=lim)

    es = new_es()
    G = max(1, int(np.ceil(lf_per_round / es.lam)))
    y_warm = None
    poolX, poolY, poolF = [], [], []
    lf_best_x, lf_best_f = None, np.inf
    rho, Yarch = rho0, []
    best_x, best_v = None, np.inf
    gen, reserve, n_restart = 0, 3 * 40, 0
    lf_mark = 0.0

    while bud.used < B - reserve:
        X = es.ask()
        lam = len(X)
        Y = np.zeros((lam, d)); FL = np.zeros(lam)
        for i in range(lam):
            Y[i], FL[i] = lf_inner(evL, X[i], rng, d, y0=y_warm)
        Fp = C.predict(X, FL)
        es.tell(X, Fp)
        k = int(np.argmin(Fp))
        y_warm = Y[k].copy()
        poolX.extend(X); poolY.extend(Y); poolF.extend(FL)
        j = int(np.argmin(FL))
        if FL[j] < lf_best_f:
            lf_best_x, lf_best_f = X[j].copy(), FL[j]
        gen += 1
        if es.stds().max() < 1e-9 * lim or es.cond() > 1e14:
            es = new_es(); n_restart += 1

        lf_units = bud.n_lf / bud.ratio
        if lf_units_per_round is None:
            due = gen % G == 0
        else:
            due = lf_units - lf_mark >= lf_units_per_round
        if due or bud.used >= B - reserve:
            lf_mark = lf_units
            xm = np.clip(es.m, -lim, lim)                       # current CMA-ES mean as a candidate
            ym, fm = lf_inner(evL, xm, rng, d, y0=y_warm)
            poolX.append(xm.copy()); poolY.append(ym); poolF.append(fm)
            PX, PY, PF = np.array(poolX), np.array(poolY), np.array(poolF)
            order = np.argsort(C.predict(PX, PF))
            picked = 0
            # ---- verification: identical to step4_adaptive_trust.m_at_ilbf -------------
            for i in order:
                if picked >= m or bud.left() < 40:
                    break
                if C.Xv and np.min(np.linalg.norm(np.array(C.Xv) - PX[i], axis=1)) < 1e-3:
                    continue
                x, yL = PX[i], PY[i]
                center = np.clip(yL + C.displacement(x), -1, 1)
                probes = [center, yL] + (Yarch[:3] if use_archive else [])
                vp = evH(x, np.array(probes))
                start = probes[int(np.argmax(vp))]
                yH, fH = inner_max(evH, x, rng, d, center=start, rho=rho)
                if vp.max() > fH:
                    yH, fH = probes[int(np.argmax(vp))], vp.max()
                rho = min(rho * 2, 2.0) if np.max(np.abs(yH - start)) > 0.8 * rho else max(rho * 0.8, 0.05)
                Yarch.insert(0, yH.copy()); Yarch = Yarch[:10]
                C.add(x, PF[i], fH, yL, yH)
                picked += 1
                if fH < best_v:
                    best_x, best_v = x.copy(), fH
            poolX, poolY, poolF = [], [], []

    if best_x is None:
        best_x = lf_best_x
    acts = [l[3] for l in C.log if l[0] >= C.n_min]
    bud.extra = {"frac_active": float(np.mean(acts)) if acts else 0.0, "restarts": n_restart,
                 "lambda": int(es.lam), "G": G}
    return best_x, bud
