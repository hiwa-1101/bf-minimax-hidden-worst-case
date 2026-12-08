"""
LFC diagnostic: does the linear (LF) model hide / displace the worst-case
scenario of the nonlinear (HF) two-area PV-thermal LFC model with GRC + GDB?

Problem:  min_x max_y J_HF(x, y)
  x = (Kp1, Ki1, Kp2, Ki2) PI gains on ACE, box [0,1]^4
  y = multiplicative scaling of (Tg, Tt, Tr, Tp, T12) in [0.5, 1.5]^5
Disturbance: 0.01 pu load step in area 1 + 0.005 pu PV drop (first-order, Tpv) at t=0.

Fidelities (all simulated with the same Euler integrator, dt=0.01, T=60 s):
  HF  : nonlinear (GRC on turbine + GDB backlash on governor), ITAE
  LF  : linear (no GRC, no GDB), ISE            <- PRIMARY pair (as specified)
  LFa : linear, ITAE   (model-only discrepancy) <- decomposition
  LFb : nonlinear, ISE (objective-only)         <- decomposition
Note: linear ISE also has a closed-form Lyapunov solution, so in practice the LF
cost ratio is real; here we simulate it for a like-for-like diagnostic.

PRE-REGISTERED DECISION RULE (fixed before the first full run):
  Evaluated on the "competitive" designs = best 25% of designs by F_HF.
  C1 (inner worst-case misidentification): median over competitive designs of
       u(x) = [F_HF(x) - J_HF(x, y*_LF(x))] / F_HF(x)  >= 0.10
  C2 (consequence for design): outer regret of the LF-minimax design
       r = F_HF(x*_LF) / min_x F_HF(x) - 1  >= 0.10
       OR Kendall tau(F_LF, F_HF) over competitive designs < 0.5
  The rule is applied separately at each GRC level run (10 %/min = 0.0017 pu/s
  is the standard level; 0.005 pu/s is a milder level chosen after a pilot showed
  that at 0.0017 nearly all PI gains give sustained/growing oscillation).
  Verdict: CONFIRMED if C1 and C2; PARTIAL if exactly one; NOT CONFIRMED if neither.
  Additionally reported (not part of the verdict): hidden fraction (HF worst
  scenario lies in the LF's benign half), argmax displacement, corner fraction.
"""
import argparse, json, time
import numpy as np
from multiprocessing import Pool
from scipy.stats import kendalltau

NOM = dict(Tg=0.08, Tt=0.3, Tr=10.0, Kr=0.5, Kps=120.0, Tp=20.0, R=2.4,
           T12=0.0866, Kpv=1.0, Tpv=1.5)
GRC = 0.0017      # pu/s  (10 %/min); overridable with --grc
KP_MAX, KI_MAX = 0.6, 0.3   # x in [0,1]^4 mapped to Kp in [0,KP_MAX], Ki in [0,KI_MAX] (from pilot)
GDB = 0.0005      # pu    (0.05 % backlash width)
DPL, DPV = 0.01, 0.005
DT, TEND = 0.0005, 60.0   # dt=0.01 was numerically unstable (checked: 1e-2 / 2e-3 / 5e-4 / 2.5e-4)
BIG = 1e3


def simulate(X, Y, nonlinear):
    """X: (n,4) gains, Y: (n,5) scalings. Returns ISE, ITAE arrays (n,)."""
    n = X.shape[0]
    Kp1, Ki1, Kp2, Ki2 = (X * np.array([KP_MAX, KI_MAX, KP_MAX, KI_MAX])).T
    Tg = NOM['Tg'] * Y[:, 0]; Tt = NOM['Tt'] * Y[:, 1]; Tr = NOM['Tr'] * Y[:, 2]
    Tp = NOM['Tp'] * Y[:, 3]; T12 = NOM['T12'] * Y[:, 4]
    Kr, Kps, R = NOM['Kr'], NOM['Kps'], NOM['R']
    B = 1.0 / R + 1.0 / Kps
    z = lambda: np.zeros(n)
    xg = [z(), z()]; xb = [z(), z()]; pm = [z(), z()]; pr = [z(), z()]
    df = [z(), z()]; ia = [z(), z()]; ptie = z(); ppv = z()
    ise = z(); itae = z(); dead = np.zeros(n, bool); w1 = z(); w2 = z()
    steps = int(TEND / DT)
    for k in range(steps):
        t = k * DT
        ace = [B * df[0] + ptie, B * df[1] - ptie]
        kp = (Kp1, Kp2); ki = (Ki1, Ki2)
        pt = [None, None]
        new = {}
        for a in range(2):
            pc = -(kp[a] * ace[a] + ki[a] * ia[a])
            ug = pc - df[a] / R
            dxg = (ug - xg[a]) / Tg
            xg_n = xg[a] + DT * dxg
            if nonlinear:   # backlash
                up = xg_n > xb[a] + GDB / 2; dn = xg_n < xb[a] - GDB / 2
                xb_n = np.where(up, xg_n - GDB / 2, np.where(dn, xg_n + GDB / 2, xb[a]))
            else:
                xb_n = xg_n
            dpm = (xb[a] - pm[a]) / Tt
            if nonlinear:
                dpm = np.clip(dpm, -GRC, GRC)
            dpr = (pm[a] - pr[a]) / Tr
            pt[a] = Kr * pm[a] + (1 - Kr) * pr[a]
            new[a] = (xg_n, xb_n, pm[a] + DT * dpm, pr[a] + DT * dpr)
        dppv = (-DPV * NOM['Kpv'] - ppv) / NOM['Tpv']
        d0 = (Kps * (pt[0] + ppv - DPL - ptie) - df[0]) / Tp
        d1 = (Kps * (pt[1] + ptie) - df[1]) / Tp
        dtie = 2 * np.pi * T12 * (df[0] - df[1])
        e2 = df[0] ** 2 + df[1] ** 2 + ptie ** 2
        e1 = np.abs(df[0]) + np.abs(df[1]) + np.abs(ptie)
        ise += DT * e2; itae += DT * t * e1
        if 10 <= t < 20: w1 += DT * e1
        elif t >= TEND - 10: w2 += DT * e1
        for a in range(2):
            ia[a] = ia[a] + DT * ace[a]
            xg[a], xb[a], pm[a], pr[a] = new[a]
        df[0] = df[0] + DT * d0; df[1] = df[1] + DT * d1
        ptie = ptie + DT * dtie; ppv = ppv + DT * dppv
        blow = ~np.isfinite(e2) | (np.abs(df[0]) > 5) | (np.abs(df[1]) > 5)
        if blow.any():
            dead |= blow
            for arr in (df[0], df[1], ptie, xg[0], xg[1], xb[0], xb[1], pm[0],
                        pm[1], pr[0], pr[1], ia[0], ia[1]):
                arr[blow] = 0.0
    ise[dead] = BIG; itae[dead] = BIG * 100
    nondecay = dead | (w2 > 0.5 * w1)   # late-window error not decayed by >=50 %
    return ise, itae, nondecay


def _job(args):
    global GRC
    X, Y, nl, g = args
    GRC = g
    return simulate(X, Y, nl)


def run(n_design, n_rand, workers, seed, chunk=4000, unc=0.5):
    rng = np.random.default_rng(seed)
    Xd = rng.uniform(0, 1, (n_design, 4))
    corners = np.array(np.meshgrid(*[[1 - unc, 1 + unc]] * 5)).reshape(5, -1).T
    Ys = np.vstack([rng.uniform(1 - unc, 1 + unc, (n_rand, 5)), corners, np.ones((1, 5))])
    S = Ys.shape[0]
    XX = np.repeat(Xd, S, 0); YY = np.tile(Ys, (n_design, 1))
    jobs = []
    for nl in (False, True):
        for i in range(0, len(XX), chunk):
            jobs.append((XX[i:i + chunk], YY[i:i + chunk], nl, GRC))
    t0 = time.time()
    with Pool(workers) as p:
        out = p.map(_job, jobs)
    nlin = sum(1 for j in jobs if not j[2])
    lin = [np.concatenate([o[q] for o in out[:nlin]]) for q in (0, 1, 2)]
    non = [np.concatenate([o[q] for o in out[nlin:]]) for q in (0, 1, 2)]
    sh = (n_design, S)
    J = dict(LF=lin[0].reshape(sh), LFa=lin[1].reshape(sh),
             LFb=non[0].reshape(sh), HF=non[1].reshape(sh))
    ND = dict(lin=lin[2].reshape(sh), non=non[2].reshape(sh))
    return Xd, Ys, J, ND, time.time() - t0


def metrics(J_lf, J_hf, Ys, lf_dead_val):
    nd = J_hf.shape[0]
    F_hf = J_hf.max(1); F_lf = J_lf.max(1)
    i_lf = J_lf.argmax(1); i_hf = J_hf.argmax(1)
    u = (F_hf - J_hf[np.arange(nd), i_lf]) / F_hf
    disp = np.abs((Ys[i_lf] - Ys[i_hf])).max(1) / (2 * np.abs(Ys - 1).max())  # fraction of box width
    tau_in = np.array([kendalltau(J_lf[i], J_hf[i])[0] for i in range(nd)])
    # hidden: HF worst scenario lies in the LF-benign half for that design
    rank_lf = J_lf.argsort(1).argsort(1) / (J_lf.shape[1] - 1)
    hidden = rank_lf[np.arange(nd), i_hf] < 0.5
    unc = np.abs(Ys - 1).max()
    corner_hf = np.all(np.isclose(np.abs(Ys[i_hf] - 1), unc), 1)
    stable = F_hf < BIG * 100
    comp = np.argsort(F_hf)[: max(5, nd // 4)]
    x_lf = np.argmin(F_lf)
    regret = F_hf[x_lf] / F_hf.min() - 1
    tau_out = kendalltau(F_lf[comp], F_hf[comp])[0]
    C1 = float(np.median(u[comp])); C2a = float(regret); C2b = float(tau_out)
    c1 = C1 >= 0.10; c2 = (C2a >= 0.10) or (C2b < 0.5)
    verdict = 'CONFIRMED' if (c1 and c2) else ('PARTIAL' if (c1 or c2) else 'NOT CONFIRMED')
    n_lf_tied = int((F_lf >= lf_dead_val * 0.999).sum())
    return dict(
        VALIDITY_designs_with_LF_blowup=n_lf_tied,
        VALIDITY_ok=bool(n_lf_tied < 0.1 * nd and np.isfinite(tau_out)),
        n_design=int(nd), n_stable_HF=int(stable.sum()),
        C1_median_u_comp=C1, C1_pass=bool(c1),
        C2_regret_LFdesign=C2a, C2_tau_outer_comp=C2b, C2_pass=bool(c2),
        verdict=verdict,
        u_comp_q25_q75=[float(np.quantile(u[comp], .25)), float(np.quantile(u[comp], .75))],
        frac_u_ge_10pct_comp=float(np.mean(u[comp] >= 0.10)),
        median_tau_inner_comp=float(np.nanmedian(tau_in[comp])),
        frac_hidden_comp=float(np.mean(hidden[comp])),
        median_displacement_comp=float(np.median(disp[comp])),
        frac_HFworst_corner_comp=float(np.mean(corner_hf[comp])),
        LF_design_rank_in_HF=int((F_hf < F_hf[x_lf]).sum()) + 1,
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--designs', type=int, default=200)
    ap.add_argument('--scen', type=int, default=200)
    ap.add_argument('--workers', type=int, default=31)
    ap.add_argument('--seed', type=int, default=41000)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--grc', type=float, default=0.0017)
    ap.add_argument('--unc', type=float, default=0.5)
    a = ap.parse_args()
    GRC = a.grc
    if a.smoke:
        a.designs, a.scen, a.seed = 12, 30, 990
    Xd, Ys, J, ND, sec = run(a.designs, a.scen, a.workers, a.seed, unc=a.unc)
    res = {'config': vars(a), 'seconds': sec}
    # robust-stability view (descriptive): design is 'robustly decaying' if no scenario is non-decaying
    rs_lin = ~ND['lin'].any(1); rs_non = ~ND['non'].any(1)
    res['stability'] = dict(frac_designs_robust_LF=float(rs_lin.mean()),
                            frac_designs_robust_HF=float(rs_non.mean()),
                            frac_LFrobust_but_HFnot=float((rs_lin & ~rs_non).mean()),
                            frac_scen_nondecay_LF=float(ND['lin'].mean()),
                            frac_scen_nondecay_HF=float(ND['non'].mean()))
    print('== stability (descriptive) ==')
    for k, v in res['stability'].items():
        print(f'  {k:28s} {v}')
    for name, key, dv in (('PRIMARY  LF=linear ISE  vs HF=nonlinear ITAE', 'LF', BIG),
                          ('DECOMP-a LF=linear ITAE vs HF (model only)', 'LFa', BIG * 100),
                          ('DECOMP-b LF=nonlin ISE  vs HF (objective only)', 'LFb', BIG)):
        m = metrics(J[key], J['HF'], Ys, dv); res[key] = m
        print(f'\n== {name} ==')
        for k, v in m.items():
            print(f'  {k:28s} {v}')
    fn = ('lfc_diag_smoke' if a.smoke else 'lfc_diag_results') + f'_grc{a.grc:g}_unc{a.unc:g}.json'
    json.dump(res, open(fn, 'w'), indent=1)
    np.savez_compressed(fn.replace('.json', '.npz'), X=Xd, Y=Ys, ND_lin=ND['lin'], ND_non=ND['non'], **J)
    print(f'\nsaved {fn}  ({sec:.0f}s)')
