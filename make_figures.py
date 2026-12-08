"""
Publication figures from the result files, prepared for the Arabian Journal for Science
and Engineering (Springer): sans-serif lettering (Arial/Helvetica), no captions or titles
inside the images, no transparency (so EPS output keeps every colour), fonts embedded.

Output, for every figure:
  figures/<name>.pdf / .png (600 dpi)     -- repository copies
  figures/journal/Fig<k>.eps / .pdf / .tif   -- files to upload to the journal (Fig1 ... Fig8, ESM_1)

Needs, in the working directory:
  results_wra_P.json, results_wra_S.json, results_theory_check.json, results_lemma_check.json

Writes to figures/:
  fig_concept              -- Figure 1, schematic of a hidden worst case (no data needed)
  fig_method               -- Figure 3, one cycle of AT-IL-BF (no data needed)
  fig_evidence             -- Figure 4, evidence chain with verdicts (no data needed)
  fig_regret_distribution  -- HF regret per method, Problem 2, H = 0 and H = 8 (box plots)
  fig_suite_relative       -- AT-IL-BF vs WRA-LF+V per suite configuration (Figure 5)
  fig_entry_dimension      -- share of runs entering the hidden region, d = 5 vs 10 (Figure 2)
  fig_lemma                -- Lemma 1 check: identical designs among non-entering runs
  fig_followup             -- Figure 7, the three follow-up experiments against WRA-LF+V
  fig_control              -- Figure 8, HF-share control on Problem 2 (results_hfc_P.json)

Run:  python make_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

os.makedirs("figures", exist_ok=True)
os.makedirs("figures/journal", exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "dejavusans",
                     "pdf.fonttype": 42, "ps.fonttype": 42,      # embed TrueType fonts
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
GREY, BLUE, GREEN, RED = "#9a9a9a", "#2b6cb0", "#3a9a5b", "#c0504d"
ORDER = ["Naive-BF(40)", "AT-IL-BF", "WRA-LF+V", "WRA-HF"]


# Journal numbering, in the order the figures are cited in the paper
JOURNAL_NAME = {"fig_concept": "Fig1", "fig_entry_dimension": "Fig2", "fig_method": "Fig3",
             "fig_evidence": "Fig4", "fig_regret_distribution": "Fig5", "fig_suite_relative": "Fig6",
             "fig_followup": "Fig7", "fig_control": "Fig8", "fig_lemma": "ESM_1"}


def tint(colour, a):
    """Opaque colour equal to `colour` drawn with alpha `a` on white (EPS has no transparency)."""
    from matplotlib.colors import to_rgb
    return tuple(1 - (1 - c) * a for c in to_rgb(colour))


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf")
    fig.savefig(f"figures/{name}.png", dpi=600)
    j = JOURNAL_NAME[name]
    fig.savefig(f"figures/journal/{j}.eps")
    fig.savefig(f"figures/journal/{j}.pdf")
    fig.savefig(f"figures/journal/{j}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"wrote figures/{name}.pdf/.png and figures/journal/{j}.eps/.pdf/.tif")


def fig_regret_distribution():
    P = json.load(open("results_wra_P.json"))["regret"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=False)
    for ax, H in zip(axes, ["0.0", "8.0"]):
        data = [np.asarray(P[H][m]) for m in ORDER]
        bp = ax.boxplot(data, vert=False, whis=(10, 90), showfliers=False, patch_artist=True,
                        medianprops={"color": "black"})
        for patch, m in zip(bp["boxes"], ORDER):
            patch.set_facecolor(BLUE if m == "AT-IL-BF" else "#e6e6e6")
            patch.set_edgecolor("black")
        ax.set_yticks(range(1, len(ORDER) + 1))
        ax.set_yticklabels(ORDER if H == "0.0" else [])
        ax.set_xlabel("HF regret")
        ax.set_title(("(a) H = 0, no hidden peak" if H == "0.0" else "(b) H = 8, hidden peak"),
                     loc="left", fontsize=9)
        for i, d in enumerate(data, start=1):
            ax.text(np.median(d), i + 0.32, f"{np.median(d):.2f}", ha="center", fontsize=7)
    # Explanatory note lives in the paper's figure caption, not in the image,
    # so it cannot collide with the x-axis labels.
    fig.tight_layout()
    save(fig, "fig_regret_distribution")


def fig_suite_relative():
    S = json.load(open("results_wra_S.json"))["medians"]
    names = list(S)
    def _rel(a, b):
        m = max(a, b)
        return (a - b) / m if m > 0 else float("nan")
    rel = [_rel(S[k]["AT-IL-BF"], S[k]["WRA-LF+V"]) for k in names]
    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    y = np.arange(len(names))[::-1]
    for yi, k, r in zip(y, names, rel):
        if "E3-d5" in k:
            ax.axhspan(yi - 0.5, yi + 0.5, color="#efefef", zorder=0)
        if not np.isfinite(r) or abs(r) < 0.02:
            # both medians zero (r undefined) or a near-tie: no visible bar, so say so
            ax.text(0.03, yi, "tie" if not np.isfinite(r) or r == 0 else f"{r:+.3f}",
                    va="center", fontsize=7, color="#555555")
            if not np.isfinite(r):
                continue
        ax.barh(yi, r, color=tint(GREEN, 0.7) if r < 0 else tint(RED, 0.7), height=0.7)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("(AT - WRA) / max(AT, WRA) of median HF regret\n← AT-IL-BF better      WRA-LF+V better →")
    # win count and shading key go in the caption (journal: no titles inside figures)
    save(fig, "fig_suite_relative")


def fig_entry_dimension():
    T = json.load(open("results_theory_check.json"))["entry"]
    methods = ["AT-IL-BF", "Naive-BF(40)", "WRA-LF+V"]
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    y = np.arange(len(methods))[::-1]
    ax.barh(y + 0.18, [T[m]["d5"] for m in methods], height=0.34, color=BLUE, label="d = 5")
    ax.barh(y - 0.18, [T[m]["d10"] for m in methods], height=0.34, color=tint(BLUE, 0.35), label="d = 10")
    for yi, m in zip(y, methods):
        ax.text(T[m]["d5"] + 0.01, yi + 0.18, f"{T[m]['d5']:.0%}", va="center", fontsize=7)
        ax.text(T[m]["d10"] + 0.01, yi - 0.18, f"{T[m]['d10']:.0%}", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("share of runs with an HF query inside B(p, 2w)")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_entry_dimension")


def fig_lemma():
    L = json.load(open("results_lemma_check.json"))["compact"]
    methods = ["Naive-BF(40)", "WRA-LF+V", "AT-IL-BF"]
    fig, ax = plt.subplots(figsize=(4.6, 2.2))
    y = np.arange(len(methods))[::-1]
    for yi, m in zip(y, methods):
        n_ne, id_ne = L[m]["n_nonentering"], L[m]["identical_nonentering"]
        n_en, id_en = L[m]["n_entering"], L[m]["identical_entering"]
        ax.barh(yi + 0.18, id_ne / n_ne if n_ne else 0, height=0.34, color=GREY)
        ax.barh(yi - 0.18, id_en / n_en if n_en else 0, height=0.34, color=tint(BLUE, 0.6))
        ax.text(1.01, yi + 0.18, f"{id_ne}/{n_ne} never entered", va="center", fontsize=7)
        ax.text(1.01, yi - 0.18, f"{id_en}/{n_en} entered", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("share of runs returning the identical design with and without the peak")
    save(fig, "fig_lemma")


# --------------------------------------------------------------------------------------------
# Diagrams (no data needed): Figure 1 concept, Figure 3 method, Figure 4 evidence chain
# --------------------------------------------------------------------------------------------
from matplotlib.patches import FancyBboxPatch  # noqa: E402


def _box(ax, cx, cy, w, h, title, lines, accent=False, fs=7.5):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#dbe7f5" if accent else "white", ec=BLUE if accent else "#555555",
                                lw=1.6 if accent else 0.9))
    ax.text(cx, cy + h * 0.22, title, ha="center", va="center", fontsize=fs + 0.5, fontweight="bold")
    for k, line in enumerate(lines):
        ax.text(cx, cy - h * 0.08 - k * h * 0.24, line, ha="center", va="center", fontsize=fs - 0.5)


def _arrow(ax, xy_from, xy_to, label=None, label_xy=None, ha="left"):
    ax.annotate("", xy=xy_to, xytext=xy_from, arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.9,
                                                              shrinkA=0, shrinkB=0))
    if label:
        ax.text(*label_xy, label, fontsize=7, color="#555555", ha=ha, va="center")


def fig_concept():
    y = np.linspace(0, 1, 600)
    hump = 1 - 2.2 * (y - 0.45) ** 2
    spike = 0.6 * np.exp(-((y - 0.8) / 0.025) ** 2)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, title in zip(axes, ["(a) What the LF model sees", "(b) What the HF model contains"]):
        ax.plot(y, hump, color=GREY, lw=1.6)
        ax.axvline(0.45, color=BLUE, lw=0.9, ls="--")
        ax.plot(0.45, 1.0, "o", color=BLUE, ms=5)
        ax.set_title(title, fontsize=9, loc="left", fontweight="bold")
        ax.set_xlabel("scenario y (one fixed design x)")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].text(0.48, 1.06, "LF worst case", fontsize=8)
    axes[1].plot(y, hump + spike, color=RED, lw=1.6)
    axes[1].plot(y, hump, color=GREY, lw=1.6)
    peak = int(np.argmax(hump + spike))
    axes[1].plot(y[peak], (hump + spike)[peak], "o", color=RED, ms=5)
    axes[1].text(0.42, 1.06, "HF checked here", fontsize=8, ha="right")
    axes[1].text(y[peak] + 0.03, (hump + spike)[peak], "true worst case,\nnever queried", fontsize=8, va="center")
    axes[0].set_ylim(0.3, 1.45)
    save(fig, "fig_concept")


def fig_method():
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    W, H, c1, c2, c3, rA, rB = 3.9, 1.3, 2.1, 6.6, 11.1, 4.6, 1.6
    _box(ax, c1, rA, W, H, "Outer search (DE)", ["population of 20 designs", "minimises corrected fitness"])
    _box(ax, c2, rA, W, H, "LF inner maximisation", ["worst case per design, cost 1/50", "10 random starts + short (1+5)-ES"])
    _box(ax, c3, rA, W, H, "Corrected fitness", ["a·F_LF + b, plus a GP residual", "only while the test trusts it"])
    _box(ax, c1, rB, W, H, "HF verification", ["probe LF worst case + 3 archived,", "then trust-region search"],
         accent=True)
    _box(ax, c2, rB, W, H, "Shared archive", ["last 10 HF-verified worst cases,", "probed for every later elite"])
    _box(ax, c3, rB, W, H, "Adaptive trust test", ["LOO Kendall τ: correction vs LF", "margin 0.05, n ≥ 8, hysteresis 2"])
    _arrow(ax, (c1 + W / 2, rA), (c2 - W / 2, rA))
    _arrow(ax, (c2 + W / 2, rA), (c3 - W / 2, rA))
    ax.plot([c3, c3, c1], [rA + H / 2, 5.95, 5.95], color="#555555", lw=0.9)
    _arrow(ax, (c1, 5.95), (c1, rA + H / 2))
    ax.text(c2, 6.12, "next generation", fontsize=7, color="#555555", ha="center")
    _arrow(ax, (c1, rA - H / 2), (c1, rB + H / 2), "every 4 generations:\n3 elite designs", (c1 + 0.12, 3.1))
    ax.text(6.6, 0.35, "Output: the design with the lowest HF-verified worst case", ha="center", fontsize=8.5)
    _arrow(ax, (c1 + W / 2, rB + 0.2), (c2 - W / 2, rB + 0.2))
    _arrow(ax, (c2 - W / 2, rB - 0.2), (c1 + W / 2, rB - 0.2))
    _arrow(ax, (c2 + W / 2, rB), (c3 - W / 2, rB))
    _arrow(ax, (c3, rB + H / 2), (c3, rA - H / 2), "correction on / off", (c3 + 0.12, 3.1))
    save(fig, "fig_method")


def fig_evidence():
    rows = [
        ("Development (exploratory)", "Three exploratory experiments and steps 4-6, development instances only", "shaped the method", GREY),
        ("Confirmatory: AT-IL-BF vs Naive-BF", "Problem 2, H = 8, d = 5; 100 new instances (200-299)", "accepted, p = 4.3e-5", GREEN),
        ("Generalisation: BF-MM suite", "24 E2 + E3 configurations, d = 5 and 10", "not accepted, p = 0.97", RED),
        ("WRA-CMA-ES, hidden worst case", "Problem 2, H = 8, d = 5; 100 new instances (300-399)", "accepted, p_Holm = 4.8e-4", GREEN),
        ("WRA-CMA-ES, suite", "24 configurations, 20 new instances each (20-39)", "reversed, p_Holm = 0.030", RED),
        ("Theory: entering predicts success", "Problem 2, H = 8; 50 new instances (400-449)", "not supported, p_Holm = 1.0", "#d9a400"),
        ("Theory: Lemma 1, bitwise test", "Problem 2c; 50 new instances (500-549)", "confirmed, 32 of 32 identical", GREEN),
        ("Application diagnostic: LFC", "Two-area PV-thermal with GRC and GDB, 200 designs", "partial: a different LF error", "#d9a400"),
        ("Follow-up 1: CMA-ES outer loop", "suite r = 40-59; Problem 2, 100 new instances (600-699)", "suite deficit remains", RED),
        ("Follow-up 2: precise LF inner search", "suite r = 60-79; Problem 2, 100 new instances (700-799)", "suite even, advantage lost", "#d9a400"),
        ("Follow-up 3: HF share restored", "suite r = 80-99; Problem 2, 100 new instances (800-899)", "accepted, p = 0.013", GREEN),
        ("Control: baseline with matched HF share", "Problem 2, 100 new instances (1000-1099)", "inconclusive, p = 0.89", "#d9a400"),
    ]
    n = len(rows)
    fig, ax = plt.subplots(figsize=(7.0, 0.52 * n + 0.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.6, n)
    ax.axis("off")
    ax.plot([0.25, 0.25], [0.5, n - 0.5], color="#888888", lw=0.9)
    for i, (name, detail, verdict, col) in enumerate(rows):
        yc = n - 1 - i + 0.5
        ax.plot(0.25, yc, "o", color="#888888", ms=4)
        ax.add_patch(FancyBboxPatch((0.55, yc - 0.38), 7.3, 0.76, boxstyle="round,pad=0.0,rounding_size=0.1",
                                    fc="white", ec="#888888", lw=0.8))
        ax.text(0.75, yc + 0.13, name, fontsize=8, fontweight="bold", va="center")
        ax.text(0.75, yc - 0.18, detail, fontsize=6.8, color="#555555", va="center")
        ax.add_patch(FancyBboxPatch((8.2, yc - 0.25), 3.6, 0.5, boxstyle="round,pad=0.0,rounding_size=0.25",
                                    fc=tint(col, 0.18), ec=col, lw=0.9))
        ax.text(10.0, yc, verdict, fontsize=7.5, ha="center", va="center")
    ax.text(0.0, -0.35, "Green: supports a claim. Red: goes against a claim. Amber: mixed or not supported. "
            "Grey: exploratory.", fontsize=6.8, color="#555555")
    save(fig, "fig_evidence")


def fig_followup():
    """Figure 7: the three follow-up experiments side by side, read from their result files."""
    def rec(path, key, holm_index=None, holm_key="holm_secondary", p_key=None):
        d = json.load(open(path))
        t = d[key] if isinstance(d.get(key), dict) else next(x for x in d["tests"] if x["b"] == "WRA-LF+V")
        p = t["p"]
        if holm_index is not None:
            p = d[holm_key][holm_index]
        if p_key:
            p = t[p_key]
        return t["better"], t["worse"], p, t["verdict"]

    rows = [  # label, Problem 2 record, suite record
        ("AT-IL-BF\n(original, DE)", rec("results_wra_P.json", None, p_key="p_holm"),
         rec("results_wra_S.json", None, p_key="p_holm")),
        ("AT-IL-CMA\n(follow-up 1)", rec("results_cma_final.json", "P1", 1), rec("results_cma_final.json", "S1")),
        ("AT-IL-CMA-SI\n(follow-up 2)", rec("results_si_final.json", "T3", 1), rec("results_si_final.json", "T1")),
        ("AT-IL-CMA-SIB\n(follow-up 3)", rec("results_bm_final.json", "U1"), rec("results_bm_final.json", "U2")),
    ]
    share = json.load(open("results_bm_S.json"))["hf_share_mean"]
    hf = [share.get("AT-IL-BF"), None, share.get("AT-IL-CMA-SI"), share.get("AT-IL-CMA-SIB")]

    def colour(verdict):
        return GREEN if verdict.startswith("ACCEPTED") else RED if verdict.startswith("REVERSED") else GREY

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    ypos = np.arange(len(rows))[::-1]
    for ax, k, title in zip(axes, (1, 2), ("(a) Problem 2, hidden worst case (H = 8, d = 5)",
                                          "(b) BF-MM suite, 24 E2 + E3 configurations")):
        for y, row in zip(ypos, rows):
            b, w, p, v = row[k]
            frac = 100 * b / (b + w)
            col = colour(v)
            ax.barh(y, frac, height=0.55, color=tint(col, 0.55), edgecolor=col, lw=0.9)
            ax.text(frac + 1.5, y, f"{b}/{b + w}, p = {p:#.2g}", va="center", fontsize=7,
                    bbox=dict(fc="white", ec="none", pad=0.6))
        ax.axvline(50, color="#555555", lw=0.8, ls="--", zorder=0)
        ax.set_xlim(0, 100)
        ax.set_xlabel("share won against WRA-LF+V (%)")
        ax.set_title(title, fontsize=8.5, loc="left")
    labels = [f"{r[0]}\nHF share {h:.2f}" if h is not None else f"{r[0]}\nHF share not recorded"
              for r, h in zip(rows, hf)]
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(labels, fontsize=7)
    axes[0].tick_params(axis="y", length=0)
    save(fig, "fig_followup")


def fig_control():
    """Figure 8: HF-share control on Problem 2 (instances 1000-1099), read from results_hfc_P.json."""
    from cma_outer_experiment import test, verdict
    d = json.load(open("results_hfc_P.json"))
    R, nhf = d["regret"], d["hf_evals_mean"]
    rows = [  # label, a, b, role
        ("AT-IL-BF vs WRA-LF+V", "AT-IL-BF", "WRA-LF+V", "descriptive"),
        ("AT-IL-BF vs WRA-LF+V(HF65)", "AT-IL-BF", "WRA-LF+V(HF65)", "descriptive"),
        ("AT-IL-CMA-SIB vs WRA-LF+V", "AT-IL-CMA-SIB", "WRA-LF+V", "descriptive"),
        ("AT-IL-CMA-SIB vs WRA-LF+V(HF65)", "AT-IL-CMA-SIB", "WRA-LF+V(HF65)", "primary V1"),
        ("WRA-LF+V(HF65) vs WRA-LF+V", "WRA-LF+V(HF65)", "WRA-LF+V", "secondary V2"),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    ypos = np.arange(len(rows))[::-1]
    for y, (label, a, b, role) in zip(ypos, rows):
        t = test(R[a], R[b], a, b)
        t["verdict"] = verdict(t, t["p"])
        frac = 100 * t["better"] / (t["better"] + t["worse"])
        col = GREEN if t["verdict"].startswith("ACCEPTED") else RED if t["verdict"].startswith("REVERSED") else GREY
        ax.barh(y, frac, height=0.55, color=tint(col, 0.55), edgecolor=col, lw=0.9)
        ax.text(frac + 1.5, y, f"{t['better']}/{t['better'] + t['worse']}, p = {t['p']:#.2g} ({role})",
                va="center", fontsize=7, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.axvline(50, color="#555555", lw=0.8, ls="--", zorder=0)
    ax.set_xlim(0, 100)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{r[0]}\nHF evaluations {nhf[r[1]]:.0f} vs {nhf[r[2]]:.0f}" for r in rows], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("share of the 100 instances on which the first method had the lower regret (%)")
    save(fig, "fig_control")


if __name__ == "__main__":
    for f in (fig_concept, fig_method, fig_evidence):
        f()
    for f, need in [(fig_regret_distribution, "results_wra_P.json"), (fig_suite_relative, "results_wra_S.json"),
                    (fig_entry_dimension, "results_theory_check.json"), (fig_lemma, "results_lemma_check.json"),
                    (fig_followup, "results_bm_final.json"), (fig_control, "results_hfc_P.json")]:
        if os.path.exists(need):
            f()
        else:
            print(f"skipped {f.__name__}: {need} not found")
