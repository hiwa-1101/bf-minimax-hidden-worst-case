# Worst-Case Misidentification in Bi-Fidelity Evolutionary Minimax Optimization

Code, raw results and figures for the paper *Worst-Case Misidentification in Bi-Fidelity Evolutionary Minimax Optimization: Lower Bound, In-Loop Verification and a Pre-Registered Evaluation* (Hiwa Hassanzadeh).

The repository contains:

- **AT-IL-BF**, the proposed adaptive-trust in-loop bi-fidelity minimax method, and its CMA-ES variants used in the follow-up experiments (AT-IL-CMA, -SI, -SIB);
- the baselines: Naive-BF, IL-BF without correction, and a re-implementation of WRA-CMA-ES (Miyagi et al., ACM TELO 2023), on HF only and as a bi-fidelity adaptation (WRA-LF+V), including the HF-share-matched control WRA-LF+V(HF65);
- the benchmarks: Problem 2 (hidden peak), Problem 2c (compact peak) and the BF-MM suite;
- every pre-registered experiment and the empirical checks of the theory;
- the load-frequency-control (LFC) diagnostic;
- every raw result file reported in the paper and the script that draws all figures.

Each confirmatory script prints its protocol, fixed before the data existed, before it prints any result.

## Installation

Python 3.11 is recommended.

```bash
conda create -n bfmm python=3.11
conda activate bfmm
pip install -r requirements.txt
```

## Budget accounting

All methods share one rule: an HF evaluation costs 1 and an LF evaluation costs 1/50 (`Budget` in `bf_minimax_feasibility.py`). Budgets are 3000 for Problem 2 and 600·d for the suite. Every run asserts that it stayed within the budget.

## Reproducing the paper

Run each command from the repository root. `--workers` sets the number of parallel processes. Every script has a `--smoke` option that runs on instances 900 and above; those instances are never used for confirmatory results.

| Paper result | Command | Output |
| --- | --- | --- |
| Sec. 7.1, development (exploratory) | `python inloop_experiment.py`, `python benchmark2_experiment.py`, `python step4_adaptive_trust.py`, `python step5_diagnose.py --runs 30`, `python step6_archive_fitness.py` | `results_inloop.json`, `results_b2.json`, `results_step4.json`, `results_step5_diag.json`, `results_step6.json` |
| Sec. 7.2 (Table 3), confirmatory vs Naive-BF | `python confirmatory_final.py --workers 31` | `results_confirmatory.json` |
| Sec. 7.3 (Table 4, Fig. 5), WRA-CMA-ES on Problem 2 | `python wra_comparison.py --part P --workers 31` | `results_wra_P.json` |
| Sec. 7.4, generalization suite | `python generalization_experiment.py --workers 31` | `results_generalization.json` |
| Sec. 7.4 (Fig. 6), WRA-CMA-ES on the suite | `python wra_comparison.py --part S --workers 31` | `results_wra_S.json` |
| Sec. 7.5, follow-up 1 (AT-IL-CMA) | `python cma_outer_experiment.py --part P/S/H --workers 31` | `results_cma_P.json`, `results_cma_S.json`, `results_cma_final.json` |
| Sec. 7.5, follow-up 2 (AT-IL-CMA-SI) | `python inner_solver_experiment.py --part P/S/H --workers 31` | `results_si_P.json`, `results_si_S.json`, `results_si_final.json` |
| Sec. 7.5, follow-up 3 (AT-IL-CMA-SIB, Tables 5–6, Fig. 7) | `python budget_matched_experiment.py --part P/S/H --workers 31` | `results_bm_P.json`, `results_bm_S.json`, `results_bm_final.json` |
| Sec. 7.6 (Fig. 8), HF-share control on the baseline | `python hf_share_control.py --workers 31` | `results_hfc_P.json` |
| Sec. 4.5 (Fig. 2), entry vs success | `python theory_check.py --workers 31` | `results_theory_check.json` |
| Sec. 4.5 (Table 1), Lemma 1 bitwise check | `python lemma_check.py --workers 31` | `results_lemma_check.json` |
| Sec. 8.2, LFC diagnostic | `python lfc_diagnostic.py --grc 0.005 --unc 0.3` (and `--grc 0.0017`, `--unc 0.5`) | `lfc_diag_results_grc*_unc*.json` |
| Figs. 1–8 and Online Resource 1 | `python make_figures.py` | `figures/*.pdf`, `figures/*.png`; submission files in `figures/journal/` (`Fig1`–`Fig8`, `ESM_1` as EPS, PDF, TIF) |

All result files reported in the paper are included in the repository root, so every table and figure can be checked without re-running the experiments. The LFC runs at ±50% uncertainty (`lfc_diag_results_*_unc0.5.json`) failed the pre-registered validity check and are kept only for transparency (paper, Sec. 8.2). Smoke-test outputs (`*_smoke.json`) are not included.

Reference optima are cached in `ref_cache_*.json`. When a cache file is missing, the scripts recompute it, which can take a long time.

## Figures

| Figure | Function in `make_figures.py` | Data |
| --- | --- | --- |
| Fig. 1, hidden worst case (concept) | `fig_concept` | analytic |
| Fig. 2, entering the hidden region vs dimension | `fig_entry_dimension` | `results_theory_check.json` |
| Fig. 3, one cycle of AT-IL-BF | `fig_method` | schematic |
| Fig. 4, evidence chain | `fig_evidence` | all result files |
| Fig. 5, regret distributions on Problem 2 | `fig_regret_distribution` | `results_wra_P.json` |
| Fig. 6, suite, relative difference to WRA-LF+V | `fig_suite_relative` | `results_wra_S.json` |
| Fig. 7, follow-up variants vs WRA-LF+V | `fig_followup` | `results_cma_*`, `results_si_*`, `results_bm_*` |
| Fig. 8, HF-share control | `fig_control` | `results_hfc_P.json` |
| Online Resource 1, Lemma 1 counts | `fig_lemma` | `results_lemma_check.json` |

## File map

| File | Content |
| --- | --- |
| `bf_minimax_feasibility.py` | Budget, evaluators, inner maximization, DE minimax, Naive-BF, Holm |
| `inloop_experiment.py` | In-loop bi-fidelity minimax (IL-BF) and its corrector |
| `benchmark2_experiment.py` | Problem 2 (hidden peak) and its reference optimum |
| `step4_adaptive_trust.py` | AT-IL-BF (closed-form leave-one-out adaptive trust) |
| `step5_diagnose.py`, `step6_archive_fitness.py`, `analyze_step6.py`, `diagnose_pool.py` | Development diagnostics and the exploratory AA-IL-BF variant |
| `bf_suite.py` | BF-MM suite (6 functions × 3 LF error types × d ∈ {5, 10}) |
| `wra_cmaes.py` | WRA-CMA-ES re-implementation; deviations D1–D5 are documented in its header |
| `confirmatory_final.py`, `generalization_experiment.py`, `wra_comparison.py` | Pre-registered experiments (Sections 7.2–7.4) |
| `at_il_cma.py` | Shared module of the follow-ups: CMA-ES outer loop, stronger LF inner solver `inner_max_strong`, LF-budget verification trigger `lf_units_per_round` |
| `cma_outer_experiment.py`, `inner_solver_experiment.py`, `budget_matched_experiment.py` | The three sequential follow-up experiments (Section 7.5) |
| `hf_share_control.py` | HF-share control on the baseline (Section 7.6) |
| `theory_check.py`, `lemma_check.py` | Empirical checks of the theory |
| `lfc_diagnostic.py` | Two-area PV-thermal LFC diagnostic |
| `make_figures.py` | All publication figures |
| `plot_results.py` | Quick plots used during development |

## Sequential follow-up experiments (registered 2026-12-03)

Three further experiments were registered and run in this order, each on fresh instances (protocol, hypotheses and decision rules in each script's docstring, written before the main runs). The third one was declared in advance as the last; all are reported whatever the outcome.

| Script | Question | Instances | Results | Outcome |
|---|---|---|---|---|
| `cma_outer_experiment.py` | Is the suite deficit caused by the DE outer loop? (AT-IL-CMA) | suite r 40-59, Problem 2 ids 600-699 | `results_cma_*.json` | Hidden-peak advantage kept (61/39, p = 0.012); suite deficit not removed. Explanation rejected. |
| `inner_solver_experiment.py` | Is it caused by LF inner-search precision? (AT-IL-CMA-SI) | suite r 60-79, Problem 2 ids 700-799 | `results_si_*.json` | Suite tie (12/12, p = 1) but hidden-peak advantage lost (49/51, p = 0.92): a trade-off. |
| `budget_matched_experiment.py` | Does restoring the HF verification share remove the trade-off? (AT-IL-CMA-SIB) | suite r 80-99, Problem 2 ids 800-899 | `results_bm_*.json` | Primary U1 accepted (63/37, p = 0.013); suite U2 not reversed (12/12, p = 1); SIB vs SI (U3) not significant after Holm (p = 0.097). |

Run order for each script: `--part S --smoke`, `--part P --smoke`, then `--part P`, `--part S`, `--part H` (`--workers N` for parallel runs). Smoke outputs (`*_smoke.json`) are not part of the evidence.

## Control on the baseline (registered 2026-12-04, after the sequence was closed)

`hf_share_control.py` gives WRA-LF+V the same HF share as AT-IL-CMA-SIB (frac_lf = 0.35) on 100 new Problem 2 instances (ids 1000-1099); results in `results_hfc_P.json`. Registered tests inconclusive (V1: SIB vs matched baseline 49/51, p = 0.89; V2: larger HF share did not help the baseline, 44/56, p = 0.11). Descriptive: AT-IL-BF beat the matched baseline (67/33, p = 0.0004) and the standard one (62/38, p = 0.011); SIB's earlier advantage did not replicate (39/61, p = 0.086).

Run: `python hf_share_control.py --smoke --n 3 --ref_gens 5`, then `python hf_share_control.py --workers 31`.

## Implementation note

In `step4_adaptive_trust.py` (`m_at_ilbf`) and `at_il_cma.py`, the HF probes at a verification are `[center, yL]` plus the three most recent archived worst cases. With `use_transfer=False`, as in the final AT-IL-BF and all its CMA-ES variants (the displacement model D(x) was removed, paper Sec. 5), `center` equals `yL`, so the LF worst case is evaluated on HF twice. This costs one HF evaluation per verified design. It is counted in the budget like every other evaluation, so all reported budgets and results are exact; the code is left unchanged so that it reproduces the published numbers.

## Repository

https://github.com/hiwa-1101/bf-minimax-hidden-worst-case

Author: Hiwa Hassanzadeh, Department of Computer Science, University of Raparin (hiwa.ahmad@uor.edu.krd, ORCID 0009-0001-2465-4880).

## License

MIT (see `LICENSE`).

## Citation

See `CITATION.cff`.
