# When the Cheap Model Hides the Worst Case

Code and data for the paper *When the Cheap Model Hides the Worst Case: Diagnosis, Limits and In-Loop Verification for Bi-Fidelity Evolutionary Minimax Optimization*.

The repository contains:

- **AT-IL-BF**, the proposed adaptive-trust in-loop bi-fidelity minimax method;
- the baselines: Naive-BF, IL-BF without correction, and a re-implementation of WRA-CMA-ES (Miyagi et al., ACM TELO 2023), on HF only and as a bi-fidelity adaptation;
- the benchmarks: Problem 2 (hidden peak), Problem 2c (compact peak) and the BF-MM suite;
- every pre-registered experiment and the empirical checks of the theory;
- the load-frequency-control (LFC) diagnostic.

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
| Sec. 7.1, development (exploratory) | `python inloop_experiment.py`, `python benchmark2_experiment.py`, `python step4_adaptive_trust.py`, `python step5_diagnose.py --runs 30`, `python step6_archive_fitness.py` | `results_*.json` |
| Sec. 7.2, confirmatory vs Naive-BF | `python confirmatory_final.py --workers 31` | `results_confirmatory.json` |
| Sec. 7.4, generalisation suite | `python generalization_experiment.py --workers 31` | `results_generalization.json` |
| Sec. 7.3, WRA-CMA-ES on Problem 2 | `python wra_comparison.py --part P --workers 31` | `results_wra_P.json` |
| Sec. 7.4 and Fig. 5, WRA-CMA-ES on the suite | `python wra_comparison.py --part S --workers 31` | `results_wra_S.json` |
| Sec. 4.5, entry vs success (T1/T2) | `python theory_check.py --workers 31` | `results_theory_check.json` |
| Sec. 4.5, Lemma 1 bitwise check | `python lemma_check.py --workers 31` | `results_lemma_check.json` |
| Sec. 8.2, LFC diagnostic | `python lfc_diagnostic.py --grc 0.005 --unc 0.3` (and `--grc 0.0017`, `--unc 0.5`) | `lfc_diag_results_grc*_unc*.json` |
| Figures | `python make_figures.py` | `figures/*.pdf`, `figures/*.png`; journal files in `figures/ajse/` (`Fig1`–`Fig6`, `ESM_1` as EPS, PDF, TIF) |

All result files reported in the paper are included in the repository root, so every table and figure can be checked without re-running the experiments. The LFC runs at ±50% uncertainty (`lfc_diag_results_*_unc0.5.json`) failed the pre-registered validity check and are kept only for transparency (paper, Sec. 8.2). Smoke-test outputs (`*_smoke.json`) are not included.

Reference optima are cached in `ref_cache_*.json`. When a cache file is missing, the scripts recompute it, which can take a long time.

## File map

| File | Content |
| --- | --- |
| `bf_minimax_feasibility.py` | Budget, evaluators, inner maximisation, DE minimax, Naive-BF, Holm |
| `inloop_experiment.py` | In-loop bi-fidelity minimax (IL-BF) and its corrector |
| `benchmark2_experiment.py` | Problem 2 (hidden peak) and its reference optimum |
| `step4_adaptive_trust.py` | AT-IL-BF (closed-form leave-one-out adaptive trust) |
| `step5_diagnose.py`, `step6_archive_fitness.py`, `analyze_step6.py` | Development diagnostics and the exploratory AA-IL-BF variant |
| `bf_suite.py` | BF-MM suite (6 functions × 3 LF error types × d ∈ {5, 10}) |
| `wra_cmaes.py` | WRA-CMA-ES re-implementation; deviations D1–D5 are documented in its header |
| `confirmatory_final.py`, `generalization_experiment.py`, `wra_comparison.py` | Pre-registered experiments |
| `theory_check.py`, `lemma_check.py` | Empirical checks of the theory |
| `lfc_diagnostic.py` | Two-area PV-thermal LFC diagnostic |
| `make_figures.py` | Publication figures |

## Repository

https://github.com/hiwa-1101/bf-minimax-hidden-worst-case

Author: Hiwa Hassanzadeh, Department of Computer Science, University of Raparin (hiwa.ahmad@uor.edu.krd, ORCID 0009-0001-2465-4880).

## Licence

MIT (see `LICENSE`).

## Citation

See `CITATION.cff`.
