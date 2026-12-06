# Fama-French (2015) five-factor replication

## Run
    pip install -r requirements.txt
    python -m pytest        # synthetic data, no internet needed
    python run.py           # downloads into data/ (21 files), writes results/
    jupyter nbconvert --to notebook --execute --inplace demo.ipynb   # or: jupyter notebook demo.ipynb

Run `run.py` before the notebook: the notebook only reads `data/` and `results/`, and it writes the report exhibits to `results/report/`. `data/` and `results/` are not in Git, so a fresh clone rebuilds them with these commands. Developed with Python 3.14; see `requirements.txt` for packages.

If a download fails, save the zip into `data/` under the file name shown in the error.

## Project steps
| Step | Where to look in results/ |
|---|---|
| 1. Data | `data/` (file names in `ff5/config.py`) |
| 2. Replication | `us/original_*`, `vintage2015_*`, `model_comparison.csv` |
| 3. After the original sample | `us/post_*`, `us/weakening.csv`, plots |
| 4. Developed ex US | `developed_ex_us/*` |
| 5. Aligned US vs ex US | `*/aligned_hist_*`, `*/aligned_recent_*` (summary tables only), `model_comparison.csv` |
| 6. Report exhibits | `results/report/` (written by `demo.ipynb`: tables as CSV, figures as PNG) |

`demo.ipynb` only reads `results/` and `data/`; run `python run.py` first. It follows Sections 0-7: setup and decisions, data, factor construction, replication of the paper (Tables 1, 2, 4, 5, 6), post-sample, developed ex-US and aligned comparisons, cross-sample tables and robustness, report outputs.

## Definitions
**Samples.** US original 1963-07 to 2013-12 (606 months, the paper's sample); US post 2014-01 to the latest month. Developed ex-US original 1990-07 to 2015-12 (306); post 2016-01 to the latest month. Two aligned windows put both universes on the same months: `aligned_hist` 1990-07 to 2015-12 and `aligned_recent` 2016-01 to the last month both have (resolved in `ff5/data.py:aligned_periods`). The ex-US start is when French's developed-market data begin; the end matches the published Fama-French (2017) international sample (December 2015 per the CFA Institute digest of the article; the SSRN working paper says October 2015).

**Factors.** SMB, HML, RMW, CMA are recombined from French's 2x3 six-portfolio files as in Table 3 of the paper; SMB is the average of the three 2x3 size factors. Reconstruction from pre-sorted portfolios is not an independent CRSP/Compustat construction.

**Models.** FF3 = Mkt-RF, SMB, HML; FF4 = Mkt-RF, SMB, RMW, CMA (the paper's four-factor model that drops HML); FF5 = all five. SMB is the same in every model, as in the paper's Table 5. Table 5 statistics follow the paper: r_i is a portfolio's mean excess return minus the cross-section average of those means, and `A(a2)/A(mu2)` corrects squared intercepts and squared r_i for sampling error (se(r_i) is the standard error of the mean of R_it minus the month-t cross-section mean, our reading of the paper). Earlier versions of this code measured r_i against the market and had no correction; both were fixed. Unadjusted (`A_R2`) and adjusted (`A_adjR2`) R-squared are both reported.

**Tests.** Model regressions, spanning regressions and the GRS test use classical OLS errors, as in the paper. Weakening tests use Newey-West errors; each reports the change, a 95% interval, t, raw p, and Benjamini-Hochberg and Holm adjusted p-values over the family of the 10 tests per universe (5 factors x premium and spanning alpha).

## Methodological decisions
| # | Decision | Specification | Why | Paper or project choice | Limitation |
|---|---|---|---|---|---|
| 1 | Samples | As above, plus the two aligned windows | The US window is the paper's; aligned windows give like-for-like US vs ex-US comparisons | US window: paper. Others: project | Post windows are short and not identical across universes |
| 2 | Rolling window | 60 months; 120 as robustness (`config.ROLL_WINDOW*`) | Conventional | Project | Noisy, overlapping |
| 3 | Newey-West lags | 6 for weakening tests; 3 and 12 as robustness (`config.NW_LAGS*`). Classical OLS and GRS for the replication | 6 is near 4(T/100)^(2/9) for about 760 months; the paper uses classical OLS and GRS | Replication: paper. Weakening: project | Classical errors ignore heteroskedasticity and autocorrelation |
| 4 | Significance | 5% primary, 10% marginal; exact p-values | Convention | Project | Thresholds are not economic importance |
| 5 | Units | Percent per month; annualized Sharpe ratio (x sqrt 12) as a supplement | The paper reports monthly percent | Units: paper. Sharpe: project | Assumes independent months |
| 6 | Weakening test | Pooled regression from the original start with a post dummy (and post-interacted slopes for spanning alphas); fixed break at the end of the original sample | Direct test with a confidence interval | Project | Low power in short post windows; non-significance is not evidence of no change |
| 7 | Models | As above; Table 5 definitions per the paper; adjusted R-squared added | Verified against Tables 3 and 5 of the paper | Paper | Only 2x3 factors |
| 8 | Data vintage | Current data for the main results; the July 2015 vintage only for factor-statistic accuracy checks (Tables 4 and 6) | Vintage is the closest available to the paper's data | Project | French's 2015 archive has no 25- or 32-portfolio files, so vintage-matched portfolio regressions are not possible |
| 9 | Multiple testing | BH (primary) and Holm (secondary) adjusted p-values for the weakening tests; raw p-values kept | Ten related tests per universe | Project | Robustness only; the family definition is a choice |

## Replication accuracy
Paper benchmarks (Tables 1, 2, 4, 5, 6; 2x3 factors) are in `ff5/paper_values.py`, typed from the published tables and checked against the printed pages. `demo.ipynb` Section 3.6 reports absolute differences. With the 2015 vintage, Table 4 and Table 6 factor statistics match the paper closely; with current data they differ slightly, and for the test-portfolio tables the cause of the differences cannot be isolated.

## Generated outputs
- `results/<universe>/{original,post}_*`: premia, correlations, spanning, factor check, per-portfolio regressions, `*_mean_excess.csv` (Tables 1 and 2), `weakening.csv`, `weakening_nw3.csv`, `weakening_nw12.csv`, `cumulative.png`, `rolling.png`, `rolling_120.png`.
- `results/<universe>/aligned_*_{premia,correlations,spanning,factor_check}.csv` (no per-portfolio regression files).
- `results/model_comparison.csv`: all windows, test sets and models.
- `results/vintage2015_{premia,correlations,spanning}.csv`.
- `results/report/`: tables (CSV) and figures (PNG) saved by `demo.ipynb`.

## Limits (state these in the write-up)
- Factors are recombined from French's published 2x3 portfolios, not rebuilt from CRSP/Compustat.
- Only 2x3 factors; the paper's 2x2 and 2x2x2x2 versions are not covered.
- Value-weighted monthly returns. Months with any missing test portfolio are dropped; check `months`.
- International factors may not recombine exactly from the 6-portfolio files; check `*_factor_check.csv`.
- The post period is shorter, so a non-significant change does not show that a premium is unchanged.
- The 2015 vintage covers factors only, not test portfolios, so Table 5 cannot be checked on vintage data.
- Many p-values are reported. Only the weakening tests carry Benjamini-Hochberg and Holm adjustments (robustness).
- The sampling-error-corrected ratio `A(a2)/A(mu2)` can be negative in short samples.
- Weakening intervals and p-values use normal critical values with Newey-West errors. Alpha heatmap stars use classical t-statistics with no adjustment across the 25 cells.
- Developed ex-US files are not the regional portfolios of Fama and French (2017); the end of their published sample rests on a secondary source.
