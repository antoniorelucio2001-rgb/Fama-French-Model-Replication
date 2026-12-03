# Fama-French (2015) five-factor replication

## Run
    pip install -r requirements.txt
    python -m pytest        # synthetic data, no internet needed
    python run.py           # downloads into data/, writes results/
    jupyter notebook demo.ipynb

If a download fails, save the zip into `data/` under the file name shown in the error.

## Project steps
| Step | Where to look in results/ |
|---|---|
| 1. Data | `data/` (file names in `ff5/config.py`) |
| 2. Replication | `us/original_*`, `vintage2015_*`, `model_comparison.csv` |
| 3. After the original sample | `us/post_*`, `us/weakening.csv`, plots |
| 4. Developed ex US | `developed_ex_us/*` |

## Limits (state these in the write-up)
- Factors are recombined from French's published 2x3 portfolios, not rebuilt from CRSP/Compustat.
- Only 2x3 factors; the paper's 2x2 and 2x2x2x2 versions are not covered.
- Value-weighted monthly returns. Months with any missing test portfolio are dropped; check `months`.
- International factors may not recombine exactly from the 6-portfolio files; check `*_factor_check.csv`.
- The post period is shorter, so a non-significant change does not show that a premium is unchanged.
- The 2015 vintage covers factors only, not test portfolios.
- Many p-values are reported with no multiple-testing adjustment.
