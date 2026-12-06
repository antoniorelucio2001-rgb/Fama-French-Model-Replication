"""Run all four steps. Usage: python run.py [--data-dir data] [--out results]"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ff5 import analysis, config, data, report


def run_universe(name, spec, data_dir, out, aligned):
    out = out / name
    out.mkdir(parents=True, exist_ok=True)
    f = data.load(spec["factors"], data_dir)
    sorts = {k: data.load(v, data_dir) for k, v in spec["sorts6"].items()}
    built = analysis.build_factors(sorts)
    tests = {k: data.load(v, data_dir) for k, v in spec["tests"].items()}
    summaries = []
    for period, (start, end) in {**spec["periods"], **aligned}.items():
        is_aligned = period in aligned   # aligned windows get summary tables only
        window = f.loc[start:end]
        analysis.premia(window[config.FACTORS]).to_csv(out / f"{period}_premia.csv")
        window[config.FACTORS].corr().to_csv(out / f"{period}_correlations.csv")
        analysis.spanning(window).to_csv(out / f"{period}_spanning.csv")

        both = pd.concat([built.loc[start:end], window[built.columns]], axis=1,
                         keys=["built", "published"]).dropna()
        gap = both["built"] - both["published"]
        pd.DataFrame({"correlation": both["built"].corrwith(both["published"]),
                      "mean_abs_diff_pct": gap.abs().mean() * 100,
                      "max_abs_diff_pct": gap.abs().max() * 100}
                     ).to_csv(out / f"{period}_factor_check.csv")

        for test_name, portfolios in tests.items():
            p = portfolios.loc[start:end]
            excess = p.sub(window["RF"].reindex(p.index), axis=0)
            if not is_aligned:
                analysis.mean_excess(excess).to_csv(out / f"{period}_{test_name}_mean_excess.csv")
            for model, cols in config.MODELS.items():
                table, summary = analysis.model_summary(excess, window[cols])
                if not is_aligned:
                    table.to_csv(out / f"{period}_{test_name}_{model}_regressions.csv")
                summaries.append({"universe": name, "period": period,
                                  "portfolios": test_name, "model": model, **summary})

    analysis.weakening(f, spec["periods"]).to_csv(out / "weakening.csv", index=False)
    for lags in config.NW_LAGS_ROBUST:
        analysis.weakening(f, spec["periods"], lags).to_csv(out / f"weakening_nw{lags}.csv", index=False)

    d = f.loc[spec["periods"]["original"][0]:, config.FACTORS]
    split = pd.Period(spec["periods"]["post"][0], "M").to_timestamp()
    w, w2 = config.ROLL_WINDOW, config.ROLL_WINDOW_ROBUST
    for series, title, filename in (
            (d.rolling(w).mean() * 100, f"{w}-month average return (% per month)", "rolling"),
            (d.rolling(w2).mean() * 100, f"{w2}-month average return (% per month)", f"rolling_{w2}"),
            (d.cumsum() * 100, "Cumulative sum of monthly returns (%)", "cumulative")):
        ax = series.set_axis(series.index.to_timestamp()).plot(figsize=(10, 5), title=title, color=report.SERIES)
        ax.axvline(split, color="black", linestyle="--", linewidth=1)
        ax.axhline(0, color="grey", linewidth=0.5)
        plt.tight_layout()
        plt.savefig(out / f"{filename}.png", dpi=150)
        plt.close()
    return summaries


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip-vintage", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summaries = []
    aligned = data.aligned_periods(config.UNIVERSES, config.ALIGNED_PERIODS, args.data_dir)
    for name, spec in config.UNIVERSES.items():
        print(f"Running {name} ...")
        summaries += run_universe(name, spec, args.data_dir, out, aligned)
    pd.DataFrame(summaries).to_csv(out / "model_comparison.csv", index=False)

    if not args.skip_vintage:
        # July 2015 vintage: closest available to the data the paper used
        old = data.load(config.UNIVERSES["us"]["factors"], args.data_dir,
                        url=data.VINTAGE_2015, save_as="vintage2015_factors")
        old = old.loc[slice(*config.UNIVERSES["us"]["periods"]["original"])]
        analysis.premia(old[config.FACTORS]).to_csv(out / "vintage2015_premia.csv")
        old[config.FACTORS].corr().to_csv(out / "vintage2015_correlations.csv")
        analysis.spanning(old).to_csv(out / "vintage2015_spanning.csv")
    print(f"Done. See {out}/")


if __name__ == "__main__":
    main()
