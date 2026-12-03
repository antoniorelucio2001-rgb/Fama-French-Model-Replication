"""Tests on synthetic data; no download needed. Run: python -m pytest"""
import zipfile

import numpy as np
import pandas as pd
import statsmodels.api as sm

import run
from ff5 import analysis, config, data

IDX = pd.period_range("1963-07", "2026-09", freq="M")


def write(path, columns, values):
    lines = ["Synthetic file", "", "  Average Value Weighted Returns -- Monthly",
             "," + ",".join(columns)]
    lines += [f"{d.year}{d.month:02d}," + ",".join(f"{x:.4f}" for x in row)
              for d, row in zip(IDX, values)]
    lines += ["", "  Average Equal Weighted Returns -- Monthly",
              "," + ",".join(columns), "196307," + ",".join("1" for _ in columns)]
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("x.csv", "\n".join(lines))


def test_parse_missing_and_first_table_only():
    df = data.parse("text\n\n,A,B\n199007, 1.00, -99.99\n199008,2,-999\n\n Annual\n,A,B\n1991,1,1\n")
    assert df.shape == (2, 2) and df["A"].iloc[0] == 0.01 and df["B"].isna().all()


def test_factor_signs():
    p = pd.DataFrame([[1, 2, 3, 4, 5, 7]], columns=list("abcdef"))
    f = analysis.build_factors({"HML": p, "RMW": p, "CMA": p}).iloc[0]
    assert f["HML"] == 2.5 and f["RMW"] == 2.5 and f["CMA"] == -2.5
    assert np.isclose(f["SMB"], 2 - 16 / 3)


def test_regressions_match_statsmodels_and_grs_size():
    rng = np.random.default_rng(0)
    rejections = 0
    for i in range(1000):
        f = pd.DataFrame(rng.normal(0.005, 0.04, (120, 3)), columns=list("xyz"))
        y = pd.DataFrame(f.to_numpy() @ rng.normal(1, 0.2, (3, 10)) + rng.normal(0, 0.02, (120, 10)))
        table, E, d = analysis.time_series_regressions(y, f)
        if i == 0:
            ref = sm.OLS(y[0], sm.add_constant(f)).fit()
            assert np.isclose(table["alpha"][0], ref.params["const"])
            assert np.isclose(table["t_alpha"][0], ref.tvalues["const"])
        rejections += analysis.grs(table["alpha"].to_numpy(), E, f.to_numpy())[1] < 0.05
    assert 0.03 < rejections / 1000 < 0.07


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    cache = tmp_path / "data"
    cache.mkdir()
    for spec in config.UNIVERSES.values():
        write(cache / f"{spec['factors']}_CSV.zip", config.FACTORS + ["RF"],
              np.column_stack([rng.normal(0.3, 3, (len(IDX), 5)), np.full(len(IDX), 0.3)]))
        names = {n: 6 for n in spec["sorts6"].values()}
        names.update({n: int(k.split("_")[0]) for k, n in spec["tests"].items()})
        for n, k in names.items():
            write(cache / f"{n}_CSV.zip", [f"P{i}" for i in range(k)],
                  rng.normal(0.8, 5, (len(IDX), k)))
    run.main(["--data-dir", str(cache), "--out", str(tmp_path / "out"), "--skip-vintage"])
    summary = pd.read_csv(tmp_path / "out" / "model_comparison.csv")
    assert len(summary) == 2 * 2 * 6 * 3
    assert summary.query("universe == 'us' and period == 'original'")["months"].eq(606).all()
