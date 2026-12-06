"""Tests on synthetic data; no download needed. Run: python -m pytest"""
import zipfile

import numpy as np
import pandas as pd
import statsmodels.api as sm

import run
from ff5 import analysis, config, data, paper_values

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
    assert len(summary) == 2 * 4 * 6 * 3          # original, post and two aligned windows
    assert summary.query("universe == 'us' and period == 'original'")["months"].eq(606).all()
    aligned = summary[summary["period"].str.startswith("aligned")]
    assert aligned.groupby("period")["months"].agg(["min", "max"]).eq([306, 306]).loc["aligned_hist"].all()
    assert set(aligned.groupby("period")["months"].nunique()) == {1}
    us = tmp_path / "out" / "us"
    assert (us / "weakening_nw3.csv").exists() and (us / "weakening_nw12.csv").exists()
    assert (us / "original_25_Size_BM_mean_excess.csv").exists()
    assert not (us / "aligned_hist_25_Size_BM_FF5_regressions.csv").exists()


def test_table5_statistics_follow_the_paper_definitions():
    rng = np.random.default_rng(2)
    f = pd.DataFrame(rng.normal(0.005, 0.04, (600, 3)), columns=list("xyz"))
    y = pd.DataFrame(f.to_numpy() @ rng.normal(1, 0.2, (3, 10)) + rng.normal(0.003, 0.02, (600, 10)))
    table, s = analysis.model_summary(y, f)
    a = table["alpha"].to_numpy()
    r = (y.mean() - y.mean().mean()).to_numpy()          # relative to the cross-section mean
    assert np.isclose(s["A|a|/A|r|"], np.abs(a).mean() / np.abs(r).mean())
    assert np.isclose(s["Aa2/Ar2"], (a ** 2).mean() / (r ** 2).mean())
    # the sampling-error correction lowers the numerator, so it can only move the ratio
    assert s["A(a2)/A(mu2)"] != s["Aa2/Ar2"]
    # adjusted R2 equals statsmodels'
    ref = sm.OLS(y[0], sm.add_constant(f)).fit()
    assert np.isclose(table["adj_R2"][0], ref.rsquared_adj) and np.isclose(table["R2"][0], ref.rsquared)
    assert s["A_adjR2"] < s["A_R2"]


def test_weakening_adjusted_p_values():
    rng = np.random.default_rng(3)
    idx = pd.period_range("1990-07", "2020-12", freq="M")
    f = pd.DataFrame(rng.normal(0.3, 3, (len(idx), 5)), index=idx, columns=config.FACTORS)
    w = analysis.weakening(f, {"original": ("1990-07", "2010-12")})
    assert len(w) == 10 and (w["p_BH"] >= w["p"] - 1e-12).all() and (w["p_Holm"] >= w["p_BH"] - 1e-12).all()
    assert ((w["ci_low"] < w["change_pct"]) & (w["change_pct"] < w["ci_high"])).all()
    assert w["n_post"].iloc[0] == 120 and w["n_original"].iloc[0] == 246


def test_paper_values_shapes():
    assert paper_values.TABLE5.shape == (18, 6) and paper_values.TABLE6.shape == (5, 13)
    assert all(np.array(v).shape == (5, 5) for v in paper_values.TABLE1.values())
    assert all(np.array(v).shape == (2, 4, 4) for v in paper_values.TABLE2.values())
    c = paper_values.TABLE4_CORR
    assert np.allclose(c, c.T) and np.allclose(np.diag(c), 1)
