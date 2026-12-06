"""Helpers for demo.ipynb: read saved results, build comparison tables, draw figures.

Everything here only reads results/ (written by run.py) and data/; nothing re-estimates a
model except `built_factors`, which recombines the 6-portfolio files.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from . import analysis, config, data, paper_values as paper

RESULTS = Path("results")
REPORT = RESULTS / "report"
LABEL = {"us": "US", "developed_ex_us": "Developed ex-US"}
MODEL = {"FF3": "FF3", "FF4_noHML": "FF4 (no HML)", "FF5": "FF5"}
SETS = list(config.UNIVERSES["us"]["tests"])
GRIDS = ["25_Size_BM", "25_Size_OP", "25_Size_Inv"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # Mkt-RF, SMB, HML, RMW, CMA
DIVERGING = LinearSegmentedColormap.from_list("div", ["#257de0", "#f2f2f2", "#f47230"])
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.titlesize": 10,
                     "font.size": 9, "figure.dpi": 110})


# ---------------------------------------------------------------- reading and saving
def read(universe, name, **kw):
    return pd.read_csv(RESULTS / universe / f"{name}.csv", **kw)


def premia(universe, period):
    return read(universe, f"{period}_premia", index_col=0)


def spanning(universe, period):
    return read(universe, f"{period}_spanning", index_col=0)


def regressions(universe, period, test, model):
    return read(universe, f"{period}_{test}_{model}_regressions", index_col=0)


def vintage(name):
    return pd.read_csv(RESULTS / f"vintage2015_{name}.csv", index_col=0)


def comparison():
    return pd.read_csv(RESULTS / "model_comparison.csv")


def save_table(df, name):
    REPORT.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT / f"{name}.csv")
    return df


def save_fig(fig, name):
    REPORT.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORT / f"{name}.png", dpi=200, bbox_inches="tight")


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def stars(p):
    """** for 5% and * for 10% (two-sided)."""
    return "**" if p < config.ALPHA else "*" if p < 0.10 else ""


# ---------------------------------------------------------------- sample and data tables
def windows():
    """Every analysis window with its resolved end month and number of months."""
    aligned = data.aligned_periods(config.UNIVERSES, config.ALIGNED_PERIODS)
    rows = []
    for u, spec in config.UNIVERSES.items():
        f = data.load(spec["factors"])
        for period, (start, end) in {**spec["periods"], **aligned}.items():
            w = f.loc[start:end]
            rows.append({"universe": LABEL[u], "window": period, "start": str(w.index[0]),
                         "end": str(w.index[-1]), "months": len(w)})
    return pd.DataFrame(rows)


def data_summary():
    rows = []
    for u, spec in config.UNIVERSES.items():
        files = {"factors (5 + RF)": spec["factors"],
                 **{f"6 sorts: {k}": v for k, v in spec["sorts6"].items()},
                 **{f"test: {k}": v for k, v in spec["tests"].items()}}
        for what, name in files.items():
            d = data.load(name)
            win = d.loc[spec["periods"]["original"][0]:]
            rows.append({"universe": LABEL[u], "dataset": what, "file": name,
                         "series": d.shape[1], "first": str(d.index[0]), "last": str(d.index[-1]),
                         "months used": len(win), "missing cells used": int(win.isna().sum().sum())})
    return pd.DataFrame(rows)


def built_factors(universe):
    spec = config.UNIVERSES[universe]
    return analysis.build_factors({k: data.load(v) for k, v in spec["sorts6"].items()})


# ---------------------------------------------------------------- comparison tables
def side_by_side(frames, columns=None):
    """{label: DataFrame} -> one DataFrame with a column level per label."""
    out = pd.concat({k: (v[columns] if columns else v) for k, v in frames.items()}, axis=1)
    return out


def diff_summary(ours, theirs):
    """Mean and max absolute difference, and correlation, between two same-shape arrays."""
    a, b = np.asarray(ours, float).ravel(), np.asarray(theirs, float).ravel()
    return {"n": len(a), "mean_abs_diff": np.abs(a - b).mean(), "max_abs_diff": np.abs(a - b).max(),
            "correlation": np.corrcoef(a, b)[0, 1] if len(a) > 2 else np.nan}


def table1_ours(test, period="original"):
    c = read("us", f"{period}_{test}_mean_excess", index_col=0)["mean_pct"].to_numpy()
    return c.reshape(5, 5)


def table2_ours(test, period="original"):
    """French lists the first-named sort variable slowest; the paper puts it in columns."""
    c = read("us", f"{period}_{test}_mean_excess", index_col=0)["mean_pct"].to_numpy()
    return c.reshape(2, 4, 4).transpose(0, 2, 1)


def grid_vs_paper(ours, theirs, index, columns):
    """Cells formatted 'ours (paper)'."""
    cells = [[f"{o:.2f} ({p:.2f})" for o, p in zip(ro, rp)] for ro, rp in zip(ours, theirs)]
    return pd.DataFrame(cells, index=index, columns=columns)


def model_table(universe, period, metrics, sets=SETS):
    """Rows = test-portfolio sets; columns = metric x model."""
    m = comparison().query("universe == @universe and period == @period")
    cols = {}
    for metric in metrics:
        for model in MODEL:
            s = m[m["model"] == model].set_index("portfolios")[metric].reindex(sets)
            cols[(metric, MODEL[model])] = s
    return pd.DataFrame(cols)


def spanning_vs(universe, period, sources):
    """Intercepts and t-statistics of the five-on-four regressions from several sources."""
    cols = {}
    for label, df in sources.items():
        cols[(label, "alpha %")] = df["alpha_pct"]
        cols[(label, "t")] = df["t_alpha"]
    return pd.DataFrame(cols)


# ---------------------------------------------------------------- figures
def alpha_grid(universe, period, test, model):
    r = regressions(universe, period, test, model)
    return (r["alpha"].to_numpy().reshape(5, 5) * 100, r["t_alpha"].to_numpy().reshape(5, 5))


def heatmap(ax, alpha, t, title, vmax, df):
    """Alpha (percent per month) with * (10%) and ** (5%) on each cell."""
    ax.imshow(alpha, cmap=DIVERGING, vmin=-vmax, vmax=vmax)
    p = 2 * stats.t.sf(np.abs(t), df)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{alpha[i, j]:.2f}{stars(p[i, j])}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(5), ["Low", "2", "3", "4", "High"])
    ax.set_yticks(range(5), ["Small", "2", "3", "4", "Big"])
    ax.set_title(title)
    ax.grid(False)


def alpha_heatmaps(universe, rows, models=("FF3", "FF5"), tests=GRIDS, vmax=0.5):
    """Grid of heatmaps: one row per test set; `rows` = [(period, label), ...] x models."""
    spec = config.UNIVERSES[universe]
    fig, axes = plt.subplots(len(tests), len(rows) * len(models),
                             figsize=(3.1 * len(rows) * len(models), 2.9 * len(tests)), squeeze=False)
    names = {"25_Size_BM": "Size-B/M", "25_Size_OP": "Size-OP", "25_Size_Inv": "Size-Inv"}
    for i, test in enumerate(tests):
        for j, (period, model) in enumerate((r, m) for r in rows for m in models):
            alpha, t = alpha_grid(universe, period, test, model)
            n = comparison().query("universe == @universe and period == @period")["months"].iloc[0]
            heatmap(axes[i, j], alpha, t, f"{names[test]}: {model}, {period}", vmax, n - len(config.MODELS[model]) - 1)
    fig.tight_layout()
    return fig


def show_images(paths, width=12):
    fig, axes = plt.subplots(1, len(paths), figsize=(width, width / len(paths) * 0.55))
    for ax, p in zip(np.atleast_1d(axes), paths):
        ax.imshow(plt.imread(p))
        ax.axis("off")
    fig.tight_layout()
    return fig


def worst_portfolios(universe, period, model="FF5", n=8):
    """Test portfolios with the largest absolute alpha t-statistics, with their loadings."""
    rows = []
    for test in SETS:
        r = regressions(universe, period, test, model).copy()
        r.insert(0, "set", test)
        r.index.name = "portfolio"
        rows.append(r.reset_index())
    d = pd.concat(rows, ignore_index=True)
    d["alpha_pct"] = d["alpha"] * 100
    d = d.loc[d["t_alpha"].abs().sort_values(ascending=False).index].head(n)
    keep = ["set", "portfolio", "alpha_pct", "t_alpha"] + [c for c in config.MODELS[model]] + ["R2"]
    return d[keep].set_index(["set", "portfolio"])


def factor_validation(universe):
    """Reconstructed vs published factors: agreement, premia side by side, largest gaps."""
    spec = config.UNIVERSES[universe]
    start, end = spec["periods"]["original"]
    built, pub = built_factors(universe), data.load(spec["factors"])
    keep = ["mean_pct", "std_pct", "t"]
    both = pd.concat([built, pub[built.columns]], axis=1, keys=["built", "published"]).dropna()
    gap = (both["built"] - both["published"]).abs() * 100
    gap = gap.loc[start:]
    return {
        "check": pd.concat({p: read(universe, f"{p}_factor_check", index_col=0)
                            for p in spec["periods"]}, axis=1),
        "premia": side_by_side({"reconstructed": analysis.premia(built.loc[start:end])[keep],
                                "published": premia(universe, "original").loc[built.columns, keep]}),
        "gaps": pd.DataFrame({"months > 0.05pp": (gap > 0.05).sum(), "max gap (pp)": gap.max(),
                              "months": len(gap)}),
    }


def weakening_table(universe, lags=None):
    """Weakening tests with levels, confidence intervals and adjusted p-values."""
    w = read(universe, "weakening" if lags is None else f"weakening_nw{lags}")
    p0, p1 = premia(universe, "original"), premia(universe, "post")
    s0, s1 = spanning(universe, "original"), spanning(universe, "post")
    prem = w["measure"] == "premium"
    w["original"] = [p0.loc[f, "mean_pct"] if m else s0.loc[f, "alpha_pct"] for f, m in zip(w["factor"], prem)]
    w["post"] = [p1.loc[f, "mean_pct"] if m else s1.loc[f, "alpha_pct"] for f, m in zip(w["factor"], prem)]
    w["sig"] = [stars(p) for p in w["p"]]
    w["sig_BH"] = [stars(p) for p in w["p_BH"]]
    w["zero_in_CI"] = (w["ci_low"] <= 0) & (0 <= w["ci_high"])
    w["full_loss_in_CI"] = (w["ci_low"] <= -w["original"]) & (-w["original"] <= w["ci_high"])
    cols = ["factor", "measure", "original", "post", "change_pct", "ci_low", "ci_high", "t", "p", "sig",
            "p_BH", "p_Holm", "sig_BH", "zero_in_CI", "full_loss_in_CI"]
    return w[cols].set_index(["factor", "measure"])


def alpha_stability(universe, periods=("original", "post"), model="FF5"):
    """Per test set: mean |alpha|, share of 5% rejections by period, and alpha correlation."""
    rows = []
    for test in SETS:
        r = {p: regressions(universe, p, test, model) for p in periods}
        row = {"set": test}
        for p in periods:
            n = comparison().query("universe == @universe and period == @p")["months"].iloc[0]
            crit = stats.t.ppf(1 - config.ALPHA / 2, n - len(config.MODELS[model]) - 1)
            row[f"mean |alpha| % ({p})"] = r[p]["alpha"].abs().mean() * 100
            row[f"share |t|>crit ({p})"] = (r[p]["t_alpha"].abs() > crit).mean()
        row["alpha correlation"] = np.corrcoef(r[periods[0]]["alpha"], r[periods[1]]["alpha"])[0, 1]
        rows.append(row)
    return pd.DataFrame(rows).set_index("set")
