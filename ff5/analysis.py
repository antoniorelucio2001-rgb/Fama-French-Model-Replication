"""Factor construction, regressions, GRS test and period comparisons."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from .config import FACTORS


def build_factors(sorts):
    """SMB, HML, RMW, CMA from the three 2x3 sorts.

    Column order in each French file: small low/mid/high, then big low/mid/high.
    """
    out, smb = {}, []
    for name, p in sorts.items():
        if p.shape[1] != 6:
            raise ValueError(f"{name}: expected 6 portfolios, got {p.shape[1]}")
        v = p.to_numpy()
        high_minus_low = (v[:, 2] + v[:, 5]) / 2 - (v[:, 0] + v[:, 3]) / 2
        # CMA is conservative (low investment) minus aggressive (high)
        out[name] = pd.Series(-high_minus_low if name == "CMA" else high_minus_low, p.index)
        smb.append(pd.Series(v[:, :3].mean(1) - v[:, 3:].mean(1), p.index))
    out["SMB"] = sum(smb) / len(smb)
    return pd.DataFrame(out)[["SMB", "HML", "RMW", "CMA"]]


def premia(f):
    n = f.count()
    return pd.DataFrame({
        "mean_pct": f.mean() * 100,
        "std_pct": f.std() * 100,
        "t": f.mean() / (f.std() / np.sqrt(n)),
        "ann_sharpe": f.mean() / f.std() * np.sqrt(12),
        "months": n,
    })


def spanning(f):
    """Regress each factor on the other four."""
    rows = {}
    for y in FACTORS:
        d = f[FACTORS].dropna()
        r = sm.OLS(d[y], sm.add_constant(d.drop(columns=y))).fit()
        row = {"alpha_pct": r.params["const"] * 100, "t_alpha": r.tvalues["const"]}
        for x in r.params.index.drop("const"):
            row[f"b_{x}"], row[f"t_{x}"] = r.params[x], r.tvalues[x]
        row["R2"] = r.rsquared
        rows[y] = row
    return pd.DataFrame(rows).T


def time_series_regressions(excess, factors):
    """OLS of every test portfolio on the factors, over months with complete data."""
    d = pd.concat([excess, factors], axis=1).dropna()
    Y = d[excess.columns].to_numpy()
    X = np.column_stack([np.ones(len(d)), d[factors.columns].to_numpy()])
    xtx_inv = np.linalg.inv(X.T @ X)
    B = xtx_inv @ X.T @ Y
    E = Y - X @ B
    s2 = (E ** 2).sum(0) / (len(d) - X.shape[1])
    se = np.sqrt(np.outer(np.diag(xtx_inv), s2))
    table = pd.DataFrame(index=excess.columns)
    for i, name in enumerate(["alpha"] + list(factors.columns)):
        table[name] = B[i]
        table[f"t_{name}"] = B[i] / se[i]
    table["se_alpha"] = se[0]
    table["R2"] = 1 - (E ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    return table, E, d


def grs(alpha, resid, f):
    """Gibbons, Ross and Shanken (1989) test that all alphas are zero."""
    T, N = resid.shape
    K = f.shape[1]
    sigma = resid.T @ resid / T
    mu = f.mean(0)
    omega = np.atleast_2d(np.cov(f, rowvar=False, ddof=0))
    stat = ((T - N - K) / N * (alpha @ np.linalg.solve(sigma, alpha))
            / (1 + mu @ np.linalg.solve(omega, mu)))
    return stat, stats.f.sf(stat, N, T - N - K)


def model_summary(excess, factors, market=None):
    """Table 5 style statistics for one model on one set of test portfolios.

    As in Fama and French (2015), r_i is portfolio i's average excess return minus the
    cross-section average of the portfolios' average excess returns (not the market's).
    A(a2c)/A(r2c) corrects the squared intercepts and squared deviations for sampling
    error, as the paper does.
    """
    table, E, d = time_series_regressions(excess, factors)
    a = table["alpha"].to_numpy()
    X = d[excess.columns]
    dev = X.sub(X.mean(axis=1), axis=0)          # month-by-month deviation from the cross-section mean
    r = dev.mean().to_numpy()
    se_r = (dev.std(ddof=1) / np.sqrt(len(d))).to_numpy()
    se_a = table["se_alpha"].to_numpy()
    stat, p = grs(a, E, d[factors.columns].to_numpy())
    return table, {
        "GRS": stat, "p_GRS": p,
        "A|a|_pct": np.abs(a).mean() * 100,
        "A|a|/A|r|": np.abs(a).mean() / np.abs(r).mean(),
        "Aa2/Ar2": (a ** 2).mean() / (r ** 2).mean(),
        "Aa2c/Ar2c": ((a ** 2 - se_a ** 2).mean()) / ((r ** 2 - se_r ** 2).mean()),
        "As2(a)/Aa2": (se_a ** 2).mean() / (a ** 2).mean(),
        "A_R2": table["R2"].mean(), "months": len(d), "N": excess.shape[1],
    }


def _shift(y, X, post, lags):
    """Coefficient on the post-period dummy, with Newey-West errors."""
    X = X.copy()
    X.insert(0, "const", 1.0)
    X["post"] = post
    for c in X.columns.drop(["const", "post"]):
        X[f"{c}_x_post"] = X[c] * post   # let loadings differ across periods
    r = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return r.params["post"] * 100, r.tvalues["post"], r.pvalues["post"]


def weakening(f, periods, lags=6):
    """Did each premium, and each spanning alpha, change after the original sample?"""
    start, end = periods["original"]
    d = f.loc[start:, FACTORS].dropna()
    post = pd.Series((d.index > pd.Period(end, "M")).astype(float), d.index)
    rows = []
    for y in FACTORS:
        for label, X in (("premium", d[[]]), ("spanning_alpha", d.drop(columns=y))):
            change, t, p = _shift(d[y], X, post, lags)
            rows.append({"factor": y, "measure": label, "change_pct": change, "t": t, "p": p})
    return pd.DataFrame(rows)
