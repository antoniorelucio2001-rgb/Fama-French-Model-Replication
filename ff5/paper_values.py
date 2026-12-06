"""Numbers printed in Fama and French (2015, JFE 116(1), 1-22), 2x3 factors only.

Typed from the published tables and checked against a rendered copy of each page.
Sample: July 1963 - December 2013, 606 months. Returns are percent per month.
The paper's 2x2 and 2x2x2x2 columns are not stored (those variants are not replicated).
"""
import numpy as np
import pandas as pd

FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]

# ---- Table 1: 5x5 average excess returns. Rows Small..Big, columns Low..High.
TABLE1 = {
    "25_Size_BM": [[0.26, 0.81, 0.85, 1.01, 1.15], [0.48, 0.72, 0.94, 0.94, 1.02],
                   [0.50, 0.78, 0.79, 0.88, 1.07], [0.60, 0.57, 0.71, 0.85, 0.86],
                   [0.46, 0.51, 0.48, 0.56, 0.62]],
    "25_Size_OP": [[0.56, 0.94, 0.90, 0.95, 0.88], [0.59, 0.78, 0.84, 0.81, 0.98],
                   [0.53, 0.77, 0.72, 0.78, 0.94], [0.57, 0.65, 0.63, 0.70, 0.82],
                   [0.39, 0.33, 0.43, 0.47, 0.57]],
    "25_Size_Inv": [[1.01, 0.98, 0.99, 0.89, 0.35], [0.92, 0.91, 0.92, 0.90, 0.48],
                    [0.90, 0.93, 0.81, 0.82, 0.50], [0.79, 0.72, 0.71, 0.75, 0.54],
                    [0.71, 0.52, 0.49, 0.48, 0.42]],
}

# ---- Table 2: 2x4x4 average excess returns, array [size (Small, Big)][row][column].
# Rows and columns run Low..High: B/M x OP -> rows OP, columns B/M; B/M x Inv -> rows Inv,
# columns B/M; OP x Inv -> rows Inv, columns OP.
TABLE2 = {
    "32_Size_BM_OP": [
        [[0.03, 0.72, 0.84, 0.93], [0.67, 0.76, 0.88, 1.08], [0.66, 0.88, 1.07, 1.30], [0.81, 1.13, 1.22, 1.63]],
        [[0.24, 0.23, 0.37, 0.60], [0.41, 0.50, 0.47, 0.69], [0.40, 0.59, 0.68, 0.91], [0.53, 0.64, 0.79, 0.71]]],
    "32_Size_BM_Inv": [
        [[0.69, 0.99, 1.18, 1.23], [0.87, 0.92, 0.93, 1.08], [0.84, 0.95, 1.01, 0.97], [0.39, 0.75, 0.87, 1.01]],
        [[0.58, 0.70, 0.62, 0.77], [0.49, 0.54, 0.54, 0.60], [0.49, 0.54, 0.56, 0.72], [0.49, 0.44, 0.39, 0.64]]],
    "32_Size_OP_Inv": [
        [[0.85, 1.01, 1.19, 1.27], [0.94, 0.90, 0.92, 1.04], [0.61, 0.93, 0.94, 1.06], [-0.09, 0.58, 0.76, 0.76]],
        [[0.63, 0.66, 0.79, 0.70], [0.32, 0.43, 0.64, 0.64], [0.52, 0.57, 0.48, 0.53], [0.29, 0.25, 0.38, 0.65]]],
}

# ---- Table 4, 2x3 factors. Panel A and Panel C.
TABLE4_STATS = pd.DataFrame(
    {"mean_pct": [0.50, 0.29, 0.37, 0.25, 0.33], "std_pct": [4.49, 3.07, 2.88, 2.14, 2.01],
     "t": [2.74, 2.31, 3.20, 2.92, 4.07]}, index=FACTORS)
TABLE4_CORR = pd.DataFrame(
    [[1.00, 0.28, -0.30, -0.21, -0.39], [0.28, 1.00, -0.11, -0.36, -0.11],
     [-0.30, -0.11, 1.00, 0.08, 0.70], [-0.21, -0.36, 0.08, 1.00, -0.11],
     [-0.39, -0.11, 0.70, -0.11, 1.00]], index=FACTORS, columns=FACTORS)

# ---- Table 5, 2x3 factors. Models: FF3 = Mkt-RF, SMB, HML ("HML" row of the paper);
# FF4_noHML = "RMW CMA" row; FF5 = "HML RMW CMA" row.
# Columns: GRS, A|a|, A|a|/A|r|, A(a^2)/A(mu^2).
_T5_COLS = ["GRS", "A|a|_pct", "A|a|/A|r|", "A(a2)/A(mu2)"]
_T5 = {
    "25_Size_BM": {"FF3": (3.62, 0.102, 0.54, 0.38), "FF4_noHML": (2.84, 0.100, 0.53, 0.22),
                   "FF5": (2.84, 0.094, 0.50, 0.23)},
    "25_Size_OP": {"FF3": (2.31, 0.108, 0.68, 0.51), "FF4_noHML": (1.87, 0.075, 0.47, 0.12),
                   "FF5": (1.87, 0.073, 0.46, 0.12)},
    "25_Size_Inv": {"FF3": (4.56, 0.112, 0.64, 0.57), "FF4_noHML": (3.33, 0.085, 0.49, 0.29),
                    "FF5": (3.32, 0.085, 0.49, 0.29)},
    "32_Size_BM_OP": {"FF3": (2.50, 0.152, 0.61, 0.35), "FF4_noHML": (2.02, 0.137, 0.55, 0.16),
                      "FF5": (2.02, 0.134, 0.54, 0.17)},
    "32_Size_BM_Inv": {"FF3": (2.72, 0.129, 0.64, 0.38), "FF4_noHML": (1.70, 0.097, 0.48, 0.18),
                       "FF5": (1.73, 0.091, 0.45, 0.18)},
    "32_Size_OP_Inv": {"FF3": (4.38, 0.182, 0.79, 0.69), "FF4_noHML": (2.92, 0.103, 0.45, 0.20),
                       "FF5": (2.92, 0.103, 0.45, 0.21)},
}
TABLE5 = pd.DataFrame(
    [{"portfolios": p, "model": m, **dict(zip(_T5_COLS, v))}
     for p, models in _T5.items() for m, v in models.items()])

# ---- Table 6, 2x3 factors: each factor regressed on the other four.
# Row = dependent factor; values are (coefficient, t-statistic).
_T6 = {
    "Mkt-RF": {"Int": (0.82, 4.94), "SMB": (0.25, 4.44), "HML": (0.03, 0.38),
               "RMW": (-0.40, -4.84), "CMA": (-0.91, -7.83), "R2": 0.24},
    "SMB": {"Int": (0.39, 3.23), "Mkt-RF": (0.13, 4.44), "HML": (0.05, 0.81),
            "RMW": (-0.48, -8.43), "CMA": (-0.17, -1.92), "R2": 0.17},
    "HML": {"Int": (-0.04, -0.47), "Mkt-RF": (0.01, 0.38), "SMB": (0.02, 0.81),
            "RMW": (0.23, 5.36), "CMA": (1.04, 23.03), "R2": 0.51},
    "RMW": {"Int": (0.43, 5.45), "Mkt-RF": (-0.09, -4.84), "SMB": (-0.22, -8.43),
            "HML": (0.20, 5.36), "CMA": (-0.44, -7.84), "R2": 0.21},
    "CMA": {"Int": (0.28, 5.03), "Mkt-RF": (-0.10, -7.83), "SMB": (-0.04, -1.92),
            "HML": (0.45, 23.03), "RMW": (-0.21, -7.84), "R2": 0.57},
}
# Same column names as analysis.spanning(): alpha_pct, t_alpha, b_<x>, t_<x>, R2
_rows = {}
for _y, _d in _T6.items():
    _row = {"alpha_pct": _d["Int"][0], "t_alpha": _d["Int"][1]}
    for _x in FACTORS:
        if _x != _y:
            _row[f"b_{_x}"], _row[f"t_{_x}"] = _d[_x]
    _row["R2"] = _d["R2"]
    _rows[_y] = _row
TABLE6 = pd.DataFrame(_rows).T


def table2_array(name):
    return np.array(TABLE2[name])
