"""File names and sample periods. Edit here to change the design."""
UNIVERSES = {
    "us": {
        "factors": "F-F_Research_Data_5_Factors_2x3",
        "sorts6": {"HML": "6_Portfolios_2x3", "RMW": "6_Portfolios_ME_OP_2x3",
                   "CMA": "6_Portfolios_ME_INV_2x3"},
        "tests": {
            "25_Size_BM": "25_Portfolios_5x5",
            "25_Size_OP": "25_Portfolios_ME_OP_5x5",
            "25_Size_Inv": "25_Portfolios_ME_INV_5x5",
            "32_Size_BM_OP": "32_Portfolios_ME_BEME_OP_2x4x4",
            "32_Size_BM_Inv": "32_Portfolios_ME_BEME_INV_2x4x4",
            "32_Size_OP_Inv": "32_Portfolios_ME_OP_INV_2x4x4",
        },
        "periods": {"original": ("1963-07", "2013-12"), "post": ("2014-01", None)},
    },
    "developed_ex_us": {
        "factors": "Developed_ex_US_5_Factors",
        "sorts6": {k: f"Developed_ex_US_6_Portfolios_{v}" for k, v in
                   {"HML": "ME_BE-ME", "RMW": "ME_OP", "CMA": "ME_INV"}.items()},
        "tests": {
            "25_Size_BM": "Developed_ex_US_25_Portfolios_ME_BE-ME",
            "25_Size_OP": "Developed_ex_US_25_Portfolios_ME_OP",
            "25_Size_Inv": "Developed_ex_US_25_Portfolios_ME_INV",
            "32_Size_BM_OP": "Developed_ex_US_32_Portfolios_ME_BE-ME_OP_2x4x4",
            "32_Size_BM_Inv": "Developed_ex_US_32_Portfolios_ME_BE-ME_INV(TA)_2x4x4",
            "32_Size_OP_Inv": "Developed_ex_US_32_Portfolios_ME_INV(TA)_OP_2x4x4",
        },
        # starts when French's developed-market data begin (July 1990) and ends where the
        # published Fama-French (2017) international sample ends (December 2015; the SSRN
        # working paper says October 2015, see README)
        "periods": {"original": ("1990-07", "2015-12"), "post": ("2016-01", None)},
    },
}
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
MODELS = {
    "FF3": ["Mkt-RF", "SMB", "HML"],
    "FF4_noHML": ["Mkt-RF", "SMB", "RMW", "CMA"],
    "FF5": FACTORS,
}

# Aligned US vs developed ex-US windows. The recent window ends at the last month both
# universes have (resolved by data.aligned_periods), so both cover the same months.
ALIGNED_PERIODS = {"aligned_hist": ("1990-07", "2015-12"), "aligned_recent": ("2016-01", None)}

# Statistical parameters
NW_LAGS = 6               # Newey-West lags for the weakening tests (main specification)
NW_LAGS_ROBUST = (3, 12)  # robustness checks
ROLL_WINDOW = 60          # months, main rolling-premium window
ROLL_WINDOW_ROBUST = 120  # months, robustness
ALPHA = 0.05              # significance level; 10% is treated as marginal
