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
        # split matches the end of the Fama-French (2017) international sample
        "periods": {"original": ("1990-07", "2015-12"), "post": ("2016-01", None)},
    },
}
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
MODELS = {
    "FF3": ["Mkt-RF", "SMB", "HML"],
    "FF4_noHML": ["Mkt-RF", "SMB", "RMW", "CMA"],
    "FF5": FACTORS,
}
