
import numpy as np
import pandas as pd

STRATEGIES = [
    "Quantitative Value",
    "Pure Value",
    "Magic Formula",
    "Quality",
    "Equity Value",
    "Custom"
]

PROFILES = {
    "Balanced": (40, 35, 25),
    "Deep Value": (70, 20, 10),
    "Quality": (20, 60, 20),
    "Conservative": (20, 30, 50)
}

# Higher values are preferable unless
# explicitly marked False.

VALUE_FACTORS = {
    "earnings_yield": True,
    "fcf_yield": True,
    "book_to_market": True
}

QUALITY_FACTORS = {
    "gross_profitability": True,
    "roa": True,
    "operating_profitability": True,
    "fcf_assets": True,
    "cfo_assets": True
}

SAFETY_FACTORS = {
    "altman_z_double_prime": True,
    "liabilities_assets": False,
    "sloan_accruals": False,
    "cash_liabilities": True
}


def percentile_score(series, higher=True):

    series = pd.to_numeric(
        series, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    return series.rank(
        pct=True,
        ascending=higher,
        method="average"
    ) * 100


def factor_group(df, factors, minimum):

    scores = pd.DataFrame(index=df.index)

    for field, higher in factors.items():

        if field in df.columns:

            scores[field] = percentile_score(
                df[field],
                higher=higher
            )

        else:

            scores[field] = np.nan

    coverage = scores.notna().sum(axis=1)

    # Missing metrics receive a neutral score,
    # but minimum coverage is still required.

    composite = scores.fillna(50).mean(axis=1)

    composite = composite.where(
        coverage >= minimum
    )

    return composite, coverage


def rank_stocks(
    snapshot,
    strategy="Custom",
    weights=(40, 35, 25),
    min_market_cap=100_000_000,
    max_market_cap=None,
    min_altman=None,
    min_earnings_yield=None,
    min_roa=None,
    max_accruals=None,
    min_fscore=None,
    cheap_fraction=0.30,
    exclude_suspect=True,
    common_universe=False
):

    if strategy not in STRATEGIES:
        raise ValueError("Unknown strategy")

    df = snapshot.copy()

    df = df.replace(
        [np.inf, -np.inf], np.nan
    )

    df = df.drop_duplicates("ticker")

    # ----------------------------------------------
    # 1. BASE UNIVERSE
    # ----------------------------------------------

    funnel = {
        "Research universe": len(df)
    }

    df = df[
        df["market_cap"].ge(min_market_cap)
        & df["market_cap"].gt(0)
        & df["price"].gt(0)
    ].copy()

    if max_market_cap is not None:

        df = df[
            df["market_cap"].le(max_market_cap)
        ]

    funnel["Market cap filter"] = len(df)

    # Flag extreme valuation observations.
    # This is a heuristic, not a full audit.

    df["valuation_warning"] = (
        df["ebit_tev"].gt(1)
        | df["earnings_yield"].abs().gt(2)
        | df["book_to_market"].gt(10)
    )

    if exclude_suspect:

        df = df[
            ~df["valuation_warning"]
        ].copy()

    funnel["Valuation checks"] = len(df)

    # ----------------------------------------------
    # 2. OPTIONAL USER FILTERS
    # ----------------------------------------------

    if min_altman is not None:

        df = df[
            df["altman_z_double_prime"]
            .ge(min_altman)
        ]

    if min_earnings_yield is not None:

        df = df[
            df["earnings_yield"]
            .ge(min_earnings_yield)
        ]

    if min_roa is not None:

        df = df[
            df["roa"].ge(min_roa)
        ]

    if max_accruals is not None:

        df = df[
            df["sloan_accruals"]
            .le(max_accruals)
        ]

    if min_fscore is not None:

        df = df[
            df["piotroski_fscore"]
            .ge(min_fscore)
        ]

    funnel["User filters"] = len(df)

    # ----------------------------------------------
    # 3. CROSS-SECTIONAL FACTOR SCORES
    # ----------------------------------------------

    df["value_score"], df["value_coverage"] = (
        factor_group(df, VALUE_FACTORS, 2)
    )

    df["quality_score"], df["quality_coverage"] = (
        factor_group(df, QUALITY_FACTORS, 3)
    )

    df["safety_score"], df["safety_coverage"] = (
        factor_group(df, SAFETY_FACTORS, 2)
    )

    df["enterprise_value_score"] = (
        percentile_score(df["ebit_tev"])
    )

    df["capital_return_score"] = (
        percentile_score(df["return_on_capital"])
    )

    df["factor_coverage"] = (
        df["value_coverage"]
        + df["quality_coverage"]
        + df["safety_coverage"]
    ) / 12 * 100

    # Optional shared eligibility for
    # cross-strategy comparisons.

    if common_universe:

        df = df[
            df["ebit_tev"].gt(0)
            & df["return_on_capital"].gt(0)
            & df["value_score"].notna()
            & df["quality_score"].notna()
            & df["safety_score"].notna()
            & df["altman_z_double_prime"].ge(1.1)
            & df["sloan_accruals"].notna()
        ].copy()

    funnel["Universe eligibility"] = len(df)

    # ----------------------------------------------
    # 4. STRATEGY-SPECIFIC RANKING
    # ----------------------------------------------

    if strategy == "Pure Value":

        df = df[
            df["ebit_tev"].gt(0)
        ].copy()

        df["score"] = percentile_score(
            df["ebit_tev"]
        )

    elif strategy == "Magic Formula":

        df = df[
            df["ebit_tev"].gt(0)
            & df["return_on_capital"].gt(0)
        ].copy()

        df["score"] = (
            percentile_score(df["ebit_tev"])
            + percentile_score(
                df["return_on_capital"]
            )
        ) / 2

    elif strategy == "Quality":

        df = df[
            df["quality_score"].notna()
        ].copy()

        df["score"] = df["quality_score"]

    elif strategy == "Equity Value":

        df = df[
            df["value_score"].notna()
        ].copy()

        df["score"] = df["value_score"]

    elif strategy == "Quantitative Value":

        # Textbook-inspired safety screen.
        # Altman Z'' and Sloan accruals are
        # substitutes for unavailable exact
        # textbook measures.

        df = df[
            df["ebit_tev"].gt(0)
            & df["altman_z_double_prime"].ge(1.1)
            & df["sloan_accruals"].notna()
            & df["quality_score"].notna()
        ].copy()

        funnel["QV safety screen"] = len(df)

        # Remove the highest-accrual quintile.

        if not df.empty:

            cutoff = df[
                "sloan_accruals"
            ].quantile(0.80)

            df = df[
                df["sloan_accruals"].le(cutoff)
            ].copy()

        funnel["QV accrual screen"] = len(df)

        # Select the cheapest 30% by EBIT/TEV.

        if not 0 < cheap_fraction <= 1:
            raise ValueError("Invalid cheap fraction")

        cheap_count = int(
            np.ceil(len(df) * cheap_fraction)
        )

        df = df.nlargest(
            cheap_count, "ebit_tev"
        ).copy()

        funnel["QV cheapest cohort"] = len(df)

        # Rank the cheap cohort by quality.

        df["score"] = df["quality_score"]

    elif strategy == "Custom":

        w = np.asarray(weights, dtype=float)

        if (
            w.shape != (3,)
            or not np.isfinite(w).all()
            or (w < 0).any()
            or w.sum() <= 0
        ):

            raise ValueError("Invalid factor weights")

        w = w / w.sum()

        columns = [
            "value_score",
            "quality_score",
            "safety_score"
        ]

        active = [
            (column, weight)
            for column, weight in zip(columns, w)
            if weight > 0
        ]

        for column, weight in active:

            df = df[
                df[column].notna()
            ].copy()

        df["score"] = sum(
            df[column] * weight
            for column, weight in active
        )

    # ----------------------------------------------
    # 5. FINAL RANKINGS
    # ----------------------------------------------

    df = df.dropna(subset=["score"])

    df = df.sort_values(
        ["score", "ticker"],
        ascending=[False, True]
    ).reset_index(drop=True)

    df["rank"] = np.arange(
        1, len(df) + 1
    )

    funnel["Final ranked universe"] = len(df)

    return df, funnel
