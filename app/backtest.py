
import numpy as np
import pandas as pd
from engine import rank_stocks


# ==================================================
# 1. PERFORMANCE STATISTICS
# ==================================================

def performance_metrics(
    equity,
    benchmark=None,
    risk_free_rate=0.02
):

    equity = equity.dropna()

    if len(equity) < 2:
        return {}

    returns = equity.pct_change().dropna()

    years = (
        equity.index[-1] - equity.index[0]
    ).days / 365.25

    total_return = (
        equity.iloc[-1] / equity.iloc[0] - 1
    )

    cagr = (
        (equity.iloc[-1] / equity.iloc[0])
        ** (1 / years) - 1
        if years > 0 else np.nan
    )

    volatility = returns.std() * np.sqrt(252)

    daily_rf = (
        (1 + risk_free_rate) ** (1 / 252) - 1
    )

    excess = returns - daily_rf

    sharpe = (
        excess.mean() / returns.std()
        * np.sqrt(252)
        if returns.std() > 0 else np.nan
    )

    downside = np.sqrt(
        np.mean(np.minimum(excess, 0) ** 2)
    )

    sortino = (
        excess.mean() / downside * np.sqrt(252)
        if downside > 0 else np.nan
    )

    drawdown = (
        equity / equity.cummax() - 1
    )

    max_drawdown = drawdown.min()

    calmar = (
        cagr / abs(max_drawdown)
        if max_drawdown < 0 else np.nan
    )

    result = {
        "Total return": total_return,
        "CAGR": cagr,
        "Annualized volatility": volatility,
        "Sharpe ratio": sharpe,
        "Sortino ratio": sortino,
        "Maximum drawdown": max_drawdown,
        "Calmar ratio": calmar,
        "Final portfolio value": equity.iloc[-1],
        "Positive trading days": (
            returns.gt(0).mean()
        )
    }

    if benchmark is not None:

        paired = pd.concat(
            [
                returns.rename("portfolio"),
                benchmark.pct_change().rename("market")
            ],
            axis=1
        ).dropna()

        if (
            len(paired) > 2
            and paired["market"].var() > 0
        ):

            beta = (
                paired["portfolio"].cov(
                    paired["market"]
                )
                / paired["market"].var()
            )

            alpha = (
                (paired["portfolio"].mean() - daily_rf)
                - beta * (
                    paired["market"].mean() - daily_rf
                )
            ) * 252

            result["Alpha"] = alpha
            result["Beta"] = beta

            result["Correlation"] = (
                paired["portfolio"].corr(
                    paired["market"]
                )
            )

    return result


# ==================================================
# 2. BACKTEST FUNCTION
# ==================================================

def run_backtest(
    valuation_history,
    adjusted_prices,
    strategy="Quantitative Value",
    start_date="2021-12-01",
    end_date=None,
    portfolio_size=30,
    initial_capital=100000,
    rebalance_months=12,
    transaction_cost=0.001,
    benchmark_ticker="SPY",
    risk_free_rate=0.02,
    weights=(40, 35, 25),
    min_market_cap=100_000_000,
    cheap_fraction=0.30,
    ranking_kwargs=None
):

    if portfolio_size < 1:
        raise ValueError("Portfolio size must be positive")

    if rebalance_months < 1:
        raise ValueError("Invalid rebalance frequency")

    if not 0 <= transaction_cost < 1:
        raise ValueError("Invalid transaction cost")

    history = valuation_history.copy()

    history["valuation_date"] = pd.to_datetime(
        history["valuation_date"]
    )

    prices = adjusted_prices.copy()

    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    prices = prices.where(prices > 0)

    start_date = pd.Timestamp(start_date)

    end_date = (
        pd.Timestamp(end_date)
        if end_date is not None
        else prices.index.max()
    )

    end_date = min(end_date, prices.index.max())

    # Forward-fill only from previously known prices.
    # Never backward-fill from future observations.

    marked_prices = prices.ffill()

    if benchmark_ticker not in prices.columns:
        raise ValueError("Benchmark price data missing")

    # ----------------------------------------------
    # Determine historical signal dates
    # ----------------------------------------------

    signal_dates = sorted(
        history.loc[
            history["valuation_date"].ge(start_date)
            & history["valuation_date"].lt(end_date),
            "valuation_date"
        ].unique()
    )

    if not signal_dates:
        raise ValueError("No valuation snapshots available")

    first_period = pd.Timestamp(
        signal_dates[0]
    ).to_period("M").ordinal

    signal_dates = [
        pd.Timestamp(date)
        for date in signal_dates
        if (
            pd.Timestamp(date).to_period("M").ordinal
            - first_period
        ) % rebalance_months == 0
    ]

    # Execute after the signal date, not on the
    # same close used to calculate valuation.

    schedule = {}

    for signal in signal_dates:

        pos = prices.index.searchsorted(
            signal, side="right"
        )

        if pos >= len(prices.index):
            continue

        execution = prices.index[pos]

        if execution <= end_date:
            schedule[execution] = signal

    if not schedule:
        raise ValueError("No executable rebalance dates")

    first_execution = min(schedule)

    first_pos = prices.index.get_loc(first_execution)

    baseline_date = prices.index[
        max(0, first_pos - 1)
    ]

    trading_dates = prices.loc[
        baseline_date:end_date
    ].index

    # ----------------------------------------------
    # Portfolio state
    # ----------------------------------------------

    cash = float(initial_capital)

    holdings = pd.Series(dtype=float)

    equity_records = {}
    trade_records = []
    holding_records = []

    total_costs = 0.0
    stale_price_days = 0
    unavailable_purchases = 0

    ranking_kwargs = dict(ranking_kwargs or {})

    # ----------------------------------------------
    # Daily simulation
    # ----------------------------------------------

    for date in trading_dates:

        marked = marked_prices.loc[date]
        actual = prices.loc[date]

        current_values = (
            holdings * marked.reindex(holdings.index)
        )

        portfolio_value = (
            cash + current_values.sum()
        )

        if len(holdings):

            stale_price_days += int(
                actual.reindex(
                    holdings.index
                ).isna().sum()
            )

        # ------------------------------------------
        # Rebalance at scheduled execution dates
        # ------------------------------------------

        if date in schedule:

            signal = schedule[date]

            snapshot = history[
                history["valuation_date"] == signal
            ]

            params = {
                "strategy": strategy,
                "weights": weights,
                "min_market_cap": min_market_cap,
                "cheap_fraction": cheap_fraction
            }

            params.update(ranking_kwargs)

            ranked, funnel = rank_stocks(
                snapshot, **params
            )

            selected = ranked.head(
                portfolio_size
            ).copy()

            # No replacement based on future returns.
            # If an execution price is unavailable,
            # the intended allocation stays in cash.

            selected_tickers = selected[
                "ticker"
            ].tolist()

            tradable = [
                ticker for ticker in selected_tickers
                if ticker in actual.index
                and pd.notna(actual[ticker])
                and actual[ticker] > 0
            ]

            unavailable_purchases += (
                len(selected_tickers) - len(tradable)
            )

            # Existing holdings without a current
            # execution price cannot be sold.

            frozen = [
                ticker for ticker in holdings.index
                if pd.isna(actual.get(ticker, np.nan))
            ]

            frozen_units = holdings.reindex(
                frozen
            ).dropna()

            frozen_value = current_values.reindex(
                frozen
            ).sum()

            tradable = [
                ticker for ticker in tradable
                if ticker not in frozen
            ]

            available_capital = max(
                portfolio_value - frozen_value, 0
            )

            old_tradable_values = (
                current_values.drop(
                    index=frozen,
                    errors="ignore"
                )
            )

            # Reserve cash for unfilled portfolio slots.
            # Estimate trading costs iteratively using
            # actual changes in dollar allocations.

            cost = 0.0

            for _ in range(12):

                target_dollars = max(
                    available_capital - cost, 0
                ) / portfolio_size

                target_values = pd.Series(
                    target_dollars,
                    index=tradable,
                    dtype=float
                )

                changes = (
                    target_values.subtract(
                        old_tradable_values,
                        fill_value=0
                    )
                )

                traded_notional = changes.abs().sum()

                cost = (
                    traded_notional * transaction_cost
                )

            target_dollars = max(
                available_capital - cost, 0
            ) / portfolio_size

            target_values = pd.Series(
                target_dollars,
                index=tradable,
                dtype=float
            )

            new_units = (
                target_values
                / actual.reindex(tradable)
            ).dropna()

            holdings = pd.concat(
                [frozen_units, new_units]
            )

            holdings = holdings[
                holdings > 0
            ]

            cash = max(
                available_capital
                - target_values.sum()
                - cost,
                0
            )

            total_costs += cost

            turnover = (
                traded_notional / portfolio_value
                if portfolio_value > 0 else 0
            )

            trade_records.append({
                "signal_date": signal,
                "execution_date": date,
                "eligible_companies": len(ranked),
                "selected_companies": len(selected),
                "actual_holdings": len(holdings),
                "portfolio_value": portfolio_value,
                "cash": cash,
                "turnover": turnover,
                "transaction_cost": cost,
                "frozen_holdings": len(frozen)
            })

            for _, row in selected.iterrows():

                ticker = row["ticker"]

                holding_records.append({
                    "signal_date": signal,
                    "execution_date": date,
                    "ticker": ticker,
                    "rank": row["rank"],
                    "score": row["score"],
                    "ebit_tev": row.get(
                        "ebit_tev", np.nan
                    ),
                    "market_cap": row.get(
                        "market_cap", np.nan
                    ),
                    "executed": ticker in tradable,
                    "target_weight": 1 / portfolio_size
                })

        # Mark portfolio after any trading costs.

        equity_records[date] = (
            cash
            + (
                holdings
                * marked.reindex(holdings.index)
            ).sum()
        )

    # ----------------------------------------------
    # 3. Equity curve and benchmark
    # ----------------------------------------------

    equity = pd.Series(
        equity_records,
        name="Portfolio"
    ).sort_index()

    benchmark_prices = (
        marked_prices[benchmark_ticker]
        .reindex(equity.index)
    )

    if (
        benchmark_prices.empty
        or pd.isna(benchmark_prices.iloc[0])
    ):
        raise ValueError("Benchmark start price missing")

    benchmark = (
        benchmark_prices
        / benchmark_prices.iloc[0]
        * initial_capital
    )

    benchmark.name = "Benchmark"

    curves = pd.concat(
        [equity, benchmark],
        axis=1
    )

    drawdowns = (
        curves / curves.cummax() - 1
    )

    # ----------------------------------------------
    # 4. Annual returns
    # ----------------------------------------------

    year_end = curves.groupby(
        curves.index.year
    ).last()

    annual_returns = year_end.pct_change()

    annual_returns.iloc[0] = (
        year_end.iloc[0] / initial_capital - 1
    )

    # ----------------------------------------------
    # 5. Performance statistics
    # ----------------------------------------------

    metrics = performance_metrics(
        equity,
        benchmark,
        risk_free_rate
    )

    benchmark_metrics = performance_metrics(
        benchmark,
        risk_free_rate=risk_free_rate
    )

    trades = pd.DataFrame(trade_records)

    holdings_history = pd.DataFrame(
        holding_records
    )

    metrics["Total transaction costs"] = total_costs

    metrics["Average turnover"] = (
        trades["turnover"].mean()
        if not trades.empty else 0
    )

    metrics["Average holdings"] = (
        trades["actual_holdings"].mean()
        if not trades.empty else 0
    )

    metrics["Rebalances"] = len(trades)

    metrics["Stale holding-price days"] = (
        stale_price_days
    )

    metrics["Unavailable purchases"] = (
        unavailable_purchases
    )

    return {
        "strategy": strategy,
        "equity": curves,
        "drawdowns": drawdowns,
        "annual_returns": annual_returns,
        "metrics": metrics,
        "benchmark_metrics": benchmark_metrics,
        "trades": trades,
        "holdings": holdings_history
    }
