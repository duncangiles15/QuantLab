
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from engine import rank_stocks, STRATEGIES, PROFILES
from backtest import run_backtest

# ==================================================
# CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="QuantLab | Systematic Equity Research",
    page_icon="QL",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
RESULTS = BASE / "results"

TEAL = "#2DD4BF"
BLUE = "#60A5FA"
MUTED = "#94A3B8"

st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
[data-testid="stMetric"] {
    background-color: #111C2E;
    border: 1px solid #243247;
    border-radius: 9px;
    padding: 12px;
}
[data-testid="stMetricValue"] {
    color: #E2E8F0;
}
.stButton > button {
    background-color: #0F766E;
    color: white;
    border: 1px solid #2DD4BF;
    border-radius: 6px;
}
.block-container {
    padding-top: 2.8rem;
    max-width: 1320px;
}
h1, h2, h3 {
    letter-spacing: -0.5px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# DATA LOADING
# ==================================================

@st.cache_data
def load_data():
    latest = pd.read_parquet(
        DATA / "latest_snapshot.parquet"
    )

    history = pd.read_parquet(
        DATA / "valuation_history.parquet"
    )

    prices = pd.read_parquet(
        DATA / "adjusted_prices.parquet"
    )

    prices.index = pd.to_datetime(prices.index)

    financials = pd.read_parquet(
        DATA / "fundamental_factors.parquet"
    )

    performance = pd.read_csv(
        RESULTS / "strategy_performance.csv"
    )

    return latest, history, prices, financials, performance


latest, history, prices, financials, performance = load_data()

latest_date = pd.Timestamp(
    latest["valuation_date"].max()
).date()


# ==================================================
# DISPLAY HELPERS
# ==================================================

def pct(x):
    return f"{x:.2%}" if pd.notna(x) else "N/A"


def number(x):
    return f"{x:.2f}" if pd.notna(x) else "N/A"


def money(x):
    if pd.isna(x):
        return "N/A"
    if abs(x) >= 1e9:
        return f"${x/1e9:,.2f}B"
    if abs(x) >= 1e6:
        return f"${x/1e6:,.2f}M"
    return f"${x:,.0f}"


def chart_style(fig, height=400):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font=dict(color="#CBD5E1"),
        height=height,
        margin=dict(l=12, r=12, t=18, b=25),
        legend=dict(orientation="h", y=1.08),
        hovermode="x unified"
    )

    fig.update_xaxes(gridcolor="#1E293B")
    fig.update_yaxes(gridcolor="#1E293B")

    return fig


def show_rankings(ranked, limit=50):

    fields = {
        "rank": "Rank",
        "ticker": "Ticker",
        "company": "Company",
        "market_cap": "Market Cap",
        "ebit_tev": "EBIT/TEV",
        "earnings_yield": "Earnings Yield",
        "value_score": "Value",
        "quality_score": "Quality",
        "safety_score": "Safety",
        "factor_coverage": "Coverage",
        "score": "Score"
    }

    table = ranked[
        list(fields)
    ].head(limit).rename(columns=fields)

    table["Market Cap"] = (
        table["Market Cap"].map(money)
    )

    for col in ["EBIT/TEV", "Earnings Yield"]:
        table[col] = table[col].map(pct)

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        height=min(420, 38 + 35 * len(table)),
        column_config={
            "Value": st.column_config.ProgressColumn(
                min_value=0, max_value=100,
                format="%.1f"
            ),
            "Quality": st.column_config.ProgressColumn(
                min_value=0, max_value=100,
                format="%.1f"
            ),
            "Safety": st.column_config.ProgressColumn(
                min_value=0, max_value=100,
                format="%.1f"
            ),
            "Score": st.column_config.ProgressColumn(
                min_value=0, max_value=100,
                format="%.1f"
            ),
            "Coverage": st.column_config.NumberColumn(
                format="%.1f%%"
            )
        }
    )


def show_funnel(funnel):

    data = pd.DataFrame(
        list(funnel.items()),
        columns=["Stage", "Companies"]
    )

    fig = go.Figure(go.Funnel(
        y=data["Stage"],
        x=data["Companies"],
        marker=dict(color=TEAL),
        textinfo="value+percent initial"
    ))

    st.plotly_chart(
        chart_style(fig, 380),
        use_container_width=True
    )


def show_performance_table(df):

    cols = [
        "Strategy",
        "CAGR",
        "Total return",
        "Annualized volatility",
        "Sharpe ratio",
        "Sortino ratio",
        "Maximum drawdown",
        "Final portfolio value"
    ]

    table = df[cols].copy()

    for col in [
        "CAGR",
        "Total return",
        "Annualized volatility",
        "Maximum drawdown"
    ]:
        table[col] = table[col].map(pct)

    for col in ["Sharpe ratio", "Sortino ratio"]:
        table[col] = table[col].map(number)

    table["Final portfolio value"] = (
        table["Final portfolio value"]
        .map(lambda x: f"${x:,.0f}")
    )

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True
    )


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        "## Quant<span style='color:#2DD4BF'>Lab</span>",
        unsafe_allow_html=True
    )

    st.caption("SYSTEMATIC EQUITY RESEARCH")

    st.divider()

    page = st.radio(
        "Workspace",
        [
            "Overview",
            "Stock Screener",
            "Equity Research",
            "Backtesting Lab",
            "Methodology"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("DATA STATUS")

    st.write(f"Snapshot: {latest_date}")
    st.write(f"Universe: {len(latest):,} companies")
    st.write("Sources: SEC / Yahoo Finance")

    st.divider()

    st.caption(
        "Research prototype | Historical data"
    )


# ==================================================
# PAGE 1 — OVERVIEW
# ==================================================

if page == "Overview":
    st.title("QuantLab | Research dashboard")
    st.caption(f"Systematic equity research · Snapshot {latest_date} · Historical data, not live quotes")
    strategy = st.selectbox("Research strategy", STRATEGIES, key="overview_strategy")
    ranked, funnel = rank_stocks(latest, strategy=strategy)
    a, b, c, d = st.columns(4)
    a.metric("Companies covered", f"{len(latest):,}")
    b.metric("Eligible candidates", len(ranked))
    c.metric("Historical snapshots", history["valuation_date"].nunique())
    d.metric("Strategies", len(STRATEGIES))
    st.subheader("Top 10 research candidates")
    st.caption("Ranked by the selected strategy using its default settings. Scores are relative, not forecasts.")
    show_rankings(ranked, 10)
    st.subheader("Historical performance")
    file = RESULTS / f"{strategy.lower().replace(' ', '_')}_equity.parquet"
    if file.exists():
        curve = pd.read_parquet(file)
        a, b, c = st.columns(3)
        a.metric("Strategy total return", pct(curve.Portfolio.iloc[-1]/curve.Portfolio.iloc[0]-1))
        b.metric("SPY total return", pct(curve.Benchmark.iloc[-1]/curve.Benchmark.iloc[0]-1))
        c.metric("Strategy drawdown", pct((curve.Portfolio/curve.Portfolio.cummax()-1).min()))
        fig = go.Figure()
        for field, name, color in [("Portfolio", strategy, TEAL), ("Benchmark", "SPY", MUTED)]:
            fig.add_trace(go.Scatter(x=curve.index, y=curve[field], name=name, line=dict(color=color,width=2)))
        fig.update_yaxes(title="Portfolio value ($)", tickprefix="$")
        st.plotly_chart(chart_style(fig, 350), use_container_width=True)
    st.caption("Default simulation: $100,000 initial capital, 30 holdings, annual rebalancing, 10 bps trading cost. Survivorship bias and incomplete data limit interpretation.")
    with st.expander("Compare all strategies"):
        show_performance_table(performance)

elif page == "Stock Screener":
    st.title("Stock screener")
    st.caption("Adjust the investment universe and ranking criteria. Results update automatically.")
    with st.sidebar:
        st.divider()
        st.subheader("Screen settings")
        dates = sorted(pd.to_datetime(history["valuation_date"]).dt.date.unique())
        selected = st.select_slider("Valuation snapshot", options=dates, value=dates[-1])
        strategy = st.selectbox("Strategy", STRATEGIES)
        weights = (40,35,25)
        if strategy == "Custom":
            profile = st.selectbox("Profile", list(PROFILES)+["Custom"])
            weights = PROFILES.get(profile, (40,35,25))
            if profile == "Custom":
                weights = tuple(st.slider(label,0,100,default,5) for label,default in zip(["Value weight","Quality weight","Safety weight"],weights))
            if not sum(weights):
                st.warning("Choose at least one positive weight.")
                st.stop()
            st.caption("Normalized: " + " · ".join(f"{label} {w/sum(weights):.0%}" for label,w in zip(["Value","Quality","Safety"],weights)))
        min_cap = st.slider("Minimum market cap ($M)",0,5000,100,50)
        limit = st.slider("Candidates displayed",5,100,10,5)
        coverage = st.slider("Minimum factor coverage (%)",0,100,0,5)
        cheap_fraction = st.slider("Cheapest cohort (%)",5,100,30,5)/100 if strategy == "Quantitative Value" else .30
        filters = {}
        with st.expander("Advanced filters"):
            if st.checkbox("Minimum Altman Z''"):
                filters["min_altman"] = st.slider("Z'' threshold",-2.0,6.0,1.1,.1)
            if st.checkbox("Minimum earnings yield"):
                filters["min_earnings_yield"] = st.slider("Earnings yield (%)",-10,30,5)/100
            if st.checkbox("Minimum ROA"):
                filters["min_roa"] = st.slider("ROA (%)",-10,30,5)/100
            if st.checkbox("Maximum Sloan accruals"):
                filters["max_accruals"] = st.slider("Accruals (%)",-20,30,5)/100
            if st.checkbox("Minimum Piotroski F-score"):
                filters["min_fscore"] = st.slider("F-score",0,9,5)
            filters["exclude_suspect"] = st.checkbox("Exclude extreme valuations",value=True)
    snapshot = history.loc[pd.to_datetime(history["valuation_date"]).dt.date == selected]
    ranked, funnel = rank_stocks(snapshot, strategy=strategy, weights=weights,min_market_cap=min_cap*1e6,cheap_fraction=cheap_fraction,**filters)
    ranked = ranked.loc[ranked["factor_coverage"] >= coverage].copy()
    a,b,c,d = st.columns(4)
    a.metric("Snapshot universe",len(snapshot))
    b.metric("Eligible candidates",len(ranked))
    c.metric("Median EBIT/TEV",pct(ranked["ebit_tev"].median()))
    d.metric("Median ROA",pct(ranked["roa"].median()))
    st.subheader(f"Top {min(limit,len(ranked))} candidates · {strategy}")
    st.caption(f"As of {selected}. Coverage filter is applied after ranking; original ranks are preserved.")
    if ranked.empty:
        st.info("No candidates match these settings. Relax the filters.")
    else:
        show_rankings(ranked,limit)
        st.subheader("Candidate spotlight")
        ticker = st.selectbox("Inspect a candidate", ranked.head(limit)["ticker"].tolist())
        row = ranked.loc[ranked.ticker == ticker].iloc[0]
        st.markdown(f"**{ticker} — {row['company']}**")
        a,b,c,d = st.columns(4)
        a.metric("Strategy rank",int(row["rank"]))
        b.metric("EBIT/TEV",pct(row["ebit_tev"]))
        c.metric("ROA",pct(row["roa"]))
        d.metric("Factor coverage",f"{row['factor_coverage']:.0f}%")
        scores = pd.DataFrame({"Factor":["Value","Quality","Safety"],"Score":[row.get(k,np.nan) for k in ["value_score","quality_score","safety_score"]]})
        st.dataframe(scores,hide_index=True,use_container_width=True,column_config={"Score":st.column_config.ProgressColumn(min_value=0,max_value=100,format="%.1f")})
        st.caption("Scores compare companies within the ranking universe. Missing scores are not zero.")
        st.download_button("Download filtered rankings",ranked.to_csv(index=False),"quantlab_rankings.csv","text/csv")
    with st.expander("Screening audit"):
        st.dataframe(pd.DataFrame(list(funnel.items())+[("After coverage filter",len(ranked))],columns=["Stage","Companies"]),hide_index=True,use_container_width=True)


elif page == "Equity Research":

    st.title("Equity Research")

    companies = latest.set_index("ticker")["company"]

    ticker = st.selectbox(
        "Search Company",
        sorted(companies.index.unique()),
        format_func=lambda x: f"{x} — {companies.loc[x]}"
    )

    row = latest[
        latest["ticker"] == ticker
    ].iloc[0]

    st.header(f"{ticker} | {row['company']}")

    st.caption(
        f"Fiscal year-end: {row['fiscal_end'].date()} | "
        f"Filed: {row['filing_date'].date()}"
    )

    a, b, c, d = st.columns(4)

    a.metric("Market Capitalization", money(row["market_cap"]))
    b.metric("EBIT/TEV", pct(row["ebit_tev"]))
    c.metric("Return on Assets", pct(row["roa"]))
    d.metric("P/E Ratio", number(row["pe_ratio"]))

    if ticker in prices.columns:

        period = st.radio(
            "Price History",
            ["1 Year", "3 Years", "5 Years", "All"],
            index=2,
            horizontal=True
        )

        price = prices[ticker].dropna()

        if period != "All" and not price.empty:

            years = int(period.split()[0])

            price = price.loc[
                price.index.max()
                - pd.DateOffset(years=years):
            ]

        fig = go.Figure(go.Scatter(
            x=price.index,
            y=price,
            mode="lines",
            line=dict(color=TEAL, width=2),
            fill="tozeroy",
            fillcolor="rgba(45,212,191,0.08)"
        ))

        fig.update_yaxes(title="Adjusted Price ($)")

        st.plotly_chart(
            chart_style(fig),
            use_container_width=True
        )

    st.subheader("Fundamental Analysis")

    groups = {
        "Valuation": {
            "EBIT/TEV": ("ebit_tev", pct),
            "Earnings Yield": ("earnings_yield", pct),
            "FCF Yield": ("fcf_yield", pct),
            "EV/EBITDA": ("ev_ebitda", number),
            "P/E": ("pe_ratio", number),
            "P/B": ("pb_ratio", number)
        },
        "Profitability": {
            "ROA": ("roa", pct),
            "ROE": ("roe", pct),
            "ROIC": ("roic", pct),
            "Gross Profitability": ("gross_profitability", pct),
            "Operating Margin": ("operating_margin", pct),
            "FCF / Assets": ("fcf_assets", pct)
        },
        "Financial Safety": {
            "Altman Z''": ("altman_z_double_prime", number),
            "Piotroski F-score": ("piotroski_fscore", number),
            "Debt / Assets": ("debt_assets", pct),
            "Current Ratio": ("current_ratio", number),
            "Sloan Accruals": ("sloan_accruals", pct),
            "SNOA Proxy": ("snoa_proxy", pct)
        }
    }

    columns = st.columns(3)

    for col, (group, metrics) in zip(
        columns, groups.items()
    ):

        with col:

            st.markdown(f"**{group}**")

            table = pd.DataFrame([
                {
                    "Metric": label,
                    "Value": formatter(
                        row.get(field, np.nan)
                    )
                }
                for label, (field, formatter)
                in metrics.items()
            ])

            st.dataframe(
                table,
                hide_index=True,
                use_container_width=True
            )

    st.subheader("Historical Financial Statements")

    annual = financials[
        financials["ticker"] == ticker
    ].sort_values("fiscal_end")

    left, right = st.columns(2)

    with left:

        fig = go.Figure()

        for field, name in [
            ("revenue", "Revenue"),
            ("ebit", "Operating Income"),
            ("net_income", "Net Income")
        ]:

            fig.add_trace(go.Bar(
                x=annual["fiscal_end"],
                y=annual[field] / 1e6,
                name=name
            ))

        fig.update_layout(barmode="group")
        fig.update_yaxes(title="$ Millions")

        st.plotly_chart(
            chart_style(fig),
            use_container_width=True
        )

    with right:

        fig = go.Figure()

        for field, name in [
            ("roa", "ROA"),
            ("gross_profitability", "Gross Profitability"),
            ("operating_margin", "Operating Margin")
        ]:

            fig.add_trace(go.Scatter(
                x=annual["fiscal_end"],
                y=annual[field] * 100,
                name=name
            ))

        fig.update_yaxes(ticksuffix="%")

        st.plotly_chart(
            chart_style(fig),
            use_container_width=True
        )

    st.subheader("Strategy Selection Diagnostics")

    diagnostics = []

    for strategy in STRATEGIES:

        ranked, _ = rank_stocks(
            latest,
            strategy=strategy
        )

        match = ranked[
            ranked["ticker"] == ticker
        ]

        diagnostics.append({
            "Strategy": strategy,
            "Eligible": not match.empty,
            "Rank": (
                int(match.iloc[0]["rank"])
                if not match.empty else None
            ),
            "Universe": len(ranked),
            "Top 30": (
                not match.empty
                and match.iloc[0]["rank"] <= 30
            )
        })

    st.dataframe(
        pd.DataFrame(diagnostics),
        hide_index=True,
        use_container_width=True
    )

    with st.expander("Accounting Data Provenance"):

        st.write(
            "Share count source:",
            row.get("shares_source", "Unavailable")
        )

        st.write(
            "Debt source:",
            row.get("debt_source", "Unavailable")
        )

        st.write(
            "Statement age:",
            row.get("statement_age_days", "Unavailable"),
            "days"
        )

        st.caption(
            "Missing values are displayed as N/A. "
            "Historical market capitalization and enterprise "
            "value are estimates."
        )


# ==================================================
# PAGE 4 — BACKTESTING LAB
# ==================================================

elif page == "Backtesting Lab":

    st.title("Backtesting Lab")

    st.caption(
        "Simulate historical portfolio construction "
        "using filing-date-aware financial data."
    )

    with st.form("backtest_settings"):

        a, b, c = st.columns(3)

        with a:

            strategy = st.selectbox(
                "Strategy", STRATEGIES
            )

            start = st.date_input(
                "Start Date",
                value=pd.Timestamp("2021-12-01").date(),
                min_value=pd.Timestamp("2016-01-01").date(),
                max_value=latest_date
            )

            end = st.date_input(
                "End Date",
                value=latest_date,
                max_value=latest_date
            )

        with b:

            capital = st.number_input(
                "Initial Capital ($)",
                min_value=1000,
                value=100000,
                step=10000
            )

            size = st.slider(
                "Portfolio Holdings", 5, 100, 30
            )

            frequency = st.selectbox(
                "Rebalance Frequency",
                ["Annually", "Semiannually",
                 "Quarterly", "Monthly"]
            )

        with c:

            cost = st.number_input(
                "Transaction Cost (bps)",
                min_value=0,
                max_value=500,
                value=10
            )

            min_cap = st.number_input(
                "Minimum Market Cap ($M)",
                min_value=0,
                value=100
            )

            cheap = st.slider(
                "QV Cheapest Cohort (%)",
                10, 100, 30
            )

        st.caption("Weights below apply only to the Custom strategy.")

        a, b, c = st.columns(3)

        v = a.slider("Value Weight", 0, 100, 40)
        q = b.slider("Quality Weight", 0, 100, 35)
        s = c.slider("Safety Weight", 0, 100, 25)

        submitted = st.form_submit_button(
            "Run Backtest",
            use_container_width=True
        )

    if submitted:

        st.session_state.pop("backtest_result", None)

        if start >= end:

            st.error("Start date must precede end date.")

        elif strategy == "Custom" and v + q + s == 0:

            st.error("Custom weights must be positive.")

        else:

            months = {
                "Annually": 12,
                "Semiannually": 6,
                "Quarterly": 3,
                "Monthly": 1
            }[frequency]

            with st.spinner("Simulating historical portfolio..."):

                try:

                    result = run_backtest(
                        history,
                        prices,
                        strategy=strategy,
                        start_date=start,
                        end_date=end,
                        portfolio_size=size,
                        initial_capital=capital,
                        rebalance_months=months,
                        transaction_cost=cost / 10000,
                        weights=(v, q, s),
                        min_market_cap=min_cap * 1e6,
                        cheap_fraction=cheap / 100
                    )

                    st.session_state["backtest_result"] = result

                except Exception as exc:

                    st.error(str(exc))

    if "backtest_result" in st.session_state:

        result = st.session_state["backtest_result"]

        m = result["metrics"]
        bm = result["benchmark_metrics"]

        st.subheader(
            f"Simulation Results | {result['strategy']}"
        )

        a, b, c, d = st.columns(4)

        a.metric(
            "CAGR",
            pct(m["CAGR"]),
            f"{(m['CAGR']-bm['CAGR'])*100:+.2f} pp vs SPY"
        )

        b.metric(
            "Final Portfolio Value",
            f"${m['Final portfolio value']:,.0f}"
        )

        c.metric(
            "Sharpe Ratio",
            number(m["Sharpe ratio"])
        )

        d.metric(
            "Maximum Drawdown",
            pct(m["Maximum drawdown"])
        )

        equity = result["equity"]

        fig = go.Figure()

        for col, color in [
            ("Portfolio", TEAL),
            ("Benchmark", BLUE)
        ]:

            fig.add_trace(go.Scatter(
                x=equity.index,
                y=equity[col],
                name=col,
                line=dict(color=color, width=2)
            ))

        fig.update_yaxes(title="Portfolio Value ($)")

        st.plotly_chart(
            chart_style(fig, 460),
            use_container_width=True
        )

        left, right = st.columns(2)

        with left:

            st.subheader("Drawdown")

            dd = result["drawdowns"]

            fig = go.Figure()

            for col, color in [
                ("Portfolio", TEAL),
                ("Benchmark", BLUE)
            ]:

                fig.add_trace(go.Scatter(
                    x=dd.index,
                    y=dd[col] * 100,
                    name=col,
                    line=dict(color=color)
                ))

            fig.update_yaxes(ticksuffix="%")

            st.plotly_chart(
                chart_style(fig),
                use_container_width=True
            )

        with right:

            st.subheader("Annual Returns")

            annual = result["annual_returns"]

            fig = go.Figure()

            for col, color in [
                ("Portfolio", TEAL),
                ("Benchmark", BLUE)
            ]:

                fig.add_trace(go.Bar(
                    x=annual.index.astype(str),
                    y=annual[col] * 100,
                    name=col,
                    marker_color=color
                ))

            fig.update_layout(barmode="group")
            fig.update_yaxes(ticksuffix="%")

            st.plotly_chart(
                chart_style(fig),
                use_container_width=True
            )

        st.subheader("Performance Statistics")

        comparison = pd.DataFrame({
            "Portfolio": m,
            "SPY": bm
        })

        percentage_metrics = {
            "Total return",
            "CAGR",
            "Annualized volatility",
            "Maximum drawdown",
            "Alpha",
            "Average turnover",
            "Positive trading days"
        }

        formatted = comparison.copy().astype(object)

        for metric in comparison.index:

            for col in comparison.columns:

                value = comparison.loc[metric, col]

                if pd.isna(value):
                    formatted.loc[metric, col] = "—"

                elif metric in percentage_metrics:
                    formatted.loc[metric, col] = pct(value)

                elif metric in {
                    "Final portfolio value",
                    "Total transaction costs"
                }:
                    formatted.loc[metric, col] = f"${value:,.2f}"

                else:
                    formatted.loc[metric, col] = number(value)

        st.dataframe(
            formatted,
            use_container_width=True
        )

        with st.expander("Rebalancing History"):

            st.dataframe(
                result["trades"],
                hide_index=True,
                use_container_width=True
            )

        with st.expander("Historical Portfolio Holdings"):

            st.dataframe(
                result["holdings"],
                hide_index=True,
                use_container_width=True
            )

            st.download_button(
                "Download Holdings",
                result["holdings"].to_csv(index=False),
                "quantlab_holdings.csv",
                "text/csv"
            )

        st.warning(
            "Simulated results are subject to survivorship "
            "bias and incomplete accounting and delisting data. "
            "Partial calendar years are not full-year returns."
        )

    else:

        st.info(
            "Configure a strategy and select Run Backtest "
            "to generate a historical simulation."
        )


# ==================================================
# PAGE 5 — METHODOLOGY
# ==================================================

elif page == "Methodology":

    st.title("Research Methodology")

    st.markdown("""
### Research objective

QuantLab is a systematic equity research platform
inspired by quantitative value investing and
fundamental financial analysis.

Its purpose is to make investment hypotheses
transparent, configurable and historically testable.

### Data sources

- SEC EDGAR Company Facts: annual financial statements.
- Yahoo Finance: historical prices, adjusted prices
  and stock split information.
- SEC CIK Mapper: company identifiers and ticker mapping.

The research universe is a sampled group of relatively
recent NYSE and NASDAQ listings, not a complete
point-in-time historical stock universe.

### Investment strategies

**Quantitative Value**

A textbook-inspired approach that screens for
financial distress and high accruals, selects a cheap
cohort using EBIT/TEV, and ranks that cohort by quality.

**Pure Value**

Ranks companies with positive EBIT/TEV by their
enterprise earnings yield.

**Magic Formula**

Combines enterprise earnings yield and an approximate
return-on-capital measure.

**Quality**

Ranks companies using gross profitability, ROA,
operating profitability, free cash flow relative to
assets and operating cash flow relative to assets.

**Equity Value**

Combines earnings yield, free cash flow yield and
book-to-market.

**Custom**

Combines value, quality and safety percentile scores
using configurable investment weights.

### Factor construction

Factors are ranked cross-sectionally using percentile
scores. Missing factors receive neutral scores where
minimum coverage requirements are satisfied.

### Important limitations

- Survivorship bias: historical membership is incomplete.
- Delisting returns may be missing.
- Missing holding prices are carried forward.
- Annual share counts are estimates of monthly shares.
- Enterprise value may omit unreported preferred equity
  and minority interests.
- Debt disclosures may overlap or be incomplete.
- Financial companies are not systematically excluded.
- SNOA and return on capital are approximations.
- The Piotroski implementation is approximate.
- Altman Z-score models have industry limitations.
- Historical statements are filtered by filing date,
  but the dataset is not fully independently audited.
- Strategies use different eligible universes.
- Trading costs exclude market impact and bid-ask spreads.
- Risk-adjusted returns assume a fixed 2% risk-free rate.
- Adjusted prices are used as total-return proxies.
- No exact replication of published research is claimed.

### Research references

Wesley R. Gray and Tobias E. Carlisle —
*Quantitative Value*.

Joel Greenblatt —
*The Little Book That Beats the Market*.

Joseph Piotroski — Value investing and historical
financial statement information.

Edward Altman — Financial ratios and bankruptcy prediction.

---

QuantLab is an educational research prototype.
It does not provide personalized investment advice.
""")

    st.caption("Developed by Duncan Giles | Finance research portfolio")
    st.subheader("Selected Factor Definitions")

    definitions = [
        ("EBIT/TEV", "Operating Income / Enterprise Value"),
        ("Earnings Yield", "Net Income / Market Capitalization"),
        ("FCF Yield", "Free Cash Flow / Market Capitalization"),
        ("Gross Profitability", "Gross Profit / Total Assets"),
        ("ROA", "Net Income / Average Assets"),
        ("ROIC Proxy", "EBIT × 0.75 / Invested Capital"),
        ("Sloan Accruals", "(Net Income − CFO) / Average Assets"),
        ("SNOA Proxy", "Estimated Net Operating Assets / Assets"),
        ("Book-to-Market", "Book Equity / Market Capitalization"),
        ("Debt / Assets", "Interest-Bearing Debt / Assets")
    ]

    st.dataframe(
        pd.DataFrame(
            definitions,
            columns=["Factor", "Definition"]
        ),
        hide_index=True,
        use_container_width=True
    )