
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
    initial_sidebar_state="collapsed"
)

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
RESULTS = BASE / "results"

TEAL = "#2DD4BF"
BLUE = "#60A5FA"
MUTED = "#94A3B8"

st.markdown("""
<style>
.stApp {background:#10151e; color:#e2e8f0;}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1440px; padding:1.5rem 2.5rem 3rem;}
[data-testid="stVerticalBlock"] {gap:.75rem;}
[data-testid="stMetric"] {background:#171e29; border:1px solid #293444; border-radius:6px; padding:12px 16px;}
[data-testid="stMetricValue"] {font-size:1.65rem; color:#f1f5f9; font-variant-numeric:tabular-nums;}
[data-testid="stMetricLabel"] {color:#a9b6c8;}
h1 {font-size:1.8rem !important; font-weight:650 !important;}
h2 {font-size:1.3rem !important;} h3 {font-size:1.08rem !important;}
h1,h2,h3 {letter-spacing:-.035em;}
[data-testid="stDataFrame"] {border:1px solid #293444; border-radius:6px; overflow:hidden;}
[data-testid="stExpander"] {border-color:#293444;}
[data-testid="stRadio"] [role="radiogroup"] {gap:.6rem; flex-wrap:wrap;}
.stButton button,.stDownloadButton button {border-radius:5px; font-weight:500;}
.ql-brand {font-size:1.65rem; font-weight:750; letter-spacing:-.06em; color:#f1f5f9;}
.ql-brand span {color:#2dd4bf;}
.ql-meta {font-size:.72rem; color:#a9b6c8; letter-spacing:.04em; text-transform:uppercase;}
.ql-rule {border-top:1px solid #293444; margin:.25rem 0 1rem;}
@media(max-width:700px){.block-container{padding:1rem;}}
</style>
""", unsafe_allow_html=True)


# ==================================================
# DATA LOADING
# ==================================================

@st.cache_data(max_entries=1)
def load_latest():
    return pd.read_parquet(DATA / "latest_snapshot.parquet")

@st.cache_data(max_entries=1)
def snapshot_dates():
    dates = pd.read_parquet(DATA / "valuation_history.parquet", columns=["valuation_date"])
    return sorted(pd.to_datetime(dates["valuation_date"]).dt.date.unique())

@st.cache_data(max_entries=2)
def load_snapshot(selected):
    return pd.read_parquet(DATA / "valuation_history.parquet", filters=[("valuation_date", "==", pd.Timestamp(selected))])

@st.cache_data(max_entries=2)
def load_company_prices(ticker):
    import pyarrow.parquet as pq
    path = DATA / "adjusted_prices.parquet"
    if ticker not in pq.ParquetFile(path).schema_arrow.names:
        return pd.DataFrame()
    frame = pd.read_parquet(path, columns=[ticker])
    frame.index = pd.to_datetime(frame.index)
    return frame

@st.cache_data(max_entries=2)
def load_company_financials(ticker):
    return pd.read_parquet(DATA / "fundamental_factors.parquet", filters=[("ticker", "==", ticker)])

def load_backtest_data():
    history = pd.read_parquet(DATA / "valuation_history.parquet")
    prices = pd.read_parquet(DATA / "adjusted_prices.parquet")
    prices.index = pd.to_datetime(prices.index)
    return history, prices

latest = load_latest()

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
        paper_bgcolor="#10151e",
        plot_bgcolor="#10151e",
        font=dict(color="#CBD5E1"),
        height=height,
        margin=dict(l=12, r=12, t=18, b=25),
        legend=dict(orientation="h", y=1.08, x=0),
        hovermode="x unified"
    )

    fig.update_xaxes(gridcolor="#1E293B")
    fig.update_yaxes(gridcolor="#1E293B")

    return fig


STRATEGY_GUIDE = {
    "Quantitative Value": "Screens for financial distress and high accruals, selects the cheapest companies by EBIT/TEV, then ranks them by quality.",
    "Pure Value": "Prioritizes operating earnings relative to enterprise value. Higher positive yields indicate cheaper valuations.",
    "Magic Formula": "Combines enterprise earnings yield with an approximate return on capital to seek inexpensive, productive businesses.",
    "Quality": "Prioritizes profitability and cash generation relative to assets, rather than cheapness.",
    "Equity Value": "Combines earnings yield, free cash flow yield and book-to-market to identify inexpensive equity.",
    "Custom": "Combines relative value, quality and financial safety scores using your chosen weights."
}
WEIGHT_HELP = {
    "Value weight": "Emphasizes inexpensive shares relative to earnings, cash flow and book equity.",
    "Quality weight": "Emphasizes profitability and cash generation relative to assets.",
    "Safety weight": "Emphasizes financial strength, lower liabilities and lower accruals. This is not a measure of share-price volatility."
}

def metric_guide():
    with st.expander("How to read these results"):
        st.markdown("""
- **Market cap:** Estimated market value of the company's equity, in USD millions.
- **EBIT/TEV:** Operating earnings divided by estimated enterprise value. Higher positive yields generally indicate cheaper businesses.
- **ROA:** Net income divided by average assets. Higher values generally indicate more profitable use of assets.
- **Score:** Relative strategy ranking on a 0–100 scale, not a probability or expected return. Scores across different strategies are not directly comparable.
- **Eligible:** Companies satisfying the selected strategy and filters. Missing data can exclude a company.
""")

def show_rankings(ranked, limit=10):
    fields = {"rank":"Rank", "ticker":"Ticker", "company":"Company", "market_cap":"Market cap ($M)", "ebit_tev":"EBIT/TEV (%)", "roa":"ROA (%)", "score":"Score"}
    table = ranked.head(limit)[list(fields)].rename(columns=fields).copy()
    table["Market cap ($M)"] /= 1e6
    for col in ["EBIT/TEV (%)", "ROA (%)"]:
        table[col] *= 100
    table["EBIT/TEV (%)"] = table["EBIT/TEV (%)"].map(lambda v: f"{v:.1f}%" if pd.notna(v) else "N/A")
    st.dataframe(table, hide_index=True, width="stretch",
        height=min(650, 38+35*len(table)), column_config={
            "Market cap ($M)":st.column_config.NumberColumn(format="%.0f"),
            "EBIT/TEV (%)":st.column_config.TextColumn(help="Operating earnings / enterprise value. N/A indicates unavailable inputs."),
            "ROA (%)":st.column_config.NumberColumn(format="%.1f%%"),
            "Score":st.column_config.NumberColumn(format="%.1f")})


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
        width="stretch"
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
        width="stretch"
    )


# ==================================================
# SIDEBAR
# ==================================================

@st.dialog("Welcome to QuantLab", width="large")
def welcome_guide():
    st.markdown("Explore systematic equity investing through financial data, stock rankings and historical simulations.")
    st.markdown("""
**1. Stock Screener** — Choose an investment strategy, adjust your filters and weights, and watch the rankings update automatically. Start with the default settings if you are unsure.

**2. Strategy Performance** — Compare historical strategy returns and risk against SPY, an S&P 500 benchmark.

**3. Equity Research** — Select a company to explore its valuation, profitability, financial strength and price history.

**4. Backtesting Lab** — Set your portfolio size, dates and investment rules, then select Run Backtest to simulate historical performance.

**5. Methodology** — Learn how the rankings are calculated, where the data comes from and what the model cannot tell you.
""")
    st.info("Tip: Value measures how cheap a company is, quality measures business profitability, and safety measures financial strength. Higher composite scores generally indicate stronger relative rankings.")
    st.warning("For educational and research purposes only. Data is historical, not live, and may be incomplete. Backtests are subject to biases and assumptions. Rankings are not investment recommendations, and past performance does not guarantee future results.")
    if st.button("Get started", type="primary", width="stretch", key="ql_welcome_close"):
        st.rerun()

brand, status, guide = st.columns([3,2,1])
with brand:
    st.markdown('<div class="ql-brand">Quant<span>Lab</span></div><div class="ql-meta">Systematic equity research</div>', unsafe_allow_html=True)
with status:
    st.caption(f"DATA AS OF {latest_date:%d %b %Y}  |  {len(latest):,} companies · USD")
with guide:
    show_guide = st.button("Help / Quick Guide", key="ql_open_guide", width="stretch")
if show_guide or not st.session_state.get("ql_welcome_seen", False):
    st.session_state["ql_welcome_seen"] = True
    welcome_guide()
page = st.radio("Workspace", ["Stock Screener", "Strategy Performance", "Equity Research", "Backtesting Lab", "Methodology"], horizontal=True, label_visibility="collapsed", key="ql_navigation")
st.markdown('<div class="ql-rule"></div>', unsafe_allow_html=True)


# ==================================================
# PAGE 1 — OVERVIEW
# ==================================================

if page == "Strategy Performance":
    st.title("Strategy performance")
    st.caption(f"Systematic equity research · Snapshot {latest_date} · Historical data, not live quotes")
    strategy = st.selectbox("Research strategy", STRATEGIES, key="overview_strategy")
    ranked, funnel = rank_stocks(latest, strategy=strategy)
    a, b, c, d = st.columns(4)
    a.metric("Companies covered", f"{len(latest):,}")
    b.metric("Eligible candidates", len(ranked))
    c.metric("Historical snapshots", len(snapshot_dates()))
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
        st.plotly_chart(chart_style(fig, 350), width="stretch")
    st.caption("Default simulation: $100,000 initial capital, 30 holdings, annual rebalancing, 10 bps trading cost. Survivorship bias and incomplete data limit interpretation.")
    with st.expander("Compare all strategies"):
        show_performance_table(pd.read_csv(RESULTS / "strategy_performance.csv"))

elif page == "Stock Screener":
    st.title("Equity screener")
    st.caption("Explore and rank companies using configurable fundamental investment rules.")
    dates = snapshot_dates()
    left, right = st.columns([1, 3.3], gap="medium")
    with left, st.container(border=True):
        st.markdown("#### Screen settings")
        strategy = st.selectbox("Strategy", STRATEGIES, index=STRATEGIES.index("Custom"), help="Choose the rules used to rank companies.")
        with st.expander("About this strategy"):
            st.caption(STRATEGY_GUIDE[strategy])
        selected = st.select_slider("Valuation snapshot", options=dates, value=dates[-1], help="Choose a historical valuation date. Financial statements are selected using filing dates; this is not live market data.")
        weights = (40, 35, 25)
        if strategy == "Custom":
            profile = st.selectbox("Investment profile", ["Custom"] + list(PROFILES), help="Choose preset weights or adjust your own.")
            if profile == "Custom":
                weights = tuple(st.slider(label, 0, 100, default, 5, help=WEIGHT_HELP[label]) for label, default in zip(["Value weight", "Quality weight", "Safety weight"], weights))
            else:
                weights = PROFILES[profile]
            if not sum(weights):
                st.warning("Choose at least one positive weight.")
                st.stop()
            st.caption("Effective weights: " + " / ".join(f"{w/sum(weights):.0%}" for w in weights))
        min_cap = st.slider("Minimum market cap ($M)", 0, 10000, 100, 100, help="Exclude companies below this estimated equity market value in USD millions.")
        coverage = st.slider("Minimum factor coverage (%)", 0, 100, 0, 5, help="Require this percentage of the 12 composite factors to be available. Applied after ranking, so original ranks are preserved.")
        limit = st.slider("Candidates displayed", 5, 100, 10, 5, help="Changes how many ranked companies are shown, not how scores are calculated.")
        cheap_fraction = st.slider("Cheapest cohort (%)", 5, 100, 30, 5, help="Keep this percentage of the cheapest eligible companies by EBIT/TEV before ranking by quality.")/100 if strategy == "Quantitative Value" else .30
        filters = {}
        with st.expander("Additional financial filters"):
            if st.checkbox("Minimum Altman Z''", help="Accounting-based financial distress indicator. Higher is generally stronger; industry limitations apply."):
                filters["min_altman"] = st.slider("Z'' threshold", -2.0, 6.0, 1.1, .1)
            if st.checkbox("Minimum earnings yield", help="Net income divided by market capitalization. Higher positive values indicate cheaper equity relative to earnings."):
                filters["min_earnings_yield"] = st.slider("Earnings yield (%)", -10, 30, 5)/100
            if st.checkbox("Minimum ROA", help="Net income divided by average assets; a measure of profitability."):
                filters["min_roa"] = st.slider("ROA (%)", -10, 30, 5)/100
            if st.checkbox("Maximum Sloan accruals", help="Net income minus operating cash flow, divided by average assets. High positive accruals can indicate weaker earnings quality."):
                filters["max_accruals"] = st.slider("Accruals (%)", -20, 30, 5)/100
            if st.checkbox("Minimum Piotroski F-score", help="Approximate nine-signal accounting strength score. Higher is generally stronger; incomplete observations may be excluded."):
                filters["min_fscore"] = st.slider("F-score", 0, 9, 5)
            filters["exclude_suspect"] = st.checkbox("Exclude extreme valuations", value=True, help="Removes unusually extreme ratios that may reflect unreliable accounting or valuation estimates.")
        st.caption("Results refresh automatically when a control changes.")
    snapshot = latest if selected == latest_date else load_snapshot(selected)
    ranked, funnel = rank_stocks(snapshot, strategy=strategy, weights=weights, min_market_cap=min_cap*1e6, cheap_fraction=cheap_fraction, **filters)
    ranked = ranked.loc[ranked["factor_coverage"] >= coverage].copy()
    with right:
        a,b,c = st.columns(3)
        a.metric("Universe", f"{len(snapshot):,}")
        b.metric("Eligible", f"{len(ranked):,}")
        c.metric("Median EBIT/TEV", pct(ranked["ebit_tev"].median()))
        st.markdown(f"### Top {min(limit,len(ranked))} candidates")
        st.caption(f"{strategy} · {selected} · Coverage filter preserves original strategy ranks")
        if ranked.empty:
            st.info("No candidates match these settings. Relax the filters.")
        else:
            show_rankings(ranked, limit)
            metric_guide()
            st.download_button("Export rankings (CSV)", ranked.to_csv(index=False), "quantlab_rankings.csv", "text/csv")
            st.divider()
            st.markdown("### Company spotlight")
            ticker = st.selectbox("Inspect a ranked company", ranked.head(limit)["ticker"].tolist(), format_func=lambda t: f"{t} — {ranked.loc[ranked.ticker == t, 'company'].iloc[0]}")
            row = ranked.loc[ranked.ticker == ticker].iloc[0]
            a,b,c = st.columns(3)
            a.metric("Strategy rank", int(row["rank"]))
            b.metric("EBIT/TEV", pct(row["ebit_tev"]))
            c.metric("ROA", pct(row["roa"]))
            scores = pd.DataFrame({"Factor":["Value", "Quality", "Safety"], "Score":[row.get(k,np.nan) for k in ["value_score","quality_score","safety_score"]]})
            st.dataframe(scores, hide_index=True, width="stretch", column_config={"Score":st.column_config.ProgressColumn(min_value=0,max_value=100,format="%.1f")})
            st.caption("Relative factor scores, not expected returns.")
            available = scores.dropna(subset=["Score"])
            if not available.empty:
                strongest = available.loc[available["Score"].idxmax()]
                st.write(f"**Factor profile:** {strongest['Factor']} is the strongest available composite dimension ({strongest['Score']:.1f}/100).")
            st.caption(STRATEGY_GUIDE[strategy] + " The strongest composite dimension is descriptive and may not drive the selected strategy rank.")
        with st.expander("Screening audit"):
            st.dataframe(pd.DataFrame(list(funnel.items())+[("After coverage filter",len(ranked))],columns=["Stage","Companies"]),hide_index=True,width="stretch")
        st.caption("Historical research data · SEC EDGAR / Yahoo Finance · Educational use")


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

    prices = load_company_prices(ticker)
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
            width="stretch"
        )

    st.subheader("Fundamental Analysis")
    metric_guide()
    st.caption("Valuation measures price relative to fundamentals; profitability measures business performance; safety measures accounting-based financial strength. N/A means unavailable, not zero.")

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
                width="stretch"
            )

    st.subheader("Historical Financial Statements")

    annual = load_company_financials(ticker).sort_values("fiscal_end")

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
            width="stretch"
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
            width="stretch"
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
        width="stretch"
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
            width="stretch"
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
                        *load_backtest_data(),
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
            width="stretch"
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
                width="stretch"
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
                width="stretch"
            )

        st.subheader("Performance Statistics")
        with st.expander("Understanding backtest metrics"):
            st.markdown("""
- **CAGR:** Annualized compounded portfolio growth.
- **Sharpe ratio:** Excess return relative to total return volatility; higher is generally better.
- **Sortino ratio:** Excess return relative to downside volatility.
- **Maximum drawdown:** Largest peak-to-trough loss during the simulation.
- **SPY:** Adjusted-price benchmark representing the S&P 500 ETF; not a risk-free investment.
- **Turnover:** Gross traded value relative to portfolio value; higher turnover can increase costs.
""")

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
            width="stretch"
        )

        with st.expander("Rebalancing History"):

            st.dataframe(
                result["trades"],
                hide_index=True,
                width="stretch"
            )

        with st.expander("Historical Portfolio Holdings"):

            st.dataframe(
                result["holdings"],
                hide_index=True,
                width="stretch"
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

### Research workflow

1. Collect annual accounting observations and historical prices.
2. Construct dated valuation snapshots using financial statements filed before each snapshot date.
3. Estimate market capitalization and enterprise value, then calculate valuation, profitability and financial safety factors.
4. Apply strategy-specific eligibility rules and rank the remaining companies. Custom weights are normalized to sum to 100%.
5. For historical simulations, select holdings at scheduled snapshots and execute using the next trading day's available closing prices. Track portfolio and benchmark values using adjusted prices.

### Reading the results

A high score identifies a company that fits the selected rules relative to its eligible peers. It does not establish intrinsic value or predict future returns. The coverage slider removes low-coverage candidates after ranking; the display-count slider changes only the number shown. Historical screens and backtests remain subject to the limitations below.

### Backtesting assumptions

The default comparison uses $100,000 initial capital, 30 target holdings, annual rebalancing, 0.1% cost per traded dollar and SPY as benchmark. Positions target equal weights at rebalancing; missing execution prices can prevent trades. Custom simulations allow different settings. The risk-free rate for risk-adjusted metrics is fixed at 2%.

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
    st.caption("These definitions describe the implemented research measures; several are approximations rather than exact textbook replications.")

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
        ).assign(Interpretation=[
            "Higher positive yield suggests cheaper enterprise valuation.",
            "Higher positive yield suggests cheaper equity.",
            "Higher positive yield indicates more free cash flow per dollar of equity value.",
            "Higher indicates greater gross profit per dollar of assets.",
            "Higher generally indicates more profitable asset use.",
            "Higher suggests greater operating return on invested capital.",
            "High positive values can indicate weaker cash conversion of earnings.",
            "High values may indicate accumulated net operating assets; proxy only.",
            "Higher can indicate cheaper equity relative to book value.",
            "Higher indicates greater debt relative to assets."
        ]),
        hide_index=True,
        width="stretch"
    )