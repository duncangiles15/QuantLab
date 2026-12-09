"""Quantitative Value Screener: Gray & Carlisle style screen on a Yahoo Finance snapshot."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Quantitative Value Screener", page_icon="◆", layout="wide")
NAVY, TEAL, GREY = "#14213d", "#1a9988", "#b8c0cc"
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html,body,[class*="css"]{{font-family:'Inter',sans-serif}}
#MainMenu,footer{{visibility:hidden}} .block-container{{padding-top:1.6rem;max-width:1250px}}
h1{{color:{NAVY};font-weight:700;letter-spacing:-.8px;margin-bottom:0}}
.sub{{color:#6b7280;margin:0 0 1.2rem}}
[data-testid="stMetric"]{{background:#f6f8fb;border-radius:10px;padding:14px 18px;border:1px solid #e5e9f0}}
[data-testid="stMetricLabel"]{{color:#6b7280}} [data-testid="stMetricValue"]{{color:{NAVY}}}
.stTabs [data-baseweb="tab"]{{font-weight:600}}
</style>""", unsafe_allow_html=True)

VALUE = {"EBIT / TEV": "ey", "Free cash flow / TEV": "fcfy", "Earnings yield (NI / Mkt cap)": "ny"}
QUAL = {"Gross profitability (GP/A)": "gpa", "Avg ROA": "roa_avg", "Avg FCF / Assets": "fcfa_avg",
        "Piotroski F-score": "f"}
PRESETS = {  # risk tolerance -> filter defaults
    "Conservative": dict(zmin=3.0, fmin=7, sta_cut=15, n=30, mincap=5000),
    "Moderate": dict(zmin=1.8, fmin=6, sta_cut=10, n=25, mincap=2000),
    "Aggressive": dict(zmin=1.0, fmin=4, sta_cut=5, n=15, mincap=300)}
PHIL = {"Deep value": 0.8, "Balanced": 0.5, "Quality compounder": 0.2}


@st.cache_data
def load():
    try:
        return pd.read_csv("data/universe.csv")
    except FileNotFoundError:
        return None


@st.cache_data
def metrics(d):
    d = d.sort_values(["ticker", "fiscal_year"]).copy()
    ta = d.total_assets
    d["tev"] = d.mktcap + d.total_debt - d.cash
    d["ey"], d["fcfy"] = d.ebit / d.tev, (d.cfo - d.capex) / d.tev
    d["ny"], d["gpa"] = d.net_income / d.mktcap, (d.revenue - d.cogs) / ta
    d["roa"], d["fcfa"] = d.net_income / ta, (d.cfo - d.capex) / ta
    g = d.groupby("ticker")
    d["roa_avg"] = g.roa.transform(lambda s: s.rolling(4, min_periods=2).mean())
    d["fcfa_avg"] = g.fcfa.transform(lambda s: s.rolling(4, min_periods=2).mean())
    d["sta"] = (d.net_income - d.cfo) / ta
    d["z"] = (1.2 * (d.current_assets - d.current_liabilities) / ta + 1.4 * d.retained_earnings / ta
              + 3.3 * d.ebit / ta + 0.6 * d.mktcap / d.total_liabilities + d.revenue / ta)
    d["lev"], d["cr"] = d.total_debt / ta, d.current_assets / d.current_liabilities
    d["gm"], d["at"] = (d.revenue - d.cogs) / d.revenue, d.revenue / ta
    g = d.groupby("ticker")
    p = lambda c: g[c].shift(1)
    f = ((d.roa > 0).astype(int) + (d.cfo > 0) + (d.roa > p("roa")) + (d.cfo > d.net_income)
         + (d.lev < p("lev")) + (d.cr > p("cr")) + (d.shares <= p("shares"))
         + (d.gm > p("gm")) + (d.at > p("at")))
    d["f"] = f.where(p("shares").notna())
    return d.replace([np.inf, -np.inf], np.nan)


def screen(d, c):
    """One fiscal-year cohort -> (ranked picks, funnel steps)."""
    steps = [("Universe", len(d))]
    d = d[(d.mktcap >= c["mincap"]) & d.sector.isin(c["sectors"])]
    steps.append(("Size & sector", len(d)))
    d = d.dropna(subset=[c["val"], "sta", "z", "f"])
    d = d[d[c["val"]] > 0]
    steps.append(("Positive earnings", len(d)))
    d = d[d.sta <= d.sta.quantile(1 - c["sta_cut"] / 100)] if len(d) else d
    steps.append(("Accrual check", len(d)))
    d = d[d.z >= c["zmin"]]
    steps.append(("Distress check", len(d)))
    d = d[d.f >= c["fmin"]].copy()
    steps.append(("Strength check", len(d)))
    if d.empty:
        return d, steps
    rk = lambda col: d[col].rank(pct=True)
    d["value"] = rk(c["val"])
    d["quality"] = pd.concat([rk(q) for q in c["qual"]], axis=1).mean(axis=1) if c["qual"] else 0.5
    d["score"] = c["w"] * d.value + (1 - c["w"]) * d.quality
    return d.sort_values("score", ascending=False), steps


def backtest(d, c):
    rows = []
    for y, yr in d.groupby("fiscal_year"):
        yr = yr.dropna(subset=["fwd_return", "bench_fwd"])
        picks, _ = screen(yr, c)
        if len(picks) >= 5:
            rows.append((y, picks.head(c["n"]).fwd_return.mean(), yr.bench_fwd.mean(), yr.fwd_return.mean()))
    return pd.DataFrame(rows, columns=["Fiscal year", "Strategy", "S&P 500 (SPY)", "Universe (equal-wt)"]).set_index("Fiscal year")



@st.cache_data(show_spinner="Running robustness grid...")
def robust(_d, c, ws, ns):
    out = np.full((len(ns), len(ws)), np.nan)
    for i, n_ in enumerate(ns):
        for j, w_ in enumerate(ws):
            b = backtest(_d, {**c, "w": w_, "n": n_})
            if len(b):
                out[i, j] = (b.Strategy - b["S&P 500 (SPY)"]).mean() * 100
    return out


def style(fig, h=360):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=0, r=0, t=40, b=0),
                      font=dict(family="Inter"), title_font=dict(size=15, color=NAVY),
                      legend=dict(orientation="h", y=-0.15))
    return fig


# ---------------- load ----------------
raw = load()
st.title("Quantitative Value Screener")
if raw is None:
    st.error("data/universe.csv not found. Run build_data.py first (see README / Colab cells).")
    st.stop()
data = metrics(raw)
st.markdown(f"<p class='sub'>{data.ticker.nunique():,} US stocks · Yahoo Finance snapshot taken {data.asof.iloc[0]} · "
            "framework from <i>Quantitative Value</i> (Gray &amp; Carlisle)</p>", unsafe_allow_html=True)

ALL = sorted(data.sector.dropna().unique())
D = dict(zmin=1.8, fmin=6, sta_cut=10, n=25, mincap=2000, w=0.5, sectors=ALL, val=list(VALUE)[0], qual=list(QUAL))
for k, v in D.items():
    st.session_state.setdefault(k, v)


def apply_profile():
    s = st.session_state
    s.update(PRESETS[s.risk])
    s.w = PHIL[s.phil]
    t = s.get("story", "").lower()
    notes = []
    if any(k in t for k in ["safe", "preserve", "retire", "lose money", "capital", "protect"]):
        s.update(PRESETS["Conservative"]); notes.append("Capital-preservation language: switched to conservative guardrails.")
    if any(k in t for k in ["growth", "aggressive", "outperform", "high return"]):
        s.update(PRESETS["Aggressive"]); notes.append("Return-seeking language: loosened guardrails, smaller portfolio.")
    if any(k in t for k in ["cheap", "bargain", "undervalued", "discount"]):
        s.w = 0.8; notes.append("Mentions cheapness: weighting value 80%.")
    if any(k in t for k in ["quality", "moat", "durable", "compounder", "stable"]):
        s.w = 0.2; notes.append("Mentions quality: weighting quality 80%.")
    s.notes = notes or ["Profile applied from your selections."]


# ---------------- sidebar filters ----------------
with st.sidebar:
    st.subheader("Screen controls")
    st.caption("Change anything; every table and chart updates.")
    year = st.select_slider("Fiscal year", sorted(data.fiscal_year.unique()), value=int(data.fiscal_year.max()))
    st.multiselect("Sectors", ALL, key="sectors")
    st.number_input("Min market cap ($M)", 0, 200000, key="mincap", step=250)
    st.markdown("**Safety filters**")
    st.slider("Exclude worst accruals (%)", 0, 30, key="sta_cut")
    st.slider("Min Altman Z", 0.0, 4.0, key="zmin", step=0.1)
    st.slider("Min Piotroski F", 0, 9, key="fmin")
    st.markdown("**Ranking**")
    st.selectbox("Value metric", list(VALUE), key="val")
    st.multiselect("Quality metrics", list(QUAL), key="qual")
    st.slider("Weight: value vs quality", 0.0, 1.0, key="w", step=0.05, help="1 = all value, 0 = all quality")
    st.slider("Portfolio size", 5, 50, key="n")

s = st.session_state
cfg = dict(mincap=s.mincap, sectors=s.sectors, sta_cut=s.sta_cut, zmin=s.zmin, fmin=s.fmin, w=s.w, n=s.n,
           val=VALUE[s.val], qual=[QUAL[q] for q in s.qual])

t0, t1, tx, t2, t3 = st.tabs(["Investor profile", "Screener", "Stock X-ray", "Backtest", "Methodology"])

# ---------------- profile ----------------
with t0:
    st.markdown("Tell the app who you are; it translates that into screen settings you can still fine-tune.")
    a, b = st.columns(2)
    a.select_slider("Risk tolerance", list(PRESETS), value="Moderate", key="risk")
    b.select_slider("Investment philosophy", list(PHIL), value="Balanced", key="phil")
    st.text_area("In your own words (optional)", key="story", height=90,
                 placeholder="e.g. I'm saving for retirement and hate losing money, but I like buying good businesses at a discount.")
    st.button("Apply profile", type="primary", on_click=apply_profile)
    for n_ in s.get("notes", []):
        st.markdown(f"- {n_}")
    if "notes" in s:
        st.caption("Settings applied in the sidebar. Open the Screener tab to see the result.")

# ---------------- screener ----------------
cohort = data[data.fiscal_year == year]
picks, steps = screen(cohort, cfg)
top = picks.head(cfg["n"])
with t1:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Universe", f"{steps[0][1]:,}")
    k2.metric("Passed all filters", f"{steps[-1][1]:,}")
    k3.metric("Median value yield", f"{top[cfg['val']].median():.1%}" if len(top) else "n/a")
    k4.metric("Median Piotroski F", f"{top.f.median():.0f}" if len(top) else "n/a")
    if picks.empty:
        st.warning("No stocks pass. Loosen a safety filter or widen the sectors.")
    else:
        l, r = st.columns(2)
        fn = go.Figure(go.Funnel(y=[x[0] for x in steps], x=[x[1] for x in steps], marker_color=NAVY, textinfo="value"))
        l.plotly_chart(style(fn).update_layout(title="How the filters narrow the universe"), use_container_width=True)
        sec = top.sector.value_counts().sort_values()
        bar = go.Figure(go.Bar(x=sec.values, y=sec.index, orientation="h", marker_color=TEAL))
        r.plotly_chart(style(bar).update_layout(title="Selected portfolio by sector"), use_container_width=True)
        sc = go.Figure()
        rest = picks.iloc[cfg["n"]:]
        sc.add_trace(go.Scatter(x=rest.value, y=rest.quality, mode="markers", name="Passed, not selected",
                                marker=dict(color=GREY, size=6), text=rest.ticker, hovertemplate="%{text}"))
        sc.add_trace(go.Scatter(x=top.value, y=top.quality, mode="markers+text", name="Selected", text=top.ticker,
                                textposition="top center", marker=dict(color=TEAL, size=10)))
        st.plotly_chart(style(sc, 420).update_layout(title="Cheap vs high quality (rank within filtered pool)",
                        xaxis_title=f"Value rank ({s.val})", yaxis_title="Quality rank"), use_container_width=True)
        show = top[["ticker", "company", "sector", "mktcap", cfg["val"], "gpa", "roa_avg", "z", "f", "score"]]
        st.dataframe(show, hide_index=True, use_container_width=True, column_config={
            "mktcap": st.column_config.NumberColumn("Mkt cap ($M)", format="%,.0f"),
            cfg["val"]: st.column_config.NumberColumn(s.val, format="%.1f%%" if False else "%.3f"),
            "gpa": st.column_config.NumberColumn("GP/A", format="%.2f"),
            "roa_avg": st.column_config.NumberColumn("Avg ROA", format="%.3f"),
            "z": st.column_config.NumberColumn("Altman Z", format="%.1f"),
            "f": st.column_config.NumberColumn("F-score", format="%d"),
            "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.2f")})
        st.download_button("Download selected stocks (CSV)", show.to_csv(index=False), f"picks_FY{year}.csv")

# ---------------- stock x-ray ----------------
with tx:
    st.markdown("Pick any stock and see **exactly why it was selected or rejected**, and how it ranks on each measure.")
    names = cohort.sort_values("ticker")
    choice = st.selectbox("Stock", names.ticker + " · " + names.company.fillna("").str[:30])
    t = choice.split(" · ")[0]
    row = cohort[cohort.ticker == t].iloc[0]
    vc = cfg["val"]
    pool = cohort[(cohort.mktcap >= cfg["mincap"]) & cohort.sector.isin(cfg["sectors"])].dropna(subset=[vc, "sta", "z", "f"])
    pool = pool[pool[vc] > 0]
    cut = pool.sta.quantile(1 - cfg["sta_cut"] / 100) if len(pool) else np.nan
    ok = lambda v, cond: bool(cond) if pd.notna(v) else False
    shown = lambda v, f: "missing" if pd.isna(v) else f.format(v)
    checks = [
        ("Market cap", shown(row.mktcap, "${:,.0f}M"), f"≥ ${cfg['mincap']:,}M", ok(row.mktcap, row.mktcap >= cfg["mincap"])),
        ("Sector", row.sector, "in selected sectors", row.sector in cfg["sectors"]),
        (f"{s.val}", shown(row[vc], "{:.3f}"), "> 0", ok(row[vc], row[vc] > 0)),
        ("Accruals", shown(row.sta, "{:.3f}"), f"≤ {cut:.3f} (worst {cfg['sta_cut']}% cut)", ok(row.sta, row.sta <= cut)),
        ("Altman Z", shown(row.z, "{:.2f}"), f"≥ {cfg['zmin']}", ok(row.z, row.z >= cfg["zmin"])),
        ("Piotroski F", shown(row.f, "{:.0f}"), f"≥ {cfg['fmin']}", ok(row.f, row.f >= cfg["fmin"]))]
    failed = next((c[0] for c in checks if not c[3]), None)
    ranked = list(picks.ticker) if len(picks) else []
    if failed:
        st.error(f"{t} was rejected at: **{failed}**")
    elif t in ranked[:cfg["n"]]:
        st.success(f"{t} is **selected** (rank {ranked.index(t) + 1} of {cfg['n']}).")
    else:
        st.info(f"{t} passed every filter but ranked **#{ranked.index(t) + 1}**, outside the top {cfg['n']}.")
    l, r = st.columns([2, 3])
    l.dataframe(pd.DataFrame([(a, b, c_, "✅ Pass" if d_ else "❌ Fail") for a, b, c_, d_ in checks],
                columns=["Test", "This stock", "Requirement", "Result"]), hide_index=True, use_container_width=True)
    meas = [(s.val + " (cheapness)", vc, True), ("Gross profitability", "gpa", True), ("Avg ROA", "roa_avg", True),
            ("Avg FCF / assets", "fcfa_avg", True), ("Piotroski F", "f", True), ("Altman Z (safety)", "z", True),
            ("Accruals (lower = better)", "sta", False)]
    pcts = []
    for lab, col, hi in meas:
        pc = cohort[col].rank(pct=True)[cohort.ticker == t].iloc[0]
        pcts.append((lab, np.nan if pd.isna(pc) else (pc if hi else 1 - pc)))
    pc = pd.DataFrame(pcts, columns=["m", "p"]).dropna().iloc[::-1]
    fb = go.Figure(go.Bar(x=pc.p * 100, y=pc.m, orientation="h", marker_color=[TEAL if v >= .5 else GREY for v in pc.p]))
    fb.add_vline(x=50, line_dash="dot", line_color=NAVY)
    r.plotly_chart(style(fb, 330).update_layout(title=f"{t}: percentile vs all {len(cohort):,} stocks (higher = better)",
                   xaxis=dict(range=[0, 100], title="Percentile")), use_container_width=True)

# ---------------- backtest ----------------
with t2:
    bt = backtest(data, cfg)
    if bt.empty:
        st.warning("Too few periods or picks to backtest. Loosen the filters.")
    else:
        eq = (1 + bt).cumprod() * 100
        eq.loc[bt.index.min() - 1] = 100
        eq = eq.sort_index()
        l, r = st.columns([3, 2])
        fg = go.Figure()
        for col, colr, dash in (("Strategy", TEAL, "solid"), ("S&P 500 (SPY)", NAVY, "dot"), ("Universe (equal-wt)", GREY, "dash")):
            fg.add_trace(go.Scatter(x=eq.index, y=eq[col], name=col, line=dict(color=colr, width=3 if col == "Strategy" else 2, dash=dash)))
        l.plotly_chart(style(fg).update_layout(title="Growth of 100, rebalanced once per fiscal year", xaxis=dict(dtick=1)), use_container_width=True)
        ex = (bt.Strategy - bt["S&P 500 (SPY)"]) * 100
        br = go.Figure(go.Bar(x=ex.index, y=ex.values, marker_color=[TEAL if v > 0 else GREY for v in ex.values]))
        r.plotly_chart(style(br).update_layout(title="Excess return vs S&P 500 (pts)", xaxis=dict(dtick=1)), use_container_width=True)
        m = st.columns(4)
        m[0].metric("Cumulative return", f"{eq.Strategy.iloc[-1] / 100 - 1:.0%}")
        m[1].metric("S&P 500 cumulative", f"{eq['S&P 500 (SPY)'].iloc[-1] / 100 - 1:.0%}")
        m[2].metric("Avg annual excess", f"{ex.mean():+.1f} pts")
        m[3].metric("Years beating S&P", f"{(ex > 0).sum()} of {len(ex)}")
        st.dataframe(bt.style.format("{:.1%}"), use_container_width=True)
        st.caption("Each fiscal-year cohort is screened with the sidebar settings using only that year's reported data, "
                   "bought 4 months after fiscal year-end (reporting lag), and held 12 months equal-weighted. "
                   "Yahoo provides only ~4 years of statements, so this is a handful of periods, not a statistical proof. "
                   "No costs or taxes; current index members only (survivorship bias).")

        st.markdown("#### Is the result robust or a lucky setting?")
        st.caption("Average annual excess return vs the S&P 500 across many settings. A strategy that only works in one cell is "
                   "probably overfit; a broadly teal map is a more convincing edge (the book's robustness warning).")
        ws, ns = [0.0, 0.25, 0.5, 0.75, 1.0], [10, 20, 30, 50]
        grid = robust(data, cfg, ws, ns)
        hm = go.Figure(go.Heatmap(z=grid, x=[f"{int(w * 100)}% value" for w in ws], y=[f"{n_} stocks" for n_ in ns],
                       zmid=0, colorscale=[[0, "#9aa3b5"], [0.5, "#ffffff"], [1, TEAL]], text=np.round(grid, 1),
                       texttemplate="%{text}", colorbar=dict(title="pts / yr")))
        st.plotly_chart(style(hm, 330).update_layout(title="Excess return by value weight and portfolio size"), use_container_width=True)

# ---------------- methodology ----------------
with t3:
    st.markdown("""
### Philosophy
*Quantitative Value* argues for removing behavioral error by following rules: **first avoid permanent loss of capital, then buy cheap, high-quality businesses.**

### The pipeline
1. **Universe**: ~1,000 US large, mid and small caps (S&P 500, 400, 600 members). Financials from Yahoo Finance annual statements, saved once to a CSV.
2. **Avoid capital loss**: drop the worst accruals (earnings not backed by cash), require a minimum Altman Z (distress), require a minimum Piotroski F (financial strength).
3. **Cheapness**: rank on EBIT/TEV (the book's best value ratio), or choose FCF/TEV or earnings yield.
4. **Quality**: average rank of the metrics you select: gross profitability, average ROA, average FCF/Assets, F-score.
5. **Select**: blended score = weight × value rank + (1 − weight) × quality rank. Top *N*, equal weight.

### Data and honesty notes
- Fundamentals are the latest ~4 fiscal years Yahoo exposes, so "8-year" averages from the book are shortened to 2-4 years.
- Backtest uses a 4-month reporting lag to limit look-ahead bias, but uses today's index members (survivorship bias).
- Accruals use (net income − CFO) / assets, a simplification of the book's balance-sheet measure.
""")
    with st.expander("Ratio definitions"):
        st.table(pd.DataFrame([
            ("EBIT / TEV", "EBIT ÷ (Market cap + Debt − Cash)", "Cheapness"),
            ("GP / A", "(Revenue − COGS) ÷ Total assets", "Profitability"),
            ("Accruals", "(Net income − CFO) ÷ Total assets", "Earnings quality"),
            ("Altman Z", "1.2·WC/TA + 1.4·RE/TA + 3.3·EBIT/TA + 0.6·MV/TL + Sales/TA", "Distress; above 3 is safe, below 1.8 is risky"),
            ("Piotroski F", "9 pass/fail signals: profit, cash flow, leverage, liquidity, dilution, margin, turnover", "Strength, 0-9")],
            columns=["Ratio", "Formula", "Reads as"]).set_index("Ratio"))
