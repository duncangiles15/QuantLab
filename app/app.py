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
