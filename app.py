"""
Ledger Lens - ACCT 3343 Long Analysis App
=========================================
SELL side  - "Integrity Alerts": earnings-quality and distress red flags
             (Ch3 STA, Ch3 SNOA, Ch3 Beneish PMAN, Ch4 Altman Z).
BUY side   - "Quality at a Fair Price": financially strong firms
             (Ch6 Piotroski F-Score gate) ranked on quality (Ch2 GPA)
             plus a value yield (Ch7 Enterprise / FCF yield or Ch2 B/M).

The two sides use different measures, so BUY is not SELL flipped.
Every formula follows the course notebooks. Missing inputs stay missing:
a firm without the inputs for a measure is never treated as if the measure were 0.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Ledger Lens | ACCT 3343", page_icon="🔎", layout="wide")

DATA_FILE = "universe.csv"

# My 60 Second Pitch companies (Adobe and Cintas) can never be recommendations: removed here.
PITCH_COMPANY_TICKERS = {"ADBE", "CTAS"}

FINANCIAL_SECTOR = "Financial Services"
MIN_SECTOR_OBS = 3            # course rule for sector de-meaning
ALTMAN_DISTRESS = 1.81        # Altman (1968) distress-zone boundary
ALTMAN_SAFE = 2.99

TEXT_COLUMNS = {"ticker", "fiscal_period_end", "company_name", "sector", "industry",
                "exchange", "financial_currency"}

# --------------------------------------------------------------------------------------
# Written investment conclusions. These are my own words, written after reading
# the drill-down for each company. The app shows them in the "Investment case" tab.
# --------------------------------------------------------------------------------------
CONCLUSIONS = {
    "SELL": {
        "SMCI": (
            "Super Micro is the clearest SELL in the screen. In fiscal 2026 revenue rose 78% to $39.1B and "
            "net income was $2.2B, but operating cash flow was -$6.8B, so STA (0.30) is the highest in the "
            "universe. The gap is working capital: receivables almost tripled to $6.1B (DSRI 1.56) and "
            "inventory went from $4.7B to $12.9B. PMAN is about 0.60, far above every peer. Earnings are being "
            "booked well before cash comes in, and the company has a history of restatement concerns. "
            "Altman Z (3.5) says it is not in distress, so this is an earnings-quality short, not a "
            "bankruptcy call. What would prove me wrong: inventory converting to cash and positive CFO next year."
        ),
        "CRWV": (
            "CoreWeave trips the PMAN and distress flags. Revenue grew 2.7x to $5.1B, but receivables grew "
            "faster (DSRI 2.84), gross margin shrank (GMI 1.65) and SG&A grew faster than sales (SGAI 2.17), "
            "which gives a manipulation probability of about 0.57. Altman Z is 0.28, deep in the distress "
            "zone: working capital is negative, EBIT is roughly zero against $49B of assets, and the business "
            "has never earned a profit (net loss of $1.2B). Its value rests on AI data-centre demand staying "
            "strong long enough to refinance heavy debt-funded capex. Risk to the call: a long-term contract "
            "base with large customers could make the balance sheet look worse than the business is."
        ),
        "FTAI": (
            "FTAI Aviation reported $0.50B of net income in 2025 but -$0.31B of operating cash flow, the "
            "second year in a row of negative CFO. STA (0.19) is in the top 1% of the universe and SNOA is "
            "high (0.80), meaning profits are building up as operating assets rather than cash. Inventory "
            "more than doubled to $1.19B and AQI is 1.78, so a growing share of assets is harder to value. "
            "Book equity is only $0.33B on $4.4B of assets. Altman Z is fine because the share price is high "
            "(MVE/TL about 5), so the risk is a de-rating if cash conversion does not improve, not distress."
        ),
        "WMG": (
            "Warner Music is the only firm with three red flags, but I see it as the weakest SELL on the list. "
            "Its flags come from sector-relative ranking: SNOA and PMAN are high compared with other media "
            "companies, and Altman Z (1.71) sits just under the distress line, mainly because retained "
            "earnings and working capital are negative. In absolute terms PMAN is low (0.009), cash flow "
            "($0.87B) exceeds net income ($0.74B) and the F-Score is a perfect 9. I would size this small or "
            "watch it rather than short it. It shows why the score needs a human read."
        ),
    },
    "BUY": {
        "FICO": (
            "Fair Isaac ranks first on the combined GPA + enterprise-yield rank. Gross profit is larger "
            "than total assets (GPA 1.05) because the FICO score is a near-monopoly that needs almost no "
            "capital. Revenue grew 27% to $2.53B and operating cash flow ($1.07B) is above net income "
            "($0.83B), so the earnings are backed by cash (STA -0.11). F-Score 8. Equity is negative "
            "(-$3.9B), but that comes from buybacks, not losses, and retained earnings are strong (RE/TA 2.6). "
            "Main risk: regulators or credit bureaus pushing back on its pricing power."
        ),
        "TPR": (
            "Tapestry (Coach, Kate Spade) combines very high gross profitability (GPA 0.93) with a 7.2% "
            "enterprise yield and an 8 F-Score. Net income recovered to $1.53B in fiscal 2026 after a "
            "weak year, and operating cash flow of $1.98B is higher still, so earnings quality is good "
            "(STA -0.07). Receivables are flat while sales grew 14% (DSRI 0.87), the opposite of the SELL "
            "names. The risk is that luxury demand is cyclical and the brand-led margin is what the market "
            "is paying for."
        ),
        "HCA": (
            "HCA Healthcare is a large, steady BUY: revenue up 7.5% to $73.1B, net income $6.8B and operating "
            "cash flow $12.6B, almost double earnings, so accruals are strongly negative (STA -0.10). It "
            "earns an 8.2% enterprise yield, among the highest of the BUY names, with an F-Score of 7. "
            "Negative equity reflects years of buybacks funded by debt, which is why Altman Z (2.7) is in the "
            "grey zone; the cash flow covers that leverage comfortably today. Risk: changes to Medicaid or "
            "insurer reimbursement."
        ),
        "INTU": (
            "Intuit has the strongest cash backing in the BUY list: fiscal 2026 operating cash flow of $8.8B "
            "against net income of $4.6B, an 11.1% free-cash-flow yield and STA of -0.12. Revenue grew 14% "
            "and Altman Z is 4.9, so there is no balance-sheet stress. GPA (0.47) is lower than FICO or "
            "Tapestry because the balance sheet carries acquisition goodwill, but the value side makes up "
            "for it. PMAN could not be computed (missing accrual lines), so the zero-red-flag result is partly "
            "untested. Risk: AI tools eroding paid tax-filing software."
        ),
    },
}


# ======================================================================================
# Helpers
# ======================================================================================
def safe_divide(numerator, denominator, positive_denominator=False):
    """Course Ch3 helper: NaN when an input is missing or the denominator is invalid."""
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")
    valid = numerator.notna() & denominator.notna()
    valid &= denominator.gt(0) if positive_denominator else denominator.ne(0)
    result = pd.Series(np.nan, index=numerator.index, dtype="float64")
    result.loc[valid] = numerator.loc[valid] / denominator.loc[valid]
    result.loc[~np.isfinite(result)] = np.nan
    return result


def col(df, name):
    """Return a column, or an all-missing column if the CSV does not have it."""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype="float64")


# ======================================================================================
# 1. Load the annual history
# ======================================================================================
@st.cache_data(show_spinner="Loading company statements...")
def load_history(path):
    df = pd.read_csv(path)
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df = df[~df["ticker"].isin(PITCH_COMPANY_TICKERS)]
    df["fiscal_period_end"] = pd.to_datetime(df["fiscal_period_end"], errors="coerce")
    df = df.dropna(subset=["fiscal_period_end"])
    for c in df.columns:
        if c not in TEXT_COLUMNS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["sector"] = df["sector"].fillna("Unclassified")
    df["company_name"] = df["company_name"].fillna(df["ticker"])
    df = (df.drop_duplicates(["ticker", "fiscal_period_end"], keep="last")
            .sort_values(["ticker", "fiscal_period_end"])
            .reset_index(drop=True))
    return df


# ======================================================================================
# 2. Measures - one function per course technique
# ======================================================================================
LAG_COLUMNS = [
    "fiscal_year", "total_revenue", "cost_of_revenue", "accounts_receivable",
    "current_assets", "net_property_plant_equipment", "total_assets",
    "depreciation_and_amortization", "selling_general_and_administration",
    "current_liabilities", "long_term_debt", "current_debt", "taxes_payable",
    "cash_and_cash_equivalents", "net_income", "operating_cash_flow",
]


def add_prior_year(h):
    """Attach last year's values. A prior year counts only if it is the
    preceding annual period (330-400 days earlier, fiscal year one less)."""
    h = h.copy()
    g = h.groupby("ticker", sort=False)
    h["prior_fiscal_period_end"] = g["fiscal_period_end"].shift(1)
    for c in LAG_COLUMNS:
        h[f"prior_{c}"] = g[c].shift(1) if c in h.columns else np.nan
    gap = (h["fiscal_period_end"] - h["prior_fiscal_period_end"]).dt.days
    h["valid_prior"] = gap.between(330, 400) & (h["fiscal_year"] - h["prior_fiscal_year"]).eq(1)
    return h


def add_gpa_bm(h):
    """Ch2: GPA = gross profit / total assets; B/M = book equity / market equity
    at the fiscal date (shares x fiscal-date close)."""
    gross_profit = col(h, "gross_profit")
    gross_profit = gross_profit.fillna(col(h, "total_revenue") - col(h, "cost_of_revenue"))
    h["GPA"] = safe_divide(gross_profit, col(h, "total_assets"), True)
    h["market_equity_fiscal"] = col(h, "ordinary_shares_number") * col(h, "fiscal_period_end_close")
    h["BM"] = safe_divide(col(h, "stockholders_equity"), h["market_equity_fiscal"], True)
    return h


def add_sta(h):
    """Ch3: STA = (net income - operating cash flow) / total assets."""
    h["STA"] = safe_divide(col(h, "net_income") - col(h, "operating_cash_flow"),
                           col(h, "total_assets"), True)
    return h


def add_snoa(h):
    """Ch3: SNOA = (operating assets - operating liabilities) / total assets, with the
    course's documented treatments for current debt, minority interest and preferred."""
    ta = col(h, "total_assets")
    cur_debt = col(h, "current_debt_and_capital_lease_obligation")
    lt_debt = col(h, "long_term_debt_and_capital_lease_obligation")
    residual_debt = col(h, "total_debt") - lt_debt
    use_residual = cur_debt.isna() & residual_debt.notna() & residual_debt.ge(-ta.abs() * 1e-9)
    cur_debt = cur_debt.where(~use_residual, residual_debt.clip(lower=0))

    minority = col(h, "minority_interest")
    minority_residual = ta - col(h, "total_liabilities_net_minority_interest") - col(h, "stockholders_equity")
    tol = ta.abs() * 1e-4
    rebuild = minority.isna() & minority_residual.notna() & minority_residual.ge(-tol)
    minority = minority.where(~rebuild, minority_residual.where(minority_residual.abs().gt(tol), 0.0))

    preferred = col(h, "preferred_stock")
    structural_zero = preferred.isna() & pd.concat(
        [ta, col(h, "common_stock_equity"), col(h, "stockholders_equity")], axis=1).notna().all(axis=1)
    preferred = preferred.where(~structural_zero, 0.0)

    operating_assets = ta - col(h, "cash_and_cash_equivalents")
    operating_liabilities = ta - cur_debt - lt_debt - minority - preferred - col(h, "common_stock_equity")
    h["SNOA"] = safe_divide(operating_assets - operating_liabilities, ta, True)
    return h


def add_pman(h):
    """Ch3: Beneish eight-variable probit; PMAN = N(PROBM). Needs a valid prior year.
    Not applied to Financial Services (excluded from Beneish's estimation sample)."""
    p = lambda c: col(h, f"prior_{c}")
    c = lambda n: col(h, n)
    h["DSRI"] = safe_divide(safe_divide(c("accounts_receivable"), c("total_revenue"), True),
                            safe_divide(p("accounts_receivable"), p("total_revenue"), True))
    gm_t = safe_divide(c("total_revenue") - c("cost_of_revenue"), c("total_revenue"), True)
    gm_p = safe_divide(p("total_revenue") - p("cost_of_revenue"), p("total_revenue"), True)
    h["GMI"] = safe_divide(gm_p, gm_t)
    aq_t = 1 - safe_divide(c("current_assets") + c("net_property_plant_equipment"), c("total_assets"), True)
    aq_p = 1 - safe_divide(p("current_assets") + p("net_property_plant_equipment"), p("total_assets"), True)
    h["AQI"] = safe_divide(aq_t, aq_p)
    h["SGI"] = safe_divide(c("total_revenue"), p("total_revenue"), True)
    dep_t = safe_divide(c("depreciation_and_amortization"),
                        c("depreciation_and_amortization") + c("net_property_plant_equipment"), True)
    dep_p = safe_divide(p("depreciation_and_amortization"),
                        p("depreciation_and_amortization") + p("net_property_plant_equipment"), True)
    h["DEPI"] = safe_divide(dep_p, dep_t)
    h["SGAI"] = safe_divide(safe_divide(c("selling_general_and_administration"), c("total_revenue"), True),
                            safe_divide(p("selling_general_and_administration"), p("total_revenue"), True))
    lev_t = safe_divide(c("long_term_debt") + c("current_liabilities"), c("total_assets"), True)
    lev_p = safe_divide(p("long_term_debt") + p("current_liabilities"), p("total_assets"), True)
    h["LVGI"] = safe_divide(lev_t, lev_p)
    # Many firms report no separate "Taxes Payable" or "Current Debt" line in either year.
    # When a line is absent in BOTH years its year-over-year change is zero by construction
    # (same "structural absence" logic the course applies to preferred stock). If it is
    # reported in one year but not the other, the change stays missing.
    def change(name):
        now, before = c(name), p(name)
        both_absent = now.isna() & before.isna()
        return (now - before).where(~both_absent, 0.0)

    accruals = ((c("current_assets") - p("current_assets"))
                - (c("cash_and_cash_equivalents") - p("cash_and_cash_equivalents"))
                - ((c("current_liabilities") - p("current_liabilities"))
                   - change("current_debt")
                   - change("taxes_payable"))
                - c("depreciation_and_amortization"))
    h["TATA"] = safe_divide(accruals, c("total_assets"), True)

    parts = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "TATA", "LVGI"]
    ok = h["valid_prior"] & h["sector"].ne(FINANCIAL_SECTOR) & h[parts].notna().all(axis=1)
    probm = (-4.84 + 0.920 * h["DSRI"] + 0.528 * h["GMI"] + 0.404 * h["AQI"] + 0.892 * h["SGI"]
             + 0.115 * h["DEPI"] - 0.172 * h["SGAI"] + 4.679 * h["TATA"] - 0.327 * h["LVGI"])
    h["PROBM"] = probm.where(ok)
    nd = NormalDist()
    h["PMAN"] = h["PROBM"].map(lambda v: nd.cdf(v) if pd.notna(v) else np.nan)
    return h


def add_altman(h):
    """Ch4: Z = 1.2 WC/TA + 1.4 RE/TA + 3.3 EBIT/TA + 0.6 MVE/TL + 1.0 Sales/TA.
    MVE at the fiscal date; working capital and liabilities use the course fallbacks."""
    ta = col(h, "total_assets")
    wc = col(h, "working_capital").fillna(col(h, "current_assets") - col(h, "current_liabilities"))
    tl = col(h, "total_liabilities").fillna(col(h, "total_liabilities_net_minority_interest"))
    h["Z_WC"] = safe_divide(wc, ta, True)
    h["Z_RE"] = safe_divide(col(h, "retained_earnings"), ta, True)
    h["Z_EBIT"] = safe_divide(col(h, "ebit"), ta, True)
    h["Z_MVE"] = safe_divide(h["market_equity_fiscal"], tl, True)
    h["Z_SALES"] = safe_divide(col(h, "total_revenue"), ta, True)
    h["Altman_Z"] = (1.2 * h["Z_WC"] + 1.4 * h["Z_RE"] + 3.3 * h["Z_EBIT"]
                     + 0.6 * h["Z_MVE"] + 1.0 * h["Z_SALES"])
    return h


F_SIGNALS = ["F_ROA", "F_CFO", "F_DROA", "F_ACCRUAL", "F_DLEV",
             "F_DLIQ", "F_EQ", "F_DGM", "F_DAT"]


def add_fscore(h):
    """Ch6: Piotroski's nine binary signals; scaled by beginning-of-year assets.
    The score exists only when all nine signals can be evaluated."""
    g = h.groupby("ticker", sort=False)
    gap = (h["fiscal_period_end"] - h["prior_fiscal_period_end"]).dt.days
    pair = gap.between(350, 380) & (h["fiscal_year"] - h["prior_fiscal_year"]).eq(1)
    begin_assets = col(h, "prior_total_assets").where(pair)

    h["ROA"] = safe_divide(col(h, "net_income"), begin_assets, True)
    h["CFO_TA"] = safe_divide(col(h, "operating_cash_flow"), begin_assets, True)
    lt = col(h, "long_term_debt")
    h["Leverage"] = safe_divide(lt.where(lt.ge(0)), col(h, "total_assets"), True)
    ca = col(h, "current_assets")
    h["Liquidity"] = safe_divide(ca.where(ca.ge(0)), col(h, "current_liabilities"), True)
    h["Gross_Margin"] = safe_divide(col(h, "total_revenue") - col(h, "cost_of_revenue"),
                                    col(h, "total_revenue"), True)
    rev = col(h, "total_revenue")
    h["Asset_Turnover"] = safe_divide(rev.where(rev.ge(0)), begin_assets, True)
    for m in ["ROA", "Leverage", "Liquidity", "Gross_Margin", "Asset_Turnover"]:
        h[f"d_{m}"] = h[m] - g[m].shift(1).where(pair)

    def indicator(left, right=0.0, greater=True):
        right = right if isinstance(right, pd.Series) else pd.Series(right, index=left.index)
        valid = np.isfinite(left) & np.isfinite(right)
        out = (left > right) if greater else (left < right)
        return out.astype("float").where(valid)

    equity = col(h, "net_common_stock_issuance")
    fallback = (equity.isna() & col(h, "issuance_of_capital_stock").ge(0)
                & col(h, "repurchase_of_capital_stock").le(0))
    equity = equity.where(~fallback, col(h, "issuance_of_capital_stock")
                          + col(h, "repurchase_of_capital_stock"))

    h["F_ROA"] = indicator(h["ROA"])
    h["F_CFO"] = indicator(h["CFO_TA"])
    h["F_DROA"] = indicator(h["d_ROA"])
    h["F_ACCRUAL"] = indicator(h["CFO_TA"], h["ROA"])
    h["F_DLEV"] = indicator(h["d_Leverage"], greater=False)
    h["F_DLIQ"] = indicator(h["d_Liquidity"])
    h["F_EQ"] = equity.le(0).astype("float").where(equity.notna())
    h["F_DGM"] = indicator(h["d_Gross_Margin"])
    h["F_DAT"] = indicator(h["d_Asset_Turnover"])
    h["F_Score"] = h[F_SIGNALS].sum(axis=1, min_count=9)
    return h


def add_yields(h):
    """Ch7: yields on current market cap and total enterprise value (TEV)."""
    mcap = col(h, "current_market_cap").where(col(h, "current_market_cap") > 0)
    debt = col(h, "current_debt_and_capital_lease_obligation") + col(h, "long_term_debt_and_capital_lease_obligation")
    tev = mcap + debt - col(h, "cash_and_cash_equivalents")
    tev = tev.where(tev > 0)
    h["TEV"] = tev
    h["Earnings_Yield"] = col(h, "net_income") / mcap
    h["Enterprise_Yield"] = col(h, "ebit") / tev
    h["FCF"] = col(h, "operating_cash_flow") - col(h, "capital_expenditure").abs()
    h["FCF_Yield"] = h["FCF"] / tev
    return h


@st.cache_data(show_spinner="Calculating course measures for every company...")
def build_measures(path):
    h = load_history(path)
    h = add_prior_year(h)
    for step in (add_gpa_bm, add_sta, add_snoa, add_pman, add_altman, add_fscore, add_yields):
        h = step(h)
    latest = h.groupby("ticker", sort=False).tail(1).reset_index(drop=True)
    latest["market_cap_b"] = col(latest, "current_market_cap") / 1e9
    return h, latest


# ======================================================================================
# 3. Screening logic (re-runs every time a filter moves)
# ======================================================================================
def percentile_in_universe(values, groups=None, demean=False):
    """Percentile (0-100) of each firm within the screened universe.
    With demean=True the measure is first expressed relative to its sector mean
    (Ch3 de-meaning; sectors with fewer than 3 valid firms are left missing)."""
    v = values.copy()
    if demean and groups is not None:
        n = v.groupby(groups).transform("count")
        v = (v - v.groupby(groups).transform("mean")).where(n >= MIN_SECTOR_OBS)
    return v.rank(pct=True) * 100


def run_screen(base, s):
    u = base.copy()
    u = u[u["sector"].isin(s["sectors"])]
    u = u[col(u, "market_cap_b").ge(s["min_cap_b"])]
    if s["exclude_financials"]:
        u = u[u["sector"].ne(FINANCIAL_SECTOR)]
    u = u.reset_index(drop=True)

    # ---- SELL: four red flags ----------------------------------------------------
    for m in ["STA", "SNOA", "PMAN"]:
        u[f"{m}_pct"] = percentile_in_universe(u[m], u["sector"], s["demean"])
    u["Z_pct_low"] = percentile_in_universe(-u["Altman_Z"])  # high = more distressed

    flags = pd.DataFrame({
        "flag_STA": u["STA_pct"] >= s["sta_pct"],
        "flag_SNOA": u["SNOA_pct"] >= s["snoa_pct"],
        "flag_PMAN": u["PMAN_pct"] >= s["pman_pct"],
        "flag_DISTRESS": u["Altman_Z"] < s["z_cutoff"],
    })
    evaluable = pd.DataFrame({
        "flag_STA": u["STA_pct"].notna(),
        "flag_SNOA": u["SNOA_pct"].notna(),
        "flag_PMAN": u["PMAN_pct"].notna(),
        "flag_DISTRESS": u["Altman_Z"].notna(),
    })
    for c in flags:
        u[c] = flags[c] & evaluable[c]
    u["red_flags"] = flags.where(evaluable, False).sum(axis=1).astype(int)
    u["flags_evaluable"] = evaluable.sum(axis=1).astype(int)
    u["risk_intensity"] = u[["STA_pct", "SNOA_pct", "PMAN_pct", "Z_pct_low"]].mean(axis=1, skipna=True)
    u["SELL"] = u["red_flags"] >= s["n_flags"]

    # ---- BUY: F-Score gate, then quality + value combined rank (Ch2 style) ----------
    value_col = s["value_measure"]
    gate = (u["F_Score"] >= s["min_f"]) & u["GPA"].notna() & u[value_col].notna()
    if value_col in ("Enterprise_Yield", "FCF_Yield"):
        gate &= u[value_col] > 0          # negative yield = no earnings / cash to buy
    if s["clean_buy"]:
        gate &= u["red_flags"].eq(0)
    gate &= ~u["SELL"]
    u["BUY_eligible"] = gate
    u["GPA_rank"] = np.nan
    u["Value_rank"] = np.nan
    u.loc[gate, "GPA_rank"] = u.loc[gate, "GPA"].rank(ascending=False, method="min")
    u.loc[gate, "Value_rank"] = u.loc[gate, value_col].rank(ascending=False, method="min")
    u["Combined_rank"] = u["GPA_rank"] + u["Value_rank"]
    u["BUY_rank"] = u["Combined_rank"].rank(method="first")
    u["BUY"] = gate & (u["BUY_rank"] <= s["top_k"])
    u["quality_value_score"] = (percentile_in_universe(u["GPA"])
                                + percentile_in_universe(u[value_col])) / 2

    u["Signal"] = np.select([u["SELL"], u["BUY"]], ["SELL", "BUY"], default="Neutral")
    return u


def conviction_scores(base, s):
    """Robustness check: re-run the screen under nearby settings and record how often
    each firm keeps its signal. SELL: 4 percentile cutoffs x 3 Altman cutoffs = 12 runs.
    BUY: 3 F-Score minimums x 3 value lenses = 9 runs. Everything else stays as chosen."""
    sell_hits, buy_hits = {}, {}
    sell_runs = [(p, z) for p in (80, 85, 90, 95) for z in (1.5, ALTMAN_DISTRESS, 2.2)]
    for p, z in sell_runs:
        alt = dict(s, sta_pct=p, snoa_pct=p, pman_pct=p, z_cutoff=z)
        for t in run_screen(base, alt).query("SELL")["ticker"]:
            sell_hits[t] = sell_hits.get(t, 0) + 1
    buy_runs = [(f, v) for f in (s["min_f"] - 1, s["min_f"], s["min_f"] + 1)
                for v in ("Enterprise_Yield", "FCF_Yield", "BM")]
    for f, v in buy_runs:
        alt = dict(s, min_f=min(max(f, 0), 9), value_measure=v)
        for t in run_screen(base, alt).query("BUY")["ticker"]:
            buy_hits[t] = buy_hits.get(t, 0) + 1
    return (pd.Series(sell_hits, dtype=float) / len(sell_runs),
            pd.Series(buy_hits, dtype=float) / len(buy_runs),
            len(sell_runs), len(buy_runs))


# ======================================================================================
# 4. Page
# ======================================================================================
st.markdown("""
<style>
.block-container {padding-top: 3rem;}
.lens-banner {background: linear-gradient(90deg,#0f2a2e 0%,#174a4f 100%); color:#f4efe6;
  padding: 1.1rem 1.4rem; border-radius: 10px; margin-bottom: 1rem;}
.lens-banner h1 {color:#f4efe6; font-size: 1.9rem; margin: 0 0 .2rem 0;}
.lens-banner p {margin: 0; opacity: .85;}
.pill {display:inline-block; padding:.1rem .55rem; border-radius:999px; font-size:.8rem; font-weight:600;}
.pill-sell {background:#fbe3dc; color:#9a2e12;}
.pill-buy {background:#dcefe9; color:#145c4a;}
</style>
<div class="lens-banner">
  <h1>🔎 Ledger Lens</h1>
  <p>Which large US companies show accounting red flags worth selling, and which pair financial
  strength with quality and a fair price? Course techniques from ACCT 3343, applied to real filings.</p>
</div>
""", unsafe_allow_html=True)

try:
    history, base = build_measures(DATA_FILE)
except FileNotFoundError:
    st.error("universe.csv was not found next to app.py. Run build_universe.ipynb in Colab and upload the CSV.")
    st.stop()

all_sectors = sorted(base["sector"].dropna().unique())

# ----------------------------------- sidebar -------------------------------------------
with st.sidebar:
    st.header("Screen settings")
    st.caption("Every control re-runs the whole screen.")

    st.subheader("Universe")
    sectors = st.multiselect("Sectors to include", all_sectors, default=all_sectors)
    min_cap_b = st.slider("Minimum market cap ($ billions)", 0.0, 50.0, 1.0, 0.5)
    exclude_financials = st.toggle(
        "Exclude Financial Services", value=True,
        help="Accrual, SNOA, Beneish and Altman models were built for industrial firms; "
             "bank balance sheets are not comparable.")

    st.subheader("🔴 SELL: integrity red flags")
    demean = st.toggle("Compare within sector (de-meaned)", value=True,
                       help="Ch3: rank each accrual measure relative to the firm's sector average, "
                            "so capital-heavy industries are not flagged just for their business model.")
    sta_pct = st.slider("STA flag: at or above percentile", 50, 99, 90)
    snoa_pct = st.slider("SNOA flag: at or above percentile", 50, 99, 90)
    pman_pct = st.slider("PMAN flag: at or above percentile", 50, 99, 90)
    z_cutoff = st.slider("Distress flag: Altman Z below", 0.0, 4.0, ALTMAN_DISTRESS, 0.01)
    n_flags = st.slider("Red flags required for SELL", 1, 4, 2)

    st.subheader("🟢 BUY: quality at a fair price")
    min_f = st.slider("Minimum Piotroski F-Score", 0, 9, 7)
    value_label = st.radio("Value lens", ["Enterprise yield (EBIT/TEV)", "Free-cash-flow yield",
                                          "Book-to-market"], index=0)
    value_measure = {"Enterprise yield (EBIT/TEV)": "Enterprise_Yield",
                     "Free-cash-flow yield": "FCF_Yield",
                     "Book-to-market": "BM"}[value_label]
    clean_buy = st.toggle("BUY must have zero red flags", value=True)
    top_k = st.slider("Number of BUY names", 5, 50, 20)

settings = dict(sectors=sectors, min_cap_b=min_cap_b, exclude_financials=exclude_financials,
                demean=demean, sta_pct=sta_pct, snoa_pct=snoa_pct, pman_pct=pman_pct,
                z_cutoff=z_cutoff, n_flags=n_flags, min_f=min_f, value_measure=value_measure,
                clean_buy=clean_buy, top_k=top_k)

if not sectors:
    st.warning("Pick at least one sector.")
    st.stop()

u = run_screen(base, settings)
sell = u[u["SELL"]].sort_values(["red_flags", "risk_intensity"], ascending=[False, False])
buy = u[u["BUY"]].sort_values("BUY_rank")

with st.spinner("Stress-testing every signal under nearby settings..."):
    sell_conv, buy_conv, n_sell_runs, n_buy_runs = conviction_scores(base, settings)
u["SELL_conviction"] = u["ticker"].map(sell_conv).fillna(0.0) * 100
u["BUY_conviction"] = u["ticker"].map(buy_conv).fillna(0.0) * 100
sell = u[u["SELL"]].sort_values(["SELL_conviction", "red_flags", "risk_intensity"], ascending=False)
buy = u[u["BUY"]].sort_values("BUY_rank")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Companies screened", f"{len(u):,}")
m2.metric("SELL candidates", len(sell))
m3.metric("BUY candidates", len(buy))
m4.metric("Pass F-Score gate", int((u["F_Score"] >= min_f).sum()))
m5.metric("Median Altman Z", f"{u['Altman_Z'].median():.2f}" if u["Altman_Z"].notna().any() else "n/a")

tab_sell, tab_buy, tab_robust, tab_map, tab_dossier, tab_case, tab_method = st.tabs(
    ["🔴 SELL: Integrity Alerts", "🟢 BUY: Quality at a Fair Price", "🧪 Robustness test",
     "🗺️ Risk vs Value map", "📁 Company dossier", "✍️ Investment case", "📐 Method & data"])

pct = lambda x: f"{x:.0f}"
fmt3 = "%.3f"

with tab_sell:
    st.subheader("Firms whose reported earnings look least backed by cash or most stretched")
    st.caption(f"A firm is SELL when it carries at least {n_flags} of 4 red flags. "
               f"{'Accrual percentiles are within-sector. ' if demean else ''}"
               "Flags a firm cannot be tested on (missing inputs) are not counted as clean or dirty: "
               "see 'Flags testable'.")
    if sell.empty:
        st.info("No company meets the SELL rule with these settings. Lower the percentiles or require fewer flags.")
    else:
        show = sell[["ticker", "company_name", "sector", "SELL_conviction", "red_flags", "flags_evaluable",
                     "STA", "STA_pct", "SNOA", "SNOA_pct", "PMAN", "PMAN_pct", "Altman_Z",
                     "market_cap_b"]].copy()
        st.dataframe(
            show, hide_index=True, width="stretch",
            column_config={
                "ticker": "Ticker", "company_name": "Company", "sector": "Sector",
                "SELL_conviction": st.column_config.ProgressColumn(
                    "Conviction", min_value=0, max_value=100, format="%.0f%%",
                    help=f"Share of {n_sell_runs} nearby settings in which this firm is still a SELL"),
                "red_flags": st.column_config.ProgressColumn("Red flags", min_value=0, max_value=4, format="%d"),
                "flags_evaluable": st.column_config.NumberColumn("Flags testable", format="%d"),
                "STA": st.column_config.NumberColumn("STA", format=fmt3),
                "STA_pct": st.column_config.NumberColumn("STA pctl", format="%.0f"),
                "SNOA": st.column_config.NumberColumn("SNOA", format=fmt3),
                "SNOA_pct": st.column_config.NumberColumn("SNOA pctl", format="%.0f"),
                "PMAN": st.column_config.NumberColumn("PMAN", format="%.3f"),
                "PMAN_pct": st.column_config.NumberColumn("PMAN pctl", format="%.0f"),
                "Altman_Z": st.column_config.NumberColumn("Altman Z", format="%.2f"),
                "market_cap_b": st.column_config.NumberColumn("Mkt cap $B", format="%.1f"),
            })
        flag_counts = pd.Series({
            "High STA": int(u["flag_STA"].sum()), "High SNOA": int(u["flag_SNOA"].sum()),
            "High PMAN": int(u["flag_PMAN"].sum()), "Distress (Z)": int(u["flag_DISTRESS"].sum())})
        st.plotly_chart(px.bar(flag_counts, orientation="h", labels={"value": "Firms flagged", "index": ""},
                               color_discrete_sequence=["#c4522a"], height=240,
                               title="How many firms trip each red flag").update_layout(showlegend=False),
                        width="stretch")

with tab_buy:
    st.subheader("Financially strong firms with high gross profitability, at a fair price")
    st.caption(f"Gate: F-Score ≥ {min_f}{', zero red flags' if clean_buy else ''}, not a SELL. "
               f"Ranked on GPA rank + {value_label} rank (lower combined rank is better), top {top_k} shown.")
    if buy.empty:
        st.info("No company passes the BUY gate. Lower the minimum F-Score or allow firms with a red flag.")
    else:
        st.dataframe(
            buy[["BUY_rank", "ticker", "company_name", "sector", "BUY_conviction", "F_Score", "GPA", "GPA_rank",
                 value_measure, "Value_rank", "Combined_rank", "market_cap_b"]],
            hide_index=True, width="stretch",
            column_config={
                "BUY_rank": st.column_config.NumberColumn("#", format="%d"),
                "ticker": "Ticker", "company_name": "Company", "sector": "Sector",
                "BUY_conviction": st.column_config.ProgressColumn(
                    "Conviction", min_value=0, max_value=100, format="%.0f%%",
                    help=f"Share of {n_buy_runs} nearby settings in which this firm is still a BUY"),
                "F_Score": st.column_config.NumberColumn("F-Score", format="%d"),
                "GPA": st.column_config.NumberColumn("GPA", format=fmt3),
                "GPA_rank": st.column_config.NumberColumn("GPA rank", format="%d"),
                value_measure: st.column_config.NumberColumn(value_label, format=fmt3),
                "Value_rank": st.column_config.NumberColumn("Value rank", format="%d"),
                "Combined_rank": st.column_config.NumberColumn("Combined", format="%d"),
                "market_cap_b": st.column_config.NumberColumn("Mkt cap $B", format="%.1f"),
            })
        fdist = u["F_Score"].dropna().astype(int).value_counts().reindex(range(10), fill_value=0)
        st.plotly_chart(px.bar(x=fdist.index, y=fdist.values, height=240,
                               labels={"x": "F-Score", "y": "Firms"},
                               color=[ "Passes gate" if i >= min_f else "Below gate" for i in fdist.index],
                               color_discrete_map={"Passes gate": "#1f7a63", "Below gate": "#c9c3b8"},
                               title="F-Score distribution in the screened universe"),
                        width="stretch")

with tab_robust:
    st.subheader("Is each call real, or an artefact of one slider setting?")
    st.caption(f"The whole screen is re-run {n_sell_runs} times for SELL (percentile cutoffs 80/85/90/95 × "
               f"Altman cutoffs 1.5/1.81/2.2) and {n_buy_runs} times for BUY (F-Score minimum ±1 × all three "
               "value lenses). Conviction = share of those runs in which the firm keeps its signal. "
               "Every other setting stays as you chose it in the sidebar.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SELL names robust in every run", int((sell["SELL_conviction"] >= 99.9).sum()))
    c2.metric("SELL names that are fragile (<50%)", int((sell["SELL_conviction"] < 50).sum()))
    c3.metric("BUY names robust in every run", int((buy["BUY_conviction"] >= 99.9).sum()))
    c4.metric("BUY names that are fragile (<50%)", int((buy["BUY_conviction"] < 50).sum()))
    left, right = st.columns(2)
    with left:
        rs = sell.nlargest(15, "SELL_conviction")[["ticker", "SELL_conviction"]].iloc[::-1]
        st.plotly_chart(px.bar(rs, x="SELL_conviction", y="ticker", orientation="h", height=460,
                               range_x=[0, 100], color_discrete_sequence=["#c4522a"],
                               labels={"SELL_conviction": "% of runs still SELL", "ticker": ""},
                               title="Most robust SELL calls"), width="stretch")
    with right:
        rb = buy.nlargest(15, "BUY_conviction")[["ticker", "BUY_conviction"]].iloc[::-1]
        st.plotly_chart(px.bar(rb, x="BUY_conviction", y="ticker", orientation="h", height=460,
                               range_x=[0, 100], color_discrete_sequence=["#1f7a63"],
                               labels={"BUY_conviction": "% of runs still BUY", "ticker": ""},
                               title="Most robust BUY calls"), width="stretch")
    near = u[(~u["SELL"]) & (u["SELL_conviction"] >= 50)].sort_values("SELL_conviction", ascending=False)
    if not near.empty:
        st.markdown("**Watch list:** not a SELL under your current settings, but flagged in at least half "
                    "of the nearby runs.")
        st.dataframe(near[["ticker", "company_name", "sector", "SELL_conviction", "red_flags"]].head(15),
                     hide_index=True, width="stretch",
                     column_config={"ticker": "Ticker", "company_name": "Company", "sector": "Sector",
                                    "SELL_conviction": st.column_config.ProgressColumn(
                                        "SELL in % of runs", min_value=0, max_value=100, format="%.0f%%"),
                                    "red_flags": st.column_config.NumberColumn("Flags now", format="%d")})
    st.markdown("**How to read it.** A screen built on percentile cutoffs can always produce a list; the "
                "question is whether the list survives small, reasonable changes to the cutoffs. High-conviction "
                "names are the ones I would act on; low-conviction names need the dossier to justify them.")

with tab_map:
    st.subheader("Where every company sits: accounting risk vs. quality-and-value")
    st.caption("Up = more red-flag pressure (average percentile across STA, SNOA, PMAN and low Altman Z). "
               "Right = better GPA and value-lens percentiles. Move a slider and the colours update.")
    plot = u.dropna(subset=["risk_intensity", "quality_value_score"]).copy()
    plot["size"] = plot["market_cap_b"].clip(lower=1).fillna(1) ** 0.5
    fig = px.scatter(plot, x="quality_value_score", y="risk_intensity", color="Signal",
                     size="size", size_max=22, hover_name="ticker",
                     hover_data={"company_name": True, "sector": True, "red_flags": True,
                                 "F_Score": True, "size": False},
                     color_discrete_map={"SELL": "#c4522a", "BUY": "#1f7a63", "Neutral": "#c9c3b8"},
                     category_orders={"Signal": ["SELL", "BUY", "Neutral"]},
                     labels={"quality_value_score": "Quality + value percentile",
                             "risk_intensity": "Red-flag intensity percentile"},
                     height=560)
    fig.add_hline(y=50, line_dash="dot", line_color="#888")
    fig.add_vline(x=50, line_dash="dot", line_color="#888")
    st.plotly_chart(fig, width="stretch")
    by_sector = (u.groupby("sector")[["SELL", "BUY"]].sum().astype(int)
                 .join(u.groupby("sector").size().rename("Screened")))
    by_sector = by_sector[by_sector["Screened"] > 0].sort_values("Screened", ascending=False)
    st.plotly_chart(px.bar(by_sector.reset_index(), x="sector", y=["SELL", "BUY"], barmode="group",
                           color_discrete_map={"SELL": "#c4522a", "BUY": "#1f7a63"}, height=320,
                           labels={"value": "Firms", "sector": "", "variable": ""},
                           title="Signals by sector"), width="stretch")

with tab_dossier:
    st.subheader("Company dossier")
    order = list(sell["ticker"]) + list(buy["ticker"]) + sorted(set(u["ticker"]) - set(sell["ticker"]) - set(buy["ticker"]))
    labels = {r.ticker: f"{r.ticker} - {r.company_name} ({r.Signal})" for r in u.itertuples()}
    pick = st.selectbox("Choose a company (SELL names first, then BUY)", order,
                        format_func=lambda t: labels.get(t, t))
    r = u.set_index("ticker").loc[pick]
    pill = {"SELL": "pill-sell", "BUY": "pill-buy"}.get(r["Signal"], "")
    st.markdown(f"### {r['company_name']}  <span class='pill {pill}'>{r['Signal']}</span>",
                unsafe_allow_html=True)
    st.caption(f"{r['sector']} · {r.get('industry', '')} · fiscal year ended "
               f"{pd.Timestamp(r['fiscal_period_end']).date()} · market cap ${r['market_cap_b']:.1f}B")

    def show_num(v, f="{:.3f}"):
        return "n/a" if pd.isna(v) else f.format(v)

    a, b, c, d = st.columns(4)
    a.metric("STA", show_num(r["STA"]), f"pctl {show_num(r['STA_pct'], '{:.0f}')}", delta_color="off")
    b.metric("SNOA", show_num(r["SNOA"]), f"pctl {show_num(r['SNOA_pct'], '{:.0f}')}", delta_color="off")
    c.metric("PMAN", show_num(r["PMAN"]), f"pctl {show_num(r['PMAN_pct'], '{:.0f}')}", delta_color="off")
    zone = ("n/a" if pd.isna(r["Altman_Z"]) else "distress" if r["Altman_Z"] < ALTMAN_DISTRESS
            else "grey" if r["Altman_Z"] < ALTMAN_SAFE else "safe")
    d.metric("Altman Z", show_num(r["Altman_Z"], "{:.2f}"), f"{zone} zone", delta_color="off")
    st.caption(f"Robustness: SELL in {r['SELL_conviction']:.0f}% of {n_sell_runs} nearby settings, "
               f"BUY in {r['BUY_conviction']:.0f}% of {n_buy_runs}.")
    a, b, c, d = st.columns(4)
    a.metric("F-Score", show_num(r["F_Score"], "{:.0f}"))
    b.metric("GPA", show_num(r["GPA"]))
    c.metric("Enterprise yield", show_num(r["Enterprise_Yield"], "{:.1%}"))
    d.metric("FCF yield", show_num(r["FCF_Yield"], "{:.1%}"))

    left, right = st.columns(2)
    with left:
        st.markdown("**Beneish components** (1.0 = no change from last year)")
        ben = pd.DataFrame({"Component": ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "LVGI", "TATA"],
                            "Value": [r[k] for k in ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "LVGI", "TATA"]],
                            "Above 1.0 means": ["receivables growing faster than sales", "gross margin shrinking",
                                         "more soft / intangible assets", "sales growth",
                                         "slower depreciation", "SG&A rising vs sales",
                                         "more leverage", "accruals / total assets"]})
        st.dataframe(ben, hide_index=True, width="stretch",
                     column_config={"Value": st.column_config.NumberColumn(format="%.3f")})
        st.markdown("**Altman Z building blocks**")
        st.dataframe(pd.DataFrame({
            "Ratio": ["WC/TA ×1.2", "RE/TA ×1.4", "EBIT/TA ×3.3", "MVE/TL ×0.6", "Sales/TA ×1.0"],
            "Value": [r["Z_WC"], r["Z_RE"], r["Z_EBIT"], r["Z_MVE"], r["Z_SALES"]]}),
            hide_index=True, width="stretch",
            column_config={"Value": st.column_config.NumberColumn(format="%.3f")})
    with right:
        st.markdown("**Piotroski signals** (1 = good news)")
        names = ["ROA > 0", "CFO > 0", "ROA improved", "CFO > ROA (accruals)", "Leverage fell",
                 "Liquidity rose", "No net share issuance", "Gross margin rose", "Asset turnover rose"]
        st.dataframe(pd.DataFrame({"Signal": names,
                                   "Score": [show_num(r[s], "{:.0f}") for s in F_SIGNALS]}),
                     hide_index=True, width="stretch")
        hist = history[history["ticker"] == pick][["fiscal_period_end", "total_revenue",
                                                    "net_income", "operating_cash_flow"]]
        hist = hist.melt("fiscal_period_end", var_name="Line", value_name="USD")
        hist["USD"] = hist["USD"] / 1e9
        hist["Line"] = hist["Line"].map({"total_revenue": "Revenue", "net_income": "Net income",
                                         "operating_cash_flow": "Operating cash flow"})
        st.plotly_chart(px.line(hist, x="fiscal_period_end", y="USD", color="Line", markers=True,
                                height=300, labels={"USD": "$ billions", "fiscal_period_end": ""},
                                title="Earnings vs. cash, by fiscal year"), width="stretch")

    note = CONCLUSIONS.get(r["Signal"], {}).get(pick)
    if note:
        st.info(note)

with tab_case:
    st.subheader("Investment case for the top names")
    st.caption("Written by me after reading each company's dossier. The scores pick the names; "
               "these notes explain what the numbers mean for the business and what could prove the call wrong.")
    left, right = st.columns(2)
    with left:
        st.markdown("#### 🔴 SELL")
        if not CONCLUSIONS["SELL"]:
            st.write("_Conclusions not written yet._")
        for t, text in CONCLUSIONS["SELL"].items():
            status = "currently flagged" if t in set(sell["ticker"]) else "not flagged under current settings"
            conv = sell_conv.get(t, 0) * 100
            status += f" · SELL in {conv:.0f}% of robustness runs"
            st.markdown(f"**{t}** · _{status}_\n\n{text}")
    with right:
        st.markdown("#### 🟢 BUY")
        if not CONCLUSIONS["BUY"]:
            st.write("_Conclusions not written yet._")
        for t, text in CONCLUSIONS["BUY"].items():
            status = "currently selected" if t in set(buy["ticker"]) else "not selected under current settings"
            conv = buy_conv.get(t, 0) * 100
            status += f" · BUY in {conv:.0f}% of robustness runs"
            st.markdown(f"**{t}** · _{status}_\n\n{text}")

with tab_method:
    st.subheader("Method and data")
    st.markdown(f"""
**Universe.** The largest US-listed companies on NYSE and Nasdaq (market cap ≥ $300M at download), pulled from
Yahoo Finance with `yfinance` in Colab: {base['ticker'].nunique():,} companies with statements,
{len(history):,} firm-years. The latest fiscal year is scored; the prior year is used for PMAN and the F-Score.
My 60 Second Pitch companies (Adobe, ADBE, and Cintas, CTAS) are removed in code. USD reporters only; one share class per company.

**SELL rule: integrity red flags (Ch3, Ch4).** A firm gets a flag for each of:
- **STA** = (net income − operating cash flow) / total assets, at or above the chosen percentile. Earnings far above cash flow.
- **SNOA** = (operating assets − operating liabilities) / total assets, at or above the chosen percentile. A bloated balance sheet from past accruals.
- **PMAN** = N(−4.84 + 0.920 DSRI + 0.528 GMI + 0.404 AQI + 0.892 SGI + 0.115 DEPI − 0.172 SGAI + 4.679 TATA − 0.327 LVGI), at or above the chosen percentile. Probability of manipulation.
- **Altman Z** = 1.2 WC/TA + 1.4 RE/TA + 3.3 EBIT/TA + 0.6 MVE/TL + 1.0 Sales/TA below the cutoff (1.81 = distress zone). MVE uses the fiscal-date price.

SELL = at least *N* flags. Percentiles are measured inside whatever universe the filters leave, optionally after
subtracting each sector's mean (sectors with fewer than {MIN_SECTOR_OBS} valid firms are left unranked).

**BUY rule: quality at a fair price (Ch2, Ch6, Ch7).** Different measures from the SELL side:
1. Gate on financial strength: **Piotroski F-Score** (nine signals, beginning-of-year assets) at or above the minimum, and not a SELL.
2. Rank survivors on **GPA** = gross profit / total assets (Ch2) and on a value lens: **Enterprise yield** = EBIT / TEV,
   **FCF yield** = (CFO − |capex|) / TEV (Ch7), or **B/M** (Ch2). TEV = market cap + debt − cash. Firms with negative yields are not eligible.
3. Add the two ranks (lower is better) and keep the top *K*.

**Robustness test.** Every signal is re-tested under {n_sell_runs} nearby SELL settings and {n_buy_runs} nearby BUY
settings; the conviction score is the share of runs in which the signal survives.

**Missing data.** Nothing is filled with zero. A measure whose inputs are missing stays missing; a red flag that
cannot be tested is neither counted nor treated as clean, and the table shows how many flags were testable.
The only substitutions are the course's documented ones (current debt from total minus long-term debt, minority
interest from the balance-sheet identity, preferred stock = 0 when structurally absent, working capital = CA − CL,
total liabilities net of minority interest), plus one of mine for PMAN: when Taxes Payable or Current Debt is not reported
in either year, its year-over-year change in TATA is taken as zero (a line that does not exist cannot change).

**Why exclude financials by default.** Banks and insurers have no meaningful working capital, gross profit or
operating-asset structure, and Beneish excluded them from his estimation sample.

**Limitations.** Yahoo data can include restatements and lacks filing dates, so this is not a point-in-time backtest.
Yields use today's market cap with last fiscal year's earnings. Percentile cutoffs are relative: a SELL is
"worse than peers," not proof of manipulation.
""")
    st.markdown("**Data coverage in the screened universe**")
    cov = pd.DataFrame({m: [100 * u[m].notna().mean()] for m in
                        ["STA", "SNOA", "PMAN", "Altman_Z", "F_Score", "GPA", "Enterprise_Yield", "FCF_Yield", "BM"]},
                       index=["Share of firms with a value"]).T
    st.dataframe(cov, width="stretch",
                 column_config={"Share of firms with a value": st.column_config.ProgressColumn(
                     min_value=0, max_value=100, format="%.0f%%")})
    st.download_button("Download the screened table (CSV)", u.to_csv(index=False).encode(),
                       "ledger_lens_screen.csv", "text/csv")
