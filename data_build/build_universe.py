"""Script version of build_universe.ipynb (same code), run by GitHub Actions."""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yfinance as yf
from yfinance import EquityQuery

pd.set_option("display.max_columns", 100)

TARGET_COMPANIES = 1000          # the slides ask for 500+, closer to 1,000 is better
MIN_MARKET_CAP = 3e8             # $300 million
YEARS_TO_KEEP = 4                # annual periods per company (Yahoo usually has 4)

# My 60 Second Pitch companies cannot be app recommendations, so they are dropped here
# and again inside app.py.
PITCH_COMPANY_TICKERS = {"ADBE", "CTAS"}   # Adobe, Cintas

q = EquityQuery("and", [
    EquityQuery("eq", ["region", "us"]),
    EquityQuery("is-in", ["exchange", "NMS", "NYQ"]),
    EquityQuery("gte", ["intradaymarketcap", MIN_MARKET_CAP]),
])

tickers = []
for start in range(0, TARGET_COMPANIES, 250):          # 250 per page
    r = yf.screen(q, offset=start, size=250, sortField="intradaymarketcap")
    tickers += [x["symbol"] for x in r["quotes"]]
    time.sleep(1)

tickers = list(dict.fromkeys(t.upper() for t in tickers))
tickers = [t for t in tickers if t not in PITCH_COMPANY_TICKERS]
print(len(tickers), "companies")
print(tickers[:20])

STATEMENT_FIELDS = {
    "income_stmt": {
        "total_revenue": ["Total Revenue", "Operating Revenue"],
        "cost_of_revenue": ["Cost Of Revenue", "Reconciled Cost Of Revenue"],
        "gross_profit": ["Gross Profit"],
        "ebit": ["EBIT"],
        "operating_income": ["Operating Income", "Total Operating Income As Reported"],
        "pretax_income": ["Pretax Income"],
        "net_income": ["Net Income"],
        "selling_general_and_administration": ["Selling General And Administration",
                                               "General And Administrative Expense"],
        "interest_expense": ["Interest Expense", "Interest Expense Non Operating"],
        "diluted_eps": ["Diluted EPS"],
    },
    "balance_sheet": {
        "total_assets": ["Total Assets"],
        "current_assets": ["Current Assets", "Total Current Assets"],
        "cash_and_cash_equivalents": ["Cash And Cash Equivalents", "Cash Financial"],
        "accounts_receivable": ["Accounts Receivable", "Receivables"],
        "inventory": ["Inventory"],
        "net_property_plant_equipment": ["Net PPE", "Property Plant Equipment Net"],
        "current_liabilities": ["Current Liabilities", "Total Current Liabilities"],
        "current_debt": ["Current Debt"],
        "current_debt_and_capital_lease_obligation": ["Current Debt And Capital Lease Obligation"],
        "taxes_payable": ["Taxes Payable", "Income Tax Payable"],
        "total_liabilities": ["Total Liabilities"],
        "total_liabilities_net_minority_interest": ["Total Liabilities Net Minority Interest"],
        "long_term_debt": ["Long Term Debt"],
        "long_term_debt_and_capital_lease_obligation": ["Long Term Debt And Capital Lease Obligation"],
        "total_debt": ["Total Debt"],
        "preferred_stock": ["Preferred Stock"],
        "minority_interest": ["Minority Interest"],
        "stockholders_equity": ["Stockholders Equity"],
        "common_stock_equity": ["Common Stock Equity"],
        "retained_earnings": ["Retained Earnings"],
        "working_capital": ["Working Capital"],
        "ordinary_shares_number": ["Ordinary Shares Number"],
    },
    "cashflow": {
        "operating_cash_flow": ["Operating Cash Flow", "Total Cash From Operating Activities"],
        "capital_expenditure": ["Capital Expenditure", "Capital Expenditures"],
        "depreciation_and_amortization": ["Depreciation And Amortization",
                                          "Depreciation Amortization Depletion",
                                          "Reconciled Depreciation"],
        "issuance_of_capital_stock": ["Issuance Of Capital Stock", "Common Stock Issuance"],
        "repurchase_of_capital_stock": ["Repurchase Of Capital Stock", "Common Stock Payments"],
        "net_common_stock_issuance": ["Net Common Stock Issuance"],
        "cash_dividends_paid": ["Cash Dividends Paid", "Common Stock Dividend Paid"],
    },
}

INFO_FIELDS = {
    "company_name": ["longName", "shortName"],
    "sector": ["sector"],
    "industry": ["industry"],
    "exchange": ["exchange"],
    "financial_currency": ["financialCurrency"],
    "current_share_price": ["currentPrice", "regularMarketPrice"],
    "current_market_cap": ["marketCap"],
}


def first_present(mapping, names):
    for name in names:
        value = mapping.get(name)
        if value is not None and not (isinstance(value, float) and np.isnan(value)):
            return value
    return np.nan


def statement_value(statement, period, labels):
    if statement is None or statement.empty or period not in statement.columns:
        return np.nan
    for label in labels:
        if label in statement.index:
            value = statement.at[label, period]
            if value is not None and not pd.isna(value):
                return value
    return np.nan


def retrieve_company(symbol, retries=3):
    for attempt in range(retries):
        try:
            company = yf.Ticker(symbol)
            info = company.info or {}
            statements = {name: getattr(company, name) for name in STATEMENT_FIELDS}
            periods = set()
            for st_ in statements.values():
                if st_ is not None and not st_.empty:
                    periods.update(pd.to_datetime(st_.columns, errors="coerce"))
            periods = sorted((p for p in periods if not pd.isna(p)), reverse=True)[:YEARS_TO_KEEP]
            rows = []
            for period in periods:
                row = {"ticker": symbol,
                       "fiscal_period_end": period.date().isoformat(),
                       "fiscal_year": int(period.year)}
                for out, names in INFO_FIELDS.items():
                    row[out] = first_present(info, names)
                for st_name, fields in STATEMENT_FIELDS.items():
                    for out, labels in fields.items():
                        row[out] = statement_value(statements[st_name], period, labels)
                rows.append(row)
            return rows, None
        except Exception as error:   # rate limit or network hiccup: wait and retry
            last_error = f"{type(error).__name__}: {error}"
            time.sleep(3 * (attempt + 1))
    return [], last_error

all_rows, problems = [], []
started = time.time()
with ThreadPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(retrieve_company, t): t for t in tickers}
    for i, future in enumerate(as_completed(futures), start=1):
        rows, error = future.result()
        all_rows.extend(rows)
        if error or not rows:
            problems.append({"ticker": futures[future], "issue": error or "no annual statements"})
        if i % 100 == 0:
            print(f"{i}/{len(tickers)} done - {time.time() - started:.0f}s")

raw = pd.DataFrame(all_rows)
issues = pd.DataFrame(problems, columns=["ticker", "issue"])
print(raw["ticker"].nunique(), "companies with statements;", len(raw), "firm-years")
print(len(issues), "companies with problems")
print(issues.head(20))

retry = issues["ticker"].tolist()
if retry:
    for t in retry:
        rows, error = retrieve_company(t, retries=4)
        all_rows.extend(rows)
        time.sleep(0.5)
    raw = pd.DataFrame(all_rows).drop_duplicates(["ticker", "fiscal_period_end"])
print(raw["ticker"].nunique(), "companies with statements")

symbols = sorted(raw["ticker"].unique())
closes = []
for i in range(0, len(symbols), 200):
    chunk = symbols[i:i + 200]
    px = yf.download(chunk, period="6y", interval="1d", auto_adjust=False,
                     progress=False, threads=True)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(chunk[0])
    closes.append(px)
    time.sleep(1)
closes = pd.concat(closes, axis=1).sort_index()
closes.index = pd.to_datetime(closes.index).tz_localize(None)


def close_on_or_before(ticker, date):
    if ticker not in closes.columns:
        return np.nan
    series = closes[ticker].loc[:pd.Timestamp(date)].dropna()
    # only accept a price within 7 days of the fiscal date (weekends / holidays)
    if series.empty or (pd.Timestamp(date) - series.index[-1]).days > 7:
        return np.nan
    return float(series.iloc[-1])


raw["fiscal_period_end_close"] = [
    close_on_or_before(t, d) for t, d in zip(raw["ticker"], raw["fiscal_period_end"])
]
print(raw["fiscal_period_end_close"].notna().mean().round(3), "share of firm-years with a fiscal-date price")

universe = raw.copy()
universe = universe[~universe["ticker"].isin(PITCH_COMPANY_TICKERS)]
universe = universe.drop_duplicates(["ticker", "fiscal_period_end"])
# Ratios across firms only make sense in one currency: keep USD reporters.
non_usd = universe["financial_currency"].notna() & universe["financial_currency"].ne("USD")
print("Dropped non-USD reporters:", universe.loc[non_usd, "ticker"].nunique())
universe = universe[~non_usd]
# One row per company: drop second share classes (e.g. GOOG vs GOOGL), keeping the
# ticker the screener listed first (larger market cap).
order = {t: i for i, t in enumerate(tickers)}
universe["_order"] = universe["ticker"].map(order)
keep = (universe.sort_values("_order")
        .drop_duplicates("company_name")["ticker"])
universe = universe[universe["ticker"].isin(keep) | universe["company_name"].isna()]
universe = universe.drop(columns="_order").sort_values(["ticker", "fiscal_period_end"])

print("Companies:", universe["ticker"].nunique())
print("Firm-years:", len(universe))
print("Companies with 2+ years:", (universe.groupby("ticker").size() >= 2).sum())
print(universe["sector"].value_counts())

# Hand check one company against its 10-K
print(universe[universe["ticker"] == universe["ticker"].iloc[0]][
    ["ticker", "fiscal_period_end", "total_revenue", "net_income",
     "operating_cash_flow", "total_assets", "fiscal_period_end_close"]])

universe.to_csv("universe.csv", index=False)
print("saved universe.csv")