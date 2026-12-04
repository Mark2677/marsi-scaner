"""Monthly quality filter for the Marsi scanner.

Keeps only companies that look like real businesses (Research makes the full call later):
  - ROIC: median of the annual years available (Yahoo gives ~4) >= MIN_ROIC
  - FCF: positive in at least MIN_FCF_YEARS of those years

ROIC = EBIT x (1 - tax rate) / invested capital (debt + equity - cash), annual, from Yahoo Finance.
Negative invested capital (heavy buybacks, e.g. negative equity) makes ROIC meaningless: such a
company is kept and flagged, and Research judges it.

Writes data/quality.csv. The nightly scanner reads it. This script only reads data.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

MIN_ROIC = 0.10      # pre-filter is looser than Research's 15% "pass": borderline names still reach Research
MIN_FCF_YEARS = 3    # of the ~4 annual years Yahoo provides
DATA = Path(__file__).resolve().parent / "data"


def _row(df, *names):
    for n in names:
        if n in df.index:
            return df.loc[n]
    return None


def measure(ticker):
    import yfinance as yf
    t = yf.Ticker(ticker)
    inc, bal, cf = t.income_stmt, t.balance_sheet, t.cashflow
    if inc is None or inc.empty or bal is None or bal.empty:
        return {"ticker": ticker, "note": "no statements"}

    ebit = _row(inc, "EBIT", "Operating Income")
    tax = _row(inc, "Tax Provision")
    pretax = _row(inc, "Pretax Income")
    debt = _row(bal, "Total Debt")
    equity = _row(bal, "Stockholders Equity", "Total Equity Gross Minority Interest")
    cash = _row(bal, "Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments")
    fcf = _row(cf, "Free Cash Flow") if cf is not None and not cf.empty else None
    if ebit is None or equity is None:
        return {"ticker": ticker, "note": "missing EBIT or equity"}

    roics, neg_ic = [], 0
    for col in ebit.index:
        e = ebit.get(col)
        if pd.isna(e):
            continue
        rate = 0.21
        if tax is not None and pretax is not None and not pd.isna(tax.get(col)) and pretax.get(col):
            rate = float(np.clip(tax.get(col) / pretax.get(col), 0, 0.35))
        ic = (0 if debt is None or pd.isna(debt.get(col)) else debt.get(col)) + \
             (0 if pd.isna(equity.get(col)) else equity.get(col)) - \
             (0 if cash is None or pd.isna(cash.get(col)) else cash.get(col))
        if ic <= 0:
            neg_ic += 1
            continue
        roics.append(e * (1 - rate) / ic)

    fcf_vals = [] if fcf is None else [v for v in fcf.values if not pd.isna(v)]
    out = {
        "ticker": ticker,
        "years": len(ebit.dropna()),
        "roic_median": round(float(np.median(roics)), 4) if roics else None,
        "roic_min": round(float(np.min(roics)), 4) if roics else None,
        "neg_invested_capital_years": neg_ic,
        "fcf_positive_years": int(sum(v > 0 for v in fcf_vals)),
        "fcf_years": len(fcf_vals),
        "note": "",
    }
    fcf_ok = out["fcf_positive_years"] >= min(MIN_FCF_YEARS, max(len(fcf_vals), 1))
    if roics:
        out["passed"] = bool(out["roic_median"] >= MIN_ROIC and fcf_ok)
    elif neg_ic:
        out["passed"] = bool(fcf_ok)
        out["note"] = "negative invested capital — ROIC not meaningful"
    else:
        out["passed"] = False
    return out


def safe(t):
    try:
        return measure(t)
    except Exception as e:
        return {"ticker": t, "note": f"error: {type(e).__name__}"}


def main():
    uni = pd.read_csv(DATA / "universe.csv")
    tickers = sorted(uni.loc[~uni["excluded"], "ticker"].unique())
    with ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(safe, tickers))
    q = pd.DataFrame(res)
    if "passed" not in q:
        q["passed"] = False
    q["passed"] = q["passed"].fillna(False).astype(bool)
    q["as_of"] = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    q.to_csv(DATA / "quality.csv", index=False)
    print(f"quality: {int(q['passed'].sum())} passed / {len(q)} checked, "
          f"{int(q['note'].astype(str).str.startswith('error').sum())} errors, "
          f"{int((q['note'] == 'no statements').sum())} without statements", file=sys.stderr)


if __name__ == "__main__":
    main()
