"""Monthly (multi-year) trend classification — TEST ONLY, does not change the scanner.

Classes (draft, for PM review):
  down      : close below a FALLING 5-year (60m) SMA
  sideways  : not down, the 3-year high is older than 24 months, and 3-year return between -20% and +20%
  up        : everything else
Output: data/monthly_trend.csv + data/monthly_trend_summary.txt
"""
import datetime as dt
import pandas as pd
import yfinance as yf

EXAMPLES = ["DLTR", "NTAP", "PLTR", "MMM", "FTNT", "CLF"]


def metrics(df):
    df = df.dropna(subset=["Close"])
    # drop the current, unfinished month
    today = dt.date.today()
    if len(df) and df.index[-1].year == today.year and df.index[-1].month == today.month:
        df = df.iloc[:-1]
    if len(df) < 40:
        return None
    c, h = df["Close"], df["High"]
    close = c.iloc[-1]
    sma60 = c.rolling(60, min_periods=36).mean()
    sma24 = c.rolling(24).mean()
    hi10 = h.iloc[-120:].max()
    h36 = h.iloc[-36:]
    hi3 = h36.max()
    months_since_hi3 = len(h36) - 1 - int(h36.values.argmax())
    c36 = c.iloc[-37:]
    ret3 = close / c36.iloc[0] - 1
    er36 = abs(c36.iloc[-1] - c36.iloc[0]) / c36.diff().abs().sum()
    s60, s60_12 = sma60.iloc[-1], sma60.iloc[-13]
    slope60 = s60 / s60_12 - 1 if pd.notna(s60_12) else float("nan")
    if pd.notna(s60) and close < s60 and slope60 < 0:
        cls = "down"
    elif months_since_hi3 > 24 and -0.20 <= ret3 <= 0.20:
        cls = "sideways"
    else:
        cls = "up"
    return {
        "close": round(close, 2), "class": cls,
        "dd_10y_high_pct": round((close / hi10 - 1) * 100, 1),
        "dd_3y_high_pct": round((close / hi3 - 1) * 100, 1),
        "months_since_3y_high": months_since_hi3,
        "ret_3y_pct": round(ret3 * 100, 1),
        "sma60": round(s60, 2) if pd.notna(s60) else None,
        "sma60_slope12m_pct": round(slope60 * 100, 1) if pd.notna(slope60) else None,
        "above_sma24": bool(close > sma24.iloc[-1]),
        "er36": round(er36, 2), "months": len(df),
    }


def main():
    uni = pd.read_csv("data/universe.csv")
    uni = uni[~uni["excluded"].astype(bool)]
    sig = set(pd.read_csv("data/marsi_signals.csv")["ticker"])
    tickers = sorted(set(uni["ticker"]) | sig | set(EXAMPLES))
    rows = []
    for i in range(0, len(tickers), 100):
        batch = tickers[i:i + 100]
        data = yf.download([t.replace(".", "-") for t in batch], period="11y", interval="1mo",
                           group_by="ticker", auto_adjust=True, progress=False, threads=True)
        for t in batch:
            try:
                m = metrics(data[t.replace(".", "-")])
            except Exception as e:  # noqa
                m = None
            if m:
                rows.append({"ticker": t, "signal": t in sig, **m})
            else:
                rows.append({"ticker": t, "signal": t in sig, "class": "no_data"})
    out = pd.DataFrame(rows)
    out.to_csv("data/monthly_trend.csv", index=False)
    lines = [f"monthly trend test {dt.date.today()}",
             "universe:", out["class"].value_counts().to_string(),
             "", "marsi signals:", out[out["signal"]]["class"].value_counts().to_string(),
             "", "examples:", out[out["ticker"].isin(EXAMPLES)].to_string(index=False)]
    open("data/monthly_trend_summary.txt", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
