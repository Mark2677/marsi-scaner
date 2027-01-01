"""Funnel test — TEST ONLY, does not change the scanner or the desk.

Part A (today): Marsi signals -> monthly filter (data/monthly_trend.csv) -> draft score -> top 30 / next 30.
  Draft score (100):
    monthly tier      40  A: <=10% below 10y high (40) | B: 10-30% (25) | C: >30% (10)
    tightness         25  high-low range of last 10 bars in ATR: <=3 -> 25, >=8 -> 0
    volume dry-up     20  avg vol 10 / avg vol 50: <=0.6 -> 20, >=1.2 -> 0
    near a level      15  min(distance to 20-bar high, to 20-bar low) in ATR: <=0.5 -> 15, >=3 -> 0
  Distance from EMA30 > 3 ATR -> "extended", goes after the others.
  Daily chop (EMA30/50 crosses in 12m, new 12m high) is reported but NOT scored.

Part B (last 12 months, whole universe): range-exit events
  close above the highest high of the previous 126 bars, volume >= 1.5x 50-bar average,
  and EMA30/EMA50 crossed >= 2 times in those 126 bars (flat / zigzag before).
  Forward 20-bar return vs SPY.
Output: data/funnel_*.csv, data/funnel_summary.txt
"""
import numpy as np
import pandas as pd
import yfinance as yf


def lin(x, good, bad, pts):
    if pd.isna(x):
        return 0.0
    if good < bad:
        f = (bad - x) / (bad - good)
    else:
        f = (x - bad) / (good - bad)
    return round(pts * min(1.0, max(0.0, f)), 1)


def prep(df):
    df = df.dropna(subset=["Close"]).copy()
    c, h, l = df["Close"], df["High"], df["Low"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["e30"] = c.ewm(span=30, adjust=False).mean()
    df["e50"] = c.ewm(span=50, adjust=False).mean()
    df["vavg50"] = df["Volume"].rolling(50).mean()
    df["above"] = (df["e30"] > df["e50"]).astype(int)
    df["cross"] = df["above"].diff().abs().fillna(0)
    return df


def retest(df):
    """Level broken in the last 20 bars, price back within 0.5 ATR of it, above EMA50.
    Levels = pivot highs (5 bars each side) in bars [-120:-5]."""
    h, c = df["High"].values, df["Close"].values
    atr, e50 = df["atr"].iloc[-1], df["e50"].iloc[-1]
    n = len(df)
    best = None
    for i in range(n - 120, n - 5):
        if i < 5 or h[i] < h[i - 5:i + 6].max():
            continue
        lvl = h[i]
        crossed = any(c[j - 1] <= lvl < c[j] for j in range(max(i + 1, n - 20), n))
        if crossed and abs(c[-1] - lvl) <= 0.5 * atr and c[-1] > e50:
            d = abs(c[-1] - lvl) / atr
            if best is None or d < best[1]:
                best = (lvl, d)
    return {"retest_level": round(best[0], 2) if best else None,
            "retest_dist_atr": round(best[1], 2) if best else None}


def today_metrics(df):
    df = df.iloc[-300:]
    last = df.iloc[-1]
    atr = last["atr"]
    c = df["Close"]
    hi10, lo10 = df["High"].iloc[-10:].max(), df["Low"].iloc[-10:].min()
    hi20, lo20 = df["High"].iloc[-20:].max(), df["Low"].iloc[-20:].min()
    closes12 = c.iloc[-252:]
    return {
        "dist_ema30_atr": round((last["Close"] - last["e30"]) / atr, 2),
        "range10_atr": round((hi10 - lo10) / atr, 2),
        "vol10_50": round(df["Volume"].iloc[-10:].mean() / last["vavg50"], 2),
        "to_hi20_atr": round((hi20 - last["Close"]) / atr, 2),
        "to_lo20_atr": round((last["Close"] - lo20) / atr, 2),
        "higher_low": bool(lo20 > df["Low"].iloc[-60:-20].min()),
        "below_ema50": bool(last["Close"] < last["e50"]),
        **retest(df),
        "crosses_12m": int(df["cross"].iloc[-252:].sum()),
        "new_12m_high_3m": bool(closes12.iloc[-63:].max() >= closes12.max()),
    }


def events(df, spy):
    out = []
    df = df.iloc[-400:]
    h, c, v = df["High"].values, df["Close"].values, df["Volume"].values
    va, cr = df["vavg50"].values, df["cross"].values
    n = len(df)
    for t in range(max(126, n - 252), n):
        if c[t] > h[t - 126:t].max() and va[t] > 0 and v[t] >= 1.5 * va[t] and cr[t - 126:t].sum() >= 2:
            d = df.index[t]
            fwd = c[t + 20] / c[t] - 1 if t + 20 < n else np.nan
            try:
                si = spy.index.get_loc(d)
                sfwd = spy.iloc[si + 20] / spy.iloc[si] - 1 if si + 20 < len(spy) else np.nan
            except KeyError:
                sfwd = np.nan
            out.append({"date": d.date(), "fwd20_pct": fwd * 100, "vs_spy_pct": (fwd - sfwd) * 100})
    return out


def main():
    uni = pd.read_csv("data/universe.csv")
    uni = uni[~uni["excluded"].astype(bool)]
    sig = pd.read_csv("data/marsi_signals.csv")
    mt = pd.read_csv("data/monthly_trend.csv")
    tickers = sorted(set(uni["ticker"]) | set(sig["ticker"]))
    spy = yf.download("SPY", period="2y", auto_adjust=True, progress=False)["Close"].squeeze()
    today, evs = {}, []
    for i in range(0, len(tickers), 100):
        batch = tickers[i:i + 100]
        data = yf.download([t.replace(".", "-") for t in batch], period="2y", group_by="ticker",
                           auto_adjust=True, progress=False, threads=True)
        for t in batch:
            try:
                df = prep(data[t.replace(".", "-")])
                if len(df) < 260:
                    continue
                if t in set(sig["ticker"]):
                    today[t] = today_metrics(df)
                for e in events(df, spy):
                    evs.append({"ticker": t, **e})
            except Exception:  # noqa
                continue

    info = pd.concat([uni[["ticker", "sector", "index"]], sig[["ticker", "sector", "index"]]]).drop_duplicates("ticker")

    # ---- Part A
    a = sig[["ticker", "name", "sector", "index", "close"]].merge(
        mt[["ticker", "class", "dd_10y_high_pct"]], on="ticker", how="left")
    a = a.merge(pd.DataFrame.from_dict(today, orient="index").rename_axis("ticker").reset_index(), on="ticker", how="left")
    a["tier"] = np.where(a["dd_10y_high_pct"] >= -10, "A", np.where(a["dd_10y_high_pct"] >= -30, "B", "C"))
    a["s_tier"] = a["tier"].map({"A": 25, "B": 20, "C": 15})
    a["s_tight"] = a["range10_atr"].apply(lambda x: lin(x, 3, 8, 20))
    a["s_vol"] = a["vol10_50"].apply(lambda x: lin(x, 0.6, 1.2, 15))
    a["s_retest"] = np.where(a["retest_level"].notna(), 25, 0)
    # near a breakout level, or near support only inside a rising structure (higher low)
    a["s_near"] = [max(lin(h, 0.5, 3, 15), lin(l, 0.5, 3, 15) if hl else 0)
                   for h, l, hl in zip(a["to_hi20_atr"], a["to_lo20_atr"], a["higher_low"].fillna(False))]
    a["score"] = a[["s_tier", "s_tight", "s_vol", "s_near", "s_retest"]].sum(axis=1)
    a["extended"] = a["dist_ema30_atr"] > 3
    # PM 2027-01-01: S&P 500 only, no Materials; close below EMA50 -> watch, re-check at weekly close
    pool = a[(a["class"] == "up") & (a["index"] == "S&P 500") & (a["sector"] != "Materials")]
    weekly = pool[pool["below_ema50"] == True].sort_values("score", ascending=False)  # noqa
    passed = pool[pool["below_ema50"] != True].sort_values(["extended", "score"], ascending=[True, False]).reset_index(drop=True)  # noqa
    passed["rank"] = passed.index + 1
    passed["group"] = np.where(passed["rank"] <= 30, "TOP30", np.where(passed["rank"] <= 60, "WATCH30", "rest"))
    weekly.to_csv("data/funnel_weekly_check.csv", index=False)
    a.to_csv("data/funnel_all_signals.csv", index=False)
    passed.to_csv("data/funnel_ranked.csv", index=False)

    # ---- Part B
    ev = pd.DataFrame(evs).merge(info, on="ticker", how="left")
    ev.to_csv("data/funnel_range_events.csv", index=False)

    def evstats(x, label):
        if len(x) == 0:
            return f"{label}: 0"
        days = x["date"].nunique()
        return (f"{label}: {len(x)} events, {len(x)/252:.2f}/day avg, "
                f"fwd20 median {x['fwd20_pct'].median():.1f}%, vs SPY median {x['vs_spy_pct'].median():.1f}%, "
                f"beat SPY {(x['vs_spy_pct'] > 0).mean()*100:.0f}% (n={x['vs_spy_pct'].notna().sum()})")

    L = ["FUNNEL TEST", "", "== A: today's signals", f"signals: {len(a)}",
         a["class"].value_counts(dropna=False).to_string(), "",
         f"S&P 500, no Materials, passed monthly: {len(pool)} | below EMA50 -> weekly check: {len(weekly)} | ranked: {len(passed)} | extended >3 ATR: {int(passed['extended'].sum())}",
         "weekly check: " + ", ".join(weekly["ticker"]),
         "by index (passed):", passed["index"].value_counts().to_string(),
         "by sector (passed):", passed["sector"].value_counts().to_string(),
         f"if S&P 500 only: {int((passed['index']=='S&P 500').sum())} | "
         f"without Materials: {int((passed['sector']!='Materials').sum())} | "
         f"both: {int(((passed['index']=='S&P 500') & (passed['sector']!='Materials')).sum())}",
         "", "TOP 30:",
         passed[passed.group == "TOP30"][["rank", "ticker", "sector", "index", "tier", "dd_10y_high_pct", "score",
                                           "range10_atr", "vol10_50", "dist_ema30_atr", "retest_level"]].to_string(index=False),
         "", "WATCH 30:", ", ".join(passed[passed.group == "WATCH30"]["ticker"]),
         "", "examples:",
         a[a["ticker"].isin(["DLTR", "NTAP", "PLTR", "MMM", "FTNT", "CLF"])][
             ["ticker", "class", "tier", "score", "range10_atr", "vol10_50", "dist_ema30_atr", "below_ema50"]].to_string(index=False),
         "example ranks: " + ", ".join(f"{t}={int(passed.loc[passed.ticker==t,'rank'].iloc[0])}" for t in ["ISRG","DLTR","NTAP","PLTR","MMM","CBOE","APP","TMUS","PANW","FTNT"] if t in set(passed.ticker)),
         "", "== B: range-exit events, last 12 months, whole universe",
         evstats(ev, "all"),
         evstats(ev[ev["index"] == "S&P 500"], "S&P 500"),
         evstats(ev[ev["index"] == "S&P 400"], "S&P 400"),
         evstats(ev[ev["sector"] == "Materials"], "Materials"),
         evstats(ev[ev["sector"] != "Materials"], "not Materials"),
         ]
    open("data/funnel_summary.txt", "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
