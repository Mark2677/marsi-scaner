"""Marsi scanner — daily swing signals for the desk.

Rule (PM decision 2026-12-04):
  1. EMA30 above EMA50 today (golden cross and/or already above). Days since the cross are reported.
  2. RSI(35) above its EMA(10) today, or crossed above it within the last RSI_RECENT_DAYS bars.

Universe: Russell 1000 + Nasdaq-100, without banks, insurance, REITs and utilities
(payment networks, exchanges, data companies and real-estate services stay in).

Outputs:
  data/marsi_signals.csv        — today's signals (Houston reads this file)
  data/history/YYYY-MM-DD.csv   — dated copy
  data/universe.csv             — the universe used
  docs/index.html               — readable page (Hebrew, RTL, dark)

Data: Yahoo Finance via yfinance, daily bars. This script only reads data; it never trades.
"""

import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
SETTINGS = {
    "ema_fast": 30,
    "ema_slow": 50,
    "ema_long": 200,
    "rsi_len": 35,
    "rsi_ema": 10,
    "atr_len": 14,
    "vol_ma": 50,
    "rsi_recent_days": 10,  # RSI35 crossed above its EMA10 within this many bars counts even if it slipped back
        "gap_check_days": 3, # gap EMA30-EMA50 compared with N bars ago
    "slope_days": 5,     # EMA50 slope measured over N bars
    "history_period": "2y",
}

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DOCS = ROOT / "docs"

EXCLUDED_SECTORS = {"Utilities"}
FINANCIALS_KEEP = {
    "Transaction & Payment Processing Services",
    "Financial Exchanges & Data",
}

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
NDX_URL = "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies"


# ---------------------------------------------------------------- universe
def _read_tables(url):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (marsi-scanner)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        html = r.read().decode("utf-8")
    return pd.read_html(io.StringIO(html))


def _pick(df, *names):
    cols = [(c, " ".join(map(str, c)) if isinstance(c, tuple) else str(c)) for c in df.columns]
    for n in names:
        for c, label in cols:
            if label.strip().lower() == n.lower():
                return c
    for n in names:
        for c, label in cols:
            if n.lower() in label.lower():
                return c
    return None


IWB_URL = ("https://www.ishares.com/us/products/239707/ishares-russell-1000-etf/"
           "1467271812596.ajax?fileType=csv&fileName=IWB_holdings&dataType=fund")
TICKER_FIX = {"BRKB": "BRK-B", "BFB": "BF-B", "BFA": "BF-A", "LENB": "LEN-B", "HEIA": "HEI-A"}


def _get(url):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (marsi-scanner)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8-sig", errors="replace")


def _russell1000():
    """Russell 1000 members from the iShares IWB holdings file (GICS sector, no sub-industry)."""
    text = _get(IWB_URL)
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("Ticker,"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), on_bad_lines="skip")
    df = df[df["Asset Class"].astype(str).str.strip() == "Equity"]
    out = []
    for _, r in df.iterrows():
        t = str(r["Ticker"]).strip()
        if not t or t == "-" or t == "nan":
            continue
        out.append({"ticker": TICKER_FIX.get(t, t), "sector": str(r["Sector"]).strip(),
                    "sub_industry": "", "index": "Russell 1000"})
    return out


def _yahoo_industry(tickers):
    """Yahoo industry for the few names that need it (Financials / Real Estate), cached."""
    cache_path = DATA / "industry_cache.csv"
    cache = pd.read_csv(cache_path) if cache_path.exists() else pd.DataFrame(columns=["ticker", "industry"])
    known = dict(zip(cache["ticker"], cache["industry"]))
    missing = [t for t in tickers if t not in known]
    if missing:
        import yfinance as yf
        for t in missing:
            try:
                known[t] = yf.Ticker(t).info.get("industry", "") or ""
            except Exception:
                known[t] = ""
        DATA.mkdir(exist_ok=True)
        pd.DataFrame({"ticker": list(known), "industry": list(known.values())}).to_csv(cache_path, index=False)
    return known


def load_universe():
    rows = []
    try:
        rows += _russell1000()
        print(f"Russell 1000: {len(rows)} equities", file=sys.stderr)
    except Exception as e:
        print(f"WARNING: Russell 1000 download failed ({e})", file=sys.stderr)

    gics_sub = {}
    try:
        sp = _read_tables(SP500_URL)[0]
        t, s, sub = _pick(sp, "Symbol"), _pick(sp, "GICS Sector"), _pick(sp, "GICS Sub-Industry")
        for _, r in sp.iterrows():
            tk = str(r[t]).replace(".", "-").strip()
            gics_sub[tk] = str(r[sub]) if sub else ""
            if not rows:  # Russell file failed: fall back to S&P 500 members
                rows.append({"ticker": tk, "sector": str(r[s]), "sub_industry": "", "index": "S&P 500"})
        for tbl in _read_tables(NDX_URL):
            t = _pick(tbl, "Ticker", "Symbol")
            if t is None or not 90 <= len(tbl) <= 110:
                continue
            s = _pick(tbl, "GICS Sector", "ICB Industry")
            sub = _pick(tbl, "GICS Sub-Industry", "ICB Subsector")
            for _, r in tbl.iterrows():
                rows.append({"ticker": str(r[t]), "sector": str(r[s]) if s else "",
                             "sub_industry": str(r[sub]) if sub else "", "index": "Nasdaq-100"})
            break
    except Exception as e:
        print(f"WARNING: Wikipedia lists failed ({e})", file=sys.stderr)

    if not rows:
        cached = DATA / "universe.csv"
        if cached.exists():
            print("universe download failed; using cached universe.csv", file=sys.stderr)
            return pd.read_csv(cached)
        raise RuntimeError("no universe source available")

    uni = pd.DataFrame(rows)
    uni["ticker"] = uni["ticker"].str.replace(".", "-", regex=False).str.strip()
    uni = uni.drop_duplicates("ticker", keep="first")  # Russell 1000 (GICS) wins over Nasdaq-100 (ICB)

    # sub-industry: GICS from the S&P 500 list, else Yahoo industry for Financials / Real Estate
    uni["sub_industry"] = [gics_sub.get(t, s) or s for t, s in zip(uni["ticker"], uni["sub_industry"])]
    need = uni[(uni["sector"].isin(["Financials", "Real Estate"])) & (uni["sub_industry"].isin(["", "nan"]))]["ticker"].tolist()
    if need:
        ind = _yahoo_industry(need)
        uni["sub_industry"] = [ind.get(t, s) if t in need else s for t, s in zip(uni["ticker"], uni["sub_industry"])]

    def excluded(r):
        sector, sub = str(r["sector"]), str(r["sub_industry"])
        low = sub.lower()
        if sector == "Utilities":
            return True
        if sector == "Real Estate":
            return "reit" in low or "investment trust" in low
        if sector == "Financials":
            if sub in FINANCIALS_KEEP:
                return False
            return any(k in low for k in ("bank", "insur", "thrift", "mortgage", "reinsur"))
        return False

    uni["excluded"] = uni.apply(excluded, axis=1)
    return uni


# ---------------------------------------------------------------- indicators
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def atr(high, low, close, n):
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def crossed_up_within(a, b, days):
    """Index of the most recent upward cross of a over b within the last `days` bars, else None."""
    above = a > b
    cross = above & ~above.shift(1, fill_value=False)
    recent = cross.iloc[-days:]
    hits = np.flatnonzero(recent.values)
    if len(hits) == 0 or not above.iloc[-1]:
        return None
    return len(a) - days + hits[-1]


def analyze(df, S=SETTINGS):
    """Return a dict of signal fields, or None if the Marsi rules are not met."""
    df = df.dropna(subset=["Close"])
    if len(df) < S["ema_long"] + 10:
        return None
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    e30, e50, e200 = ema(c, S["ema_fast"]), ema(c, S["ema_slow"]), ema(c, S["ema_long"])
    r = rsi(c, S["rsi_len"])
    r_ema = ema(r, S["rsi_ema"])
    a = atr(h, l, c, S["atr_len"])

    above = e30 > e50
    if not above.iloc[-1]:
        return None
    gcs = np.flatnonzero((above & ~above.shift(1, fill_value=False)).values)
    gc_i = gcs[-1] if len(gcs) else 0
    r_above = r > r_ema
    r_up = np.flatnonzero((r_above & ~r_above.shift(1, fill_value=False)).values)
    rc_i = r_up[-1] if len(r_up) else None
    last = len(c) - 1
    rsi_recent = rc_i is not None and last - rc_i < S["rsi_recent_days"]
    if not (r_above.iloc[-1] or rsi_recent):
        return None

    # previous opposite (bearish) cross before the golden cross
    below = e30 < e50
    bear = below & ~below.shift(1, fill_value=False)
    prev_bear = np.flatnonzero(bear.values[:gc_i])
    days_since_prev = (len(c) - 1 - prev_bear[-1]) if len(prev_bear) else None

    last = len(c) - 1
    k = S["gap_check_days"]
    gap_now = (e30.iloc[-1] - e50.iloc[-1]) / c.iloc[-1] * 100
    gap_then = (e30.iloc[-1 - k] - e50.iloc[-1 - k]) / c.iloc[-1 - k] * 100
    slope = (e50.iloc[-1] / e50.iloc[-1 - S["slope_days"]] - 1) * 100
    atr_now = a.iloc[-1]
    vol_ma = v.rolling(S["vol_ma"]).mean().iloc[-1]

    return {
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "close": round(c.iloc[-1], 2),
        "atr": round(atr_now, 2),
        "ema30": round(e30.iloc[-1], 2),
        "ema50": round(e50.iloc[-1], 2),
        "ema200": round(e200.iloc[-1], 2),
        "gc_days_ago": last - gc_i,
        "rsi35": round(r.iloc[-1], 2),
        "rsi35_ema10": round(r_ema.iloc[-1], 2),
        "rsi_above_ema10": bool(r_above.iloc[-1]),
        "rsi_cross_days_ago": (last - rc_i) if rc_i is not None else None,
        "rsi_at_cross": round(r.iloc[rc_i], 2) if rc_i is not None else None,
        "gap_pct": round(gap_now, 2),
        "gap_widening": bool(gap_now > gap_then),
        "ema50_slope_pct": round(slope, 2),
        "days_since_prev_bear_cross": days_since_prev,
        "dist_ema30_atr": round((c.iloc[-1] - e30.iloc[-1]) / atr_now, 2),
        "dist_ema200_atr": round((c.iloc[-1] - e200.iloc[-1]) / atr_now, 2),
        "vol_ratio": round(v.iloc[-1] / vol_ma, 2) if vol_ma else None,
    }


# ---------------------------------------------------------------- data
def download(tickers):
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        raw = yf.download(chunk, period=SETTINGS["history_period"], interval="1d",
                          auto_adjust=False, group_by="ticker", threads=True, progress=False)
        for t in chunk:
            try:
                df = raw[t] if len(chunk) > 1 else raw
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
                if len(df):
                    out[t] = df
            except KeyError:
                pass
    return out


# ---------------------------------------------------------------- output
COLS_HE = [
    ("ticker", "מניה"), ("sector", "סקטור"), ("close", "מחיר"), ("gc_days_ago", "חצייה לפני (ימים)"),
    ("gap_pct", "פער 30/50 %"), ("gap_widening", "פער מתרחב"), ("ema50_slope_pct", "שיפוע EMA50 %"),
    ("rsi35", "RSI35"), ("rsi_above_ema10", "RSI35 מעל EMA10"), ("rsi_cross_days_ago", "חציית RSI לפני (ימים)"), ("days_since_prev_bear_cross", "חצייה הפוכה קודמת (ימים)"),
    ("dist_ema30_atr", "מרחק EMA30 (ATR)"), ("dist_ema200_atr", "מרחק EMA200 (ATR)"),
    ("vol_ratio", "ווליום/ממוצע"), ("atr", "ATR"),
]


def write_html(sig, run_date, n_scanned):
    rows = []
    for _, r in sig.iterrows():
        cells = []
        for k, _ in COLS_HE:
            val = r.get(k, "")
            if k == "ticker":
                val = f'<a href="https://www.tradingview.com/chart/?symbol={val}" target="_blank">{val}</a>'
            elif k in ("gap_widening", "rsi_above_ema10"):
                val = "כן" if val else "לא"
            elif pd.isna(val):
                val = "—"
            cells.append(f"<td>{val}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    head = "".join(f"<th>{h}</th>" for _, h in COLS_HE)
    body = "\n".join(rows) if rows else f'<tr><td colspan="{len(COLS_HE)}">אין סיגנלים היום</td></tr>'
    html = f"""<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>סורק מארסי</title>
<style>
body{{margin:0;background:#0f1419;color:#e6e9ee;font:15px/1.5 "Segoe UI",Arial,sans-serif}}
main{{max-width:1200px;margin:0 auto;padding:20px 16px}} h1{{font-size:22px;margin:0 0 4px}}
.meta{{color:#9aa5b1;font-size:13px;margin-bottom:14px}} .wrap{{overflow-x:auto;border:1px solid #2a3441;border-radius:8px}}
table{{border-collapse:collapse;width:100%;background:#161c24}} th,td{{padding:7px 9px;border-bottom:1px solid #2a3441;white-space:nowrap;text-align:start}}
th{{background:#1d2530}} a{{color:#4ea1ff}}
</style></head><body><main>
<h1>סורק מארסי</h1>
<div class="meta">נתוני סגירה {run_date} · נסרקו {n_scanned} מניות · {len(sig)} סיגנלים · EMA30 מעל EMA50 · RSI35 מעל EMA10 (או חצה ב-{SETTINGS['rsi_recent_days']} הימים האחרונים)</div>
<div class="wrap"><table><tr>{head}</tr>{body}</table></div>
</main></body></html>"""
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(html, encoding="utf-8")


def main():
    DATA.mkdir(exist_ok=True)
    (DATA / "history").mkdir(exist_ok=True)

    uni = load_universe()
    uni.to_csv(DATA / "universe.csv", index=False)
    active = uni[~uni["excluded"]]
    tickers = sorted(active["ticker"].unique().tolist())

    prices = download(tickers)
    signals = []
    for t, df in prices.items():
        try:
            res = analyze(df)
        except Exception as e:
            print(f"{t}: {e}", file=sys.stderr)
            continue
        if res:
            meta = active[active["ticker"] == t].iloc[0]
            signals.append({"ticker": t, "sector": meta["sector"], "sub_industry": meta["sub_industry"], **res})

    sig = pd.DataFrame(signals)
    if len(sig):
        sig = sig.sort_values(["gap_widening", "gc_days_ago"], ascending=[False, True])
    run_date = sig["date"].max() if len(sig) else datetime.now(timezone.utc).strftime("%Y-%m-%d")

    sig.to_csv(DATA / "marsi_signals.csv", index=False)
    sig.to_csv(DATA / "history" / f"{run_date}.csv", index=False)
    write_html(sig, run_date, len(prices))
    print(f"scanned {len(prices)} / {len(tickers)} tickers, {len(sig)} signals ({run_date})")


if __name__ == "__main__":
    main()
