"""Marsi scanner — daily swing signals for the desk.

Rule (PM decision 2026-12-04):
  1. EMA30 above EMA50 today, with the golden cross within the last MAX_GC_DAYS bars.
  2. RSI(35) above its EMA(10) today, or crossed above it within the last RSI_RECENT_DAYS bars.

Universe: S&P 500 (US companies), without Utilities, REITs and Materials; market cap >= $2B, price >= $10, 50-day average volume >= 1M shares

Outputs:
  data/marsi_signals.csv        — today's signals (Houston reads this file)
  data/history/YYYY-MM-DD.csv   — dated copy
  data/universe.csv             — the universe used
  docs/index.html               — readable page (Hebrew, RTL, dark)

Data: Yahoo Finance via yfinance, daily bars. This script only reads data; it never trades.
"""

import io
import json
import re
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
    "max_gc_days": 60,      # golden cross no older than this (PM decision 2026-12-05)
    "min_mcap": 2e9,        # universe: US companies with market cap >= $2B (PM decision 2027-01-01)
    "min_price": 10,        # last close >= $10
    "min_avg_vol": 1e6,     # 50-day average volume >= 1M shares
    "rsi_recent_days": 10,  # RSI35 crossed above its EMA10 within this many bars counts even if it slipped back
        "gap_check_days": 3, # gap EMA30-EMA50 compared with N bars ago
    "slope_days": 5,     # EMA50 slope measured over N bars
    "history_period": "2y",
}

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DOCS = ROOT / "docs"

EXCLUDED_SECTORS = {"Utilities", "Materials"}  # PM 2027-01-01: Materials out (too cyclical)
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


SP400_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"
NASDAQ_SCREENER = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&download=true"
MIN_UNIVERSE = 800  # market-cap screener: fewer rows than this = treat the download as failed
MIN_MEMBERS = 450   # S&P 500 member list: fewer rows than this = treat the download as failed

MANAGED_CARE_EXTRA = {"CI", "OSCR", "ALHC", "CLOV"}  # health insurers GICS files elsewhere or not at all
MANAGED_CARE_KEEP = {"HQY"}  # HealthEquity: HSA custodian, not an insurer
NASDAQ_EXCLUDE_WORDS = ("bank", "savings institution", "insurance", "real estate investment trust",
                        "electric utilities", "water supply", "natural gas distribution", "power generation")


def _get(url, accept="text/html"):
    import urllib.request
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                             "Chrome/131.0 Safari/537.36",
               "Accept": accept, "Accept-Language": "en-US,en;q=0.9"}
    if "nasdaq.com" in url:  # the Nasdaq API answers 403 without browser-like origin headers
        headers.update({"Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/"})
    req = urllib.request.Request(url, headers=headers)
    import time
    for attempt in range(2):  # the Nasdaq screener sometimes answers slowly: one retry
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8-sig", errors="replace")
        except Exception:
            if attempt == 1:
                raise
            time.sleep(10)


def _us_universe():
    """All US-listed US companies with market cap >= min_mcap and price >= min_price (Nasdaq screener)."""
    import json
    rows = json.loads(_get(NASDAQ_SCREENER, "application/json"))["data"]["rows"]
    df = pd.DataFrame(rows)
    df["mc"] = pd.to_numeric(df["marketCap"], errors="coerce")
    df["px"] = pd.to_numeric(df["lastsale"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    df = df[(df["country"] == "United States") & df["mc"].ge(SETTINGS["min_mcap"]) & df["px"].ge(SETTINGS["min_price"])]
    df = df[~df["symbol"].str.contains(r"[\^ ]", regex=True)]
    df["symbol"] = df["symbol"].str.replace("/", "-", regex=False).str.strip()
    df = df.sort_values("mc", ascending=False)
    clean = lambda x: re.sub(r"\s+(Class [A-C] )?(Common Stock|Ordinary Shares|Common Shares).*$", "", str(x)).strip()
    return [{"ticker": r.symbol, "name": clean(r.name), "sector": "", "sub_industry": "", "nasdaq_sector": r.sector,
             "nasdaq_industry": r.industry, "market_cap": r.mc, "index": "US >= $2B"} for r in df.itertuples()]


def _yahoo_universe():
    """Backup source: Yahoo screener (US exchanges), market cap >= min_mcap, price >= min_price."""
    from yfinance import EquityQuery, screen
    q = EquityQuery("and", [EquityQuery("eq", ["region", "us"]),
                            EquityQuery("gte", ["intradaymarketcap", SETTINGS["min_mcap"]]),
                            EquityQuery("gte", ["intradayprice", SETTINGS["min_price"]])])
    out, offset, total = [], 0, None
    while total is None or offset < total:
        r = screen(q, size=250, offset=offset, sortField="intradaymarketcap", sortAsc=False)
        quotes = r.get("quotes", [])
        total = r.get("total", 0)
        if not quotes:
            break
        for x in quotes:
            if x.get("quoteType") != "EQUITY" or x.get("exchange") in ("PNK", "OQB", "OQX", "OEM", "OGM"):
                continue
            out.append({"ticker": str(x["symbol"]).replace(".", "-"), "name": x.get("longName") or x.get("shortName", ""),
                        "sector": "", "sub_industry": "", "nasdaq_sector": x.get("sector", ""), "nasdaq_industry": x.get("industry", ""),
                        "market_cap": x.get("marketCap"), "index": "US >= $2B (Yahoo)"})
        offset += len(quotes)
    return out


def _gics_lists():
    """GICS sector and sub-industry from the S&P 500 member list (S&P 400 dropped, PM 2027-01-01)."""
    gics = {}
    for url, name in ((SP500_URL, "S&P 500"),):
        tbl = _read_tables(url)[0]
        t, s, sub = _pick(tbl, "Symbol"), _pick(tbl, "GICS Sector"), _pick(tbl, "GICS Sub-Industry")
        sec = _pick(tbl, "Security")
        for _, r in tbl.iterrows():
            gics[str(r[t]).replace(".", "-").strip()] = (str(r[s]), str(r[sub]), name, str(r[sec]) if sec else "")
    return gics


def _nasdaq100():
    for tbl in _read_tables(NDX_URL):
        t = _pick(tbl, "Ticker", "Symbol")
        if t is None or not 90 <= len(tbl) <= 110:
            continue
        s, sub, co = _pick(tbl, "ICB Industry"), _pick(tbl, "ICB Subsector"), _pick(tbl, "Company")
        return [{"ticker": str(r[t]).replace(".", "-").strip(), "name": str(r[co]) if co else "", "sector": "", "sub_industry": "",
                 "nasdaq_sector": str(r[s]) if s else "", "nasdaq_industry": str(r[sub]) if sub else "",
                 "index": "Nasdaq-100"} for _, r in tbl.iterrows()]
    return []


def _mcap_map():
    """Market cap by ticker from the Yahoo screener, or the Nasdaq screener if Yahoo fails. Empty dict if both fail."""
    for name, fn in (("Yahoo screener", _yahoo_universe), ("Nasdaq screener", _us_universe)):
        try:
            rows = fn()
        except Exception as e:
            print(f"WARNING: {name} failed ({type(e).__name__}: {e})", file=sys.stderr)
            continue
        if len(rows) >= MIN_UNIVERSE:
            print(f"market caps from {name}: {len(rows)}", file=sys.stderr)
            return {r["ticker"]: r["market_cap"] for r in rows}
    return {}


def load_universe():
    """S&P 500 members (US companies), PM decisions 2027-01-01.
    Out: Utilities, REITs, Materials. In: banks and insurance. Market cap >= $2B where a market cap is known.
    Price >= $10 and 50-day average volume >= 1M shares are checked in analyze()."""
    cached = DATA / "universe.csv"
    try:
        gics = _gics_lists()
    except Exception as e:
        print(f"WARNING: S&P lists failed ({type(e).__name__}: {e})", file=sys.stderr)
        gics = {}
    print(f"S&P 500 members: {len(gics)}", file=sys.stderr)
    if len(gics) < MIN_MEMBERS:
        if cached.exists():
            print(f"WARNING: S&P list too small ({len(gics)}); using cached universe.csv", file=sys.stderr)
            c = pd.read_csv(cached)
            c["excluded"] = c["excluded"].astype(bool) | (c["index"] != "S&P 500") | c["sector"].isin(EXCLUDED_SECTORS)
            return c
        raise RuntimeError("no universe source available")
    uni = pd.DataFrame([{"ticker": t, "name": v[3], "sector": v[0], "sub_industry": v[1], "nasdaq_sector": "",
                         "nasdaq_industry": "", "index": v[2]} for t, v in gics.items()]).drop_duplicates("ticker")
    mc = _mcap_map()
    uni["market_cap"] = uni["ticker"].map(mc)

    def excluded(r):
        if r["sector"] in EXCLUDED_SECTORS:
            return True
        if r["sector"] == "Real Estate" and "reit" in str(r["sub_industry"]).lower():
            return True
        if mc and pd.notna(r["market_cap"]) and r["market_cap"] < SETTINGS["min_mcap"]:
            return True
        return False

    uni["excluded"] = uni.apply(excluded, axis=1)
    print(f"universe after exclusions: {int((~uni['excluded']).sum())}", file=sys.stderr)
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

    vol_ma = v.rolling(S["vol_ma"]).mean().iloc[-1]
    if c.iloc[-1] < S["min_price"] or not vol_ma or vol_ma < S["min_avg_vol"]:
        return None  # liquidity: price >= $10 and 50-day average volume >= 1M shares

    above = e30 > e50
    if not above.iloc[-1]:
        return None
    gcs = np.flatnonzero((above & ~above.shift(1, fill_value=False)).values)
    gc_i = gcs[-1] if len(gcs) else 0
    if len(c) - 1 - gc_i > S["max_gc_days"]:
        return None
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
        "avg_vol": int(vol_ma),
        "chg_pct": round((c.iloc[-1] / c.iloc[-2] - 1) * 100, 2),
        "above_ema200": bool(c.iloc[-1] > e200.iloc[-1]),
        "chart": {"c": [round(x, 2) for x in c.iloc[-90:]],
                  "e30": [round(x, 2) for x in e30.iloc[-90:]],
                  "e50": [round(x, 2) for x in e50.iloc[-90:]]},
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
def _clean(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else round(float(x), 4)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def write_page(signals, run_date, n_scanned, n_universe):
    hist = []
    for f in sorted((DATA / "history").glob("*.csv"), reverse=True)[:30]:
        try:
            h = pd.read_csv(f)
            hist.append({"date": f.stem, "n": len(h), "fresh": h.loc[h["gc_days_ago"] <= 10, "ticker"].tolist() if len(h) else []})
        except Exception:
            pass
    order = sorted(signals, key=lambda r: (not r["gap_widening"], r["gc_days_ago"]))
    payload = _clean({
        "asof": run_date, "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "scanned": n_scanned, "universe": n_universe, "params": SETTINGS, "results": order, "history": hist,
    })
    tpl = (ROOT / "template.html").read_text(encoding="utf-8")
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(tpl.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False)), encoding="utf-8")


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
            mc = meta.get("market_cap") if hasattr(meta, "get") else None
            res["market_cap"] = float(mc) if mc is not None and pd.notna(mc) else None
            txt = lambda *ks: next((str(meta[k]) for k in ks if k in meta and isinstance(meta[k], str) and meta[k] and meta[k] != "nan"), "")
            signals.append({"ticker": t, "name": txt("name"), "sector": txt("sector", "nasdaq_sector"),
                            "sub_industry": txt("sub_industry", "nasdaq_industry"), "index": meta["index"], **res})

    sig = pd.DataFrame(signals)
    if len(sig):
        sig = sig.sort_values(["gap_widening", "gc_days_ago"], ascending=[False, True])
    run_date = sig["date"].max() if len(sig) else datetime.now(timezone.utc).strftime("%Y-%m-%d")

    lean = sig.drop(columns=["chart"]) if "chart" in sig else sig
    lean.to_csv(DATA / "marsi_signals.csv", index=False)
    lean.to_csv(DATA / "history" / f"{run_date}.csv", index=False)
    write_page(signals, run_date, len(prices), len(tickers))
    print(f"scanned {len(prices)} / {len(tickers)} tickers, {len(sig)} signals ({run_date})")


if __name__ == "__main__":
    main()
