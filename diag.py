import io, urllib.request, pandas as pd
def get(u):
    req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8-sig", errors="replace")
try:
    t = get("https://www.ishares.com/us/products/239707/ishares-russell-1000-etf/1467271812596.ajax?fileType=csv&fileName=IWB_holdings&dataType=fund")
    print("DIAG IWB len", len(t)); print("DIAG IWB head", repr(t[:400]))
except Exception as e: print("DIAG IWB error", e)
try:
    for i, tb in enumerate(pd.read_html(io.StringIO(get("https://en.wikipedia.org/wiki/Russell_1000_Index")))):
        if len(tb) > 50: print("DIAG WIKI", i, tb.shape, list(tb.columns)); print("DIAG ROW", tb.iloc[0].tolist())
except Exception as e: print("DIAG WIKI error", e)
