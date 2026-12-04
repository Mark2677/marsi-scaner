import io, json, urllib.request, pandas as pd
def get(u, h=None):
    req = urllib.request.Request(u, headers=h or {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8-sig", errors="replace")
try:
    t = get("https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&download=true",
            {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9"})
    d = json.loads(t); rows = d["data"]["rows"]; print("DIAG NASDAQ rows", len(rows)); print("DIAG NASDAQ sample", rows[0])
    df = pd.DataFrame(rows); df["mc"] = pd.to_numeric(df["marketCap"], errors="coerce")
    print("DIAG NASDAQ >2B", int((df.mc > 2e9).sum()), "BAH", df[df.symbol=="BAH"][["marketCap","sector","industry","country"]].to_dict("records"), "KVYO", df[df.symbol=="KVYO"][["marketCap","sector","industry"]].to_dict("records"))
except Exception as e: print("DIAG NASDAQ error", e)
try:
    for i, tb in enumerate(pd.read_html(io.StringIO(get("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies")))):
        if len(tb) > 50: print("DIAG SP400", i, tb.shape, list(tb.columns)); print("DIAG SP400 BAH", tb[tb.iloc[:,0].astype(str).str.contains("BAH")].values.tolist()[:1], "ACM", tb[tb.iloc[:,0].astype(str).str.contains("ACM")].values.tolist()[:1], "EXPO", tb[tb.iloc[:,0].astype(str).str.contains("EXPO")].values.tolist()[:1])
except Exception as e: print("DIAG SP400 error", e)
