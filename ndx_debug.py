import io, urllib.request, pandas as pd
for u in ["https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies", "https://en.wikipedia.org/wiki/List_of_Nasdaq-100_companies"]:
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (marsi-scanner)"})
        html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
        for i, t in enumerate(pd.read_html(io.StringIO(html))):
            if len(t) > 50: print("TABLE", u, i, t.shape, list(t.columns)[:8]); print("ROW", t.iloc[0].tolist()[:6])
    except Exception as e:
        print("Error", u, e)
