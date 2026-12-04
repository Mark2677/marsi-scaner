import io, urllib.request, pandas as pd
req = urllib.request.Request("https://en.wikipedia.org/wiki/Nasdaq-100", headers={"User-Agent": "Mozilla/5.0 (marsi-scanner)"})
html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
for i, t in enumerate(pd.read_html(io.StringIO(html))):
    print("TABLE", i, t.shape, list(t.columns)[:8])
