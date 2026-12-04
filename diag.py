import numpy as np, pandas as pd, yfinance as yf, scanner as s
u = pd.read_csv("data/universe.csv")
for t in ["CSGP","TSCO","LEN","FISV","BAH","ABT","ZTS","AOS","PPG","KVYO","STZ"]:
    df = yf.download(t, period="2y", auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    c=df.Close; e30=s.ema(c,30); e50=s.ema(c,50); r=s.rsi(c,35); re=s.ema(r,10); a=s.atr(df.High,df.Low,c,14)
    ab=(e30>e50); gc=np.flatnonzero((ab&~ab.shift(1,fill_value=False)).values)
    rab=(r>re); rc=np.flatnonzero((rab&~rab.shift(1,fill_value=False)).values)
    n=len(c)-1
    row=u[u.ticker==t]; inu = "no" if row.empty else ("excluded" if bool(row.excluded.iloc[0]) else "yes")
    print(f"DIAG {t} universe={inu} e30>e50={bool(ab.iloc[-1])} gc_ago={n-gc[-1] if len(gc) else None} rsi>ema10={bool(rab.iloc[-1])} rsi_cross_ago={n-rc[-1] if len(rc) else None} dist_e30_atr={(c.iloc[-1]-e30.iloc[-1])/a.iloc[-1]:.1f}")
