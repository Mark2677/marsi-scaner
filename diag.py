import numpy as np, pandas as pd, yfinance as yf, scanner as s
for t in ["BAH","NXPI","EXPO","ACM","CRWD","MPWR"]:
    df = yf.download(t, period="2y", auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    c=df.Close; e30=s.ema(c,30); e50=s.ema(c,50); r=s.rsi(c,35); re=s.ema(r,10)
    ab=(e30>e50); gc=np.flatnonzero((ab&~ab.shift(1,fill_value=False)).values)
    rab=(r>re); rc=np.flatnonzero((rab&~rab.shift(1,fill_value=False)).values)
    n=len(c)-1
    print(f"DIAG {t} close={c.iloc[-1]:.2f} e30>e50={bool(ab.iloc[-1])} last_gc_days_ago={n-gc[-1] if len(gc) else None} rsi>ema10={bool(rab.iloc[-1])} last_rsi_cross_days_ago={n-rc[-1] if len(rc) else None} rsi={r.iloc[-1]:.1f}")
