# Which step of rebuild_4day_v1.py does each ticker pass/fail on the latest session? (diagnostic, prints only)
import ast, os, subprocess, sys
subprocess.call([sys.executable, "-m", "pip", "install", "-q", "yfinance", "pandas", "numpy"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
import numpy as np, pandas as pd, yfinance as yf
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src = open(os.path.join(ROOT, "rebuild_4day_v1.py")).read()
keep = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("CFG", "STAGES", "FUNNEL"))]
g = {"np": np, "pd": pd}; exec(compile(ast.Module(keep, []), "x", "exec"), g)
jobs = []
for t in (sys.argv[1:] or ["RCL", "PYPL", "PBA"]):
    full = yf.download(t, period="2y", auto_adjust=True, progress=False)
    if isinstance(full.columns, pd.MultiIndex): full.columns = full.columns.get_level_values(0)
    full = full.dropna()
    jobs += [(t, full.iloc[:-1]), (t, full)]          # as of the previous session, then with the latest (maybe live) bar
for t, df in jobs:
    for s in g["STAGES"]: g["FUNNEL"][s] = 0
    r = g["analyze_stock"](t, df)
    passed = [s for s in g["STAGES"] if g["FUNNEL"][s]]
    nxt = g["STAGES"][len(passed)] if len(passed) < len(g["STAGES"]) else "-"
    print(f"\n=== {t}  last bar {df.index[-1].date()}  passed: {', '.join(passed)}  FAILS AT: {nxt}")
    c = df["Close"]; o = df["Open"]; h = df["High"]; l = df["Low"]; v = df["Volume"]
    rsi = g["wilder_rsi"](c); ra = pd.Series(rsi).rolling(14).mean().values
    jma = g["calc_jma"](c).values; e8 = c.ewm(span=8, adjust=False).mean().values
    s50 = c.rolling(50).mean(); s200 = c.rolling(200).mean()
    print(f"SMA50 {s50.iloc[-1]:.2f} (10d ago {s50.iloc[-11]:.2f}) SMA200 {s200.iloc[-1]:.2f} (20d ago {s200.iloc[-21]:.2f}) close {c.iloc[-1]:.2f}")
    print(f"prior high (30 bars before D1) {h.iloc[-34:-4].max():.2f}  4-day low {l.iloc[-4:].min():.2f}  min RSI bars -16..-3 {np.min(rsi[-16:-3]):.1f}")
    vavg = v.iloc[-24:-4].mean()
    for k in range(-6, 0):
        rng = h.iloc[k] - l.iloc[k]
        print(f"  {df.index[k].date()} O {o.iloc[k]:.2f} H {h.iloc[k]:.2f} L {l.iloc[k]:.2f} C {c.iloc[k]:.2f} {'G' if c.iloc[k] > o.iloc[k] else 'R'} "
              f"CLV {(c.iloc[k]-l.iloc[k])/rng if rng else 0:.2f} JMA {jma[k]:.2f} EMA8 {e8[k]:.2f} RSI {rsi[k]:.1f} avg {ra[k]:.1f} vol {v.iloc[k]/vavg:.2f}x")
    print("  result:", None if r is None else {k: r[k] for k in ("Entry_Price", "Stop_Loss", "Risk_%", "Target_1", "Reward_R", "Room_To_High_R")})
