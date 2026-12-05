# Sanity check for multibagger_potential_v1.py: score well-known recent winners with the scanner's own functions.
# Prints stage-1 status and the stage-2 score for each (no gates), so we can see whether the scoring ranks them high.
import ast, os, sys, re, subprocess
subprocess.call([sys.executable, "-m", "pip", "install", "-q", "yfinance", "pandas", "numpy"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
import numpy as np, pandas as pd, yfinance as yf
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
src = open(os.path.join(ROOT, "multibagger_potential_v1.py"), encoding="utf-8").read()
keep = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("CFG", "STAGES", "FUNNEL", "THEMES"))]
g = {"np": np, "pd": pd, "re": re, "yf": yf}; exec(compile(ast.Module(keep, []), "mb", "exec"), g)
KNOWN = ["ALAB", "SNDK", "CRDO", "CLS", "VRT", "APP", "PLTR", "MU", "NVDA", "RKLB", "HOOD", "IREN", "NBIS", "OKLO", "COHR", "LITE", "WDC", "STX"]
spy = yf.download("SPY", period="2y", auto_adjust=True, progress=False)["Close"].squeeze()
spy126 = float(spy.iloc[-1] / spy.iloc[-127] - 1)
rows = []
for t in KNOWN:
    try:
        df = yf.download(t, period="2y", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        s1 = g["stage1"](t, df)
        c = df["Close"].values.astype(float)
        ret126 = c[-1] / c[-127] - 1
        fb = g["stage1_fallen"](t, df) if s1 is None else None
        if fb is not None:
            s1, st1 = fb, f"fallen leader ({fb['run_x']:.1f}x run, turn points {fb['turn_pts']})"
        elif s1 is None:
            hi = float(df["High"].values[-252:].max()); sma50 = float(pd.Series(c).rolling(50).mean().iloc[-1])
            a = float((df["High"] - df["Low"]).rolling(14).mean().iloc[-1])
            s1 = {"Ticker": t, "Price": float(c[-1]), "ret126": ret126, "ret63": c[-1] / c[-64] - 1, "Off_High_%": (1 - c[-1] / hi) * 100,
                  "Dollar_Vol_M": 0, "atr": a, "sma50": sma50, "Signal_Date": str(df.index[-1].date())}
            st1 = "fails stage 1"
        else:
            st1 = "passes stage 1"
        if s1.get("mode") != "fallen": s1["rs_pct"] = 95 if ret126 > spy126 + 0.3 else 85 if ret126 > spy126 + 0.1 else 50
        f = g["stage2"](s1)
        sc, parts, notes, gate = g["score_fundamentals"](s1, f)
        rows.append((t, sc, gate, st1, round(ret126 * 100), round(s1["Off_High_%"], 1), parts, f.get("rev_g0"), f.get("next_yr_g"), f.get("eps_rev90"), f.get("mcap_b"), notes))
    except Exception as e:
        rows.append((t, None, None, f"error {type(e).__name__}: {e}", None, None, None, None, None, None, None, None))
rows.sort(key=lambda r: -(r[1] or -1))
for r in rows:
    print(f"{r[0]:5s} score {r[1]}  gate {r[2]}  {r[3]}  6m {r[4]}%  off-high {r[5]}%  parts {r[6]}")
    print(f"       rev g {r[7]}  next-yr {r[8]}  EPS rev90 {r[9]}  mcap_b {r[10]}  | {r[11]}")
