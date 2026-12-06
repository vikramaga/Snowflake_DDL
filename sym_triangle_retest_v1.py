# ============================================================
# NASDAQ / NYSE - Symmetrical triangle: breakout -> retest entry - daily, v1
# ============================================================
#
# From Vik's "Symmetrical Triangle" chart (6 Dec 2026): 1. uptrend, 2. lower highs, 3. higher lows,
# 4. breakout, 5. retest = entry, 6. SL, 7. TP. Checks the latest session:
#   Triangle: swing highs/lows (3 bars each side) in the last 120 sessions: H1 > H2 (lower highs) and
#     L1 < L2 (higher lows) in the order H1, L1, H2, L2; H1 is the highest high up to H2; 15-100 sessions
#     from H1 to L2; no close more than 0.25 ATR outside the two lines before L2.
#   Uptrend: H1 >= 15% above the lowest low of the 60 sessions before it.
#   Breakout: the first close above the upper (falling) line after L2, 1-15 sessions ago.
#   Retest = entry (today): after the breakout price first moved >= 1 ATR(14) above the breakout level; today is the
#     first session since then whose low comes back to within 0.5 ATR of the level, closing above it and green;
#     no close since the breakout more than 0.25 ATR below it.
# Entry = today's close | Stop = lower of L2 and today's low - 0.1 ATR (max 15%) | T1 = breakout level +
# triangle height (H1 - L1; 2R if closer than 1R) | T2 = 2R. Liquidity $5 / 200k.
# TradingView list "Sym Triangle - YYYY-MM-DD".
#
# ============================================================

import subprocess, sys, os

def pip_install(*packages):
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--upgrade", "-q", *packages],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

pip_install("yfinance", "pandas", "numpy", "requests", "tqdm", "matplotlib")
print("✅  Dependencies installed")

def _detect_notebook():
    try:
        if "google.colab" in sys.modules: return True
        if os.environ.get("COLAB_BACKEND_VERSION"): return True
        if os.environ.get("JPY_PARENT_PID"):
            import importlib
            if importlib.util.find_spec("ipywidgets") is not None: return True
    except Exception: pass
    return False

_IN_NOTEBOOK = _detect_notebook()
from tqdm import tqdm

def display_html(h):
    if _IN_NOTEBOOK and "IPython" in sys.modules:
        try:
            sys.modules["IPython"].display.display(
                sys.modules["IPython"].display.HTML(h))
            return True
        except Exception: pass
    return False

def display(obj):
    if _IN_NOTEBOOK and "IPython" in sys.modules:
        try: sys.modules["IPython"].display.display(obj); return
        except Exception: pass
    try: print(obj.to_string())
    except Exception: print(obj)

import yfinance as yf
import pandas as pd
import numpy as np
import requests, time, warnings, io
from datetime import datetime, timedelta
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")
pd.set_option("display.max_rows", 200)
env = "Colab/Jupyter" if _IN_NOTEBOOK else "Script/CI"
print(f"✅  yfinance {yf.__version__}  |  numpy {np.__version__}  |  [{env}]")

# ── Email secret diagnostic ────────────────────────────────────
_GMAIL_USER = os.environ.get("GMAIL_USER", "")
_GMAIL_PASS = os.environ.get("GMAIL_PASS", "")
_EMAIL_TO   = os.environ.get("EMAIL_TO",   "")

print()
print("━"*65)
print("  EMAIL CONFIGURATION")
print("━"*65)
if _GMAIL_USER and _GMAIL_PASS and _EMAIL_TO:
    print(f"  ✅ GMAIL_USER  : {_GMAIL_USER[:4]}***{_GMAIL_USER[-4:]}")
    print(f"  ✅ GMAIL_PASS  : {'*'*16}  ({len(_GMAIL_PASS.replace(' ',''))} chars)")
    print(f"  ✅ EMAIL_TO    : {_EMAIL_TO}")
    print(f"  ✅ Email will be sent after scan")
else:
    missing = [k for k,v in [("GMAIL_USER",_GMAIL_USER),
                               ("GMAIL_PASS",_GMAIL_PASS),
                               ("EMAIL_TO",_EMAIL_TO)] if not v]
    print(f"  ⚠️  Missing secrets: {', '.join(missing)}")
    print(f"  ℹ️  Go to: GitHub repo → Settings → Secrets → Actions")
    print(f"       Add: GMAIL_USER, GMAIL_PASS (App Password), EMAIL_TO")
    print(f"  ℹ️  Email will be SKIPPED this run")
print("━"*65)
print()


# -- CONFIG
CFG = {
    "history_days"     : 500,
    "min_bars"         : 220,
    "pivot_k"          : 3,       # swing high/low = highest/lowest of 3 bars each side
    "lookback"         : 120,     # first lower high (H1) within the last 120 sessions
    "min_span"         : 15,      # H1 -> last higher low (L2): 15-100 sessions
    "max_span"         : 100,
    "uptrend_bars"     : 60,      # uptrend into H1: H1 >= 15% above the lowest low of the 60 sessions before it
    "uptrend_min_pct"  : 15.0,
    "max_bo_age"       : 15,      # breakout (first close above the upper line) within the last 15 sessions
    "retest_atr"       : 0.5,     # retest: today's low within 0.5 ATR of the breakout level ...
    "hold_atr"         : 0.25,    # ... and no close since the breakout more than 0.25 ATR below it
    "away_atr"         : 1.0,     # after the breakout, price first moved >= 1 ATR above the level (a real move away)
    "stop_buffer_atr"  : 0.1,
    "max_risk_pct"     : 15.0,
    "atr_period"       : 14,
    "min_price"        : 5.0,
    "min_avg_volume"   : 200_000,
    "tv_list_prefix"   : "Sym Triangle",
    "batch_size"       : 50,
    "batch_sleep"      : 1.5,
}

STAGES = ["tickers_checked", "triangle", "uptrend_before", "breakout", "retest_today", "risk_ok"]
FUNNEL = {k: 0 for k in STAGES}

def _pivots(h, l, k, lo, hi):
    """Swing highs / lows (index lists) between lo and hi (exclusive of the last k bars, which cannot be confirmed)."""
    ph, pl = [], []
    for j in range(max(lo, k), hi - k):
        if h[j] == h[j - k:j + k + 1].max() and h[j] > h[j - 1]: ph.append(j)
        if l[j] == l[j - k:j + k + 1].min() and l[j] < l[j - 1]: pl.append(j)
    return ph, pl

def analyze_stock(sym, df):
    if df is None or len(df) < CFG["min_bars"]: return None
    o, h, l, c, v = (df[k].values.astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    i = len(df) - 1
    if c[i] < CFG["min_price"] or float(np.mean(v[-20:])) < CFG["min_avg_volume"]: return None
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    atr = pd.Series(tr).rolling(CFG["atr_period"]).mean().values
    a = atr[i - 1]
    if not np.isfinite(a) or a <= 0: return None
    FUNNEL["tickers_checked"] += 1
    k = CFG["pivot_k"]
    ph, pl = _pivots(h, l, k, i - CFG["lookback"], i)
    best = None
    # most recent triangle: H1 > H2 (lower highs), L1 < L2 (higher lows), order H1 < L1 < H2 < L2
    for b in range(len(ph) - 1, 0, -1):
        h2 = ph[b]
        for a1 in range(b - 1, -1, -1):
            h1 = ph[a1]
            if not h[h1] > h[h2]: continue
            lows_mid = [j for j in pl if h1 < j < h2]
            lows_after = [j for j in pl if j > h2]
            if not lows_mid or not lows_after: continue
            l1 = min(lows_mid, key=lambda j: l[j]); l2 = min(lows_after, key=lambda j: l[j])
            if not (l[l2] > l[l1] and CFG["min_span"] <= l2 - h1 <= CFG["max_span"]): continue
            if max(h[h1 + 1:h2 + 1]) > h[h1]: continue                     # H1 = the top of the triangle
            best = (h1, l1, h2, l2); break
        if best: break
    if best is None: return None
    h1, l1, h2, l2 = best
    su = (h[h2] - h[h1]) / (h2 - h1); sl = (l[l2] - l[l1]) / (l2 - l1)
    upper = lambda j: h[h1] + su * (j - h1); lower = lambda j: l[l1] + sl * (j - l1)
    # nothing between the pivots broke the lines (closes inside the triangle until the breakout)
    if any(c[j] > upper(j) + 0.25 * a or c[j] < lower(j) - 0.25 * a for j in range(h1 + 1, l2 + 1)): return None
    FUNNEL["triangle"] += 1
    pre = h[h1] / l[max(0, h1 - CFG["uptrend_bars"]):h1].min() - 1
    if pre * 100 < CFG["uptrend_min_pct"]: return None
    FUNNEL["uptrend_before"] += 1
    # breakout: first close above the upper line after L2, within the last N sessions, before today
    bo = next((j for j in range(l2 + 1, i) if c[j] > upper(j)), None)
    if bo is None or i - bo > CFG["max_bo_age"]: return None
    FUNNEL["breakout"] += 1
    level = upper(bo)
    # retest today: low back near the breakout level, close above it, green; no close well below it since the breakout
    if any(c[j] < level - CFG["hold_atr"] * a for j in range(bo + 1, i + 1)): return None
    if not (l[i] <= level + CFG["retest_atr"] * a and c[i] > level and c[i] > o[i]): return None
    away = next((j for j in range(bo, i) if h[j] >= level + CFG["away_atr"] * a), None)     # moved away first ...
    if away is None: return None
    if any(l[j] <= level + CFG["retest_atr"] * a for j in range(away + 1, i)): return None  # ... then today = first pullback to it
    FUNNEL["retest_today"] += 1
    stop = float(min(l[l2], l[i])) - CFG["stop_buffer_atr"] * a
    entry = float(c[i]); risk = entry - stop
    if not (risk > 0 and risk / entry * 100 <= CFG["max_risk_pct"]): return None
    FUNNEL["risk_ok"] += 1
    height = h[h1] - l[l1]
    t1 = level + height
    if t1 < entry + risk: t1 = entry + 2 * risk
    rr = (t1 - entry) / risk
    vavg = float(np.mean(v[i - 20:i])) or 1.0
    bo_vx = v[bo] / vavg
    cs = df["Close"].astype(float); s50 = cs.rolling(50).mean().values
    score = 50 + min(15, rr * 5) + min(10, max(0, (bo_vx - 1) * 10)) + (10 if c[i] > s50[i] else 0) \
            + (5 if (l2 - h1) >= 30 else 0) + (5 if risk / entry < 0.06 else 0) + (5 if v[i] < v[bo] else 0)
    d = lambda j: df.index[j].strftime("%Y-%m-%d")
    flags = [f"uptrend +{pre * 100:.0f}% into {h[h1]:.2f} ({d(h1)})",
             f"lower highs {h[h1]:.2f} -> {h[h2]:.2f}, higher lows {l[l1]:.2f} -> {l[l2]:.2f} ({l2 - h1} sessions)",
             f"breakout {d(bo)} at {level:.2f} on {bo_vx:.1f}x volume", f"retest today: low {l[i]:.2f}, close {c[i]:.2f}"]
    return {"Score": round(min(100, score)), "Price": round(entry, 2), "Entry_Price": round(entry, 2), "Stop_Loss": round(stop, 2),
            "Risk_%": round(risk / entry * 100, 2), "Target_1": round(t1, 2), "Reward_R": round(rr, 2), "Target_2R": round(entry + 2 * risk, 2),
            "Breakout_Level": round(level, 2), "Breakout_Date": d(bo), "Breakout_Vol_x": round(bo_vx, 2), "Triangle_Height": round(height, 2),
            "H1": round(h[h1], 2), "H2": round(h[h2], 2), "L1": round(l[l1], 2), "L2": round(l[l2], 2), "Triangle_Days": l2 - h1,
            "Uptrend_%": round(pre * 100, 1), "Signal_Date": d(i), "Flags": " | ".join(flags)}

# ── Download: daily bars ─────────────────────────────────────────────
def _clean(df, min_bars=200):
    if df is None or df.empty: return None
    need = [c for c in ["Open","High","Low","Close","Volume"] if c in df.columns]
    if not all(c in need for c in ["High","Low","Close","Volume"]): return None
    df = df[need].copy()
    df.index = pd.to_datetime(df.index)
    if hasattr(df.index,"tz") and df.index.tz:
        df.index = df.index.tz_localize(None)
    df.dropna(subset=["Close","Volume"], inplace=True)
    return df if (len(df)>=min_bars and float(df["Close"].iloc[-1])>0) else None

def download_daily(symbols, days):
    end = datetime.today(); start = end - timedelta(days=days)
    out = {}
    try:
        raw = yf.download(symbols, start=start.strftime("%Y-%m-%d"),
                          end=end.strftime("%Y-%m-%d"), group_by="ticker",
                          auto_adjust=True, actions=False,
                          threads=True, progress=False)
        if raw is not None and not raw.empty:
            pf = {"Open","High","Low","Close","Volume","Adj Close"}
            if isinstance(raw.columns, pd.MultiIndex):
                l0 = set(raw.columns.get_level_values(0))
                for sym in symbols:
                    try:
                        df = raw.xs(sym,axis=1,level=1) if l0&pf else raw[sym]
                        df = _clean(df, min_bars=150)
                        if df is not None: out[sym] = df
                    except Exception: pass
            elif len(symbols) == 1:
                df = _clean(raw, min_bars=150)
                if df is not None: out[symbols[0]] = df
    except Exception: pass
    for sym in [s for s in symbols if s not in out]:
        for _ in range(2):
            try:
                df = yf.Ticker(sym).history(
                    start=start.strftime("%Y-%m-%d"),
                    end=end.strftime("%Y-%m-%d"),
                    auto_adjust=True, actions=False)
                df = _clean(df, min_bars=150)
                if df is not None: out[sym] = df; break
            except Exception: time.sleep(0.2)
        time.sleep(0.04)
    return out

# ── Health check ──────────────────────────────────────────────
print("━"*65)
print("  STEP 1  DATA CHECK")
print("━"*65)
chk_d = download_daily(["AAPL","MSFT","NVDA"], CFG["history_days"])
if not chk_d:
    print("❌  No data.")
else:
    for s, dd in chk_d.items():
        print(f"  ✅ {s}: daily {len(dd)} bars (${float(dd['Close'].iloc[-1]):.2f}, "
              f"{dd.index[-1].date()})")
print()

# ── Ticker list ───────────────────────────────────────────────
print("━"*65)
print("  STEP 2  FETCH TICKERS")
print("━"*65)

def get_tickers():
    pool = set()
    hdrs = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    for url, label in [
        ("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt","nasdaqlisted"),
        ("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", "otherlisted"),
    ]:
        try:
            r  = requests.get(url,headers=hdrs,timeout=20); r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text),sep="|")
            df.columns = [c.strip() for c in df.columns]
            sc = next((c for c in ["Symbol","ACT Symbol","Nasdaq Symbol"] if c in df.columns),None)
            ec = next((c for c in ["ETF","Is ETF"] if c in df.columns),None)
            if not sc: continue
            b = len(pool)
            for _,row in df.iterrows():
                s = str(row[sc]).strip()
                if not s or s=="nan": continue
                if any(x in s for x in ["^","/","."," ","-"]): continue
                if s.endswith(tuple("WRUPQ")): continue
                if not(s.isalpha() and 1<=len(s)<=5): continue
                if ec and str(row.get(ec,"")).strip().upper()=="Y": continue
                pool.add(s.upper())
            print(f"  ✅ {label:<18}: +{len(pool)-b:>4} → {len(pool)}")
        except Exception as e: print(f"  ⚠️  {label}: {e}")
    try:
        r = requests.get("https://api.nasdaq.com/api/screener/stocks"
                       "?tableonly=true&limit=10000&exchange=nasdaq&download=true",
                       headers={**hdrs,"Referer":"https://www.nasdaq.com/"},timeout=25)
        r.raise_for_status()
        rows = r.json()["data"]["rows"]
        t = {row["symbol"].strip() for row in rows
             if row.get("symbol","").strip().isalpha()
             and 1<=len(row["symbol"].strip())<=5}
        b = len(pool); pool |= t
        print(f"  ✅ {'NASDAQ API':<18}: +{len(pool)-b:>4} → {len(pool)}")
    except Exception as e: print(f"  ⚠️  NASDAQ API: {e}")
    static = {
        "AAPL","MSFT","NVDA","AMZN","META","GOOGL","GOOG","TSLA","AVGO","COST",
        "NFLX","AMD","INTC","CSCO","ADBE","QCOM","TXN","AMAT","MU","KLAC",
        "LRCX","MRVL","MELI","PANW","CRWD","SNPS","CDNS","TEAM","WDAY","PLTR",
        "ALAB","SMCI","HOOD","COIN","SOFI","UPST","BILL","ZS","OKTA","DDOG",
        "SNOW","MDB","REGN","VRTX","ALNY","PODD","MPWR","ONTO","ENTG","SWKS",
        "ADSK","ANSS","BIIB","CPRT","ENPH","FAST","FTNT","IDXX","ISRG","LULU",
        "ODFL","ORLY","PAYX","PCAR","SBUX","TMUS","VRSK","ZM","ZBRA","RBRK",
        "SMAR","PSTG","NET","GTLB","CFLT","MNDY","HUBS","VEEV","PCTY","PAYC",
        "BRZE","IONQ","ABNB","DASH","RBLX","KVYO","SOUN","CRWV","MSTR","MARA",
        "QUBT","RGTI","ASTS","RKLB","LUNR","FSLR","PYPL","ROKU","ROST","POOL",
        "ALGN","AMGN","CTAS","DOCU","EA","FISV","GILD","INTU","MCHP","MNST",
        "NXPI","PDD","SIRI","ULTA","XEL","ESTC","QRVO","ACLS","EXAS","IRTC",
    }
    b = len(pool); pool |= static
    print(f"  ✅ {'Static fallback':<18}: +{len(pool)-b:>4} → {len(pool)}")
    clean = sorted({s.upper() for s in pool if isinstance(s,str)
                    and s.isalpha() and 1<=len(s)<=5})
    print(f"\n  🎯 Total: {len(clean)} tickers")
    return clean

TICKERS = get_tickers()
print()

# -- Main scan
print("=" * 65)
print(f"  STEP 3  SCANNING {len(TICKERS)} TICKERS")
print("=" * 65)

results, no_daily_data, daily_map = [], 0, {}
daily_batches = [TICKERS[i:i+CFG["batch_size"]]
                 for i in range(0, len(TICKERS), CFG["batch_size"])]
with tqdm(total=len(TICKERS), desc="Daily fetch", unit="stk") as pbar:
    for batch in daily_batches:
        got = download_daily(batch, CFG["history_days"])
        daily_map.update(got)
        no_daily_data += len(batch) - len(got)
        pbar.update(len(batch))
        time.sleep(CFG["batch_sleep"])
got_daily = len(TICKERS) - no_daily_data
print(f"\n  Daily data : {got_daily}/{len(TICKERS)} tickers\n")

for sym in tqdm(list(daily_map.keys()), desc="Checking pattern", unit="stk"):
    try:
        r = analyze_stock(sym, daily_map[sym])
        if r: r["Ticker"] = sym; results.append(r)
    except Exception: pass

results.sort(key=lambda x: -x["Score"])
GROUPS = [("Breakout on volume (>= 1.5x average)", lambda r: r["Breakout_Vol_x"] >= 1.5), ("Breakout on normal volume", lambda r: True)]
for r in results:
    r["Group"] = next(g for g, f in GROUPS if f(r))
fc = FUNNEL
print(f"\n{'=' * 65}\n  SCAN COMPLETE - {len(results)} matches from {got_daily} tickers with data")
print(f"  checked {fc['tickers_checked']} -> symmetrical triangle {fc['triangle']} -> uptrend before it {fc['uptrend_before']}"
      f" -> breakout in {CFG['max_bo_age']} sessions {fc['breakout']} -> retest today {fc['retest_today']} -> risk <= {CFG['max_risk_pct']:g}% {fc['risk_ok']}")
for g, _ in GROUPS:
    names = [r["Ticker"] for r in results if r["Group"] == g]
    print(f"  {g}: {len(names)}  {', '.join(names[:60])}")
print("=" * 65)

ts      = datetime.today().strftime("%Y%m%d_%H%M")
out_dir = os.environ.get("GITHUB_WORKSPACE", os.getcwd())
COLS = ["Ticker","Group","Score","Price","Entry_Price","Stop_Loss","Risk_%","Target_1","Reward_R","Target_2R","Breakout_Level",
        "Breakout_Date","Breakout_Vol_x","Triangle_Height","H1","H2","L1","L2","Triangle_Days","Uptrend_%","Signal_Date","Flags"]
df_out = pd.DataFrame(results) if results else pd.DataFrame(columns=COLS)
df_out = df_out[[c for c in COLS if c in df_out.columns]].reset_index(drop=True)
fpath = os.path.join(out_dir, f"sym_triangle_{ts}.csv")
try:
    from position_sizing import add_position_size
    df_out = add_position_size(df_out)
    try: __import__("best_picks").rank_best(df_out)
    except Exception as _bp_err: print(f"  Best 10 skipped: {_bp_err}")
except Exception as _ps_err:
    print(f"  Position sizing skipped: {_ps_err}")
df_out.to_csv(fpath, index=False)
print(f"\n  CSV -> {fpath}")
tv = os.path.join(out_dir, f"tv_sym_triangle_{ts}.txt")
with open(tv, "w") as f:
    for g, _ in GROUPS:
        names = [r["Ticker"] for r in results if r["Group"] == g]
        if names: f.write(f"###{g}\n"); f.writelines(f"NASDAQ:{s}\n" for s in names)
print(f"  TradingView file -> {tv}")

TV_STATUS = "not created"
def _tv_sync():
    global TV_STATUS
    if not results:
        TV_STATUS = "skipped (no matches)"; return
    if not (os.environ.get("TV_SESSIONID") and os.environ.get("TV_SESSIONID_SIGN")):
        TV_STATUS = "skipped (TV_SESSIONID secrets not set)"; return
    from zoneinfo import ZoneInfo
    name = f"{CFG['tv_list_prefix']} - {datetime.now(ZoneInfo('Asia/Kolkata')):%Y-%m-%d}"
    os.environ["TV_WATCHLIST"] = name
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "claude_run", "tools"))
    import tv_watchlist_sync as tvs
    tvs.NAME = name
    s = tvs.session(); lists = tvs.get_lists(s); ex = tvs.exchange_map()
    symbols = []
    for g, _ in GROUPS:
        syms = [tvs.tv_symbol(r["Ticker"], ex) for r in results if r["Group"] == g]
        if syms: symbols.append(f"###{g.split(' - ')[0]} ({len(syms)})"); symbols += syms
    tvs.replace_list(s, lists, symbols)
    after = next((x for x in tvs.get_lists(s) if x.get("name") == name), None)
    got = [x for x in (after or {}).get("symbols") or [] if not str(x).startswith("###")]
    TV_STATUS = f"'{name}' - {len(got)} symbols"
try:
    _tv_sync()
except Exception as e:
    TV_STATUS = f"failed ({type(e).__name__}: {e})"
print(f"[TradingView] {TV_STATUS}")

EMAIL_COLS = ["Ticker","Score","Price","Stop_Loss","Risk_%","Target_1","Reward_R","Breakout_Level","Breakout_Date","Breakout_Vol_x",
              "Triangle_Days","Uptrend_%"]
def _table(rows):
    th = "".join(f'<th style="background:#1e293b;color:#e2e8f0;padding:6px 8px;font-size:11px;white-space:nowrap">{c}</th>' for c in EMAIL_COLS)
    body = ""
    for i, r in enumerate(rows):
        bg = "#fff" if i % 2 == 0 else "#f0f9ff"
        body += f'<tr style="background:{bg}">' + "".join(
            f'<td style="padding:5px 8px;font-size:12px;{"font-weight:700" if c in ("Ticker", "Score") else ""}">{r.get(c, "-")}</td>'
            for c in EMAIL_COLS) + "</tr>"
    return f'<table style="border-collapse:collapse;width:100%;margin-bottom:14px"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'

def _send_email(rl, csv_path):
    import smtplib
    from email.mime.multipart import MIMEMultipart
    from email.mime.text      import MIMEText
    from email.mime.base      import MIMEBase
    from email                import encoders
    gu = _GMAIL_USER; gp = _GMAIL_PASS; et = _EMAIL_TO
    if not (gu and gp and et):
        print("[Email] GMAIL_USER / GMAIL_PASS / EMAIL_TO missing - skipped"); return
    eto = [e.strip() for e in et.split(",") if e.strip()]
    try:
        secs = ""
        for g, _ in GROUPS:
            rows = [r for r in rl if r["Group"] == g]
            secs += f'<h3 style="font-size:14px;margin:12px 0 6px">{g} ({len(rows)})</h3>'
            secs += _table(rows[:80]) if rows else '<p style="color:#94a3b8;font-size:12px">none</p>'
        html = f"""<!DOCTYPE html><html><body style="margin:0;background:#f1f5f9;font-family:'Segoe UI',Arial,sans-serif">
<table width="100%" cellpadding="0" cellspacing="0"><tr><td align="center" style="padding:20px 10px">
<table width="100%" style="max-width:960px;background:#fff;border-radius:12px;overflow:hidden">
<tr><td style="background:linear-gradient(135deg,#0f172a,#1e3a5f);padding:20px 26px">
<h1 style="margin:0;color:#60a5fa;font-size:19px">Symmetrical Triangle &rarr; Breakout &rarr; Retest Entry</h1>
<p style="margin:6px 0 0;color:#94a3b8;font-size:12px">{datetime.today().strftime('%Y-%m-%d %H:%M UTC')} &middot; {len(rl)} matches
&middot; TradingView: {TV_STATUS}</p></td></tr>
<tr><td style="padding:16px 22px">{secs}
<p style="font-size:11px;color:#64748b">Uptrend into a symmetrical triangle (lower highs, higher lows, {CFG['min_span']}-{CFG['max_span']} sessions), breakout above the falling line in the last {CFG['max_bo_age']} sessions,
and today the first retest of the breakout level that holds (green close above it).
Entry = today's close &middot; Stop = lower of the last higher low and today's low - {CFG['stop_buffer_atr']:g} ATR &middot; T1 = breakout level + triangle height &middot; T2 = 2R.
Funnel: checked {FUNNEL['tickers_checked']} &rarr; triangle {FUNNEL['triangle']} &rarr; uptrend before {FUNNEL['uptrend_before']}
&rarr; breakout {FUNNEL['breakout']} &rarr; retest today {FUNNEL['retest_today']} &rarr; risk ok {FUNNEL['risk_ok']}.
Full results (with Quantity for a fixed max loss) attached.</p></td></tr>
<tr><td style="background:#f8fafc;padding:10px;text-align:center;color:#94a3b8;font-size:10px">Not financial advice &middot; Auto-generated by GitHub Actions</td></tr>
</table></td></tr></table></body></html>"""
        plain = [f"Sym Triangle - {datetime.today().strftime('%Y-%m-%d')}", f"{len(rl)} matches", f"TradingView: {TV_STATUS}", ""]
        for g, _ in GROUPS:
            plain.append(f"{g}: " + ", ".join(r["Ticker"] for r in rl if r["Group"] == g))
        subj = f"Symmetrical Triangle Retest - {len(rl)} signals - {datetime.today().strftime('%Y-%m-%d')}"
        msg = MIMEMultipart("mixed"); msg["Subject"] = subj; msg["From"] = gu; msg["To"] = ", ".join(eto)
        alt = MIMEMultipart("alternative"); alt.attach(MIMEText("\n".join(plain), "plain")); alt.attach(MIMEText(html, "html")); msg.attach(alt)
        if csv_path and os.path.exists(csv_path):
            with open(csv_path, "rb") as f:
                part = MIMEBase("application", "octet-stream"); part.set_payload(f.read())
            encoders.encode_base64(part)
            part.add_header("Content-Disposition", f"attachment; filename={os.path.basename(csv_path)}")
            msg.attach(part)
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as srv:
            srv.login(gu, gp.replace(" ", ""))
            try: __import__("best_picks").attach_to_email(msg)
            except Exception as _bp_err: print(f"  Best 10 not added: {_bp_err}")
            srv.sendmail(gu, eto, msg.as_string())
        print(f"[Email] Sent to {', '.join(eto)} - {subj}")
    except Exception as e:
        print(f"[Email] {type(e).__name__}: {e}")

_send_email(results, fpath)
