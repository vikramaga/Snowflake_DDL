# ============================================================
# NASDAQ / NYSE - SMA50/EMA50 turns up after a long decline -> green cross -> red retest -> entry - daily, v1
# ============================================================
#
# From Vik's setup (12 Dec 2026). Checked separately on SMA50 and EMA50 (either may match):
#   1. MA turn: the MA's lowest point of the last 40 sessions was 3-30 sessions ago; before it the MA fell
#      >= 3% over 30 sessions, lower than the day before on >= 70% of them; MA higher today than 3 sessions ago.
#   2. Green cross: a green candle closing above the MA after closing at/below it (up to 10 sessions before
#      the turn, within the last 30 sessions); every close since above the MA.
#   3. Red retest: after the cross, a red candle whose low went below the MA but closed above it.
#   4. Entry (today): green candle, first close above that red candle's high, within 5 sessions of it.
#   5. Supertrend(10, 3) green today.
# Entry = today's close | Stop = red candle low - 0.1 ATR(14) (max 12%) | T1 = 60-session high if >= 1R away,
# else 2R | T2 = 2R. Liquidity $5 / 200k. TradingView list "MA Turn Retest - YYYY-MM-DD".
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
    "ma_len"           : 50,      # checked on both SMA50 and EMA50
    "turn_window"      : 40,      # the MA's lowest point (the turn) is searched in the last 40 sessions
    "turn_min_ago"     : 3,       # turn at least 3 sessions ago ...
    "turn_max_ago"     : 30,      # ... and at most 30
    "decline_bars"     : 30,      # before the turn the MA fell for a long time:
    "decline_min_pct"  : 3.0,     #   at least 3% lower than 30 sessions before the turn
    "decline_frac"     : 0.70,    #   and lower than the day before on >= 70% of those 30 sessions
    "rise_bars"        : 3,       # MA higher today than 3 sessions ago
    "cross_max_ago"    : 30,      # green cross candle within the last 30 sessions
    "cross_before_turn": 10,      # the cross may come up to 10 sessions before the MA's turn
    "entry_max_after_red": 5,     # today's entry within 5 sessions of the red retest candle
    "st_period"        : 10,
    "st_mult"          : 3.0,
    "stop_buffer_atr"  : 0.1,
    "max_risk_pct"     : 12.0,
    "atr_period"       : 14,
    "min_price"        : 5.0,
    "min_avg_volume"   : 200_000,
    "tv_list_prefix"   : "MA Turn Retest",
    "batch_size"       : 50,
    "batch_sleep"      : 1.5,
}

STAGES = ["tickers_checked", "ma_turned_up", "green_cross", "red_retest_held", "entry_above_red_high", "supertrend_green", "risk_ok"]
FUNNEL = {k: 0 for k in STAGES}

def supertrend(h, l, c, n, m):
    """TradingView Supertrend: returns (line, direction) with direction +1 = green (up), -1 = red (down)."""
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = np.full(len(c), np.nan); atr[n - 1] = tr[:n].mean()
    for j in range(n, len(c)): atr[j] = (atr[j - 1] * (n - 1) + tr[j]) / n          # RMA, as ta.atr
    hl2 = (h + l) / 2
    up = hl2 - m * atr; dn = hl2 + m * atr
    fu, fd = up.copy(), dn.copy(); d = np.ones(len(c)); line = np.full(len(c), np.nan)
    for j in range(n, len(c)):
        fu[j] = up[j] if (np.isnan(fu[j - 1]) or c[j - 1] < fu[j - 1]) else max(up[j], fu[j - 1])
        fd[j] = dn[j] if (np.isnan(fd[j - 1]) or c[j - 1] > fd[j - 1]) else min(dn[j], fd[j - 1])
        if d[j - 1] == -1 and c[j] > fd[j - 1]: d[j] = 1
        elif d[j - 1] == 1 and c[j] < fu[j - 1]: d[j] = -1
        else: d[j] = d[j - 1]
        line[j] = fu[j] if d[j] == 1 else fd[j]
    return line, d

def _setup(o, h, l, c, ma, i):
    """Steps 1-4 on one moving average. Returns (stage_reached, details); stage 4 = entry today."""
    W = CFG["turn_window"]
    seg = ma[i - W:i + 1]
    if np.isnan(seg).any(): return 0, None
    t = i - W + int(np.argmin(seg))                                   # the MA's lowest point = the turn
    ago = i - t
    if not (CFG["turn_min_ago"] <= ago <= CFG["turn_max_ago"]): return 0, None
    D = CFG["decline_bars"]
    before = ma[t - D:t + 1]
    if np.isnan(before).any(): return 0, None
    drop = (before[0] / before[-1] - 1) * 100
    frac = float(np.mean(np.diff(before) < 0))
    if not (drop >= CFG["decline_min_pct"] and frac >= CFG["decline_frac"] and ma[i] > ma[i - CFG["rise_bars"]]): return 0, None
    # 2. green candle crossing and closing above the MA (previous close at/below it), the latest one
    lo_k = max(t - CFG["cross_before_turn"], i - CFG["cross_max_ago"])
    ks = [k for k in range(lo_k, i - 1) if c[k] > o[k] and c[k] > ma[k] and c[k - 1] <= ma[k - 1]]
    if not ks: return 1, None
    k = ks[-1]
    if np.any(c[k:i] <= ma[k:i]): return 1, None                       # every close since the cross above the MA
    # 3. red candle after the cross whose low went below the MA but closed above it (the latest one before today)
    rs = [r for r in range(k + 1, i) if c[r] < o[r] and l[r] < ma[r] and c[r] > ma[r]]
    if not rs: return 2, None
    r = rs[-1]
    if i - r > CFG["entry_max_after_red"]: return 2, None
    # 4. entry today: green candle, first close above the red candle's high
    if not (c[i] > o[i] and c[i] > h[r] and not np.any(c[r + 1:i] > h[r]) and c[i] > ma[i]): return 3, None
    return 4, {"turn": t, "turn_ago": ago, "drop": drop, "frac": frac, "cross": k, "red": r}

def analyze_stock(sym, df):
    if df is None or len(df) < CFG["min_bars"]: return None
    o, h, l, c, v = (df[k].values.astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    i = len(df) - 1
    if c[i] < CFG["min_price"] or float(np.mean(v[i - 20:i])) < CFG["min_avg_volume"]: return None
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    a = float(pd.Series(tr).rolling(CFG["atr_period"]).mean().iloc[-2])      # ATR as of yesterday
    if not np.isfinite(a) or a <= 0: return None
    FUNNEL["tickers_checked"] += 1
    cs = df["Close"].astype(float); n = CFG["ma_len"]
    mas = {"SMA50": cs.rolling(n).mean().values, "EMA50": cs.ewm(span=n, adjust=False).mean().values}
    res = {name: _setup(o, h, l, c, ma, i) for name, ma in mas.items()}
    best = max(s for s, _ in res.values())
    for st, key in ((1, "ma_turned_up"), (2, "green_cross"), (3, "red_retest_held"), (4, "entry_above_red_high")):
        if best >= st: FUNNEL[key] += 1
    if best < 4: return None
    hits = [name for name, (s, _) in res.items() if s == 4]
    name = hits[0]; dt = res[name][1]; ma = mas[name]
    line, d = supertrend(h, l, c, CFG["st_period"], CFG["st_mult"])
    if d[i] != 1: return None
    FUNNEL["supertrend_green"] += 1
    r, k, t = dt["red"], dt["cross"], dt["turn"]
    stop = float(l[r]) - CFG["stop_buffer_atr"] * a
    entry = float(c[i]); risk = entry - stop
    if not (risk > 0 and risk / entry * 100 <= CFG["max_risk_pct"]): return None
    FUNNEL["risk_ok"] += 1
    hi60 = float(h[i - 60:i].max())
    t1 = hi60 if hi60 >= entry + risk else entry + 2 * risk
    rr = (t1 - entry) / risk
    s200 = cs.rolling(200).mean().values
    vavg = float(np.mean(v[i - 20:i])) or 1.0; vx = v[i] / vavg
    st_flip = 0
    while st_flip < 60 and d[i - st_flip] == 1: st_flip += 1
    dates = df.index
    score = 50 + (10 if len(hits) == 2 else 0) + min(10, dt["drop"]) + min(10, max(0, (vx - 1) * 10)) + min(10, rr * 3) \
            + (5 if c[i] > s200[i] else 0) + (5 if risk / entry < 0.05 else 0)
    flags = [f"{' & '.join(hits)} fell {dt['drop']:.1f}% over {CFG['decline_bars']} sessions ({dt['frac'] * 100:.0f}% down days), turned up {dt['turn_ago']} sessions ago",
             f"green cross above {name} on {dates[k]:%Y-%m-%d}", f"red retest {dates[r]:%Y-%m-%d}: low {l[r]:.2f} below {name} {ma[r]:.2f}, close {c[r]:.2f} above",
             f"today closed {c[i]:.2f} above the red high {h[r]:.2f}", f"Supertrend green ({st_flip} sessions), line {line[i]:.2f}", f"volume {vx:.1f}x average"]
    return {"Score": round(min(100, score)), "Price": round(entry, 2), "Entry_Price": round(entry, 2), "Stop_Loss": round(stop, 2),
            "Risk_%": round(risk / entry * 100, 2), "Target_1": round(t1, 2), "Reward_R": round(rr, 2), "Target_2R": round(entry + 2 * risk, 2),
            "MA": " & ".join(hits), "MA_Value": round(float(ma[i]), 2), "MA_Drop_%": round(dt["drop"], 1), "Turn_Days_Ago": dt["turn_ago"],
            "Cross_Date": dates[k].strftime("%Y-%m-%d"), "Red_Date": dates[r].strftime("%Y-%m-%d"), "Red_High": round(float(h[r]), 2),
            "Supertrend": round(float(line[i]), 2), "ST_Green_Days": st_flip, "Vol_x": round(vx, 2), "Above_SMA200": "Yes" if c[i] > s200[i] else "No",
            "Signal_Date": dates[i].strftime("%Y-%m-%d"), "Flags": " | ".join(flags)}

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
GROUPS = [("Both SMA50 and EMA50", lambda r: "&" in r["MA"]), ("SMA50", lambda r: r["MA"] == "SMA50"), ("EMA50", lambda r: True)]
for r in results:
    r["Group"] = next(g for g, f in GROUPS if f(r))
fc = FUNNEL
print(f"\n{'=' * 65}\n  SCAN COMPLETE - {len(results)} matches from {got_daily} tickers with data")
print(f"  checked {fc['tickers_checked']} -> MA turned up after a decline {fc['ma_turned_up']} -> green cross {fc['green_cross']}"
      f" -> red retest held {fc['red_retest_held']} -> close above red high {fc['entry_above_red_high']} -> Supertrend green {fc['supertrend_green']}"
      f" -> risk <= {CFG['max_risk_pct']:g}% {fc['risk_ok']}")
for g, _ in GROUPS:
    names = [r["Ticker"] for r in results if r["Group"] == g]
    print(f"  {g}: {len(names)}  {', '.join(names[:60])}")
print("=" * 65)

ts      = datetime.today().strftime("%Y%m%d_%H%M")
out_dir = os.environ.get("GITHUB_WORKSPACE", os.getcwd())
COLS = ["Ticker","Group","Score","Price","Entry_Price","Stop_Loss","Risk_%","Target_1","Reward_R","Target_2R","MA","MA_Value",
        "MA_Drop_%","Turn_Days_Ago","Cross_Date","Red_Date","Red_High","Supertrend","ST_Green_Days","Vol_x","Above_SMA200","Signal_Date","Flags"]
df_out = pd.DataFrame(results) if results else pd.DataFrame(columns=COLS)
df_out = df_out[[c for c in COLS if c in df_out.columns]].reset_index(drop=True)
fpath = os.path.join(out_dir, f"ma_turn_retest_{ts}.csv")
try:
    from position_sizing import add_position_size
    df_out = add_position_size(df_out)
    try: __import__("best_picks").rank_best(df_out)
    except Exception as _bp_err: print(f"  Best 10 skipped: {_bp_err}")
except Exception as _ps_err:
    print(f"  Position sizing skipped: {_ps_err}")
df_out.to_csv(fpath, index=False)
print(f"\n  CSV -> {fpath}")
tv = os.path.join(out_dir, f"tv_ma_turn_retest_{ts}.txt")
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

EMAIL_COLS = ["Ticker","Score","Price","Stop_Loss","Risk_%","Target_1","Reward_R","MA","MA_Drop_%","Turn_Days_Ago","Cross_Date",
              "Red_Date","Vol_x","Above_SMA200"]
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
<h1 style="margin:0;color:#60a5fa;font-size:19px">50-Day MA Turn &rarr; Green Cross &rarr; Red Retest &rarr; Entry</h1>
<p style="margin:6px 0 0;color:#94a3b8;font-size:12px">{datetime.today().strftime('%Y-%m-%d %H:%M UTC')} &middot; {len(rl)} matches
&middot; TradingView: {TV_STATUS}</p></td></tr>
<tr><td style="padding:16px 22px">{secs}
<p style="font-size:11px;color:#64748b">SMA50 or EMA50 fell for {CFG['decline_bars']}+ sessions (&ge; {CFG['decline_min_pct']:g}%) and turned up; a green candle crossed and closed above it;
a red candle dipped below it but closed above; today a green candle closed above that red candle's high; Supertrend({CFG['st_period']}, {CFG['st_mult']:g}) green.
Entry = today's close &middot; Stop = red candle low - {CFG['stop_buffer_atr']:g} ATR &middot; T1 = 60-session high (2R if under 1R away) &middot; T2 = 2R.
Funnel: checked {FUNNEL['tickers_checked']} &rarr; MA turned up {FUNNEL['ma_turned_up']} &rarr; green cross {FUNNEL['green_cross']}
&rarr; red retest {FUNNEL['red_retest_held']} &rarr; close above red high {FUNNEL['entry_above_red_high']} &rarr; Supertrend green {FUNNEL['supertrend_green']} &rarr; risk ok {FUNNEL['risk_ok']}.
Full results (with Quantity for a fixed max loss) attached.</p></td></tr>
<tr><td style="background:#f8fafc;padding:10px;text-align:center;color:#94a3b8;font-size:10px">Not financial advice &middot; Auto-generated by GitHub Actions</td></tr>
</table></td></tr></table></body></html>"""
        plain = [f"MA Turn Retest - {datetime.today().strftime('%Y-%m-%d')}", f"{len(rl)} matches", f"TradingView: {TV_STATUS}", ""]
        for g, _ in GROUPS:
            plain.append(f"{g}: " + ", ".join(r["Ticker"] for r in rl if r["Group"] == g))
        subj = f"50-Day MA Turn + Red Retest Entry - {len(rl)} signals - {datetime.today().strftime('%Y-%m-%d')}"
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
