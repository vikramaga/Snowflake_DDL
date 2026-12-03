# ============================================================
# NASDAQ / NYSE - 4-Day Rebuild after a pullback (volume / candles / RSI) - daily, v1
# ============================================================
#
# From Vik's RCL chart (1 Dec 2026): the last 4 sessions of a pullback in an uptrend.
# D1..D4 = the last 4 candles, D4 = the latest:
#   1. Uptrend: SMA50 > SMA200, SMA50 rising (10 bars), SMA200 rising (20 bars), close > SMA50.
#   2. Pullback before it: the highest high of the 30 bars before D1 is >= 5% and >= 2 ATR(14)
#      above the 4-day low.
#   3. Higher lows: D2-D4 lows at or above D1's low (0.25 ATR tolerance), D4 low >= D2 low.
#   4. Candles GGRG (since 3 Dec): D1 green, D2 green, D3 red, D4 green; D4 close = highest close of the 4, top 40% of range.
#   5. Reclaim: D4 closes above JMA(13,40,2) and EMA8; D1 or the day before it closed at or below one of them.
#   6. RSI(14): dipped <= 48 during the pullback, rising D1 -> D4, 50-65 on D4, and just crossed above
#      its 14-day average (at or below it on D1-D3).
#   7. Volume: D2 volume > D1 volume; D3 (red) very small - <= 50% of D2's volume and <= 70% of the 20-day average;
#      D4 volume > 2x D3's volume.
# Bonus (score): MACD histogram rising 2 days, D4 volume >= the 20-day average, a high-volume red bar near the low
# (selling climax), D4 volume >= 3x D3's, risk < 6%.
# Entry = D4 close | Stop = lowest low of the last 6 bars - 0.1 ATR (max 12%) | T1 = the prior high
# (2R if it is less than 1R away; Room_To_High_R shows the room) | T2 = 2R. Liquidity $5 / 200k. TradingView list "4-Day Rebuild - YYYY-MM-DD".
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
    "pullback_lookback": 30,      # the prior high = highest high of the 30 bars before the 4 days
    "min_pullback_pct" : 5.0,     # prior high at least 5% above the 4-day low ...
    "min_pullback_atr" : 2.0,     # ... and at least 2 ATR
    "low_tol_atr"      : 0.25,    # D2-D4 lows may undercut D1's low by up to 0.25 ATR (RCL: 304.00 vs 304.95)
    "min_clv"          : 0.6,     # day 4 closes in the top 40% of its range
    "rsi_min"          : 50.0,    # day 4 RSI(14) between 50 and 65
    "rsi_max"          : 65.0,
    "rsi_reset_max"    : 48.0,    # RSI dipped to <= 48 during the pullback (last 15 bars)
    "rsi_avg_period"   : 14,
    "d3_vol_max_vs_d2" : 0.5,     # D3 (red) volume <= 50% of D2 volume ...
    "d3_vol_max_vs_avg": 0.7,     # ... and <= 70% of the 20-day average (very small selling)
    "d4_vol_min_vs_d3" : 2.0,     # D4 (green) volume > 2x D3 volume
    "stop_lookback"    : 6,       # stop under the lowest low of the last 6 bars (covers the swing low)
    "stop_buffer_atr"  : 0.1,
    "max_risk_pct"     : 12.0,
    "atr_period"       : 14,
    "min_price"        : 5.0,
    "min_avg_volume"   : 200_000,
    "tv_list_prefix"   : "4-Day Rebuild",
    "batch_size"       : 50,
    "batch_sleep"      : 1.5,
}

STAGES = ["tickers_checked", "uptrend", "pullback", "higher_lows", "candles", "reclaim", "rsi", "volume", "risk_ok"]
FUNNEL = {k: 0 for k in STAGES}

def calc_jma(series, period=13, phase=40, power=2):
    """Jurik Moving Average, same formula as TradingView's "Jurik Moving Average" indicator."""
    phase_ratio = 0.5 if phase < -100 else (2.5 if phase > 100 else phase / 100.0 + 1.5)
    beta  = 0.45 * (period - 1) / (0.45 * (period - 1) + 2)
    alpha = beta ** power
    vals  = np.asarray(series.values, dtype=float)
    out   = np.full(len(vals), np.nan)
    e0 = e1 = e2 = jma = 0.0
    for i, v in enumerate(vals):
        if np.isnan(v):
            continue
        e0  = (1 - alpha) * v + alpha * e0
        e1  = (v - e0) * (1 - beta) + beta * e1
        e2  = (e0 + phase_ratio * e1 - jma) * (1 - alpha) ** 2 + alpha ** 2 * e2
        jma = e2 + jma
        out[i] = jma
    return pd.Series(out, index=series.index)

def wilder_rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100).values

def analyze_stock(sym, df):
    if df is None or len(df) < CFG["min_bars"]: return None
    o, h, l, c, v = (df[k].values.astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    i = len(df) - 1
    if c[i] < CFG["min_price"] or float(np.mean(v[-20:])) < CFG["min_avg_volume"]: return None
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    atr = pd.Series(tr).rolling(CFG["atr_period"]).mean().values
    if not np.isfinite(atr[i]): return None
    FUNNEL["tickers_checked"] += 1
    cs = df["Close"].astype(float)
    s50 = cs.rolling(50).mean().values; s200 = cs.rolling(200).mean().values
    d = list(range(i - 3, i + 1))                               # D1..D4, D4 = today
    # 1. uptrend: SMA50 > SMA200, both rising, close above SMA50
    if not (s50[i] > s200[i] and s50[i] > s50[i - 10] and s200[i] > s200[i - 20] and c[i] > s50[i]): return None
    FUNNEL["uptrend"] += 1
    # 2. pullback before the 4 days: prior high >= 5% and 2 ATR above the 4-day low
    low4 = l[d].min(); ph = h[i - 3 - CFG["pullback_lookback"]:i - 3].max()
    if not (ph >= low4 * (1 + CFG["min_pullback_pct"] / 100) and ph - low4 >= CFG["min_pullback_atr"] * atr[i]): return None
    FUNNEL["pullback"] += 1
    # 3. higher lows: D2-D4 lows not below D1's low (0.25 ATR tolerance, an equal low counts), D4 low >= D2 low
    if not (min(l[d[1]], l[d[2]], l[d[3]]) >= l[d[0]] - CFG["low_tol_atr"] * atr[i] and l[d[3]] >= l[d[1]]): return None
    FUNNEL["higher_lows"] += 1
    # 4. candles GGRG: green, green, red, green; D4 close = highest close of the 4, top 40% of its range
    green = [c[k] > o[k] for k in d]; red3 = c[d[2]] < o[d[2]]
    rng = h[i] - l[i]
    if not (green[0] and green[1] and red3 and green[3] and c[i] >= c[d].max() and rng > 0
            and (c[i] - l[i]) / rng >= CFG["min_clv"]): return None
    FUNNEL["candles"] += 1
    # 5. reclaim: D4 closes above JMA and EMA8; D1 or the day before it closed at/below one of them
    jma = calc_jma(cs).values; e8 = cs.ewm(span=8, adjust=False).mean().values
    if not (c[i] > jma[i] and c[i] > e8[i] and any(c[k] <= jma[k] or c[k] <= e8[k] for k in (i - 4, d[0]))): return None
    FUNNEL["reclaim"] += 1
    # 6. RSI: dipped <= 48 in the pullback, rising D1 -> D4, 50-65 today, just crossed above its average
    rsi = wilder_rsi(cs); ra = pd.Series(rsi).rolling(CFG["rsi_avg_period"]).mean().values
    if not (rsi[i - 15:i - 2].min() <= CFG["rsi_reset_max"] and rsi[i] > rsi[d[0]] and CFG["rsi_min"] <= rsi[i] <= CFG["rsi_max"]
            and rsi[i] > ra[i] and any(rsi[k] <= ra[k] for k in d[:3])): return None
    FUNNEL["rsi"] += 1
    # 7. volume: rising on the two greens, very small on the red, D4 more than 2x the red's
    vavg = float(np.mean(v[i - 23:i - 3]))
    v1, v2, v3, v4d = v[d[0]], v[d[1]], v[d[2]], v[d[3]]
    if not (vavg > 0 and v3 > 0 and v2 > v1 and v3 <= CFG["d3_vol_max_vs_d2"] * v2 and v3 <= CFG["d3_vol_max_vs_avg"] * vavg
            and v4d > CFG["d4_vol_min_vs_d3"] * v3): return None
    FUNNEL["volume"] += 1
    stop = float(l[i - CFG["stop_lookback"] + 1:i + 1].min()) - CFG["stop_buffer_atr"] * atr[i]
    entry = float(c[i]); risk = entry - stop
    if not (risk > 0 and risk / entry * 100 <= CFG["max_risk_pct"]): return None
    FUNNEL["risk_ok"] += 1
    room_r = (float(ph) - entry) / risk                         # room to the prior high in R
    t1 = float(ph) if room_r >= 1.0 else entry + 2 * risk         # prior high closer than 1R -> 2R target
    macd = cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()
    hist = (macd - macd.ewm(span=9, adjust=False).mean()).values
    macd_turn = hist[i] > hist[i - 1] > hist[i - 2]
    vol_up = v4d >= vavg                                     # D4 volume at or above the 20-day average
    # selling climax at the swing low: a red bar >= 1.3x average volume in the 10 bars before today
    climax = any(c[k] < o[k] and v[k] >= 1.3 * vavg for k in range(i - 10, i))
    rr = (t1 - entry) / risk
    score = 50 + (10 if macd_turn else 0) + (10 if vol_up else 0) + (10 if climax else 0) + min(10, rr * 4) \
            + (5 if v4d >= 3 * v3 else 0) + (5 if risk / entry < 0.06 else 0)
    flags = [f"GGRG, higher lows, close at the top of the 4 days",
             f"volume D1 {v1 / vavg:.2f}x -> D2 {v2 / vavg:.2f}x -> red D3 {v3 / vavg:.2f}x -> D4 {v4d / vavg:.2f}x ({v4d / v3:.1f}x the red)",
             f"RSI {rsi[d[0]]:.0f} -> {rsi[i]:.0f}, crossed its average ({ra[i]:.1f})",
             "MACD histogram rising 2 days" if macd_turn else "MACD histogram not yet rising",
             "high-volume red bar near the low (selling climax)" if climax else "no volume climax at the low",
             f"pullback from {ph:.2f} ({(ph / low4 - 1) * 100:.0f}%)"]
    return {"Score": round(min(100, score)), "Price": round(entry, 2), "Entry_Price": round(entry, 2), "Stop_Loss": round(stop, 2),
            "Risk_%": round(risk / entry * 100, 2), "Target_1": round(t1, 2), "Reward_R": round(rr, 2), "Target_2R": round(entry + 2 * risk, 2),
            "Prior_High": round(float(ph), 2), "Room_To_High_R": round(room_r, 2), "Pullback_%": round((ph / low4 - 1) * 100, 1), "RSI": round(rsi[i], 1),
            "RSI_Avg": round(ra[i], 1), "D3_Vol_x": round(v3 / vavg, 2), "D4_vs_D3_Vol": round(v4d / v3, 2), "D4_Vol_x": round(v4d / vavg, 2), "D4_Vol_Above_Avg": "Yes" if vol_up else "No",
            "MACD_Turning": "Yes" if macd_turn else "No", "Climax_Low": "Yes" if climax else "No", "JMA": round(jma[i], 2),
            "Signal_Date": df.index[i].strftime("%Y-%m-%d"), "Flags": " | ".join(flags)}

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
GROUPS = [("Strong D4 volume (>= 20-day average) or climax at the low", lambda r: r["D4_Vol_Above_Avg"] == "Yes" or r["Climax_Low"] == "Yes"), ("GGRG volume pattern only", lambda r: True)]
for r in results:
    r["Group"] = next(g for g, f in GROUPS if f(r))
fc = FUNNEL
print(f"\n{'=' * 65}\n  SCAN COMPLETE - {len(results)} matches from {got_daily} tickers with data")
print(f"  checked {fc['tickers_checked']} -> uptrend {fc['uptrend']} -> pullback {fc['pullback']} -> higher lows {fc['higher_lows']}"
      f" -> candles {fc['candles']} -> JMA/EMA8 reclaim {fc['reclaim']} -> RSI {fc['rsi']} -> GGRG volume {fc['volume']} -> risk <= {CFG['max_risk_pct']:g}% {fc['risk_ok']}")
for g, _ in GROUPS:
    names = [r["Ticker"] for r in results if r["Group"] == g]
    print(f"  {g}: {len(names)}  {', '.join(names[:60])}")
print("=" * 65)

ts      = datetime.today().strftime("%Y%m%d_%H%M")
out_dir = os.environ.get("GITHUB_WORKSPACE", os.getcwd())
COLS = ["Ticker","Group","Score","Price","Entry_Price","Stop_Loss","Risk_%","Target_1","Reward_R","Target_2R","Prior_High",
        "Room_To_High_R","Pullback_%","RSI","RSI_Avg","D3_Vol_x","D4_vs_D3_Vol","D4_Vol_x","D4_Vol_Above_Avg","MACD_Turning","Climax_Low","JMA","Signal_Date","Flags"]
df_out = pd.DataFrame(results) if results else pd.DataFrame(columns=COLS)
df_out = df_out[[c for c in COLS if c in df_out.columns]].reset_index(drop=True)
fpath = os.path.join(out_dir, f"rebuild_4day_{ts}.csv")
try:
    from position_sizing import add_position_size
    df_out = add_position_size(df_out)
    try: __import__("best_picks").rank_best(df_out)
    except Exception as _bp_err: print(f"  Best 10 skipped: {_bp_err}")
except Exception as _ps_err:
    print(f"  Position sizing skipped: {_ps_err}")
df_out.to_csv(fpath, index=False)
print(f"\n  CSV -> {fpath}")
tv = os.path.join(out_dir, f"tv_rebuild_4day_{ts}.txt")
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

EMAIL_COLS = ["Ticker","Score","Price","Stop_Loss","Risk_%","Target_1","Reward_R","Room_To_High_R","Pullback_%","RSI","D3_Vol_x","D4_vs_D3_Vol",
              "D4_Vol_x","Climax_Low"]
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
<h1 style="margin:0;color:#60a5fa;font-size:19px">4-Day Rebuild after a Pullback (volume &middot; candles &middot; RSI)</h1>
<p style="margin:6px 0 0;color:#94a3b8;font-size:12px">{datetime.today().strftime('%Y-%m-%d %H:%M UTC')} &middot; {len(rl)} matches
&middot; TradingView: {TV_STATUS}</p></td></tr>
<tr><td style="padding:16px 22px">{secs}
<p style="font-size:11px;color:#64748b">Uptrend (SMA50 &gt; SMA200, both rising) after a 5%+ pullback. Last 4 candles GGRG with higher lows: volume rising on the two greens, the red on very small volume
(&lt;= 50% of the 2nd green, &lt;= 70% of average), today green on more than 2x the red's volume, the highest close of the 4 and back above JMA and EMA8;
RSI(14) rising from a dip &lt;= 48 to 50-65, just crossed above its average.
Entry = today's close &middot; Stop = lowest low of 6 bars - {CFG['stop_buffer_atr']:g} ATR &middot; T1 = prior high (2R if it is under 1R away; see Room_To_High_R) &middot; T2 = 2R.
Funnel: checked {FUNNEL['tickers_checked']} &rarr; uptrend {FUNNEL['uptrend']} &rarr; pullback {FUNNEL['pullback']} &rarr; higher lows {FUNNEL['higher_lows']}
&rarr; candles {FUNNEL['candles']} &rarr; reclaim {FUNNEL['reclaim']} &rarr; RSI {FUNNEL['rsi']} &rarr; GGRG volume {FUNNEL['volume']} &rarr; risk ok {FUNNEL['risk_ok']}.
Full results (with Quantity for a fixed max loss) attached.</p></td></tr>
<tr><td style="background:#f8fafc;padding:10px;text-align:center;color:#94a3b8;font-size:10px">Not financial advice &middot; Auto-generated by GitHub Actions</td></tr>
</table></td></tr></table></body></html>"""
        plain = [f"4-Day Rebuild - {datetime.today().strftime('%Y-%m-%d')}", f"{len(rl)} matches", f"TradingView: {TV_STATUS}", ""]
        for g, _ in GROUPS:
            plain.append(f"{g}: " + ", ".join(r["Ticker"] for r in rl if r["Group"] == g))
        subj = f"4-Day Rebuild (volume/candles/RSI) - {len(rl)} signals - {datetime.today().strftime('%Y-%m-%d')}"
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
