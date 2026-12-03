# ============================================================
# NASDAQ / NYSE - Decline -> Sideways Range -> Volume Breakout - daily, v1
# ============================================================
#
# From Vik's chart (3 Dec 2026): after a decline, price goes sideways in a range, then a strong
# green breakout candle on high volume starts a potential uptrend. Latest session only:
#   1. Breakout candle: green, body >= 0.8 ATR(14) and >= 50% of its range, close in the top 30%.
#   2. Volume >= 2x the 20-day average.
#   3. Base: the longest window of 15-60 sessions before today whose high is <= 20% above its low
#      and <= 6 ATR tall, with closes crossing the middle of the range >= 4 times (roaming).
#   4. Prior decline: the highest high of the 80 sessions before the base is >= 20% above the base low
#      and >= 8% above the base high.
#   5. Today = first close above the base high.
# Entry = today's close | Stop = breakout candle low - 0.1 ATR (max 12%) | T1 = base high + base height
# (measured move; 2R if closer than 1R) | T2 = 2R | Decline_High shown as a further target.
# Liquidity $5 / 200k. TradingView list "Base Breakout - YYYY-MM-DD".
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
    "base_min"         : 15,      # sideways range (base) of 15-60 sessions before today; the longest valid one is used
    "base_max"         : 60,
    "base_max_range_pct": 20.0,   # base high <= 20% above base low ...
    "base_max_range_atr": 6.0,    # ... and <= 6 ATR(14) tall
    "base_mid_cross_min": 4,      # closes crossed the middle of the range at least 4 times (roaming, not a one-way drift)
    "decline_lookback" : 80,      # the high the decline started from: highest high of the 80 sessions before the base
    "min_decline_pct"  : 20.0,    # that high is >= 20% above the base low ...
    "min_decline_over_top_pct": 8.0,  # ... and >= 8% above the base high (the range sits well below it)
    "bo_body_atr"      : 0.8,     # breakout candle: green, body >= 0.8 ATR ...
    "bo_body_frac"     : 0.5,     # ... and >= 50% of its range
    "bo_min_clv"       : 0.7,     # close in the top 30% of the candle
    "bo_vol_x"         : 2.0,     # volume >= 2x the 20-day average
    "stop_buffer_atr"  : 0.1,
    "max_risk_pct"     : 12.0,
    "atr_period"       : 14,
    "min_price"        : 5.0,
    "min_avg_volume"   : 200_000,
    "tv_list_prefix"   : "Base Breakout",
    "batch_size"       : 50,
    "batch_sleep"      : 1.5,
}

STAGES = ["tickers_checked", "strong_candle", "volume", "base", "prior_decline", "breakout", "risk_ok"]
FUNNEL = {k: 0 for k in STAGES}

def analyze_stock(sym, df):
    if df is None or len(df) < CFG["min_bars"]: return None
    o, h, l, c, v = (df[k].values.astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    i = len(df) - 1
    if c[i] < CFG["min_price"] or float(np.mean(v[-20:])) < CFG["min_avg_volume"]: return None
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    atr = pd.Series(tr).rolling(CFG["atr_period"]).mean().values
    a = atr[i - 1]                                              # ATR before the breakout bar
    if not np.isfinite(a) or a <= 0: return None
    FUNNEL["tickers_checked"] += 1
    # 1. strong breakout candle today
    rng = h[i] - l[i]; body = c[i] - o[i]
    if not (body > 0 and rng > 0 and body >= CFG["bo_body_atr"] * a and body >= CFG["bo_body_frac"] * rng
            and (c[i] - l[i]) / rng >= CFG["bo_min_clv"]): return None
    FUNNEL["strong_candle"] += 1
    # 2. good volume
    vavg = float(np.mean(v[i - 20:i]))
    if not (vavg > 0 and v[i] >= CFG["bo_vol_x"] * vavg): return None
    FUNNEL["volume"] += 1
    # 3. sideways base: the longest 15-60 session window before today that is a tight, roaming range
    best = None
    for L in range(CFG["base_max"], CFG["base_min"] - 1, -1):
        s0 = i - L
        if s0 - CFG["decline_lookback"] < 0: continue
        bh = float(h[s0:i].max()); bl = float(l[s0:i].min())
        if bl <= 0 or (bh / bl - 1) * 100 > CFG["base_max_range_pct"] or (bh - bl) > CFG["base_max_range_atr"] * a: continue
        mid = (bh + bl) / 2
        side = np.sign(c[s0:i] - mid); side = side[side != 0]
        crosses = int(np.sum(side[1:] != side[:-1])) if len(side) > 1 else 0
        if crosses < CFG["base_mid_cross_min"]: continue
        best = (L, s0, bh, bl, crosses); break
    if best is None: return None
    FUNNEL["base"] += 1
    L, s0, bh, bl, crosses = best
    # 4. decline before the base
    pre = slice(s0 - CFG["decline_lookback"], s0)
    ph = float(h[pre].max()); ph_k = s0 - CFG["decline_lookback"] + int(np.argmax(h[pre]))
    if not (ph >= bl * (1 + CFG["min_decline_pct"] / 100) and ph >= bh * (1 + CFG["min_decline_over_top_pct"] / 100)): return None
    FUNNEL["prior_decline"] += 1
    # 5. today = first close above the base high (no close in the 3 sessions before today above the earlier range high)
    if not (c[i] > bh and c[i - 1] <= bh and c[i - 3:i].max() <= h[s0:i - 3].max()): return None
    FUNNEL["breakout"] += 1
    stop = float(l[i]) - CFG["stop_buffer_atr"] * a                # under the breakout candle
    entry = float(c[i]); risk = entry - stop
    if not (risk > 0 and risk / entry * 100 <= CFG["max_risk_pct"]): return None
    FUNNEL["risk_ok"] += 1
    height = bh - bl
    t1 = bh + height                                              # measured move
    if t1 < entry + risk: t1 = entry + 2 * risk
    rr = (t1 - entry) / risk
    cs = df["Close"].astype(float)
    s50 = cs.rolling(50).mean().values; s200 = cs.rolling(200).mean().values
    vx = v[i] / vavg
    base_vol = float(np.mean(v[s0:i])) / float(np.mean(v[pre]))      # volume drying up in the base vs the decline
    score = 50 + min(15, (vx - 2) * 7.5) + (10 if c[i] > s50[i] else 0) + (5 if s50[i] > s50[i - 5] else 0) \
            + (10 if L >= 30 else 5 if L >= 20 else 0) + (5 if (bh / bl - 1) * 100 <= 12 else 0) + (5 if base_vol < 0.8 else 0)
    flags = [f"{L}-session range {bl:.2f}-{bh:.2f} ({(bh / bl - 1) * 100:.1f}%, closes crossed its middle {crosses}x)",
             f"declined from {ph:.2f} ({df.index[ph_k].strftime('%Y-%m-%d')}), {(ph / bl - 1) * 100:.0f}% above the range low",
             f"breakout body {body / a:.1f} ATR, close in top {(1 - (c[i] - l[i]) / rng) * 100:.0f}% of the candle, volume {vx:.1f}x average",
             f"base volume {base_vol:.2f}x the decline's",
             f"{'above' if c[i] > s50[i] else 'below'} SMA50, {'above' if c[i] > s200[i] else 'below'} SMA200"]
    return {"Score": round(min(100, score)), "Price": round(entry, 2), "Entry_Price": round(entry, 2), "Stop_Loss": round(stop, 2),
            "Risk_%": round(risk / entry * 100, 2), "Target_1": round(t1, 2), "Reward_R": round(rr, 2), "Target_2R": round(entry + 2 * risk, 2),
            "Decline_High": round(ph, 2), "Base_High": round(bh, 2), "Base_Low": round(bl, 2), "Base_Days": L,
            "Base_Range_%": round((bh / bl - 1) * 100, 1), "Mid_Crosses": crosses, "Breakout_Vol_x": round(vx, 2),
            "Base_Vol_vs_Decline": round(base_vol, 2), "Body_ATR": round(body / a, 2),
            "Above_SMA50": "Yes" if c[i] > s50[i] else "No", "Above_SMA200": "Yes" if c[i] > s200[i] else "No",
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
GROUPS = [("Breakout volume >= 3x average", lambda r: r["Breakout_Vol_x"] >= 3), ("Breakout volume 2-3x average", lambda r: True)]
for r in results:
    r["Group"] = next(g for g, f in GROUPS if f(r))
fc = FUNNEL
print(f"\n{'=' * 65}\n  SCAN COMPLETE - {len(results)} matches from {got_daily} tickers with data")
print(f"  checked {fc['tickers_checked']} -> strong green candle {fc['strong_candle']} -> volume >= {CFG['bo_vol_x']:g}x {fc['volume']}"
      f" -> sideways base {fc['base']} -> decline before it {fc['prior_decline']} -> first close above the base {fc['breakout']} -> risk <= {CFG['max_risk_pct']:g}% {fc['risk_ok']}")
for g, _ in GROUPS:
    names = [r["Ticker"] for r in results if r["Group"] == g]
    print(f"  {g}: {len(names)}  {', '.join(names[:60])}")
print("=" * 65)

ts      = datetime.today().strftime("%Y%m%d_%H%M")
out_dir = os.environ.get("GITHUB_WORKSPACE", os.getcwd())
COLS = ["Ticker","Group","Score","Price","Entry_Price","Stop_Loss","Risk_%","Target_1","Reward_R","Target_2R","Decline_High",
        "Base_High","Base_Low","Base_Days","Base_Range_%","Mid_Crosses","Breakout_Vol_x","Base_Vol_vs_Decline","Body_ATR",
        "Above_SMA50","Above_SMA200","Signal_Date","Flags"]
df_out = pd.DataFrame(results) if results else pd.DataFrame(columns=COLS)
df_out = df_out[[c for c in COLS if c in df_out.columns]].reset_index(drop=True)
fpath = os.path.join(out_dir, f"base_breakout_{ts}.csv")
try:
    from position_sizing import add_position_size
    df_out = add_position_size(df_out)
    try: __import__("best_picks").rank_best(df_out)
    except Exception as _bp_err: print(f"  Best 10 skipped: {_bp_err}")
except Exception as _ps_err:
    print(f"  Position sizing skipped: {_ps_err}")
df_out.to_csv(fpath, index=False)
print(f"\n  CSV -> {fpath}")
tv = os.path.join(out_dir, f"tv_base_breakout_{ts}.txt")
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

EMAIL_COLS = ["Ticker","Score","Price","Stop_Loss","Risk_%","Target_1","Reward_R","Decline_High","Base_Days","Base_Range_%",
              "Breakout_Vol_x","Body_ATR","Above_SMA50"]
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
<h1 style="margin:0;color:#60a5fa;font-size:19px">Decline &rarr; Sideways Range &rarr; Volume Breakout</h1>
<p style="margin:6px 0 0;color:#94a3b8;font-size:12px">{datetime.today().strftime('%Y-%m-%d %H:%M UTC')} &middot; {len(rl)} matches
&middot; TradingView: {TV_STATUS}</p></td></tr>
<tr><td style="padding:16px 22px">{secs}
<p style="font-size:11px;color:#64748b">After a decline (prior high &gt;= {CFG['min_decline_pct']:g}% above the range low), price moved sideways for {CFG['base_min']}-{CFG['base_max']} sessions in a range &lt;= {CFG['base_max_range_pct']:g}%;
today a strong green candle (body &gt;= {CFG['bo_body_atr']:g} ATR, close in the top 30%) on &gt;= {CFG['bo_vol_x']:g}x average volume made the first close above the range.
Entry = today's close &middot; Stop = breakout candle low - {CFG['stop_buffer_atr']:g} ATR &middot; T1 = measured move (range high + range height) &middot; T2 = 2R &middot; Decline_High = further target.
Funnel: checked {FUNNEL['tickers_checked']} &rarr; strong green candle {FUNNEL['strong_candle']} &rarr; volume {FUNNEL['volume']}
&rarr; sideways base {FUNNEL['base']} &rarr; decline before it {FUNNEL['prior_decline']} &rarr; breakout {FUNNEL['breakout']} &rarr; risk ok {FUNNEL['risk_ok']}.
Full results (with Quantity for a fixed max loss) attached.</p></td></tr>
<tr><td style="background:#f8fafc;padding:10px;text-align:center;color:#94a3b8;font-size:10px">Not financial advice &middot; Auto-generated by GitHub Actions</td></tr>
</table></td></tr></table></body></html>"""
        plain = [f"Base Breakout - {datetime.today().strftime('%Y-%m-%d')}", f"{len(rl)} matches", f"TradingView: {TV_STATUS}", ""]
        for g, _ in GROUPS:
            plain.append(f"{g}: " + ", ".join(r["Ticker"] for r in rl if r["Group"] == g))
        subj = f"Decline-Range-Breakout - {len(rl)} signals - {datetime.today().strftime('%Y-%m-%d')}"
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
