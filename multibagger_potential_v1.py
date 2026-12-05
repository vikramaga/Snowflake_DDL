# ============================================================
# NASDAQ / NYSE - Multibagger potential (growth + demand + momentum) - weekly, v1
# ============================================================
#
# From Vik (5 Dec 2026): find stocks like ALAB / SNDK with very strong potential to become multibaggers,
# based on demand, orders/contracts, earnings and other facts. Two stages:
#   Stage 1 (price data, every US stock): price >= $5, 20-day average traded value >= $10M, close > SMA50 > SMA200,
#     SMA200 rising, close within 30% of the 52-week high, 6-month return in the top 20% of all stocks
#     (relative strength). The 250 strongest go to stage 2.
#   Stage 2 (Yahoo fundamentals, analyst estimates, news) - score 0-100:
#     Growth 35   latest-quarter revenue growth vs a year ago, growth accelerating vs the quarter before,
#                 analysts' next-year revenue growth estimate
#     Earnings 20 EPS estimates raised over the last 90 days, earnings growth, gross margin >= 40% with a
#                 positive operating margin
#     Momentum 20 relative-strength percentile, distance from the 52-week high
#     Demand 15   contract / order / partnership headlines (30 days), net analyst upgrades (60 days),
#                 growth theme in the business description (AI, data center, memory, optical, power, ...)
#     Size 10     smaller companies have more room to multiply ($0.3-5B best, none above $60B)
#     Penalty     offering / dilution / lawsuit headlines -5 each
#   Gate: latest-quarter revenue growth >= 20%, or analysts' next-year revenue growth >= 25%; next-year revenue estimate
#     not below +10% (drops one-off spikes: milestone payments, cyclical peaks); market cap <= $100B.
#   List B "Fallen leaders" (added 5 Dec after the first run missed ALAB, SNDK, CRDO, CLS, LITE - all 35-70% below their
#     highs in the AI/memory pullback): stocks that at least doubled from their 1-year low to their 52-week high and are now
#     25-75% below that high. The 150 biggest prior runs get the same fundamentals check; listed only with Growth >= 20 and
#     Earnings >= 10 points. Momentum points are replaced by turn points: close > EMA21 (8), EMA21 rising (4), RSI(14) > 50 (4),
#     close > SMA50 (4). Groups: turning up (turn points >= 12) / still basing.
# Runs on the Saturday scheduled run (fundamentals change slowly) and on any manual run.
# Entry = last close | Stop = higher of close - 3 ATR(14) and SMA50 - 0.5 ATR (max 20%) | T1 = analyst mean target
# (2R if lower) | T2 = 2R. TradingView list "Multibagger Watch - YYYY-MM-DD".
# Not a prediction: it ranks stocks with the traits past multibaggers had while they were running.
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
import requests, time, warnings, io, re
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
    "history_days"     : 420,
    "min_bars"         : 220,
    "min_price"        : 5.0,
    "min_avg_volume"   : 100_000,
    "min_dollar_vol"   : 10_000_000,  # 20-day average traded value
    "max_off_high_pct" : 30.0,        # close within 30% of the 52-week high
    "min_rs_pct"       : 80.0,        # 6-month return percentile across all stocks checked
    "stage2_max"       : 250,         # strongest names that get the fundamentals check
    "time_budget_s"    : 2700,        # stop stage 2 after 45 minutes (Yahoo rate limits)
    "min_rev_growth"   : 20.0,        # gate: latest-quarter revenue growth % ...
    "min_next_yr_growth": 25.0,       # ... or analysts' next-year revenue growth %
    "max_mcap_b"       : 100.0,
    "min_next_yr_floor": 10.0,        # gate: next-year revenue estimate (when known) not below +10%
    "fallen_min_run"   : 2.0,         # list B: 52-week high >= 2x the 1-year low ...
    "fallen_off_min"   : 25.0,        # ... and the close 25-75% below that high
    "fallen_off_max"   : 75.0,
    "fallen_max"       : 150,
    "fallen_min_growth_pts": 20,
    "fallen_min_earn_pts"  : 10,
    "strong_score"     : 70,
    "show_min_score"   : 50,
    "max_risk_pct"     : 20.0,
    "atr_period"       : 14,
    "tv_list_prefix"   : "Multibagger Watch",
    "batch_size"       : 50,
    "batch_sleep"      : 1.5,
}
STAGES = ["tickers_checked", "liquid", "stage2_trend", "near_high", "rs_top", "fundamentals_read", "growth_gate", "listed",
          "fallen_pool", "fallen_read", "fallen_listed"]
FUNNEL = {k: 0 for k in STAGES}
THEMES = {
    "AI / data center": r"artificial intelligence|\bai\b|data cent|hyperscal|accelerat|gpu|inference",
    "Memory / storage": r"\bmemory\b|nand|dram|\bhbm\b|flash storage|solid.state|\bssd",
    "Semis / connectivity": r"semiconductor|interconnect|\bpcie\b|cxl|ethernet|optical|photonic|transceiver|retimer",
    "Power / electrification": r"power generation|nuclear|uranium|grid|electrical equipment|cooling|transformer|turbine",
    "Defense / space": r"defense|missile|satellite|space launch|drone|aerospace",
    "Cybersecurity / software": r"cybersecurity|zero trust|cloud security|observability",
    "Biotech / GLP-1": r"obesity|glp-1|gene therapy|oncology",
}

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


# -- Stage 1: price strength (every stock)
def stage1(sym, df):
    if df is None or len(df) < CFG["min_bars"]: return None
    h, l, c, v = (df[k].values.astype(float) for k in ("High", "Low", "Close", "Volume"))
    i = len(df) - 1
    if c[i] < CFG["min_price"] or float(np.mean(v[-20:])) < CFG["min_avg_volume"]: return None
    FUNNEL["tickers_checked"] += 1
    dv = float(np.mean(c[-20:] * v[-20:]))
    if dv < CFG["min_dollar_vol"]: return None
    FUNNEL["liquid"] += 1
    cs = pd.Series(c)
    s50 = cs.rolling(50).mean().values; s200 = cs.rolling(200).mean().values
    if not (c[i] > s50[i] > s200[i] and s200[i] > s200[i - 20]): return None
    FUNNEL["stage2_trend"] += 1
    hi52 = float(h[-252:].max())
    off = (1 - c[i] / hi52) * 100
    if off > CFG["max_off_high_pct"]: return None
    FUNNEL["near_high"] += 1
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    atr = float(pd.Series(tr).rolling(CFG["atr_period"]).mean().iloc[-1])
    r126 = c[i] / c[max(0, i - 126)] - 1; r63 = c[i] / c[i - 63] - 1
    return {"Ticker": sym, "Price": float(c[i]), "ret126": r126, "ret63": r63, "Off_High_%": off, "Dollar_Vol_M": dv / 1e6,
            "atr": atr, "sma50": float(s50[i]), "Signal_Date": df.index[i].strftime("%Y-%m-%d")}

def stage1_fallen(sym, df):
    """List B: a prior leader (doubled within the year) now 25-75% below its 52-week high."""
    if df is None or len(df) < CFG["min_bars"]: return None
    h, l, c, v = (df[k].values.astype(float) for k in ("High", "Low", "Close", "Volume"))
    i = len(df) - 1
    if c[i] < CFG["min_price"] or float(np.mean(v[-20:])) < CFG["min_avg_volume"]: return None
    dv = float(np.mean(c[-20:] * v[-20:]))
    if dv < CFG["min_dollar_vol"]: return None
    k_hi = len(h) - 252 + int(np.argmax(h[-252:])) if len(h) >= 252 else int(np.argmax(h))
    hi52 = float(h[k_hi]); lo = float(np.min(l[max(0, len(l) - 252):k_hi + 1]))
    if lo <= 0 or hi52 / lo < CFG["fallen_min_run"]: return None
    off = (1 - c[i] / hi52) * 100
    if not (CFG["fallen_off_min"] <= off <= CFG["fallen_off_max"]): return None
    cs = pd.Series(c)
    e21 = cs.ewm(span=21, adjust=False).mean().values; s50 = cs.rolling(50).mean().values
    d = cs.diff(); up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = float((100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(100).iloc[-1])
    turn = (8 if c[i] > e21[i] else 0) + (4 if e21[i] > e21[i - 5] else 0) + (4 if rsi > 50 else 0) + (4 if c[i] > s50[i] else 0)
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    atr = float(pd.Series(tr).rolling(CFG["atr_period"]).mean().iloc[-1])
    return {"Ticker": sym, "Price": float(c[i]), "ret126": c[i] / c[max(0, i - 126)] - 1, "ret63": c[i] / c[i - 63] - 1, "Off_High_%": off,
            "Dollar_Vol_M": dv / 1e6, "atr": atr, "sma50": float(min(s50[i], e21[i])), "Signal_Date": df.index[i].strftime("%Y-%m-%d"),
            "mode": "fallen", "turn_pts": turn, "run_x": hi52 / lo, "rsi": rsi, "rs_pct": 0.0}

def _num(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan

def _rev_growth(tk):
    """Latest-quarter revenue growth vs the same quarter a year ago, and the quarter before that."""
    try:
        q = tk.quarterly_income_stmt
        if q is None or q.empty or "Total Revenue" not in q.index: return np.nan, np.nan, np.nan
        rev = q.loc["Total Revenue"].dropna().sort_index()
        if len(rev) >= 6:
            g0 = (rev.iloc[-1] / rev.iloc[-5] - 1) * 100 if rev.iloc[-5] > 0 else np.nan
            g1 = (rev.iloc[-2] / rev.iloc[-6] - 1) * 100 if rev.iloc[-6] > 0 else np.nan
        elif len(rev) >= 5:
            g0 = (rev.iloc[-1] / rev.iloc[-5] - 1) * 100 if rev.iloc[-5] > 0 else np.nan; g1 = np.nan
        else:
            g0 = g1 = np.nan
        seq = (rev.iloc[-1] / rev.iloc[-2] - 1) * 100 if len(rev) >= 2 and rev.iloc[-2] > 0 else np.nan
        return g0, g1, seq
    except Exception:
        return np.nan, np.nan, np.nan

def _estimates(tk):
    """Analysts' revenue growth estimates (this year, next year) and EPS revision over 90 days (%)."""
    cy = ny = rev90 = np.nan
    try:
        re_ = tk.revenue_estimate
        if re_ is not None and len(re_) and "growth" in re_.columns:
            if "0y" in re_.index: cy = _num(re_.loc["0y", "growth"]) * 100
            if "+1y" in re_.index: ny = _num(re_.loc["+1y", "growth"]) * 100
    except Exception:
        pass
    try:
        et = tk.eps_trend
        if et is not None and len(et) and "current" in et.columns and "90daysAgo" in et.columns:
            row = "+1y" if "+1y" in et.index else "0y"
            cur, old = _num(et.loc[row, "current"]), _num(et.loc[row, "90daysAgo"])
            if np.isfinite(cur) and np.isfinite(old) and old != 0:
                rev90 = (cur - old) / abs(old) * 100
    except Exception:
        pass
    return cy, ny, rev90

def _demand(tk, sym, name):
    """Contract/order headlines, net upgrades, negative headlines (helpers from best_picks.py)."""
    contract, neg, heads, net_up = 0, 0, [], 0
    try:
        import best_picks as bp
        nk = bp._name_key(name)
        for when, title, tags in bp._news_items(tk):
            if not bp._about(sym, nk, title, tags): continue
            low = title.lower()
            if re.search(r"\b(offering|dilution|lawsuit|probe|investigation|fraud|bankruptcy|default|delist)", low):
                neg += 1; continue
            if re.search(bp.CONTRACT_WORDS, low):
                contract += 1
                if len(heads) < 2: heads.append(title[:110])
    except Exception:
        pass
    try:
        ud = tk.upgrades_downgrades
        if ud is not None and len(ud):
            idx = pd.to_datetime(ud.index)
            idx = idx.tz_localize(None) if getattr(idx, "tz", None) is not None else idx
            act = ud[idx >= pd.Timestamp.now() - pd.Timedelta(days=60)]["Action"].astype(str).str.lower()
            net_up = int((act == "up").sum() - (act == "down").sum())
    except Exception:
        pass
    return contract, neg, heads, net_up

def score_fundamentals(s1, f):
    """Score 0-100 from stage-1 data and the fundamentals dict f. Returns (score, parts, notes, passes_gate)."""
    notes = []
    g0, g1, ny = f.get("rev_g0", np.nan), f.get("rev_g1", np.nan), f.get("next_yr_g", np.nan)
    mcap_b = f.get("mcap_b", np.nan)
    gate = ((np.isfinite(g0) and g0 >= CFG["min_rev_growth"]) or (np.isfinite(ny) and ny >= CFG["min_next_yr_growth"])) \
           and not (np.isfinite(ny) and ny < CFG["min_next_yr_floor"]) \
           and not (np.isfinite(mcap_b) and mcap_b > CFG["max_mcap_b"])
    # growth 35
    gr = 0
    if np.isfinite(g0): gr += 20 if g0 >= 50 else 15 if g0 >= 30 else 10 if g0 >= 20 else 5 if g0 >= 10 else 0
    if np.isfinite(g0) and np.isfinite(g1) and g0 > g1 + 2: gr += 8; notes.append(f"revenue growth accelerating ({g1:.0f}% -> {g0:.0f}%)")
    elif np.isfinite(g0): notes.append(f"revenue +{g0:.0f}% y/y")
    if np.isfinite(ny): gr += 7 if ny >= 30 else 5 if ny >= 20 else 2 if ny >= 10 else 0
    if np.isfinite(ny) and ny >= 20: notes.append(f"analysts see next-year revenue +{ny:.0f}%")
    # earnings 20
    ea = 0; r90 = f.get("eps_rev90", np.nan); eg = f.get("earn_g", np.nan)
    if np.isfinite(r90): ea += 10 if r90 >= 10 else 6 if r90 > 0 else 0
    if np.isfinite(r90) and r90 > 0: notes.append(f"EPS estimates raised {r90:.0f}% in 90 days")
    if np.isfinite(eg): ea += 6 if eg >= 50 else 4 if eg >= 20 else 0
    gm, om = f.get("gross_m", np.nan), f.get("op_m", np.nan)
    if np.isfinite(gm) and gm >= 40 and np.isfinite(om) and om > 0: ea += 4; notes.append(f"gross margin {gm:.0f}%, profitable")
    # momentum 20
    rs = s1.get("rs_pct", 0); off = s1["Off_High_%"]
    mo = (12 if rs >= 95 else 9 if rs >= 90 else 6 if rs >= 80 else 0) + (8 if off <= 10 else 5 if off <= 20 else 2)
    if s1.get("mode") == "fallen":
        mo = s1.get("turn_pts", 0)
        notes.append(f"{s1['run_x']:.1f}x run to the 52w high, now {off:.0f}% below it" + (", turning up" if mo >= 12 else ""))
    # demand 15
    de = min(8, 4 * f.get("contracts", 0)) + min(4, 2 * max(0, f.get("net_up", 0))) + (3 if f.get("themes") else 0)
    if f.get("contracts"): notes.append(f"{f['contracts']} contract/order headline(s) in 30 days")
    if f.get("net_up", 0) > 0: notes.append(f"{f['net_up']} net analyst upgrade(s)")
    de = min(15, de)
    # size 10
    sz = 0
    if np.isfinite(mcap_b): sz = 10 if 0.3 <= mcap_b <= 5 else 7 if mcap_b <= 20 else 4 if mcap_b <= 60 else 0
    pen = 5 * f.get("neg", 0)
    if pen: notes.append(f"{f['neg']} offering/lawsuit-type headline(s)")
    score = max(0, min(100, gr + ea + mo + de + sz - pen))
    return round(score), {"Growth": gr, "Earnings": ea, "Momentum": mo, "Demand": de, "Size": sz, "Penalty": -pen}, notes, gate

def stage2(s1):
    tk = yf.Ticker(s1["Ticker"])
    import best_picks as bp
    info = bp._get_info(tk)
    f = {"mcap_b": _num(info.get("marketCap")) / 1e9, "earn_g": _num(info.get("earningsGrowth")) * 100,
         "gross_m": _num(info.get("grossMargins")) * 100, "op_m": _num(info.get("operatingMargins")) * 100}
    g0, g1, seq = _rev_growth(tk)
    if not np.isfinite(g0): g0 = _num(info.get("revenueGrowth")) * 100
    f.update({"rev_g0": g0, "rev_g1": g1, "rev_seq": seq})
    cy, ny, r90 = _estimates(tk)
    f.update({"this_yr_g": cy, "next_yr_g": ny, "eps_rev90": r90})
    name = info.get("shortName") or info.get("longName") or s1["Ticker"]
    text = " ".join(str(info.get(k) or "") for k in ("industry", "sector", "longBusinessSummary")).lower()
    f["themes"] = [t for t, rx in THEMES.items() if re.search(rx, text)]
    contracts, neg, heads, net_up = _demand(tk, s1["Ticker"], name)
    f.update({"contracts": contracts, "neg": neg, "heads": heads, "net_up": net_up})
    f.update({"name": name, "industry": info.get("industry") or "", "target": _num(info.get("targetMeanPrice")),
              "rec": _num(info.get("recommendationMean")), "n_analysts": _num(info.get("numberOfAnalystOpinions"))})
    return f

def build_row(s1, f, score, parts, notes):
    entry = s1["Price"]; a = s1["atr"]
    stop = entry - 3 * a
    if s1["sma50"] - 0.5 * a < entry: stop = max(stop, s1["sma50"] - 0.5 * a)
    stop = max(stop, entry * (1 - CFG["max_risk_pct"] / 100))
    risk = max(entry - stop, 0.01)
    tgt = f.get("target", np.nan)
    t1 = tgt if np.isfinite(tgt) and tgt >= entry + risk else entry + 2 * risk
    r = lambda x, n=1: round(x, n) if np.isfinite(x) else None
    return {"Ticker": s1["Ticker"], "Score": score, "Price": round(entry, 2), "Entry_Price": round(entry, 2), "Stop_Loss": round(stop, 2),
            "Risk_%": round(risk / entry * 100, 2), "Target_1": round(t1, 2), "Reward_R": round((t1 - entry) / risk, 2),
            "Target_2R": round(entry + 2 * risk, 2), "Name": f.get("name", ""), "Industry": f.get("industry", ""),
            "Themes": ", ".join(f.get("themes", [])), "Mcap_B": r(f.get("mcap_b", np.nan), 2),
            "Rev_Growth_%": r(f.get("rev_g0", np.nan)), "Prev_Q_Rev_Growth_%": r(f.get("rev_g1", np.nan)),
            "Next_Yr_Rev_Est_%": r(f.get("next_yr_g", np.nan)), "EPS_Est_Rev_90d_%": r(f.get("eps_rev90", np.nan)),
            "Earnings_Growth_%": r(f.get("earn_g", np.nan)), "Gross_Margin_%": r(f.get("gross_m", np.nan)),
            "Op_Margin_%": r(f.get("op_m", np.nan)), "Contract_News": f.get("contracts", 0), "Net_Upgrades": f.get("net_up", 0),
            "Analyst_Target": r(tgt, 2), "Analyst_Upside_%": r((tgt / entry - 1) * 100 if np.isfinite(tgt) else np.nan),
            "RS_Pct": round(s1.get("rs_pct", 0)), "Ret_6m_%": round(s1["ret126"] * 100, 1), "Off_High_%": round(s1["Off_High_%"], 1),
            "Dollar_Vol_M": round(s1["Dollar_Vol_M"], 1), "Growth_Pts": parts["Growth"], "Earnings_Pts": parts["Earnings"],
            "Momentum_Pts": parts["Momentum"], "Demand_Pts": parts["Demand"], "Size_Pts": parts["Size"],
            "List": "B Fallen leader" if s1.get("mode") == "fallen" else "A Leader",
            "Turn_Pts": s1.get("turn_pts"), "Prior_Run_x": round(s1["run_x"], 2) if s1.get("run_x") else None,
            "Signal_Date": s1["Signal_Date"], "Headline": " | ".join(f.get("heads", [])), "Flags": " | ".join(notes)}

# -- Main scan
from zoneinfo import ZoneInfo
_now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
_event = os.environ.get("GITHUB_EVENT_NAME", "")
RUN_TODAY = _now_ist.weekday() == 5 or _event not in ("schedule",) or os.environ.get("MULTIBAGGER_FORCE") == "1"
if not RUN_TODAY:
    print(f"Multibagger scanner runs on Saturdays (and manual runs); today is {_now_ist:%A} - skipped.")
    sys.exit(0)

print("=" * 65)
print(f"  STEP 3  STAGE 1 - PRICE STRENGTH ON {len(TICKERS)} TICKERS")
print("=" * 65)
s1_rows, daily_map = [], {}
for k in tqdm(range(0, len(TICKERS), CFG["batch_size"]), desc="Daily fetch", unit="batch"):
    daily_map.update(download_daily(TICKERS[k:k + CFG["batch_size"]], CFG["history_days"]))
    time.sleep(CFG["batch_sleep"])
all_ret, fallen = [], []
for sym, df in daily_map.items():
    try:
        fb = stage1_fallen(sym, df)
        if fb: fallen.append(fb)
        r = stage1(sym, df)
        if df is not None and len(df) > 130:
            cc = df["Close"].values.astype(float); all_ret.append(cc[-1] / cc[-127] - 1)
        if r: s1_rows.append(r)
    except Exception:
        pass
all_ret = np.array(all_ret)
for r in s1_rows:
    r["rs_pct"] = float(((all_ret < r["ret126"]).mean() + 0.5 * (all_ret == r["ret126"]).mean()) * 100) if len(all_ret) else 0.0
s1_rows = [r for r in s1_rows if r["rs_pct"] >= CFG["min_rs_pct"]]
FUNNEL["rs_top"] = len(s1_rows)
s1_rows.sort(key=lambda r: -r["ret126"])
s1_rows = s1_rows[:CFG["stage2_max"]]
_lead = {r["Ticker"] for r in s1_rows}
fallen = [r for r in fallen if r["Ticker"] not in _lead]
FUNNEL["fallen_pool"] = len(fallen)
fallen.sort(key=lambda r: -r["run_x"])
fallen = fallen[:CFG["fallen_max"]]
print(f"  Stage 1: {len(daily_map)} with data -> {len(s1_rows)} leaders + {len(fallen)} fallen leaders go to stage 2")

print("=" * 65)
print("  STEP 4  STAGE 2 - FUNDAMENTALS, ESTIMATES, NEWS")
print("=" * 65)
results, t0 = [], time.time()
for s1 in tqdm(s1_rows + fallen, desc="Fundamentals", unit="stk"):
    if time.time() - t0 > CFG["time_budget_s"]:
        print(f"  time budget reached after {FUNNEL['fundamentals_read'] + FUNNEL['fallen_read']} stocks"); break
    fb = s1.get("mode") == "fallen"
    try:
        f = stage2(s1)
    except Exception as e:
        if FUNNEL["fundamentals_read"] < 3: print(f"  {s1['Ticker']}: fundamentals failed ({type(e).__name__}: {e})")
        continue
    score, parts, notes, gate = score_fundamentals(s1, f)
    if fb:
        FUNNEL["fallen_read"] += 1
        if not (gate and parts["Growth"] >= CFG["fallen_min_growth_pts"] and parts["Earnings"] >= CFG["fallen_min_earn_pts"]): continue
        FUNNEL["fallen_listed"] += 1
        results.append(build_row(s1, f, score, parts, notes)); time.sleep(0.3); continue
    FUNNEL["fundamentals_read"] += 1
    if not gate: continue
    FUNNEL["growth_gate"] += 1
    if score < CFG["show_min_score"]: continue
    FUNNEL["listed"] += 1
    results.append(build_row(s1, f, score, parts, notes))
    time.sleep(0.3)

results.sort(key=lambda x: -x["Score"])
GROUPS = [(f"A. Leaders - strong potential (score >= {CFG['strong_score']})", lambda r: r["List"] == "A Leader" and r["Score"] >= CFG["strong_score"]),
          (f"A. Leaders - watch (score {CFG['show_min_score']}-{CFG['strong_score'] - 1})", lambda r: r["List"] == "A Leader"),
          ("B. Fallen leaders, strong fundamentals - turning up", lambda r: (r.get("Turn_Pts") or 0) >= 12),
          ("B. Fallen leaders, strong fundamentals - still basing", lambda r: True)]
for r in results:
    r["Group"] = next(g for g, fn in GROUPS if fn(r))
fc = FUNNEL
got_daily = len(daily_map)
print(f"\n{'=' * 65}\n  SCAN COMPLETE - {len(results)} candidates from {got_daily} tickers with data")
print(f"  checked {fc['tickers_checked']} -> liquid {fc['liquid']} -> SMA50 > SMA200 uptrend {fc['stage2_trend']} -> near 52w high {fc['near_high']}"
      f" -> top-20% RS {fc['rs_top']} -> fundamentals read {fc['fundamentals_read']} -> growth gate {fc['growth_gate']} -> score >= {CFG['show_min_score']} {fc['listed']}")
print(f"  fallen leaders: pool {fc['fallen_pool']} -> fundamentals read {fc['fallen_read']} -> strong growth + earnings {fc['fallen_listed']}")
for g, _ in GROUPS:
    names = [r["Ticker"] for r in results if r["Group"] == g]
    print(f"  {g}: {len(names)}  {', '.join(names[:60])}")
print("=" * 65)

ts      = datetime.today().strftime("%Y%m%d_%H%M")
out_dir = os.environ.get("GITHUB_WORKSPACE", os.getcwd())
COLS = ["Ticker","Group","List","Score","Turn_Pts","Prior_Run_x","Name","Industry","Themes","Price","Entry_Price","Stop_Loss","Risk_%","Target_1","Reward_R","Target_2R",
        "Mcap_B","Rev_Growth_%","Prev_Q_Rev_Growth_%","Next_Yr_Rev_Est_%","EPS_Est_Rev_90d_%","Earnings_Growth_%","Gross_Margin_%",
        "Op_Margin_%","Contract_News","Net_Upgrades","Analyst_Target","Analyst_Upside_%","RS_Pct","Ret_6m_%","Off_High_%","Dollar_Vol_M",
        "Growth_Pts","Earnings_Pts","Momentum_Pts","Demand_Pts","Size_Pts","Signal_Date","Headline","Flags"]
df_out = pd.DataFrame(results) if results else pd.DataFrame(columns=COLS)
df_out = df_out[[c for c in COLS if c in df_out.columns]].reset_index(drop=True)
fpath = os.path.join(out_dir, f"multibagger_{ts}.csv")
try:
    from position_sizing import add_position_size
    df_out = add_position_size(df_out)
except Exception as _ps_err:
    print(f"  Position sizing skipped: {_ps_err}")
df_out.to_csv(fpath, index=False)
print(f"\n  CSV -> {fpath}")
tv = os.path.join(out_dir, f"tv_multibagger_{ts}.txt")
with open(tv, "w") as fh:
    for g, _ in GROUPS:
        names = [r["Ticker"] for r in results if r["Group"] == g]
        if names: fh.write(f"###{g}\n"); fh.writelines(f"NASDAQ:{s}\n" for s in names)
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

EMAIL_COLS = ["Ticker","Score","Name","Themes","Price","Mcap_B","Turn_Pts","Rev_Growth_%","Prev_Q_Rev_Growth_%","Next_Yr_Rev_Est_%","EPS_Est_Rev_90d_%",
              "Gross_Margin_%","Contract_News","Analyst_Upside_%","RS_Pct","Off_High_%","Stop_Loss"]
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
            secs += _table(rows[:60]) if rows else '<p style="color:#94a3b8;font-size:12px">none</p>'
        html = f"""<!DOCTYPE html><html><body style="margin:0;background:#f1f5f9;font-family:'Segoe UI',Arial,sans-serif">
<table width="100%" cellpadding="0" cellspacing="0"><tr><td align="center" style="padding:20px 10px">
<table width="100%" style="max-width:960px;background:#fff;border-radius:12px;overflow:hidden">
<tr><td style="background:linear-gradient(135deg,#0f172a,#1e3a5f);padding:20px 26px">
<h1 style="margin:0;color:#60a5fa;font-size:19px">Multibagger Potential &mdash; growth &middot; demand &middot; momentum</h1>
<p style="margin:6px 0 0;color:#94a3b8;font-size:12px">{datetime.today().strftime('%Y-%m-%d %H:%M UTC')} &middot; {len(rl)} matches
&middot; TradingView: {TV_STATUS}</p></td></tr>
<tr><td style="padding:16px 22px">{secs}
<p style="font-size:11px;color:#64748b">Stage 1: liquid (&gt;= $10M/day), close &gt; SMA50 &gt; SMA200 with SMA200 rising, within 30% of the 52-week high, 6-month return in the top 20% of all stocks.
Stage 2 score: Growth 35 (revenue growth, acceleration, next-year estimate) + Earnings 20 (EPS estimates raised, earnings growth, margins)
+ Momentum 20 + Demand 15 (contract/order headlines, upgrades, growth theme) + Size 10 (smaller = more room). Gate: revenue growth &gt;= 20% or next-year estimate &gt;= 25%.
List B (fallen leaders): doubled within the year, now 25-75% below the high, still strong growth and earnings estimates; turn points = above EMA21, EMA21 rising, RSI &gt; 50, above SMA50.
Next-year revenue estimate must be &gt;= +10% (drops one-off spikes). Stop = higher of close - 3 ATR and SMA50 (or EMA21) - 0.5 ATR (max 20%) &middot; T1 = analyst mean target.
Ranks traits past multibaggers had; it does not predict which will become one.
Funnel: checked {FUNNEL['tickers_checked']} &rarr; liquid {FUNNEL['liquid']} &rarr; uptrend {FUNNEL['stage2_trend']} &rarr; near high {FUNNEL['near_high']}
&rarr; top-20% RS {FUNNEL['rs_top']} &rarr; fundamentals read {FUNNEL['fundamentals_read']} &rarr; growth gate {FUNNEL['growth_gate']} &rarr; listed {FUNNEL['listed']}.
Fallen leaders: pool {FUNNEL['fallen_pool']} &rarr; read {FUNNEL['fallen_read']} &rarr; listed {FUNNEL['fallen_listed']}.
Full results (with Quantity for a fixed max loss) attached.</p></td></tr>
<tr><td style="background:#f8fafc;padding:10px;text-align:center;color:#94a3b8;font-size:10px">Not financial advice &middot; Auto-generated by GitHub Actions</td></tr>
</table></td></tr></table></body></html>"""
        plain = [f"Multibagger Watch - {datetime.today().strftime('%Y-%m-%d')}", f"{len(rl)} matches", f"TradingView: {TV_STATUS}", ""]
        for g, _ in GROUPS:
            plain.append(f"{g}: " + ", ".join(r["Ticker"] for r in rl if r["Group"] == g))
        subj = f"Multibagger Potential (weekly) - {len(rl)} candidates - {datetime.today().strftime('%Y-%m-%d')}"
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
            srv.sendmail(gu, eto, msg.as_string())
        print(f"[Email] Sent to {', '.join(eto)} - {subj}")
    except Exception as e:
        print(f"[Email] {type(e).__name__}: {e}")

_send_email(results, fpath)
