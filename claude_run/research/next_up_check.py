# Follow-up to next_up_research.py: the leading rule families on the test period and the fresh sample,
# by half/year, with a simple trade (buy next open; exit on the first close above SMA5 within 5 sessions,
# else the 5th close; stop at entry - 2 ATR(14) checked on lows). Writes next_up_check.csv.
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import next_up_research as nr
be = nr.be

def features2(df, spy_c):
    F = nr.features(df, spy_c)
    o, h, l, c = (df[k] for k in ("Open", "High", "Low", "Close"))
    pc = c.shift(1); tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean(); s5 = c.rolling(5).mean(); no = o.shift(-1)
    stop = no - 2 * atr
    ret = pd.Series(np.nan, index=c.index); done = pd.Series(False, index=c.index); days = pd.Series(np.nan, index=c.index)
    for k in range(1, 6):
        hit_stop = (~done) & (l.shift(-k) <= stop)
        ret[hit_stop] = (np.minimum(stop, o.shift(-k))[hit_stop] / no[hit_stop] - 1) * 100 if k > 1 else (stop[hit_stop] / no[hit_stop] - 1) * 100
        days[hit_stop] = k; done |= hit_stop
        ex = (~done) & ((c.shift(-k) > s5.shift(-k)) | (k == 5))
        ret[ex] = (c.shift(-k)[ex] / no[ex] - 1) * 100; days[ex] = k; done |= ex
    F["trade"] = ret; F["tdays"] = days; F["year"] = c.index.year
    return F

RULES = ["rs63", "rs63 + rsi14_lt40", "rs63 + rsi2_lt5", "rs63 + rsi14_lt40 + inside", "rs63 + rsi2_lt5 + inside",
         "rs63 + rsi2_lt5 + rsi14_lt40", "rs63 + rsi14_lt40 + red", "rs63 + rsi14_lt40 + ibs_lt25", "rs63 + rsi2_lt10 + rsi14_lt40",
         "rs63 + rsi14_lt40 + atr_ge3", "rs63 + rsi14_lt40 + down3", "rs63 + rsi2_lt5 + ibs_lt25", "rsi2_lt5 + ibs_lt25",
         "rs63 + rsi14_lt40 + ibs_lt25 + s200_rising", "rs63 + rsi14_lt40 + ibs_lt25 + atr_ge3", "rs63 + rsi2_lt10 + rsi14_lt40 + atr_ge3",
         "rs63 + rsi14_lt40 + ibs_lt25 + spy_up", "rs63 + rsi14_lt40 + red + atr_ge3", "rs63 + rsi2_lt5 + rsi14_lt40 + ibs_lt25",
         "rs63 + rsi14_lt40 + inside + ibs_lt25"]

def build(seed, start):
    be.SEED = seed; be.N_TICKERS = 1000
    syms = be.universe(); data = be.download(syms + ["SPY"]); spy = data.pop("SPY")["Close"]
    rows = []
    for s, df in data.items():
        F = features2(df, spy); F = F[(F.index >= start) & F["liq"]].dropna(subset=["r1", "r3", "r5", "trade"])
        F["ticker"] = s; rows.append(F)
    A = pd.concat(rows); A["date"] = A.index; return A

def one(x):
    if len(x) == 0: return {}
    d = x.groupby("date")["r5"].mean()
    return {"n": len(x), "up1": round((x.r1 > 0).mean() * 100, 1), "up3": round((x.r3 > 0).mean() * 100, 1), "up5": round((x.r5 > 0).mean() * 100, 1),
            "avg5": round(x.r5.mean(), 2), "day_up5": round((d > 0).mean() * 100, 1), "trade_win": round((x.trade > 0).mean() * 100, 1),
            "trade_avg": round(x.trade.mean(), 2), "trade_days": round(x.tdays.mean(), 1)}

def main():
    t0 = time.time(); SPLIT = pd.Timestamp("2025-06-01")
    out = []
    for tag, seed in (("A", 42), ("B", 99)):
        A = build(seed, pd.Timestamp("2023-12-01"))
        parts = {"test": A[A.date >= SPLIT]} if tag == "A" else {"fresh": A}
        for pname, P in parts.items():
            mid = P.date.sort_values().iloc[len(P) // 2]
            base = one(P); out.append({"sample": pname, "rule": "ALL (baseline)", **base})
            for rule in RULES:
                cb = rule.split(" + "); x = P[np.logical_and.reduce([P[f].values for f in cb])]
                row = {"sample": pname, "rule": rule, **one(x)}
                row["h1_up5"] = one(x[x.date < mid]).get("up5"); row["h2_up5"] = one(x[x.date >= mid]).get("up5")
                row["h1_trade"] = one(x[x.date < mid]).get("trade_avg"); row["h2_trade"] = one(x[x.date >= mid]).get("trade_avg")
                if pname == "fresh":
                    for y in (2024, 2025, 2026): row[f"y{y}_up5"] = one(x[x.year == y]).get("up5")
                out.append(row)
        del A
    T = pd.DataFrame(out); T.to_csv("next_up_check.csv", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print(T.to_string()); print(f"done {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
