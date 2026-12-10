# Research: which daily setups are most often UP 1, 3 and 5 sessions later (entry at the next open).
# Rules picked on sample A (seed 42) train period, checked on A's test period (both halves) and on
# a fresh sample B (seed 99) never used for picking. Writes next_up_rules.csv, next_up_top.csv.
import os, sys, itertools, random, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import backtest_engine as be

def rsi(c, n):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def features(df, spy_c):
    o, h, l, c, v = (df[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean(); atrp = atr / c * 100
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean(); e21 = c.ewm(span=21, adjust=False).mean()
    sp = spy_c.reindex(c.index).ffill()
    rng = (h - l).replace(0, np.nan); ibs = (c - l) / rng
    r2 = rsi(c, 2); r14 = rsi(c, 14)
    av20 = v.rolling(20).mean().shift(1)
    F = pd.DataFrame(index=c.index)
    F["liq"] = (c >= 5) & (av20 >= 200_000)
    F["uptrend"] = (c > s200) & (s50 > s200)
    F["above200"] = c > s200
    F["s200_rising"] = s200 > s200.shift(20)
    F["rs63"] = (c / c.shift(63)) > (sp / sp.shift(63))
    F["rsi2_lt10"] = r2 < 10
    F["rsi2_lt5"] = r2 < 5
    F["rsi14_lt40"] = r14 < 40
    F["ibs_lt25"] = ibs < 0.25
    F["down3"] = (c < c.shift(1)) & (c.shift(1) < c.shift(2)) & (c.shift(2) < c.shift(3))
    F["atr_lt25"] = atrp < 2.5
    F["atr_ge3"] = atrp >= 3
    F["inside"] = (h < h.shift(1)) & (l > l.shift(1))
    F["at_e21"] = l <= e21
    F["near_s50"] = (c >= s50 * 0.98) & (c <= s50 * 1.04)
    F["vol_dry"] = v < av20
    F["red"] = c < o
    F["not_ext"] = c <= s50 * 1.10
    F["spy_up"] = (sp > sp.rolling(50).mean())
    # outcomes: buy next open, close k sessions after the signal (k = 1, 3, 5); also next-open to 5-day high
    no = o.shift(-1)
    for k in (1, 3, 5):
        F[f"r{k}"] = (c.shift(-k) / no - 1) * 100
    F["mfe5"] = (h.shift(-1).rolling(5).max().shift(-4) / no - 1) * 100
    return F

FEATS = ["uptrend", "above200", "s200_rising", "rs63", "rsi2_lt10", "rsi2_lt5", "rsi14_lt40", "ibs_lt25", "down3",
         "atr_lt25", "atr_ge3", "inside", "at_e21", "near_s50", "vol_dry", "red", "not_ext", "spy_up"]

def build(seed, start):
    be.SEED = seed; be.N_TICKERS = 1000
    syms = be.universe(); data = be.download(syms + ["SPY"]); spy = data.pop("SPY")["Close"]
    rows = []
    for s, df in data.items():
        F = features(df, spy); F = F[(F.index >= start) & F["liq"]].dropna(subset=["r1", "r3", "r5"])
        F["ticker"] = s; rows.append(F)
    A = pd.concat(rows); A["date"] = A.index
    print(f"seed {seed}: {len(data)} stocks, {len(A)} stock-days"); return A

def stats(x):
    d = x.groupby("date")["r5"].mean()
    return {"n": len(x), "dates": x["date"].nunique(),
            "up1": round((x.r1 > 0).mean() * 100, 1), "up3": round((x.r3 > 0).mean() * 100, 1), "up5": round((x.r5 > 0).mean() * 100, 1),
            "avg1": round(x.r1.mean(), 2), "avg3": round(x.r3.mean(), 2), "avg5": round(x.r5.mean(), 2), "med5": round(x.r5.median(), 2),
            "mfe5_ge2": round((x.mfe5 >= 2).mean() * 100, 1), "t5": round(d.mean() / d.std() * np.sqrt(len(d)), 2) if len(d) > 2 else 0}

def main():
    t0 = time.time()
    START, SPLIT = pd.Timestamp("2023-12-01"), pd.Timestamp("2025-06-01")
    A = build(42, START)
    tr, te = A[A.date < SPLIT], A[A.date >= SPLIT]
    mid = te.date.sort_values().iloc[len(te) // 2]
    base_tr, base_te = stats(tr), stats(te)
    print("baseline train", base_tr); print("baseline test", base_te)
    combos = [c for k in (1, 2, 3) for c in itertools.combinations(FEATS, k)]
    out = []
    for cb in combos:
        if ("rsi2_lt5" in cb and "rsi2_lt10" in cb) or ("atr_lt25" in cb and "atr_ge3" in cb) or ("uptrend" in cb and "above200" in cb): continue
        m_tr = np.logical_and.reduce([tr[f].values for f in cb]); x = tr[m_tr]
        if len(x) < 300 or x.date.nunique() < 60: continue
        s = stats(x); s["rule"] = " + ".join(cb)
        out.append(s)
    R = pd.DataFrame(out).sort_values("up5", ascending=False)
    R["edge5"] = R.up5 - base_tr["up5"]
    print(f"{len(R)} rules with >= 300 train signals")
    top = R[(R.avg5 > 0) & (R.t5 >= 2)].head(40)
    rows = []
    for _, r in top.iterrows():
        cb = r.rule.split(" + ")
        m = np.logical_and.reduce([te[f].values for f in cb]); x = te[m]
        if len(x) < 100: continue
        s_te = stats(x); h1 = x[x.date < mid]; h2 = x[x.date >= mid]
        rows.append({"rule": r.rule, "train_n": r.n, "train_up5": r.up5, "train_avg5": r.avg5,
                     **{f"test_{k}": v for k, v in s_te.items()},
                     "test_h1_up5": round((h1.r5 > 0).mean() * 100, 1), "test_h2_up5": round((h2.r5 > 0).mean() * 100, 1),
                     "test_h1_avg5": round(h1.r5.mean(), 2), "test_h2_avg5": round(h2.r5.mean(), 2)})
    T = pd.DataFrame(rows)
    T = T[(T.test_h1_avg5 > 0) & (T.test_h2_avg5 > 0)].sort_values("test_up5", ascending=False)
    del A, tr
    B = build(99, START); base_B = stats(B); print("baseline fresh", base_B)
    fres = []
    for _, r in T.iterrows():
        cb = r.rule.split(" + "); m = np.logical_and.reduce([B[f].values for f in cb]); x = B[m]
        s = stats(x); fres.append({f"fresh_{k}": v for k, v in s.items()})
    T = pd.concat([T.reset_index(drop=True), pd.DataFrame(fres)], axis=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\nBASELINES  train", base_tr, "\n           test ", base_te, "\n           fresh", base_B)
    cols = ["rule", "train_n", "train_up5", "test_n", "test_up1", "test_up3", "test_up5", "test_avg5", "test_h1_up5", "test_h2_up5",
            "fresh_n", "fresh_up1", "fresh_up3", "fresh_up5", "fresh_avg1", "fresh_avg5", "fresh_t5", "fresh_mfe5_ge2"]
    print(T[cols].head(25).to_string())
    R.to_csv("next_up_rules.csv", index=False); T.to_csv("next_up_top.csv", index=False)
    print(f"done {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
