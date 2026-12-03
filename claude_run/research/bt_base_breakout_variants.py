# Backtest variants of base_breakout_after_decline_v1.py (research only; writes temp copies)
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_engine as be
src = open("base_breakout_after_decline_v1.py", encoding="utf-8").read()
STOP = "    stop = float(l[i]) - CFG[\"stop_buffer_atr\"] * a                # under the breakout candle\n"
RISK = "    \"max_risk_pct\"     : 12.0,"
GATE = "    FUNNEL[\"risk_ok\"] += 1\n"
VOL = "    \"bo_vol_x\"         : 2.0,"
VARIANTS = {
    "bb_v1_stop_mid":   [(STOP, "    stop = (bh + bl) / 2 - CFG[\"stop_buffer_atr\"] * a\n"), (RISK, "    \"max_risk_pct\"     : 15.0,")],
    "bb_v2_stop_low":   [(STOP, "    stop = bl - CFG[\"stop_buffer_atr\"] * a\n"), (RISK, "    \"max_risk_pct\"     : 25.0,")],
    "bb_v3_above_sma50": [(GATE, GATE + "    _s50 = df[\"Close\"].astype(float).rolling(50).mean().values\n    if not c[i] > _s50[i]: return None\n")],
    "bb_v4_vol3":       [(VOL, "    \"bo_vol_x\"         : 3.0,")],
    "bb_v5_stop_low_sma50": [(STOP, "    stop = bl - CFG[\"stop_buffer_atr\"] * a\n"), (RISK, "    \"max_risk_pct\"     : 25.0,"),
                         (GATE, GATE + "    _s50 = df[\"Close\"].astype(float).rolling(50).mean().values\n    if not c[i] > _s50[i]: return None\n")],
}
os.makedirs("claude_run/research/_variants", exist_ok=True)
files = []
for name, reps in VARIANTS.items():
    s = src
    for a, b in reps:
        assert s.count(a) == 1, (name, a[:40]); s = s.replace(a, b)
    p = f"claude_run/research/_variants/{name}.py"
    open(p, "w", encoding="utf-8").write(s); files.append(p)
be.N_TICKERS = 1000
be.scheduled = lambda: files
be.main(0, 1)
