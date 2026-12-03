# Backtest GGRG variants of rebuild_4day_v1.py: which context filters to keep (research only; writes temp copies)
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_engine as be
src = open("rebuild_4day_v1.py", encoding="utf-8").read()
GATES = {   # marker line -> the gate's "if not (" to switch off
    "higher_lows": "    if not (min(l[d[1]], l[d[2]], l[d[3]]) >= l[d[0]]",
    "reclaim":     "    if not (c[i] > jma[i] and c[i] > e8[i]",
    "rsi":         "    if not (rsi[i - 15:i - 2].min()",
    "pullback":    "    if not (ph >= low4 * (1 + CFG",
    "uptrend":     "    if not (s50[i] > s200[i]",
}
VARIANTS = {
    "ggrg_v1_trend_pullback":        ["higher_lows", "reclaim", "rsi"],
    "ggrg_v2_trend_pullback_reclaim": ["higher_lows", "rsi"],
    "ggrg_v3_trend_pullback_rsi":    ["higher_lows", "reclaim"],
    "ggrg_v4_trend_only":            ["higher_lows", "reclaim", "rsi", "pullback"],
    "ggrg_v5_any_trend":             ["higher_lows", "reclaim", "rsi", "pullback", "uptrend"],
}
os.makedirs("claude_run/research/_variants", exist_ok=True)
files = []
for name, off in VARIANTS.items():
    s = src
    for g in off:
        assert s.count(GATES[g]) == 1, g
        s = s.replace(GATES[g], GATES[g].replace("if not (", "if False and not (", 1))
    p = f"claude_run/research/_variants/{name}.py"
    open(p, "w", encoding="utf-8").write(s); files.append(p)
be.N_TICKERS = 1000
be.scheduled = lambda: files
be.main(0, 1)
