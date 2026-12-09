# Variants of st_flat_support_v1.py (research only; writes temp copies)
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_engine as be
src = open("st_flat_support_v1.py", encoding="utf-8").read()
STOP = ('"stop_buffer_atr"  : 0.1,', '"stop_buffer_atr"  : 1.0,')
STACK = ('    s50 = cs.rolling(50).mean().values; s200 = cs.rolling(200).mean().values\n',
         '    s50 = cs.rolling(50).mean().values; s200 = cs.rolling(200).mean().values\n    if not (c[i] > s50[i] > s200[i]): return None\n')
PIERCE = ('    pierced = l[i] < line[i]\n', '    pierced = l[i] < line[i]\n    if not pierced: return None\n')
FLAT5 = ('"flat_bars"        : 3,', '"flat_bars"        : 5,')
VARS = {"stop1atr": [STOP], "stack": [STACK], "pierced": [PIERCE], "flat5": [FLAT5],
        "stop1atr_stack": [STOP, STACK], "stop1atr_pierced": [STOP, PIERCE]}
os.makedirs("claude_run/research/_variants", exist_ok=True)
files = []
for name, reps in VARS.items():
    s = src
    for a, b in reps:
        assert s.count(a) == 1, (name, a); s = s.replace(a, b)
    p = f"claude_run/research/_variants/stfs_{name}.py"
    open(p, "w", encoding="utf-8").write(s); files.append(p)
be.N_TICKERS = 1000
be.scheduled = lambda: files
be.main(0, 1)
