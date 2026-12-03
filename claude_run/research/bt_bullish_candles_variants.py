# Backtest each pattern of bullish_candles_v1.py on its own (research only; writes temp copies)
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_engine as be
src = open("bullish_candles_v1.py", encoding="utf-8").read()
APP = {"pin": '        out.append(("Bullish pin bar", i))\n',
       "eng": '        out.append(("Bullish engulfing", i - 1))\n',
       "star": '        out.append(("Morning doji star", i - 2))\n'}
os.makedirs("claude_run/research/_variants", exist_ok=True)
files = []
for keep in APP:
    s = src
    for k, line in APP.items():
        if k != keep:
            assert s.count(line) == 1, k; s = s.replace(line, line.replace("out.append(", "pass  # out.append("))
    p = f"claude_run/research/_variants/bc_only_{keep}.py"
    open(p, "w", encoding="utf-8").write(s); files.append(p)
be.N_TICKERS = 1000
be.scheduled = lambda: files
be.main(0, 1)
