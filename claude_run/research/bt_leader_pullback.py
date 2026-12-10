# One-scanner backtest of leader_pullback_v1.py - same engine, universe and rules as the 22 Nov full backtest
# (engine exits: stop, Target_1 = SMA5 at the signal, or 20 sessions; the scanner's real exit is the first
# close above SMA5 within 5 sessions, measured in next_up_check.py)
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_engine as be
_orig = be.load_scanner
def _load(path):
    ns, fn, errs, hist = _orig(path)
    if ns.get("SPY_CLOSE") is None: ns.pop("SPY_CLOSE", None)   # the scanner's placeholder; the engine then fills real SPY
    return ns, fn, errs, hist
be.load_scanner = _load
be.N_TICKERS = 1000
be.scheduled = lambda: ["leader_pullback_v1.py"]
be.main(0, 1)
