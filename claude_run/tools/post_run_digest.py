# Runs the end-of-day emails for the newest results run, the same way the RSI Digest workflow
# does after a scheduled run: rsi_amount_filter.py --email, which then runs best10_digest.py
# (Best 10 email + "Best 10 - YYYY-MM-DD" TradingView list) and chart_review.py --email.
# Use it via claude_run/run.txt after a manual re-run of the schedule (e.g. when GitHub skips
# the 06:00 IST scheduled run). Optional env RESULTS_RUN=<run_id>.
import os, subprocess, sys

subprocess.call([sys.executable, "-m", "pip", "install", "-q", "yfinance", "pandas", "numpy", "requests", "matplotlib", "lxml"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
here = os.path.dirname(os.path.abspath(__file__))
sys.exit(subprocess.call([sys.executable, os.path.join(here, "rsi_amount_filter.py"), "--email"]))
