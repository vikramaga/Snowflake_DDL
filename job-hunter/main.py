"""Daily Databricks Lead/Manager job hunt: fetch -> filter/score -> notes -> email digest.

Usage:
    python main.py                 # full run (fetch from APIs, email digest)
    python main.py --dry-run       # don't email or update seen_jobs.json; writes output/digest.html
    python main.py --fixture tests/sample_jobs.json --dry-run   # offline test
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path

import yaml

from jobhunt import digest, notes, scoring, sources

ROOT = Path(__file__).parent
SEEN = ROOT / "data" / "seen_jobs.json"
LOG_CSV = ROOT / "data" / "jobs_log.csv"
OUT = ROOT / "output"


def load_seen():
    if SEEN.exists():
        data = json.loads(SEEN.read_text())
        # keep 60 days of history so reposts eventually resurface
        cutoff = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
        return {k: v for k, v in data.items() if v >= cutoff}
    return {}


def load_fixture(path):
    jobs = json.loads(Path(path).read_text())
    now = datetime.now(timezone.utc)
    for j in jobs:
        if "posted_days_ago" in j:
            j["posted"] = now - timedelta(days=j.pop("posted_days_ago"))
        else:
            j["posted"] = sources._parse_dt(j.get("posted"))
        j.setdefault("id", sources._job_id(j["company"], j["title"], j["location"]))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fixture")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    seen = load_seen()

    raw = load_fixture(args.fixture) if args.fixture else sources.fetch_all(cfg)
    ranked, stats = scoring.rank(raw, cfg, set(seen))
    top = ranked[: cfg["digest"]["top_n"]]
    notes.add_notes(top, cfg)
    logging.info("Funnel: %s", stats)

    subject, body = digest.render(top, stats, cfg)
    OUT.mkdir(exist_ok=True)
    (OUT / "digest.html").write_text(body, encoding="utf-8")

    if args.dry_run:
        logging.info("Dry run - digest written to output/digest.html (%d jobs)", len(top))
        return

    to_addr = os.getenv("DIGEST_TO") or cfg["candidate"].get("email_to") or os.getenv("SMTP_USER")
    if top or os.getenv("SEND_EMPTY_DIGEST") == "1":
        digest.send(subject, body, to_addr)

    now = datetime.now(timezone.utc).isoformat()
    for j in top:
        seen[j["id"]] = now
    SEEN.parent.mkdir(exist_ok=True)
    SEEN.write_text(json.dumps(seen, indent=0, sort_keys=True))

    new_file = not LOG_CSV.exists()
    with LOG_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["date_sent", "score", "title", "company", "location", "source", "url", "status"])
        for j in top:
            w.writerow([now[:10], j["score"], j["title"], j["company"], j["location"], j["source"], j["url"], "to_apply"])


if __name__ == "__main__":
    main()
