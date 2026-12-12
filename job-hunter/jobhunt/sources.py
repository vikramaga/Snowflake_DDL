"""Job sources. Each fetcher returns a list of normalised Job dicts.

Job dict keys: id, title, company, location, url, description, posted (datetime|None), source
Every fetcher is defensive: a failing source logs a warning and returns [].
"""
from __future__ import annotations

import hashlib
import html
import logging
import os
import re
import time
from datetime import datetime, timezone

import requests

log = logging.getLogger(__name__)
TIMEOUT = 25
UA = {"User-Agent": "databricks-job-hunter/1.0 (personal job search)"}


def _strip_html(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _job_id(company: str, title: str, location: str) -> str:
    key = f"{company}|{title}|{location}".lower()
    key = re.sub(r"[^a-z0-9|]", "", key)
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def _job(title, company, location, url, description, posted, source):
    return {
        "id": _job_id(company or "", title or "", location or ""),
        "title": (title or "").strip(),
        "company": (company or "").strip(),
        "location": (location or "").strip(),
        "url": url or "",
        "description": _strip_html(description)[:8000],
        "posted": posted,
        "source": source,
    }


def _get(url, **kw):
    for attempt in range(2):
        try:
            r = requests.get(url, timeout=TIMEOUT, headers={**UA, **kw.pop("headers", {})}, **kw)
            if r.status_code == 429 and attempt == 0:
                time.sleep(5)
                continue
            return r
        except requests.RequestException as e:
            if attempt == 1:
                log.warning("Request failed %s: %s", url, e)
    return None


# ---------------------------------------------------------------- Adzuna (India)
def fetch_adzuna(queries, wheres, max_age_days):
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not (app_id and app_key):
        log.info("Adzuna: no keys set, skipping")
        return []
    jobs = []
    for q in queries:
        for where in wheres:
            params = {
                "app_id": app_id, "app_key": app_key, "what": q,
                "results_per_page": 50, "max_days_old": max_age_days,
                "content-type": "application/json",
            }
            if where.lower() != "remote":
                params["where"] = where
            else:
                params["what"] = f"{q} remote"
            r = _get("https://api.adzuna.com/v1/api/jobs/in/search/1", params=params)
            if not r or r.status_code != 200:
                log.warning("Adzuna %s/%s -> %s", q, where, r.status_code if r else "err")
                continue
            for j in r.json().get("results", []):
                posted = _parse_dt(j.get("created"))
                jobs.append(_job(j.get("title"), (j.get("company") or {}).get("display_name"),
                                 (j.get("location") or {}).get("display_name"),
                                 j.get("redirect_url"), j.get("description"), posted, "Adzuna"))
            time.sleep(0.5)
    log.info("Adzuna: %d jobs", len(jobs))
    return jobs


# ---------------------------------------------------------------- JSearch (Google Jobs: LinkedIn, Naukri, Indeed...)
def fetch_jsearch(queries, wheres, max_age_days):
    key = os.getenv("RAPIDAPI_KEY")
    if not key:
        log.info("JSearch: no RAPIDAPI_KEY set, skipping")
        return []
    date_posted = "today" if max_age_days <= 1 else "3days" if max_age_days <= 3 else "week"
    headers = {"X-RapidAPI-Key": key, "X-RapidAPI-Host": "jsearch.p.rapidapi.com"}
    jobs = []
    # JSearch free tier is small: one call per query, location folded into the query text
    for q in queries:
        query = f"{q} in India"
        r = _get("https://jsearch.p.rapidapi.com/search", headers=headers,
                 params={"query": query, "country": "in", "date_posted": date_posted,
                         "num_pages": 1, "page": 1})
        if not r or r.status_code != 200:
            log.warning("JSearch %s -> %s", q, r.status_code if r else "err")
            continue
        for j in r.json().get("data", []) or []:
            loc = ", ".join(x for x in [j.get("job_city"), j.get("job_state"), j.get("job_country")] if x)
            if j.get("job_is_remote"):
                loc = f"Remote, {loc}" if loc else "Remote"
            jobs.append(_job(j.get("job_title"), j.get("employer_name"), loc,
                             j.get("job_apply_link") or j.get("job_google_link"),
                             j.get("job_description"),
                             _parse_dt(j.get("job_posted_at_datetime_utc")),
                             f"JSearch/{j.get('job_publisher') or 'web'}"))
        time.sleep(1)
    log.info("JSearch: %d jobs", len(jobs))
    return jobs


# ---------------------------------------------------------------- Greenhouse boards
def fetch_greenhouse(tokens):
    jobs = []
    for t in tokens:
        r = _get(f"https://boards-api.greenhouse.io/v1/boards/{t}/jobs", params={"content": "true"})
        if not r or r.status_code != 200:
            log.warning("Greenhouse board '%s' unavailable (%s)", t, r.status_code if r else "err")
            continue
        data = r.json()
        company = t
        for j in data.get("jobs", []):
            company = (j.get("company_name") or t)
            jobs.append(_job(j.get("title"), company, (j.get("location") or {}).get("name"),
                             j.get("absolute_url"), j.get("content"),
                             _parse_dt(j.get("updated_at") or j.get("first_published")), "Greenhouse"))
    log.info("Greenhouse: %d jobs", len(jobs))
    return jobs


# ---------------------------------------------------------------- Lever boards
def fetch_lever(tokens):
    jobs = []
    for t in tokens:
        r = _get(f"https://api.lever.co/v0/postings/{t}", params={"mode": "json"})
        if not r or r.status_code != 200:
            log.warning("Lever board '%s' unavailable (%s)", t, r.status_code if r else "err")
            continue
        for j in r.json():
            cats = j.get("categories") or {}
            loc = cats.get("location") or ", ".join(cats.get("allLocations") or [])
            if (j.get("workplaceType") or "").lower() == "remote":
                loc = f"Remote, {loc}"
            created = j.get("createdAt")
            posted = datetime.fromtimestamp(created / 1000, tz=timezone.utc) if created else None
            desc = (j.get("descriptionPlain") or "") + " " + " ".join(
                _strip_html(l.get("content", "")) for l in j.get("lists") or [])
            jobs.append(_job(j.get("text"), t.title(), loc, j.get("hostedUrl"), desc, posted, "Lever"))
    log.info("Lever: %d jobs", len(jobs))
    return jobs


def _parse_dt(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def fetch_all(cfg):
    d = cfg["digest"]
    loc = cfg["locations"]
    jobs = []
    jobs += fetch_adzuna(cfg["queries"], loc["search_where"], d["max_age_days"])
    jobs += fetch_jsearch(cfg["queries"], loc["search_where"], d["max_age_days"])
    boards = cfg.get("company_boards") or {}
    jobs += fetch_greenhouse(boards.get("greenhouse") or [])
    jobs += fetch_lever(boards.get("lever") or [])
    return jobs
