"""Filter and score jobs against the candidate profile in config.yaml."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone


def _has(text: str, phrase: str) -> bool:
    phrase = phrase.lower().strip()
    # word-boundary match for short tokens, substring for longer phrases (handles 'data warehous')
    if len(phrase) <= 4 or phrase.isalpha() and " " not in phrase and len(phrase) <= 6:
        return re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", text) is not None
    return phrase in text


def title_ok(title: str, cfg) -> tuple[bool, str]:
    t = title.lower()
    tc = cfg["title"]
    if any(_has(t, x) for x in tc["exclude_any"]):
        return False, "excluded title"
    if not any(_has(t, x) for x in tc["must_match_any"]):
        return False, "not a data engineering title"
    if not any(_has(t, x) for x in tc["seniority_any"]):
        return False, "below Senior Lead"
    return True, ""


def location_ok(job, cfg) -> tuple[bool, str]:
    loc = f"{job['location']}".lower()
    lc = cfg["locations"]
    if any(_has(loc, k) for k in lc["remote_keywords"]):
        # remote must still be India-friendly (or unspecified)
        if any(_has(loc, k) for k in lc["country_keywords"]) or loc.strip() in ("remote", "remote,"):
            return True, "Remote"
        desc = job["description"].lower()
        if "india" in desc or "ist" in desc.split():
            return True, "Remote"
    for group in lc["cities"]:
        if any(_has(loc, c) for c in group):
            return True, group[0].title()
    return False, "location"


def years_required(desc: str):
    m = re.findall(r"(\d{1,2})\s*\+?\s*(?:-|to|–)?\s*(\d{1,2})?\s*\+?\s*years", desc.lower())
    vals = []
    for lo, hi in m:
        lo = int(lo)
        if 2 <= lo <= 25:
            vals.append((lo, int(hi) if hi else None))
    return vals[0] if vals else None


def score(job, cfg) -> dict:
    """Returns dict(score 0-100, matched skills, notes)."""
    text = f"{job['title']} {job['description']}".lower()
    weights = cfg["skills"]
    total = sum(weights.values())
    matched = [s for s in weights if _has(text, s)]
    skill_pts = sum(weights[s] for s in matched)
    # Typical JD mentions ~35-45% of a broad profile; scale so that 45% coverage ~ full marks
    skill_score = min(1.0, skill_pts / (total * 0.45)) * 70

    t = job["title"].lower()
    title_score = 0
    if "databricks" in t:
        title_score += 12
    if any(w in t for w in ("manager", "head", "director")):
        title_score += 10
    elif any(w in t for w in ("lead", "principal", "architect", "staff")):
        title_score += 8
    if "data engineer" in t:
        title_score += 4
    title_score = min(title_score, 25)

    notes = []
    exp_adj = 0
    yrs = years_required(job["description"])
    if yrs:
        lo = yrs[0]
        e = cfg["experience"]
        if lo > e["max_years_ok"]:
            exp_adj = -15
            notes.append(f"asks {lo}+ yrs")
        elif lo < e["min_years_ok"] - 3:
            exp_adj = -10
            notes.append(f"junior-ish ({lo}+ yrs)")
        else:
            exp_adj = 5
            notes.append(f"{lo}+ yrs fits")

    final = max(0, min(100, round(skill_score + title_score + exp_adj)))
    return {"score": final, "matched": matched, "notes": notes}


def rank(jobs, cfg, seen_ids: set) -> tuple[list, dict]:
    d = cfg["digest"]
    cutoff = datetime.now(timezone.utc) - timedelta(days=d["max_age_days"])
    stats = {"fetched": len(jobs), "duplicate": 0, "seen": 0, "old": 0, "title": 0,
             "location": 0, "low_score": 0}
    out, ids = [], set()
    for j in jobs:
        if j["id"] in ids:
            stats["duplicate"] += 1
            continue
        ids.add(j["id"])
        if j["id"] in seen_ids:
            stats["seen"] += 1
            continue
        if j["posted"] and j["posted"] < cutoff and j["source"] in ("Greenhouse", "Lever"):
            stats["old"] += 1
            continue
        kws = cfg.get("keywords_any") or []
        if kws:
            text = f"{j['title']} {j['description']}".lower()
            hit = [k for k in kws if _has(text, k)]
            n_hit = len(hit) - (1 if {"adf", "azure data factory"} <= set(hit) else 0)
            if n_hit < int(cfg.get("keywords_min") or 1) or any(_has(j["title"].lower(), e) for e in cfg["title"]["exclude_any"]):
                stats["title"] += 1
                continue
        else:
            ok, _ = title_ok(j["title"], cfg)
            if not ok:
                stats["title"] += 1
                continue
        ok, place = location_ok(j, cfg)
        if not ok:
            stats["location"] += 1
            continue
        s = score(j, cfg)
        if kws:
            s["notes"] = [f"keywords: {', '.join(hit)}"] + s["notes"]
        if not kws and s["score"] < d["min_score"]:
            stats["low_score"] += 1
            continue
        out.append({**j, **s, "place": place})
    out.sort(key=lambda x: (-x["score"], x["company"]))
    stats["kept"] = len(out)
    return out, stats
