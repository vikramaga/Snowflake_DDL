"""Render the daily HTML digest and send it via SMTP."""
from __future__ import annotations

import html
import logging
import os
import smtplib
from datetime import datetime, timezone, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

log = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30))


def _e(s):
    return html.escape(str(s or ""))


def _badge(score):
    c = "#1a7f37" if score >= 70 else "#9a6700" if score >= 50 else "#57606a"
    return f'<span style="background:{c};color:#fff;border-radius:10px;padding:2px 8px;font-weight:600">{score}</span>'


def render(jobs, stats, cfg) -> tuple[str, str]:
    today = datetime.now(IST).strftime("%a %d %b %Y")
    subject = f"Databricks Lead/Manager jobs - {len(jobs)} new matches - {today}"
    rows = []
    for i, j in enumerate(jobs, 1):
        posted = j["posted"].astimezone(IST).strftime("%d %b") if j.get("posted") else "-"
        skills = ", ".join(j["matched"][:10])
        extra = f" · {_e('; '.join(j['notes']))}" if j["notes"] else ""
        note = ""
        if j.get("note"):
            note = (f'<div style="margin-top:8px;padding:10px;background:#f6f8fa;border-left:3px solid #0969da;'
                    f'font-size:13px;line-height:1.45"><b>Application note (copy/paste):</b><br>{_e(j["note"])}</div>')
        rows.append(f"""
<tr><td style="padding:14px 0;border-bottom:1px solid #d0d7de">
  <div style="font-size:15px">{_badge(j['score'])} &nbsp;<b>{i}. <a href="{_e(j['url'])}" style="color:#0969da;text-decoration:none">{_e(j['title'])}</a></b></div>
  <div style="color:#57606a;font-size:13px;margin-top:4px">{_e(j['company'])} · {_e(j['location'] or j['place'])} · posted {posted} · via {_e(j['source'])}{extra}</div>
  <div style="font-size:12px;color:#57606a;margin-top:4px">Matched: {_e(skills)}</div>
  {note}
  <div style="margin-top:8px"><a href="{_e(j['url'])}" style="background:#1f883d;color:#fff;padding:6px 12px;border-radius:6px;text-decoration:none;font-size:13px">Apply now →</a></div>
</td></tr>""")
    if not rows:
        rows.append('<tr><td style="padding:20px 0;color:#57606a">No new matching roles today. The search will run again tomorrow.</td></tr>')
    s = stats
    funnel = (f"Fetched {s['fetched']} · duplicates {s['duplicate']} · already sent {s['seen']} · "
              f"title/keyword filtered {s['title']} · location filtered {s['location']} · low score {s['low_score']} · "
              f"<b>kept {s['kept']}</b>")
    body = f"""<html><body style="font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:720px;margin:auto;color:#1f2328">
<h2 style="margin-bottom:4px">Databricks Lead / Manager - daily matches</h2>
<div style="color:#57606a;font-size:13px">{today} · Remote India, NCR, Bangalore, Hyderabad, Pune · {_e(('mentions ' + ', '.join(cfg['keywords_any'])) if cfg.get('keywords_any') else 'Senior Lead and above')}</div>
<table style="width:100%;border-collapse:collapse;margin-top:10px">{''.join(rows)}</table>
<p style="font-size:12px;color:#57606a;margin-top:18px">{funnel}<br>
Score = skill overlap with your resume (70) + title fit (25) ± experience fit. Tune weights in config.yaml.</p>
</body></html>"""
    return subject, body


def send(subject, body, to_addr):
    user, pwd = os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD")
    host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    port = int(os.getenv("SMTP_PORT", "465"))
    if not (user and pwd):
        log.warning("SMTP_USER/SMTP_PASSWORD not set - digest not emailed")
        return False
    msg = MIMEMultipart("alternative")
    msg["Subject"], msg["From"], msg["To"] = subject, user, to_addr
    msg.attach(MIMEText(body, "html", "utf-8"))
    with smtplib.SMTP_SSL(host, port, timeout=60) as s:
        s.login(user, pwd)
        s.sendmail(user, [to_addr], msg.as_string())
    log.info("Digest emailed to %s", to_addr)
    return True
