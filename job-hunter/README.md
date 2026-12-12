# Databricks Lead / Manager job hunter

Searches daily for Databricks Lead / Manager / Architect roles in Remote-India, Delhi NCR, Bangalore,
Hyderabad and Pune. Each role is scored against your resume, and an HTML digest arrives in your inbox
at 08:15 IST. Top matches come with a tailored application note and a direct Apply link.

```
Adzuna (India) ─┐
JSearch (LinkedIn/Naukri/Indeed via Google Jobs) ─┼─> dedupe ─> title/seniority ─> location ─> score ─> notes ─> email
Greenhouse + Lever company boards ─┘                                   (skips jobs already sent)
```

## Setup (about 15 minutes)

1. The code lives in `job-hunter/`; the workflow is `.github/workflows/daily-job-hunt.yml` at the repo root.
2. Get free API keys. Adding at least one source works; adding both gives the best coverage.
   - **Adzuna**: https://developer.adzuna.com → `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`
   - **JSearch**: https://rapidapi.com/letscrape-6bRBa3QguO5/api/jsearch → `RAPIDAPI_KEY`
     (the free tier is about 200 requests a month; 7 queries a day is roughly 210, so trim `queries` to 6 or upgrade)
3. Create a Gmail **App Password** (Google Account → Security → 2-Step Verification → App passwords).
4. Add the repo secrets under **Settings → Secrets and variables → Actions**:

| Secret | Value |
|---|---|
| `SMTP_USER` | your Gmail address |
| `SMTP_PASSWORD` | the 16-character App Password |
| `DIGEST_TO` | optional; where the digest goes. Defaults to `SMTP_USER` |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | from Adzuna |
| `RAPIDAPI_KEY` | from RapidAPI (JSearch) |
| `ANTHROPIC_API_KEY` | optional; Claude writes each application note. Without it, a resume-based template is used |

5. Go to **Actions → Daily Databricks job hunt → Run workflow** and tick *Dry run* for the first run.
   Download the `job-digest-N` artifact to preview it, then run again without dry run.

## Tuning (`config.yaml`)
- `queries`: search phrases.
- `title.*`: seniority and domain filters. Plain "Senior Data Engineer" is excluded on purpose.
- `skills`: weights taken from your resume. Raise `healthcare` or `hipaa` to favour health-tech roles.
- `digest.min_score`, `digest.top_n`: how strict the digest is and how long it runs.
- `company_boards`: add Greenhouse/Lever tokens for companies you're targeting. Unknown tokens are skipped.

## Tracking
- `data/seen_jobs.json`: jobs already emailed, so you're never sent the same one twice. Kept for 60 days.
- `data/jobs_log.csv`: every job sent to you, with a `status` column (`to_apply` → `applied` / `skip`)
  that you can edit as your application tracker.

## Local test
```
cd job-hunter
pip install -r requirements.txt
python main.py --fixture tests/sample_jobs.json --dry-run   # offline; writes output/digest.html
```

## Why no blind auto-submit
LinkedIn and Naukri forbid automated applications, and accounts that use bots get restricted. Job-board
APIs also don't accept applications from candidates. Applying yourself takes about one click per role:
use the Apply link and paste the note. That keeps your profile safe and every application deliberate.
