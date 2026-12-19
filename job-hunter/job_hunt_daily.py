# ClaudeRunner entry point for the Databricks job hunter (listed in claude_run/schedule.txt, 06:00 IST Tue-Sat).
# Maps ClaudeRunner's email secrets to the names main.py expects, runs main.py, copies the digest to the
# repo root (ClaudeRunner keeps *.html from there) and commits job-hunter/data so no job is emailed twice.
# Adzuna / JSearch keys are not passed by ClaudeRunner, so these runs use the Greenhouse + Lever company boards
# unless ADZUNA_APP_ID / ADZUNA_APP_KEY / RAPIDAPI_KEY are present in the environment.
import os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-r", str(HERE / "requirements.txt")])

env = dict(os.environ)
if not env.get("SMTP_USER"):
    env["SMTP_USER"] = env.get("GMAIL_USER") or env.get("EMAIL_FROM") or ""
if not env.get("SMTP_PASSWORD"):
    env["SMTP_PASSWORD"] = (env.get("GMAIL_PASS") or env.get("EMAIL_PASSWORD") or "").replace(" ", "")
if not env.get("DIGEST_TO") and env.get("EMAIL_TO"):
    env["DIGEST_TO"] = env["EMAIL_TO"].split(",")[0].strip()
dry = env.get("JOB_HUNT_DRY_RUN") == "1"
env.setdefault("SEND_EMPTY_DIGEST", "1")   # email every run, even with no new roles, so a quiet day is visible
print(f"Job hunt: email {'set' if env['SMTP_USER'] and env['SMTP_PASSWORD'] else 'NOT set'}, "
      f"Adzuna {'on' if env.get('ADZUNA_APP_ID') else 'off'}, JSearch {'on' if env.get('RAPIDAPI_KEY') else 'off'}, "
      f"Claude notes {'on' if env.get('ANTHROPIC_API_KEY') else 'off'}, dry run {dry}", flush=True)

code = subprocess.call([sys.executable, "main.py"] + (["--dry-run"] if dry else []), cwd=HERE, env=env)
digest = HERE / "output" / "digest.html"
if digest.exists():
    shutil.copy(digest, ROOT / "job_digest.html")

if code == 0 and not dry and env.get("GITHUB_ACTIONS") == "true":
    def git(*a):
        return subprocess.call(["git", *a], cwd=ROOT)
    git("config", "user.name", "job-hunt-bot")
    git("config", "user.email", "actions@users.noreply.github.com")
    git("add", "job-hunter/data")
    if subprocess.call(["git", "diff", "--cached", "--quiet"], cwd=ROOT) != 0:
        git("commit", "-m", f"job hunt: {time.strftime('%Y-%m-%d')} results")
        for _ in range(3):
            if git("pull", "--rebase", "origin", "master") == 0 and git("push", "origin", "HEAD:master") == 0:
                break
            time.sleep(10)
sys.exit(code)
