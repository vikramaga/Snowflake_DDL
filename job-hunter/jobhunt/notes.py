"""Tailored application notes. Uses the Anthropic API when ANTHROPIC_API_KEY is set,
otherwise falls back to a resume-grounded template."""
from __future__ import annotations

import logging
import os

import requests

log = logging.getLogger(__name__)
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

RESUME_FACTS = """\
- 14 years in data engineering / data warehousing / ETL; 6+ years at FinThrive (Sep 2020 - Dec 2026)
  growing Data Engineer -> Senior -> Lead -> Data Engineering Manager.
- Managed a team of 7 (engineers + QA): hiring, appraisals, mentoring, roadmap and capacity planning,
  client calls, SLA-driven delivery, final escalation point.
- Azure Databricks Lakehouse, Medallion (Bronze/Silver/Gold), Delta Lake, Unity Catalog, PySpark, Python, SQL,
  orchestrated via Azure Data Factory; CI/CD with Azure DevOps Git.
- Re-architected ingress to run notebooks in parallel: job runtime 48h -> 15h (69% faster);
  built parallel egress so multiple client pipelines run concurrently within SLAs.
- Led Databricks performance tuning and cost optimisation; owned production support and RCA.
- Set up Databricks Genie spaces/agents and AI/BI dashboards; introduced Genie for development and debugging.
- US healthcare data: claims, remittance, charge master, PHI tokenisation, ICD/CPT/HCPCS/NDC;
  HIPAA Expert Determination dataset certification.
- Earlier: SSIS/SQL Server/Azure SQL DW/Snowflake POC at Saxo Bank, Bajaj Finance, Global Payments.
"""

HIGHLIGHTS = {
    "databricks": "built and led an Azure Databricks Lakehouse product for 6+ years (Medallion architecture, Delta Lake, Unity Catalog)",
    "performance tuning": "cut a core Databricks job from 48 hours to 15 hours by re-architecting ingress for parallel notebook runs",
    "cost optimization": "led Spark performance tuning and cost optimisation across the product's pipelines",
    "azure data factory": "orchestrated the full notebook estate through Azure Data Factory, with CI/CD on Azure DevOps",
    "people management": "managed a team of 7 engineers and QA, owning hiring, appraisals, mentoring and capacity planning",
    "healthcare": "worked deeply with US healthcare data (claims, remittance, charge master) and certified datasets for HIPAA Expert Determination",
    "genie": "set up Databricks Genie spaces and agents and AI/BI dashboards to raise team productivity",
    "stakeholder": "ran client calls and owned SLA-driven delivery across all product clients",
    "snowflake": "worked hands-on with Snowflake and Azure Synapse alongside Databricks",
}


def _template(job, cfg) -> str:
    m = set(job["matched"])
    picks = []
    order = ["databricks", "healthcare", "people management", "performance tuning", "azure data factory", "genie", "stakeholder", "cost optimization", "snowflake"]
    aliases = {"people management": {"people management", "team management", "hiring", "mentoring"},
               "healthcare": {"healthcare", "claims", "hipaa", "revenue cycle", "phi"},
               "azure data factory": {"azure data factory", "adf"},
               "performance tuning": {"performance tuning", "spark", "pyspark"},
               "stakeholder": {"stakeholder", "delivery", "roadmap"}}
    for k in order:
        if k in m or (aliases.get(k, set()) & m):
            picks.append(HIGHLIGHTS[k])
        if len(picks) == 3:
            break
    while len(picks) < 2:
        for k in ("databricks", "people management", "performance tuning"):
            if HIGHLIGHTS[k] not in picks:
                picks.append(HIGHLIGHTS[k])
                break
    bullets = "; ".join(picks[:-1]) + "; and " + picks[-1] if len(picks) > 2 else " and ".join(picks)
    return (f"Hi {job['company']} hiring team - I'm applying for the {job['title']} role. "
            f"I bring 14 years in data engineering. Most recently, as Data Engineering Manager at FinThrive, I "
            f"{bullets}. I'd welcome a conversation about how I can help your team. - Vikram Agarwal")


def _claude(job) -> str | None:
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    prompt = (
        "Write a concise application note (90-130 words, first person, no greeting fluff, no placeholders) "
        "for the job below. Use ONLY facts from the candidate profile; do not invent numbers or employers. "
        "Lead with the 2-3 facts most relevant to the job's requirements. End with '- Vikram Agarwal'.\n\n"
        f"CANDIDATE PROFILE:\n{RESUME_FACTS}\n"
        f"JOB: {job['title']} at {job['company']} ({job['location']})\n"
        f"DESCRIPTION:\n{job['description'][:4000]}"
    )
    try:
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": MODEL, "max_tokens": 400, "messages": [{"role": "user", "content": prompt}]},
            timeout=60,
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json().get("content", [])).strip()
    except Exception as e:  # noqa: BLE001
        log.warning("Claude note failed for %s: %s", job["title"], e)
        return None


def add_notes(jobs, cfg):
    n = cfg["digest"]["cover_notes_for_top"]
    for i, j in enumerate(jobs):
        if i < n:
            j["note"] = _claude(j) or _template(j, cfg)
        else:
            j["note"] = ""
    return jobs
