"""Bounded live career lookup. Index results are leads, not evidence of open jobs."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import asyncio
import re
import tomllib
from urllib.parse import unquote, urlsplit

from amane.discovery.ashby import AshbyJobSourceProvider
from amane.discovery.greenhouse import GreenhouseJobSourceProvider
from amane.discovery.lever import LeverJobSourceProvider
from amane.discovery.network import SafeHttpClient
from amane.discovery.normalizer import JobNormalizer
from amane.paths import config_dir
from amane.reply import BilingualReply
from amane.research.base import SearchAuthenticationError, SearchError

_AI = r"(?:ai(?:\s*/\s*ml)?|artificial intelligence|gen[ -]?ai|generative ai|agentic ai|llm|applied ai)"
_ML = r"(?:ml|machine learning|mlops)"
_TECH_JOB = r"(?:engineer\w*|developer\w*|intern\w*)"
_ROLES = {
    "AI engineering": rf"\b(?:{_AI}[\s-]+(?:research[\s-]+)?{_TECH_JOB}|"
                      rf"{_TECH_JOB}[\s–—,:()/.-]+(?:of |for |in )?{_AI})\b",
    "ML engineering": rf"\b(?:{_ML}[\s-]+(?:research[\s-]+)?{_TECH_JOB}|"
                      rf"{_TECH_JOB}[\s–—,:()/.-]+(?:of |for |in )?{_ML})\b",
    "Data engineering": r"\bdata[ -]+(?:engineer\w*|engineering intern\w*)\b",
    "Backend engineering": r"\bback[ -]?end[ -]+(?:engineer\w*|developer\w*|intern\w*)\b",
    "Software development": r"\b(?:sde(?:[ -](?:i|1))?|software (?:development|developer|engineer\w*)(?:[ -]intern\w*)?)\b",
}
_ATS = {
    "boards.greenhouse.io": "greenhouse", "job-boards.greenhouse.io": "greenhouse",
    "job-boards.eu.greenhouse.io": "greenhouse", "boards.eu.greenhouse.io": "greenhouse",
    "jobs.lever.co": "lever", "jobs.eu.lever.co": "lever", "jobs.ashbyhq.com": "ashby",
}
_DISPLAY = {"greenhouse": "Greenhouse", "lever": "Lever", "ashby": "Ashby"}
_CITY = {
    "Bengaluru": r"\b(?:bengaluru|bangalore)\b",
    "Hyderabad": r"\bhyderabad\b",
    "Remote India": r"(?:\bremote\b.{0,25}\bindia\b|\bindia\b.{0,25}\bremote\b)",
}
_SENIOR = re.compile(r"\b(?:sr\.?|senior|staff|principal|manager|director|lead|architect|sde[ -]?(?:ii|iii|iv|2|3|4))\b", re.I)
_EXPERIENCE = re.compile(r"\b(\d{1,2})\s*(?:\+|[-–]\s*\d+|\s+to\s+\d+)?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:\w+\s+){0,2}experience\b", re.I)
_EARLY = re.compile(r"\b(?:new grad\w*|graduate programme?|fresher\w*|entry[- ]level|intern(?:ship)?|junior|early career)\b", re.I)
_COHORT = re.compile(r"(?:\b(?:class of|batch(?: of)?|graduat\w*|passout)\b[^.;\n]{0,50}\b20\d{2}\b|\b20\d{2}\b\s*(?:cohort|batch|graduates?|passouts?))", re.I)


def _local_preferences():
    """Read only the documented filters from the local Amane configuration."""
    try:
        with (config_dir() / "career.toml").open("rb") as stream:
            data = tomllib.loads(stream.read(8193).decode("utf-8"))
    except (OSError, ValueError):
        return [], None, None
    locations = data.get("locations")
    if not isinstance(locations, list):
        locations = []
    locations = list(dict.fromkeys(
        value.strip() for value in locations[:8]
        if isinstance(value, str) and re.fullmatch(r"[\w .,'-]{1,64}", value.strip())
    ))
    year = data.get("graduation_year")
    salary = data.get("preferred_salary_lpa")
    return (
        locations,
        year if type(year) is int and 2000 <= year <= 2099 else None,
        salary if type(salary) in (float, int) and 0 < salary <= 10000 else None,
    )


def _location_pattern(location):
    return _CITY.get(location, rf"(?<!\w){re.escape(location)}(?!\w)")



def wants_live_jobs(prompt):
    text = prompt.casefold()
    if re.search(r"\b(?:cached|historical|saved|database)\b", text):
        return False
    return bool(re.search(r"\b(?:find|search|discover|look for|show|list)\b", text)
                and re.search(r"\b(?:jobs?|openings?|opportunities|internships?|vacancies|roles)\b", text)
                and not re.search(r"\b(?:my application|match my cv|tailor|switch conversation|job details|application status)\b", text))


def _source_identity(url):
    try:
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (443, None):
            return None
        host = parsed.hostname
        provider = _ATS.get(host)
        parts = [unquote(part) for part in parsed.path.split("/") if part]
    except (ValueError, TypeError, AttributeError):
        return None
    if not provider or not parts or not re.fullmatch(r"[a-z\d_-]{1,80}", parts[0], re.I):
        return None
    board = parts[0].lower()
    job_id = None
    if provider == "greenhouse" and len(parts) >= 3 and parts[1] == "jobs" and parts[2].isdigit():
        job_id = parts[2]
    elif provider in ("lever", "ashby") and len(parts) >= 2 and re.fullmatch(r"[a-f\d-]{36}", parts[1], re.I):
        job_id = parts[1].lower()
    return provider, board, host, job_id


def _job_url(record, job):
    for value in (record.raw_payload.get("applyUrl"), job.official_apply_url, job.canonical_url):
        identity = _source_identity(value)
        if identity and identity[0] == record.source_provider and identity[1] == record.board_identifier.lower() \
                and identity[3] == record.external_job_id.lower():
            owner, board, host, job_id = identity
            if owner == "greenhouse":
                return f"https://{host}/{board}/jobs/{job_id}"
            suffix = "/application" if owner == "ashby" and urlsplit(value).path.endswith("/application") else ""
            if owner == "lever" and urlsplit(value).path.endswith("/apply"):
                suffix = "/apply"
            return f"https://{host}/{board}/{job_id}{suffix}"
    return None


def _salary(record, job):
    raw = record.raw_payload.get("salaryRange")
    if isinstance(raw, dict) and raw.get("currency") == "INR" and raw.get("interval") in ("year", "annual"):
        low, high = raw.get("min"), raw.get("max")
        if type(low) in (int, float) and type(high) in (int, float) and 0 < low <= high:
            return f"₹{low:,.0f}–₹{high:,.0f} annually", low / 100000
    text = job.stipend_salary
    if text:
        match = re.search(r"(?:₹\s*|\bINR\s*)([\d,]+)(?:\s*[-–]\s*₹?[\d,]+)?\s*(?:annually|per year|/yr)", text, re.I)
        return text[:130], int(match[1].replace(",", "")) / 100000 if match else None
    return "Not disclosed in the board data", None


def _classify(job, record, wanted_roles, cities, year, internship_only):
    if not any(re.search(pattern, job.title, re.I) for pattern in wanted_roles.values()):
        return None, "role"
    location = job.location
    listed_locations = record.raw_payload.get("secondaryLocations") or record.raw_payload.get("categories", {}).get("allLocations") or []
    if isinstance(listed_locations, list):
        location += " " + " ".join(str(x.get("location", "")) if isinstance(x, dict) else str(x) for x in listed_locations)
    if job.work_mode == "remote" and re.search(r"\bindia\b", location, re.I):
        location += " Remote India"
    if cities and not any(re.search(_location_pattern(city), location, re.I) for city in cities):
        return None, "location"
    title_and_description = f"{job.title}. {job.description_text[:18000]}"
    if internship_only and not (job.role_type == "internship" or re.search(r"\bintern(?:ship)?\b", job.title, re.I)):
        return None, "role"
    required = [int(m[1]) for m in _EXPERIENCE.finditer(title_and_description)]
    if _SENIOR.search(job.title) or (required and min(required) > 1):
        return None, "experience"
    cohorts = set(re.findall(r"\b20\d{2}\b", " ".join(_COHORT.findall(title_and_description))))
    if year is not None and cohorts and str(year) not in cohorts:
        return None, "graduation cohort"
    url = _job_url(record, job)
    if url is None:
        return None, "official link could not be verified"
    early = (bool(required) and min(required) <= 1) or bool(_EARLY.search(title_and_description))
    salary, lpa = _salary(record, job)
    return {
        "title": job.title, "location": job.location, "apply": url,
        "board": record.board_identifier, "date": job.posted_at,
        "date_label": "Board updated" if record.source_provider == "greenhouse" else "Posted",
        "salary": salary, "lpa": lpa, "early": early, "cohort": bool(cohorts),
        "ppo": bool(re.search(r"\b(?:PPO|pre[- ]placement offer)\b", job.description_text, re.I)),
    }, ""


def _board(key):
    provider, board, host = key
    client = SafeHttpClient(connect_timeout_sec=3, read_timeout_sec=6, max_response_bytes=8 * 1024 * 1024)
    if provider == "greenhouse":
        adapter = GreenhouseJobSourceProvider(client)
    elif provider == "lever":
        adapter = LeverJobSourceProvider(client, use_eu_endpoint=host == "jobs.eu.lever.co")
    else:
        adapter = AshbyJobSourceProvider(client)
    return adapter.discover_jobs(board)


def _safe_public_lead(url):
    try:
        p = urlsplit(url)
        if p.scheme != "https" or p.username or p.password or p.port not in (443, None) or not p.hostname:
            return None
        return p._replace(query="", fragment="").geturl()
    except (ValueError, AttributeError):
        return None


def _review_allowed_pages(leads):
    from amane.browser.configuration import BrowserConfiguration
    from amane.browser.public_document import read_public_document

    hosts = BrowserConfiguration.load().effective().hosts
    checked = []
    for url in dict.fromkeys(leads):
        if urlsplit(url).hostname not in hosts:
            continue
        try:
            route, excerpt = asyncio.run(read_public_document(url))
            if len(excerpt) < 150:
                route, excerpt = asyncio.run(read_public_document(url, javascript=True))
        except Exception:
            checked.append(f"{url} — allowed page could not be read")
        else:
            checked.append(f"{url} — read via {route.value}; open status and eligibility not confirmed")
        if len(checked) >= 2:
            break
    return checked


def live_career_reply(prompt, search_provider, *, cancel=lambda: None, provider_name=None, cached_count=None):
    query = prompt.casefold()
    roles = {name: pattern for name, pattern in _ROLES.items() if re.search(pattern, query, re.I)}
    if not roles:
        tags = {"AI engineering": rf"\b{_AI}\b", "ML engineering": rf"\b{_ML}\b",
                "Data engineering": r"\bdata engineering\b", "Backend engineering": r"\bback[ -]?end\b"}
        roles = {name: _ROLES[name] for name, tag in tags.items() if re.search(tag, query, re.I)} or _ROLES
    local_locations, local_year, salary_target = _local_preferences()
    cities = [name for name in dict.fromkeys([*_CITY, *local_locations])
              if re.search(_location_pattern(name), query, re.I)] or local_locations
    year_match = re.search(r"\b20\d{2}\b", query)
    year = int(year_match[0]) if year_match else local_year
    internship_only = bool(re.search(r"\binternships?\b", query)) and not re.search(r"\b(?:job|jobs|roles)\b", query)
    search_terms = {
        "AI engineering": '"AI Engineer" OR "GenAI Engineer" OR "Agentic AI Engineer" OR "AI intern"',
        "ML engineering": '"ML Engineer" OR "Machine Learning Engineer" OR "ML intern"',
        "Data engineering": '"Data Engineer" OR "Data Engineering Intern"',
        "Backend engineering": '"Backend Engineer" OR "Backend Intern"',
        "Software development": '"Software Engineer" OR SDE OR "Software Engineer Intern"',
    }
    role_search = " OR ".join(search_terms[name] for name in roles)
    if len(role_search) > 220:
        role_search = " OR ".join(next(iter(search_terms[name].split(" OR "))) for name in roles)
    city_search = " OR ".join(f'"{city}"' if city != "Bengaluru" else '"Bengaluru" OR "Bangalore"'
                              for city in cities)
    location_query = f" ({city_search})" if city_search else ""
    cohort_query = f" {year}" if year is not None else ""
    queries = [
        f"({role_search}){location_query}{cohort_query} graduate fresher internship entry level 0-1 years official careers",
        f"({role_search}){location_query} junior graduate internship site:boards.greenhouse.io OR site:job-boards.greenhouse.io",
        f"({role_search}){location_query} early career internship site:jobs.lever.co",
        f"({role_search}){location_query} graduate junior internship site:jobs.ashbyhq.com",
    ]
    boards = {}
    leads = []
    online = []
    search_count = 0
    if search_provider is None:
        online.append("Search index unavailable: no provider configured.")
    else:
        for index, search in enumerate(queries, 1):
            cancel()
            try:
                found = search_provider.search(search, count=8)
            except SearchAuthenticationError:
                online.append(f"{provider_name or 'Search provider'} authentication failed.")
                break
            except SearchError as exc:
                online.append(f"{provider_name or 'Search provider'} query {index} failed ({type(exc).__name__}).")
                if index == 1:
                    break
                continue
            search_count += len(found)
            domain = ("general employer search", "Greenhouse domain", "Lever domain", "Ashby domain")[index-1]
            online.append(f"{provider_name or 'Search index'} — {domain}: {len(found)} leads.")
            for item in found:
                identity = _source_identity(item.url)
                if identity:
                    provider, board, host, job_id = identity
                    boards.setdefault((provider, board, host), set())
                    if job_id:
                        boards[(provider, board, host)].add(job_id)
                elif (url := _safe_public_lead(item.url)):
                    leads.append(url)

    # Prefer boards with a search-index requisition and cap live network work.
    ordered_boards = sorted(boards, key=lambda key: not bool(boards[key]))
    selected = []
    for provider in _DISPLAY:
        first = next((key for key in ordered_boards if key[0] == provider), None)
        if first:
            selected.append(first)
    selected += [key for key in ordered_boards if key not in selected]
    normalizer = JobNormalizer()
    rows = {}
    omissions = Counter()
    boarded = 0
    reviewed = 0
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="AmaneLiveCareer") as pool:
        pending = [(key, pool.submit(_board, key)) for key in selected[:9]]
        for key, future in pending:
            cancel()
            provider, board, _ = key
            try:
                records = future.result()
            except Exception as exc:
                online.append(f"{_DISPLAY[provider]} / {board} — unavailable ({type(exc).__name__}).")
                continue
            boarded += 1
            reviewed += len(records)
            online.append(f"{_DISPLAY[provider]} / {board} — live public API, {len(records)} records.")
            tids = boards[key]
            if tids:
                seen = {record.external_job_id.casefold() for record in records}
                missing = tids - seen
                if missing:
                    online.append(f"  {len(missing)} indexed requisition(s) absent from the current board; treated as unavailable.")
            for record in records:
                try:
                    job = normalizer.normalize(record)
                    match, reason = _classify(job, record, roles, cities, year, internship_only)
                except (ValueError, TypeError, AttributeError):
                    omissions["malformed board data"] += 1
                    continue
                if match:
                    rows.setdefault(match["apply"], match)
                else:
                    omissions[reason] += 1
    cancel()
    checked = _review_allowed_pages(leads) if leads else []
    def matches_evidence(row):
        return row["early"] and (year is None or row["cohort"])

    result = sorted(rows.values(), key=lambda x: (
        matches_evidence(x), x["early"], salary_target is not None and (x["lpa"] or 0) >= salary_target,
        x["date"] or "" if x["date_label"] == "Posted" else "", x["date"] or "",
    ), reverse=True)
    qualified = [row for row in result if matches_evidence(row)]
    potential = [row for row in result if row not in qualified]
    evidence = "cohort and early-career" if year is not None else "early-career"
    target = ["fresher or 0–1 years", ", ".join(cities) if cities else "any location"]
    if year is not None:
        target.append(f"{year} graduate")
    if salary_target is not None:
        target.append(f"₹{salary_target:g} LPA preferred")
    lines = [
        "Live career discovery — " + " / ".join(roles),
        "Target: " + "; ".join(target) + ".",
        f"Verified open board results with explicit {evidence} evidence: {len(qualified)}.",
        f"Potential open matches with incomplete eligibility evidence: {len(potential)}.",
        f"Search-index leads: {search_count}. Official boards fetched: {boarded}. Live records reviewed: {reviewed}.",
    ]
    if cached_count is not None:
        lines.append(f"Cached database records: {cached_count}. Excluded from live counts.")
    for header, group in (("Verified openings", qualified), ("Open postings to check", potential)):
        if group:
            lines.append(header + ":")
        for row in group[:5]:
            graduation = ""
            if year is not None:
                graduation = (f"{year} cohort mentioned; check exact graduation cutoff; "
                              if row["cohort"] else "Graduation cohort eligibility not stated; ")
            experience = "early-career evidence" if row["early"] else "0–1 years eligibility unclear"
            ppo = "; PPO mentioned" if row["ppo"] else ""
            date = str(row["date"] or "not disclosed").split("T", 1)[0]
            lines.extend([
                f"- {row['title']} — {row['location']} ({row['board']})",
                f"  {graduation}{experience}{ppo}. Salary: {row['salary']}. {row['date_label']}: {date}.",
                f"  Official application: {row['apply']}",
            ])
    if omissions:
        lines.append("Exclusions: " + ", ".join(f"{k}: {v}" for k, v in omissions.most_common()) + ".")
    lines.append("Sources actually searched:")
    lines.extend("- " + line for line in online)
    lines.extend("- " + line for line in checked)
    if not qualified:
        lines.append(f"No opening with confirmed {evidence} evidence was found in this run.")
    if leads:
        lines.append(f"Non-ATS leads: {len(set(leads))}. These were not counted as verified openings.")
    english = (
        f"I checked {boarded} live job boards and reviewed {reviewed} postings. "
        f"I found {len(qualified)} openings with {evidence} evidence. "
        f"There are {len(potential)} other open leads with incomplete eligibility information. "
        "Sources and official application links are in chat."
    )
    japanese_cohort = f"{year}年卒と" if year is not None else ""
    japanese = (
        f"公開求人サイトを{boarded}件調べ、{reviewed}件の求人を確認しました。"
        f"{japanese_cohort}新人向けの条件を確認できた求人は{len(qualified)}件です。"
        f"応募条件がはっきりしない募集中の候補は{len(potential)}件です。"
        "情報源と公式の応募リンクはチャットに表示しています。"
    )
    return BilingualReply("\n".join(lines), english, japanese)
