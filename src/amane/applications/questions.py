"""Structured application Question-and-Answer draft generation, grounding, and provenance tracking (Milestone 5E).

Enforces strict provenance classification:
- GROUNDED: Directly supported by approved candidate profile facts (skills, education, verified experience).
- DRAFTED: Contextual synthesis connecting candidate qualifications to job posting.
- NEEDS_USER_INPUT: Mandatory personal/logistical questions (availability, work auth, salary, relocation).
  NEVER fabricated, guessed, or assumed.
- REJECTED: User-rejected or unsupported assertions.
"""

from __future__ import annotations

from typing import Any

from amane.applications.models import PackageQuestionAnswer, get_utc_now_iso
from amane.storage.career_repository import JobPosting
from amane.tailoring.models import TailoredProfile


def initialize_package_questions(
    tailored_profile: TailoredProfile,
    job: JobPosting,
    employer_name: str = "",
) -> list[PackageQuestionAnswer]:
    """Initialize structured question-and-answer items for an application package.

    Candidate profile facts are strictly grounded.
    Personal and logistical fields (availability, work auth, salary) are NEVER synthesized.
    """
    questions: list[PackageQuestionAnswer] = []

    # 1. Skills question (GROUNDED in profile)
    skills_text = ", ".join(tailored_profile.skills) if tailored_profile.skills else ""
    questions.append(
        PackageQuestionAnswer(
            question_id="q_skills",
            question_text=f"What relevant technical and professional skills do you bring to the {job.title} role?",
            answer_text=skills_text or None,
            classification="GROUNDED" if skills_text else "NEEDS_USER_INPUT",
            provenance="tailored_cv" if skills_text else None,
            is_mandatory=True,
            notes="Extracted from approved tailored profile skills.",
        )
    )

    # 2. Education question (GROUNDED in profile)
    edu_items = []
    for edu in tailored_profile.education:
        if isinstance(edu, dict):
            deg = edu.get("degree", "")
            inst = edu.get("institution", "")
            year = edu.get("year", "")
            part = f"{deg} from {inst} ({year})" if year else f"{deg} from {inst}"
            edu_items.append(part.strip())
        elif isinstance(edu, str):
            edu_items.append(edu.strip())
    edu_text = "; ".join(e for e in edu_items if e)
    questions.append(
        PackageQuestionAnswer(
            question_id="q_education",
            question_text="What is your highest level of education and academic background?",
            answer_text=edu_text or None,
            classification="GROUNDED" if edu_text else "NEEDS_USER_INPUT",
            provenance="tailored_cv" if edu_text else None,
            is_mandatory=True,
            notes="Extracted from approved tailored profile education history.",
        )
    )

    # 3. Relevant experience question (GROUNDED in profile)
    exp_summary_parts = []
    if tailored_profile.summary:
        exp_summary_parts.append(tailored_profile.summary.strip())
    for exp in tailored_profile.work_experience[:2]:
        if isinstance(exp, dict):
            role = exp.get("role") or exp.get("title", "")
            company = exp.get("company", "")
            if role and company:
                exp_summary_parts.append(f"{role} at {company}")
        elif isinstance(exp, str):
            exp_summary_parts.append(exp.strip())
    exp_text = ". ".join(p for p in exp_summary_parts if p)
    questions.append(
        PackageQuestionAnswer(
            question_id="q_relevant_experience",
            question_text=f"Briefly describe your relevant experience for this role at {employer_name or 'the company'}.",
            answer_text=exp_text or None,
            classification="GROUNDED" if exp_text else "NEEDS_USER_INPUT",
            provenance="tailored_cv" if exp_text else None,
            is_mandatory=True,
            notes="Extracted from approved tailored profile summary and verified experience.",
        )
    )

    # 4. Alignment / Motivation question (DRAFTED synthesis)
    emp_ref = f" at {employer_name}" if employer_name else ""
    motivation_text = (
        f"I am interested in the {job.title} position{emp_ref} because it aligns directly with my background "
        f"and core skills in {', '.join(tailored_profile.skills[:3]) if tailored_profile.skills else 'software engineering'}. "
        f"My practical experience enables me to contribute effectively to your team's objectives."
    )
    questions.append(
        PackageQuestionAnswer(
            question_id="q_why_interested",
            question_text=f"Why are you interested in joining {employer_name or 'our company'} in this role?",
            answer_text=motivation_text,
            classification="DRAFTED",
            provenance="tailored_cv_and_job",
            is_mandatory=True,
            notes="Contextual synthesis combining approved candidate skills and target job requirements.",
        )
    )

    # 5. Availability / Notice Period (NEEDS_USER_INPUT - NEVER FABRICATED)
    questions.append(
        PackageQuestionAnswer(
            question_id="q_availability",
            question_text="What is your notice period or earliest available start date?",
            answer_text=None,
            classification="NEEDS_USER_INPUT",
            provenance=None,
            is_mandatory=True,
            notes="Mandatory candidate logistics: must be explicitly provided by candidate.",
        )
    )

    # 6. Work Authorization (NEEDS_USER_INPUT - NEVER FABRICATED)
    questions.append(
        PackageQuestionAnswer(
            question_id="q_work_authorization",
            question_text="Are you legally authorized to work in the role location without requiring sponsorship?",
            answer_text=None,
            classification="NEEDS_USER_INPUT",
            provenance=None,
            is_mandatory=True,
            notes="Mandatory legal status: must be explicitly confirmed by candidate.",
        )
    )

    # 7. Salary Expectations (NEEDS_USER_INPUT - Optional but unguessable)
    questions.append(
        PackageQuestionAnswer(
            question_id="q_salary",
            question_text="What are your compensation or salary expectations?",
            answer_text=None,
            classification="NEEDS_USER_INPUT",
            provenance=None,
            is_mandatory=False,
            notes="Candidate compensation preference: must be explicitly provided by candidate.",
        )
    )

    # 8. Relocation / Location Preference (NEEDS_USER_INPUT - Optional)
    questions.append(
        PackageQuestionAnswer(
            question_id="q_relocation",
            question_text="Are you open to relocation or working onsite/hybrid as required by this role?",
            answer_text=None,
            classification="NEEDS_USER_INPUT",
            provenance=None,
            is_mandatory=False,
            notes="Candidate location preference: must be explicitly provided by candidate.",
        )
    )

    return questions


def update_question_answer(
    questions: list[PackageQuestionAnswer],
    question_id: str,
    answer_text: str | None,
    notes: str | None = None,
) -> bool:
    """Update a specific question answer with explicit candidate input and provenance tracking.

    Returns True if the question was found and updated, False otherwise.
    """
    clean_answer = answer_text.strip() if answer_text is not None else ""
    for q in questions:
        if q.question_id.lower() == question_id.lower():
            if clean_answer:
                q.answer_text = clean_answer
                q.classification = "GROUNDED"
                q.provenance = "user_input"
            else:
                q.answer_text = None
                q.classification = "NEEDS_USER_INPUT"
                q.provenance = None
            if notes is not None:
                q.notes = notes
            q.updated_at = get_utc_now_iso()
            return True
    return False
