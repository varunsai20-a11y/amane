"""Amane FormMapper - Proposes Deterministic Associations with Application Package Fields.

Maps inspected form controls to grounded application package materials:
- Candidate name, email, phone, location
- CV Attachment uploads
- Question-Answer items
- Cover letter text
- Degree, institution, graduation year, skills, URLs
"""

from __future__ import annotations

import re
from typing import Any

from amane.applications.models import ApplicationPackageManifest
from amane.browser.models import FieldMappingProposal, InspectedField, InspectedForm
from amane.vault.models import CandidateProfile


class FormMapper:
    """Proposes deterministic mappings between inspected form fields and application package data.

    Strict rules:
    - Never invents candidate facts.
    - Never maps password or sensitive financial/SSN fields.
    - Differentiates EXACT, PROBABLE, AMBIGUOUS, and UNMATCHED.
    - Preserves matching evidence and flags ambiguities for mandatory user review.
    """

    def __init__(
        self,
        package: ApplicationPackageManifest | None = None,
        candidate_profile: CandidateProfile | None = None,
    ) -> None:
        self.package = package
        self.candidate_profile = candidate_profile

    def propose_mappings(self, form: InspectedForm) -> list[FieldMappingProposal]:
        proposals: list[FieldMappingProposal] = []

        # Track usage to detect ambiguous multiple matches
        matched_targets: dict[str, list[str]] = {}

        for field in form.fields:
            proposal = self._map_single_field(field)
            proposals.append(proposal)
            if proposal.proposed_package_field:
                matched_targets.setdefault(proposal.proposed_package_field, []).append(field.field_id)

        # Post-process: detect multiple form fields mapped to the exact same package field (ambiguity)
        for target, field_ids in matched_targets.items():
            if len(field_ids) > 1:
                for prop in proposals:
                    if prop.proposed_package_field == target:
                        prop.confidence = "AMBIGUOUS"
                        prop.ambiguity_warnings.append(
                            f"Multiple form fields ({', '.join(field_ids)}) compete for package field '{target}'."
                        )
                        prop.requires_user_review = True

        return proposals

    def _map_single_field(self, field: InspectedField) -> FieldMappingProposal:
        # 1. Reject Password and Sensitive Fields Immediately
        if field.input_type == "password" or self._matches_pattern(
            field, r"\b(password|passwd|pin|ssn|social security|credit card|cvv|bank account)\b"
        ):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field=None,
                confidence="UNMATCHED",
                matching_evidence=["Excluded sensitive security or financial credential field."],
                ambiguity_warnings=["Sensitive field detected; automated mapping strictly prohibited."],
                requires_user_review=True,
            )

        # 2. File Uploads (CV / Resume / Cover Letter Attachment)
        if field.input_type == "file":
            if self._matches_pattern(field, r"\b(resume|cv|curriculum vitae)\b"):
                evidence = ["File upload matched resume/CV keywords in label/name."]
                return FieldMappingProposal(
                    field_id=field.field_id,
                    field_label=field.label,
                    dom_selector=field.dom_selector,
                    proposed_package_field="attachments.tailored_cv_pdf",
                    confidence="EXACT",
                    matching_evidence=evidence,
                    requires_user_review=True,
                    proposed_value_type="attachment_path",
                )
            if self._matches_pattern(field, r"\b(cover letter|letter)\b"):
                evidence = ["File upload matched cover letter keywords."]
                return FieldMappingProposal(
                    field_id=field.field_id,
                    field_label=field.label,
                    dom_selector=field.dom_selector,
                    proposed_package_field="attachments.cover_letter_pdf",
                    confidence="PROBABLE",
                    matching_evidence=evidence,
                    requires_user_review=True,
                    proposed_value_type="attachment_path",
                )
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field=None,
                confidence="UNMATCHED",
                matching_evidence=["Unrecognized file upload requirement."],
                ambiguity_warnings=["Unrecognized attachment field."],
                requires_user_review=True,
                proposed_value_type="attachment_path",
            )

        # 3. Candidate Name (Full, First, Last)
        if self._matches_pattern(field, r"\b(full name|legal name|candidate name|your name)\b") or (
            field.name and field.name.lower() in ("name", "fullname")
        ):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field="candidate_name",
                confidence="EXACT",
                matching_evidence=["Matched full candidate name pattern."],
                requires_user_review=False,
            )

        if self._matches_pattern(field, r"\b(first name|given name)\b") or (
            field.name and field.name.lower() in ("firstname", "fname")
        ):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field="candidate_name.first",
                confidence="EXACT",
                matching_evidence=["Matched first name pattern."],
                requires_user_review=False,
            )

        if self._matches_pattern(field, r"\b(last name|surname|family name)\b") or (
            field.name and field.name.lower() in ("lastname", "lname")
        ):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field="candidate_name.last",
                confidence="EXACT",
                matching_evidence=["Matched last name pattern."],
                requires_user_review=False,
            )

        # 4. Email Address
        if field.input_type == "email" or self._matches_pattern(field, r"\b(email|e-mail|email address)\b"):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field="candidate_email",
                confidence="EXACT",
                matching_evidence=["Matched email input type or label pattern."],
                requires_user_review=False,
            )

        # 5. Phone Number
        if field.input_type == "tel" or self._matches_pattern(field, r"\b(phone|mobile|telephone|cell phone|phone number)\b"):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field="candidate_phone",
                confidence="EXACT",
                matching_evidence=["Matched telephone input type or label pattern."],
                requires_user_review=False,
            )

        # 6. Cover Letter Text Area
        if field.element_tag == "textarea" and self._matches_pattern(field, r"\b(cover letter|letter of motivation)\b"):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field="cover_letter.text",
                confidence="EXACT",
                matching_evidence=["Textarea matched cover letter keywords."],
                requires_user_review=True,
            )

        # 7. Education Fields (University, Degree, Graduation Year)
        if self._matches_pattern(field, r"\b(university|college|school|institution)\b"):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field="education.institution",
                confidence="PROBABLE",
                matching_evidence=["Matched educational institution keywords."],
                requires_user_review=True,
            )

        if self._matches_pattern(field, r"\b(degree|major|field of study|branch)\b"):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field="education.degree",
                confidence="PROBABLE",
                matching_evidence=["Matched degree/major keywords."],
                requires_user_review=True,
            )

        if self._matches_pattern(field, r"\b(graduation year|grad year|year of completion|passing year)\b"):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field="education.graduation_year",
                confidence="EXACT",
                matching_evidence=["Matched graduation year keywords."],
                requires_user_review=True,
                proposed_value_type="number",
            )

        # 8. Web URLs (LinkedIn, GitHub, Portfolio)
        if self._matches_pattern(field, r"\b(linkedin|linkedin profile|linkedin url)\b"):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field="candidate_urls.linkedin",
                confidence="EXACT",
                matching_evidence=["Matched LinkedIn URL pattern."],
                requires_user_review=False,
            )

        if self._matches_pattern(field, r"\b(github|github profile|github url)\b"):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field="candidate_urls.github",
                confidence="EXACT",
                matching_evidence=["Matched GitHub URL pattern."],
                requires_user_review=False,
            )

        if self._matches_pattern(field, r"\b(portfolio|website|personal website)\b"):
            return FieldMappingProposal(
                field_id=field.field_id,
                field_label=field.label,
                dom_selector=field.dom_selector,
                proposed_package_field="candidate_urls.portfolio",
                confidence="PROBABLE",
                matching_evidence=["Matched portfolio/website keywords."],
                requires_user_review=False,
            )

        # 9. Application Package Grounded Questions Match
        if self.package and self.package.questions:
            best_q, best_score = self._match_question(field, self.package.questions)
            if best_q and best_score >= 0.7:
                conf = "EXACT" if best_score >= 0.9 else "PROBABLE"
                return FieldMappingProposal(
                    field_id=field.field_id,
                    field_label=field.label,
                    dom_selector=field.dom_selector,
                    proposed_package_field=f"questions.{best_q.question_id}",
                    confidence=conf,
                    matching_evidence=[f"Fuzzy-matched question: '{best_q.question_text}' (score: {best_score:.2f})"],
                    requires_user_review=True,
                )

        # 10. Default Unmatched
        return FieldMappingProposal(
            field_id=field.field_id,
            field_label=field.label,
            dom_selector=field.dom_selector,
            proposed_package_field=None,
            confidence="UNMATCHED",
            matching_evidence=["No deterministic association found."],
            ambiguity_warnings=["Field does not correspond to any known package material."],
            requires_user_review=True,
        )

    def _matches_pattern(self, field: InspectedField, pattern: str) -> bool:
        text_corpus = f"{field.label} {field.name or ''} {field.field_id} {field.placeholder or ''} {field.accessible_name or ''} {field.field_group or ''}".lower()
        return bool(re.search(pattern, text_corpus, re.IGNORECASE))

    def _match_question(self, field: InspectedField, questions: list[Any]) -> tuple[Any | None, float]:
        field_text = re.sub(r"[^\w\s]", "", field.label.lower())
        best_match = None
        highest_score = 0.0

        for q in questions:
            q_text = re.sub(r"[^\w\s]", "", q.question_text.lower())
            if not q_text or not field_text:
                continue

            # Word overlap Jaccard similarity
            words_field = set(field_text.split())
            words_q = set(q_text.split())
            intersection = len(words_field.intersection(words_q))
            union = len(words_field.union(words_q))
            score = intersection / union if union > 0 else 0.0

            if score > highest_score:
                highest_score = score
                best_match = q

        return best_match, highest_score
