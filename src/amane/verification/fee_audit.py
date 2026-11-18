"""Deterministic, rule-based recruitment fee and scam red-flag audit."""

from __future__ import annotations

import re
from typing import Any

from amane.verification.models import FeeAuditResult, get_utc_now_iso

# Regex patterns identifying high-risk recruitment fee indicators
FEE_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "TRAINING_FEE",
        "HIGH",
        re.compile(
            r"\b(training\s+fees?|pay\s+for\s+training|training\s+charges?|course\s+fees?|certification\s+fees?|onboarding\s+fees?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SECURITY_DEPOSIT",
        "HIGH",
        re.compile(
            r"(?<!direct\s)\b(security\s+deposit|refundable\s+deposit|laptop\s+deposit|equipment\s+deposit|asset\s+deposit)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "APPLICATION_PROCESSING_FEE",
        "HIGH",
        re.compile(
            r"\b(registration\s+fees?|processing\s+fees?|application\s+fees?|interview\s+fees?|selection\s+fees?|exam\s+fees?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PAYMENT_BEFORE_OFFER",
        "HIGH",
        re.compile(
            r"\b(pay\s+before\s+interview|payment\s+required\s+before|pay\s+for\s+placement|placement\s+fees?|job\s+guarantee\s+fees?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PERSONAL_PAYMENT_CHANNEL",
        "HIGH",
        re.compile(
            r"\b(transfer\s+to\s+personal\s+account|send\s+money\s+via\s+gpay|phonepe\s+transfer|upi\s+to\s+personal|usdt|crypto\s+transfer|gift\s+cards?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "AMBIGUOUS_DEPOSIT",
        "MEDIUM",
        re.compile(
            r"(?<!direct\s)(?<!salary\s)(?<!payroll\s)\b(mandatory\s+deposit|initial\s+deposit|cash\s+deposit)\b",
            re.IGNORECASE,
        ),
    ),
]

# Legitimate phrases that should negate false positive fee alarms
LEGITIMATE_PHRASES: list[re.Pattern[str]] = [
    re.compile(r"\b(no\s+fees?|never\s+charge\s+any\s+fee|fee[- ]free|free\s+of\s+charge|direct\s+deposit)\b", re.IGNORECASE),
]

MIN_AUDITABLE_CHAR_LENGTH: int = 50


class FeeAuditor:
    """Scans job descriptions for recruitment fee demands, deposits, and payment red flags."""

    def audit(self, description_text: str | None, title: str | None = None) -> FeeAuditResult:
        """Evaluate text for recruitment fee indicators.

        Rules:
        - If description is empty or truncated (< 50 chars), returns UNKNOWN.
        - If fee/deposit patterns match, extracts context and returns INDICATORS_FOUND.
        - If no patterns match, returns NO_INDICATORS_FOUND (explicitly noting that absence of keywords does not certify fee-free status).
        """
        combined_text = f"{title or ''}\n{description_text or ''}".strip()
        now = get_utc_now_iso()

        if not description_text or len(description_text.strip()) < MIN_AUDITABLE_CHAR_LENGTH:
            return FeeAuditResult(
                status="UNKNOWN",
                flagged_phrases=[],
                risk_level="NONE",
                explanation="Job description is absent, empty, or truncated (< 50 characters); fee audit inconclusive.",
                audited_at=now,
            )

        # Check for explicit fee-free employer disclosure
        has_fee_free_statement = any(pat.search(combined_text) for pat in LEGITIMATE_PHRASES)

        flagged: list[dict[str, str]] = []
        highest_risk = "NONE"

        for category, severity, pattern in FEE_PATTERNS:
            for match in pattern.finditer(combined_text):
                matched_phrase = match.group(0)
                # Avoid flagging 'deposit' if immediately preceded by direct/payroll
                start = max(0, match.start() - 30)
                end = min(len(combined_text), match.end() + 30)
                context_snippet = combined_text[start:end].replace("\n", " ").strip()

                flagged.append(
                    {
                        "category": category,
                        "severity": severity,
                        "matched_text": matched_phrase,
                        "context": f"...{context_snippet}...",
                    }
                )
                if severity == "HIGH":
                    highest_risk = "HIGH"
                elif severity == "MEDIUM" and highest_risk != "HIGH":
                    highest_risk = "MEDIUM"

        if flagged:
            status = "INDICATORS_FOUND"
            explanation = (
                f"Identified {len(flagged)} suspicious recruitment fee or deposit indicator(s). "
                f"Requires manual verification before applying."
            )
        else:
            status = "NO_INDICATORS_FOUND"
            if has_fee_free_statement:
                explanation = "No recruitment fee indicators found; posting includes explicit fee-free hiring language."
            else:
                explanation = (
                    "No recruitment fee indicators detected in description. Note: absence of fee keywords "
                    "does not conclusively guarantee that an opportunity is fee-free."
                )

        return FeeAuditResult(
            status=status,
            flagged_phrases=flagged,
            risk_level=highest_risk,
            explanation=explanation,
            audited_at=now,
        )
