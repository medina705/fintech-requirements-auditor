"""Strict Pydantic schemas for evidence-based requirement analysis."""

from __future__ import annotations

import re
import unicodedata
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ReviewStatus(str, Enum):
    PASS = "соответствует"
    PARTIAL = "частично соответствует"
    FAIL = "не соответствует"
    INSUFFICIENT = "недостаточно данных"


class IndividualCriterion(str, Enum):
    NECESSARY = "необходимость"
    APPROPRIATE = "соответствие уровню детализации"
    UNAMBIGUOUS = "однозначность"
    COMPLETE = "завершённость формулировки"
    SINGULAR = "атомарность"
    FEASIBLE = "осуществимость"
    IMPLEMENTATION_FREE = "независимость от реализации"
    VERIFIABLE = "проверяемость"
    CORRECT = "корректность"


ISO_SET_STANDARD = "ISO/IEC/IEEE 29148:2018, п. 5.2.6"
IEEE_830_STANDARD = "IEEE Std 830-1998, п. 4.3"

ISO_SET_CRITERIA = (
    "полнота",
    "непротиворечивость",
    "осуществимость",
    "понятность",
    "возможность валидации",
    "корректность",
    "независимость от реализации",
    "прослеживаемость",
)

IEEE_830_CRITERIA = (
    "корректность",
    "однозначность",
    "полнота",
    "непротиворечивость",
    "ранжирование по важности или стабильности",
    "проверяемость",
    "изменяемость",
    "прослеживаемость",
)

SetStandard = Literal[
    "ISO/IEC/IEEE 29148:2018, п. 5.2.6",
    "IEEE Std 830-1998, п. 4.3",
]

ReadinessVerdict = Literal[
    "готово к разработке",
    "условно готово после правок",
    "не готово к разработке",
    "недостаточно данных",
]

FixPriority = Literal["P0 — критический", "P1 — высокий", "P2 — средний", "P3 — низкий"]


class Requirement(StrictModel):
    id: str = Field(pattern=r"^R-\d{3,}$")
    text: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class IndividualCriterionReview(StrictModel):
    criterion: IndividualCriterion
    status: ReviewStatus
    finding: str = Field(min_length=8)
    evidence_quote: str = Field(min_length=1)
    recommendation: str


class RequirementReview(StrictModel):
    requirement_id: str = Field(pattern=r"^R-\d{3,}$")
    overall_status: ReviewStatus
    checks: list[IndividualCriterionReview] = Field(min_length=len(IndividualCriterion))

    @model_validator(mode="after")
    def has_each_individual_criterion_once(self) -> "RequirementReview":
        actual = [check.criterion for check in self.checks]
        expected = set(IndividualCriterion)
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError("Каждое требование должно иметь ровно одну оценку по всем критериям п. 5.2.5.")
        return self


class WholeSetCriterionReview(StrictModel):
    standard: SetStandard
    criterion: str = Field(min_length=1)
    status: ReviewStatus
    finding: str = Field(min_length=8)
    evidence_quotes: list[str] = Field(min_length=1)
    recommendation: str

    @model_validator(mode="after")
    def criterion_belongs_to_standard(self) -> "WholeSetCriterionReview":
        allowed = {
            ISO_SET_STANDARD: ISO_SET_CRITERIA,
            IEEE_830_STANDARD: IEEE_830_CRITERIA,
        }[self.standard]
        if self.criterion not in allowed:
            raise ValueError(f"Неизвестный критерий для {self.standard}: {self.criterion}")
        return self


class EvidenceStatement(StrictModel):
    text: str = Field(min_length=1)
    evidence_quotes: list[str] = Field(min_length=1)


class AnalysisSummary(StrictModel):
    overview: EvidenceStatement
    strengths: list[EvidenceStatement]
    main_gaps: list[EvidenceStatement]


class Readiness(StrictModel):
    verdict: ReadinessVerdict
    rationale: str = Field(min_length=1)
    evidence_quotes: list[str] = Field(min_length=1)


class PriorityFix(StrictModel):
    priority: FixPriority
    requirement_ids: list[str]
    issue: str = Field(min_length=1)
    recommended_change: str = Field(min_length=1)
    evidence_quote: str = Field(min_length=1)


class RequirementExtractionResult(StrictModel):
    document_title: str = Field(min_length=1)
    requirements: list[Requirement]

    @model_validator(mode="after")
    def requirement_ids_are_unique(self) -> "RequirementExtractionResult":
        ids = [requirement.id for requirement in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("ID требований должны быть уникальными.")
        return self


class RequirementReviewBatch(StrictModel):
    reviews: list[RequirementReview]

    @model_validator(mode="after")
    def review_ids_are_unique(self) -> "RequirementReviewBatch":
        ids = [review.requirement_id for review in self.reviews]
        if len(ids) != len(set(ids)):
            raise ValueError("Для каждого требования должна быть только одна проверка.")
        return self


class AggregateAssessment(StrictModel):
    set_checks: list[WholeSetCriterionReview]
    summary: AnalysisSummary
    readiness: Readiness
    priority_fixes: list[PriorityFix]

    @model_validator(mode="after")
    def set_criteria_are_complete(self) -> "AggregateAssessment":
        expected_by_standard = {
            ISO_SET_STANDARD: set(ISO_SET_CRITERIA),
            IEEE_830_STANDARD: set(IEEE_830_CRITERIA),
        }
        actual_by_standard = {standard: [] for standard in expected_by_standard}
        for check in self.set_checks:
            actual_by_standard[check.standard].append(check.criterion)
        for standard, expected in expected_by_standard.items():
            actual = actual_by_standard[standard]
            if len(actual) != len(expected) or set(actual) != expected:
                raise ValueError(f"Набор критериев {standard} должен быть проверен ровно по одному разу.")
        if len(self.set_checks) != sum(map(len, expected_by_standard.values())):
            raise ValueError("Ответ содержит повторяющиеся проверки всего набора требований.")
        return self


class AnalysisResult(StrictModel):
    document_title: str = Field(min_length=1)
    requirements: list[Requirement]
    requirement_reviews: list[RequirementReview]
    set_checks: list[WholeSetCriterionReview]
    summary: AnalysisSummary
    readiness: Readiness
    priority_fixes: list[PriorityFix]

    @model_validator(mode="after")
    def analysis_is_complete_and_referentially_valid(self) -> "AnalysisResult":
        requirement_ids = [requirement.id for requirement in self.requirements]
        review_ids = [review.requirement_id for review in self.requirement_reviews]
        if len(requirement_ids) != len(set(requirement_ids)):
            raise ValueError("ID требований должны быть уникальными.")
        if len(review_ids) != len(set(review_ids)):
            raise ValueError("Для каждого требования должна быть только одна проверка.")
        if set(requirement_ids) != set(review_ids):
            raise ValueError("Проверки должны ссылаться ровно на требования из нарезки.")

        for fix in self.priority_fixes:
            if not set(fix.requirement_ids).issubset(set(requirement_ids)):
                raise ValueError("Исправление ссылается на неизвестный ID требования.")

        expected_by_standard = {
            ISO_SET_STANDARD: set(ISO_SET_CRITERIA),
            IEEE_830_STANDARD: set(IEEE_830_CRITERIA),
        }
        actual_by_standard = {standard: [] for standard in expected_by_standard}
        for check in self.set_checks:
            actual_by_standard[check.standard].append(check.criterion)
        for standard, expected in expected_by_standard.items():
            actual = actual_by_standard[standard]
            if len(actual) != len(expected) or set(actual) != expected:
                raise ValueError(f"Набор критериев {standard} должен быть проверен ровно по одному разу.")
        if len(self.set_checks) != sum(map(len, expected_by_standard.values())):
            raise ValueError("Ответ содержит повторяющиеся проверки всего набора требований.")
        return self


def validate_citations(source_text: str, analysis: AnalysisResult) -> None:
    """Normalize citations to exact source excerpts and reject unsupported quotations."""

    invalid: list[str] = []
    requirements_by_id = {requirement.id: requirement for requirement in analysis.requirements}

    def repair(label: str, quote: str, fallback_quote: str | None = None) -> str:
        exact_quote = _find_source_quote(source_text, quote)
        if exact_quote is None and fallback_quote:
            exact_quote = _find_source_quote(source_text, fallback_quote)
        if exact_quote is None:
            invalid.append(label)
            return quote
        return exact_quote

    for requirement in analysis.requirements:
        requirement.quote = repair(f"{requirement.id}: цитата требования", requirement.quote)
    for review in analysis.requirement_reviews:
        source_requirement_quote = requirements_by_id[review.requirement_id].quote
        for check in review.checks:
            check.evidence_quote = repair(
                f"{review.requirement_id}: {check.criterion.value}",
                check.evidence_quote,
                fallback_quote=source_requirement_quote,
            )
    for check in analysis.set_checks:
        fallback_quote = _relevant_requirement_quote(
            check.finding,
            analysis.requirements,
            source_text,
        )
        check.evidence_quotes = [
            repair(f"{check.standard}: {check.criterion}", quote, fallback_quote)
            for quote in check.evidence_quotes
        ]
    for claim in (
        [analysis.summary.overview]
        + analysis.summary.strengths
        + analysis.summary.main_gaps
    ):
        fallback_quote = _relevant_requirement_quote(
            claim.text,
            analysis.requirements,
            source_text,
        )
        claim.evidence_quotes = [
            repair("сводка", quote, fallback_quote) for quote in claim.evidence_quotes
        ]
    readiness_fallback = _relevant_requirement_quote(
        analysis.readiness.rationale,
        analysis.requirements,
        source_text,
    )
    analysis.readiness.evidence_quotes = [
        repair("вердикт готовности", quote, readiness_fallback)
        for quote in analysis.readiness.evidence_quotes
    ]
    for fix in analysis.priority_fixes:
        fallback_quote = _relevant_requirement_quote(
            f"{fix.issue} {fix.recommended_change}",
            analysis.requirements,
            source_text,
            fix.requirement_ids,
        )
        fix.evidence_quote = repair(
            f"исправление {fix.priority}",
            fix.evidence_quote,
            fallback_quote,
        )

    if invalid:
        sample = ", ".join(invalid[:5])
        remainder = " и другие" if len(invalid) > 5 else ""
        raise ValueError(f"Цитаты не найдены в исходном тексте: {sample}{remainder}.")


def _relevant_requirement_quote(
    context: str,
    requirements: list[Requirement],
    source_text: str,
    preferred_ids: list[str] | None = None,
) -> str:
    """Choose a source-backed requirement excerpt when a generated citation is not exact."""

    by_id = {requirement.id: requirement for requirement in requirements}
    for requirement_id in preferred_ids or []:
        requirement = by_id.get(requirement_id)
        if requirement and _find_source_quote(source_text, requirement.quote):
            return requirement.quote

    if not requirements:
        for line in source_text.splitlines():
            excerpt = line.strip()
            if excerpt and _find_source_quote(source_text, excerpt):
                return excerpt
        return ""

    stop_words = {
        "это", "для", "или", "при", "что", "как", "его", "она", "они",
        "the", "and", "for", "with", "from", "this", "that",
    }

    def tokens(value: str) -> set[str]:
        return {
            unicodedata.normalize("NFKC", token).casefold().replace("ё", "е")
            for token in re.findall(r"\w+", value, flags=re.UNICODE)
            if len(token) > 2 and token.casefold() not in stop_words
        }

    context_tokens = tokens(context)
    best_requirement = requirements[0]
    best_score = -1
    for requirement in requirements:
        candidate_tokens = tokens(requirement.text + " " + requirement.quote)
        score = len(context_tokens & candidate_tokens)
        if score > best_score:
            best_requirement = requirement
            best_score = score
    return best_requirement.quote


def _find_source_quote(source: str, quote: str) -> str | None:
    if quote and quote in source:
        return quote

    token_pattern = re.compile(r"\w+", flags=re.UNICODE)
    ellipsis_pattern = re.compile(r"\[\s*(?:\.{3,}|…)\s*\]|\.{3,}|…")

    def tokens_with_spans(value: str) -> list[tuple[str, int, int]]:
        return [
            (
                unicodedata.normalize("NFKC", match.group()).casefold().replace("ё", "е"),
                match.start(),
                match.end(),
            )
            for match in token_pattern.finditer(value)
        ]

    source_tokens = tokens_with_spans(source)
    quote_parts = ellipsis_pattern.split(quote)
    quote_part_tokens = [
        [token for token, _, _ in tokens_with_spans(part)]
        for part in quote_parts
    ]
    quote_part_tokens = [tokens for tokens in quote_part_tokens if tokens]
    if not quote_part_tokens:
        return None

    def find_part(part_tokens: list[str], minimum_start: int = 0) -> tuple[int, int] | None:
        width = len(part_tokens)
        for start in range(minimum_start, len(source_tokens) - width + 1):
            candidate = source_tokens[start : start + width]
            if [token for token, _, _ in candidate] == part_tokens:
                return start, start + width - 1
        return None

    if len(quote_part_tokens) == 1:
        match = find_part(quote_part_tokens[0])
        if match:
            return source[source_tokens[match[0]][1] : source_tokens[match[1]][2]]
        return None

    ordered_matches: list[tuple[int, int]] = []
    cursor = 0
    all_ordered = True
    for part_tokens in quote_part_tokens:
        match = find_part(part_tokens, cursor)
        if match is None:
            all_ordered = False
            break
        ordered_matches.append(match)
        cursor = match[1] + 1
    if all_ordered:
        start = source_tokens[ordered_matches[0][0]][1]
        end = source_tokens[ordered_matches[-1][1]][2]
        if end - start <= 250:
            return source[start:end]

    exact_parts = []
    for part_tokens in quote_part_tokens:
        match = find_part(part_tokens)
        if match:
            exact_parts.append(
                (
                    len(part_tokens),
                    source_tokens[match[0]][1],
                    source_tokens[match[1]][2],
                )
            )
    if exact_parts:
        _, start, end = max(exact_parts, key=lambda item: item[0])
        return source[start:end]
    return None