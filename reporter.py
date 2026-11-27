"""Deterministic Russian Markdown report generation."""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .analyzer import RetryDiagnostic
from .schemas import (
    IEEE_830_CRITERIA,
    IEEE_830_STANDARD,
    ISO_SET_CRITERIA,
    ISO_SET_STANDARD,
    AnalysisResult,
    IndividualCriterion,
    ReviewStatus,
)


@dataclass(frozen=True)
class ReportMetadata:
    input_path: str
    model_name: str
    generated_at: datetime
    version: str


def get_project_version(project_dir: Path | None = None) -> str:
    """Use the nearest repository tag/commit when available, otherwise v1.0.0."""

    base_dir = project_dir or Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "describe", "--tags", "--always"],
            cwd=base_dir,
            capture_output=True,
            check=True,
            text=True,
            timeout=2,
        )
        version = result.stdout.strip()
        return version or "v1.0.0"
    except (OSError, subprocess.SubprocessError):
        return "v1.0.0"


def build_report(analysis: AnalysisResult, metadata: ReportMetadata) -> str:
    """Build the report without asking the model to calculate any metrics."""

    requirement_reviews = {
        review.requirement_id: review for review in analysis.requirement_reviews
    }
    requirement_status_counts = Counter(
        review.overall_status.value for review in analysis.requirement_reviews
    )
    all_individual_checks = [
        check
        for review in analysis.requirement_reviews
        for check in review.checks
    ]
    individual_status_counts = Counter(check.status.value for check in all_individual_checks)
    set_status_counts = Counter(check.status.value for check in analysis.set_checks)

    lines = [
        "# Отчёт статической проверки требований",
        "",
        "## Паспорт прогона",
        "",
        f"- **Документ:** {escape_inline(Path(metadata.input_path).name)}",
        f"- **Время запуска (UTC):** {metadata.generated_at.astimezone(timezone.utc).isoformat(timespec='seconds')}",
        f"- **Версия проекта:** {escape_inline(metadata.version)}",
        f"- **Модель:** {escape_inline(metadata.model_name)}",
        "- **Проверка цитат:** все приведённые цитаты сверены с извлечённым текстом документа",
        "- **Тип проверки:** статический анализ требований; не является юридическим заключением или сертификацией",
        "",
        "## Нарезка требований",
        "",
    ]

    if analysis.requirements:
        lines.extend(
            [
                "| ID | Цитата из документа | Формулировка требования |",
                "|---|---|---|",
            ]
        )
        for requirement in analysis.requirements:
            lines.append(
                "| "
                + " | ".join(
                    (
                        escape_table(requirement.id),
                        escape_table(requirement.quote),
                        escape_table(requirement.text),
                    )
                )
                + " |"
            )
    else:
        lines.append("В исходном документе не выделено ни одного требования.")
    lines.extend(["", "## Проверка каждого требования", ""])

    if analysis.requirements:
        criterion_order = {
            criterion: index for index, criterion in enumerate(IndividualCriterion)
        }
        for requirement in analysis.requirements:
            review = requirement_reviews[requirement.id]
            lines.extend(
                [
                    f"### {escape_inline(requirement.id)} — {escape_inline(requirement.text)}",
                    "",
                    f"**Общая оценка:** {review.overall_status.value}",
                    "",
                    "| Критерий ISO/IEC/IEEE 29148:2018, п. 5.2.5 | Оценка | Цитата-основание | Вывод | Рекомендуемое действие |",
                    "|---|---|---|---|---|",
                ]
            )
            for check in sorted(review.checks, key=lambda item: criterion_order[item.criterion]):
                lines.append(
                    "| "
                    + " | ".join(
                        (
                            escape_table(check.criterion.value),
                            escape_table(check.status.value),
                            escape_table(check.evidence_quote),
                            escape_table(check.finding),
                            escape_table(check.recommendation or "—"),
                        )
                    )
                    + " |"
                )
            lines.append("")
    else:
        lines.extend(["Нет выделенных требований для индивидуальной проверки.", ""])

    lines.extend(["## Проверка всего набора требований", ""])
    for standard, criteria in (
        (ISO_SET_STANDARD, ISO_SET_CRITERIA),
        (IEEE_830_STANDARD, IEEE_830_CRITERIA),
    ):
        lines.extend(
            [
                f"### {standard}",
                "",
                "| Критерий | Оценка | Цитаты-основания | Вывод | Рекомендуемое действие |",
                "|---|---|---|---|---|",
            ]
        )
        checks_by_criterion = {
            check.criterion: check
            for check in analysis.set_checks
            if check.standard == standard
        }
        for criterion in criteria:
            check = checks_by_criterion[criterion]
            evidence = "<br>".join(escape_table(quote) for quote in check.evidence_quotes)
            lines.append(
                "| "
                + " | ".join(
                    (
                        escape_table(check.criterion),
                        escape_table(check.status.value),
                        evidence,
                        escape_table(check.finding),
                        escape_table(check.recommendation or "—"),
                    )
                )
                + " |"
            )
        lines.append("")

    passing_count = individual_status_counts[ReviewStatus.PASS.value]
    total_individual = len(all_individual_checks)
    pass_rate = (passing_count / total_individual * 100) if total_individual else 0.0
    citation_count = sum(1 for requirement in analysis.requirements if requirement.quote)
    lines.extend(
        [
            "## Сводка",
            "",
            f"**Обзор:** {render_statement(analysis.summary.overview)}",
            "",
            "### Метрики, рассчитанные программой",
            "",
            f"- Выделено требований: **{len(analysis.requirements)}**.",
            "- Общая оценка требований: "
            + "; ".join(
                f"{status}: {requirement_status_counts[status]}"
                for status in (item.value for item in ReviewStatus)
            )
            + ".",
            f"- Индивидуальных критериев оценено: **{total_individual}**; полностью соответствует: **{passing_count}** ({pass_rate:.1f}%).",
            "- Результаты индивидуальных критериев: "
            + "; ".join(
                f"{status}: {individual_status_counts[status]}"
                for status in (item.value for item in ReviewStatus)
            )
            + ".",
            "- Результаты критериев набора: "
            + "; ".join(
                f"{status}: {set_status_counts[status]}"
                for status in (item.value for item in ReviewStatus)
            )
            + ".",
            f"- Требования с цитатой из документа: **{citation_count} из {len(analysis.requirements)}**.",
            "",
            "### Сильные стороны",
            "",
        ]
    )
    lines.extend(render_statements(analysis.summary.strengths, "В отчёте не отмечено подтверждённых сильных сторон."))
    lines.extend(["", "### Основные пробелы", ""])
    lines.extend(render_statements(analysis.summary.main_gaps, "В отчёте не отмечено конкретных пробелов."))

    lines.extend(
        [
            "",
            "## Итог",
            "",
            f"**Вердикт готовности к разработке:** {analysis.readiness.verdict}.",
            "",
            f"{escape_inline(analysis.readiness.rationale)}",
            "",
            "**Цитаты-основания:**",
        ]
    )
    lines.extend(f"- {escape_inline(quote)}" for quote in analysis.readiness.evidence_quotes)
    lines.extend(["", "### Приоритеты правок", ""])
    priority_rank = {"P0 — критический": 0, "P1 — высокий": 1, "P2 — средний": 2, "P3 — низкий": 3}
    ordered_fixes = sorted(
        enumerate(analysis.priority_fixes),
        key=lambda item: (priority_rank[item[1].priority], item[0]),
    )
    if ordered_fixes:
        for _, fix in ordered_fixes:
            ids = ", ".join(fix.requirement_ids) if fix.requirement_ids else "весь набор"
            lines.extend(
                [
                    f"- **{fix.priority} — {escape_inline(fix.issue)}** (затронуты: {escape_inline(ids)}).",
                    f"  - Действие: {escape_inline(fix.recommended_change)}",
                    f"  - Цитата: {escape_inline(fix.evidence_quote)}",
                ]
            )
    else:
        lines.append("Приоритетные исправления не сформированы.")
    lines.append("")
    return "\n".join(lines)


def build_diagnostic_report(
    input_path: str,
    diagnostic: RetryDiagnostic,
    generated_at: datetime,
    version: str,
) -> str:
    """Create an auditable report when every retryable Gemini attempt fails."""

    lines = [
        "# Диагностический отчёт запуска агента",
        "",
        "## Паспорт прогона",
        "",
        f"- **Входной документ:** {escape_inline(Path(input_path).name)}",
        f"- **Время формирования отчёта (UTC):** {generated_at.astimezone(timezone.utc).isoformat(timespec='seconds')}",
        f"- **Версия проекта:** {escape_inline(version)}",
        f"- **Последовательность моделей:** {escape_inline(' → '.join(diagnostic.models))}",
        f"- **Этап:** {escape_inline(diagnostic.stage)}",
        f"- **Попыток выполнено:** {len(diagnostic.attempts)}",
        f"- **Паузы между попытками:** {', '.join(f'{delay} сек' for delay in diagnostic.retry_delays_seconds)}",
        "- **Минимальный интервал между запросами:** 4,5 сек",
        "",
        "## Результат",
        "",
        "Анализ документа не завершён: попытки указанного этапа завершились временной ошибкой Gemini. "
        "Обычный отчёт по требованиям не сформирован.",
        "",
        "## Время и результат каждой попытки",
        "",
        "| № | Модель | Статус | Начало (UTC) | Завершение (UTC) | Пауза после ошибки |",
        "|---:|---|---|---|---|---:|",
    ]

    for attempt in diagnostic.attempts:
        wait = f"{attempt.wait_after_seconds} сек" if attempt.wait_after_seconds is not None else "—"
        lines.append(
            "| "
            + " | ".join(
                (
                    str(attempt.number),
                    escape_table(attempt.model),
                    escape_table(attempt.status),
                    attempt.started_at.astimezone(timezone.utc).isoformat(timespec="seconds"),
                    attempt.finished_at.astimezone(timezone.utc).isoformat(timespec="seconds"),
                    wait,
                )
            )
            + " |"
        )

    lines.extend(["", "## Точные сообщения ошибок", ""])
    for attempt in diagnostic.attempts:
        lines.extend(
            [
                f"### Попытка {attempt.number} — {escape_inline(attempt.model)} ({escape_inline(attempt.status)})",
                "",
                markdown_code_block(attempt.error_message),
                "",
            ]
        )
    lines.extend(
        [
            "Значения секретов перед сохранением диагностических сообщений были замаскированы. "
            "Ключ API не записывался в этот файл.",
            "",
        ]
    )
    return "\n".join(lines)


def render_statement(statement: object) -> str:
    text = escape_inline(statement.text)
    quotes = "; ".join(f"«{escape_inline(quote)}»" for quote in statement.evidence_quotes)
    return f"{text} Цитаты: {quotes}."


def render_statements(statements: list[object], empty_message: str) -> list[str]:
    if not statements:
        return [empty_message]
    return [f"- {render_statement(statement)}" for statement in statements]


def escape_table(value: str) -> str:
    return escape_inline(value).replace("|", r"\|").replace("\n", "<br>")


def escape_inline(value: str) -> str:
    escaped = value.replace("\\", r"\\")
    for character in ("`", "*", "_", "[", "]", "<", ">"):
        escaped = escaped.replace(character, f"\\{character}")
    return escaped.replace("\r", "").replace("\n", " ")


def markdown_code_block(value: str) -> str:
    backtick_groups = re.findall(r"`+", value)
    fence = "`" * max(3, max((len(group) + 1 for group in backtick_groups), default=3))
    return f"{fence}text\n{value}\n{fence}"