"""Command-line entry point for the requirements auditor."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .analyzer import AnalyzerError, analyze_document
from .loader import load_document
from .reporter import (
    ReportMetadata,
    build_diagnostic_report,
    build_report,
    get_project_version,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Статическая проверка требований финтех-документа с помощью Gemini."
    )
    parser.add_argument("--input", required=True, help="Путь к .md, .txt, .pdf или .docx документу.")
    parser.add_argument("--output", required=True, help="Путь для Markdown-отчёта.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = Path(args.input).expanduser()
    output_path = Path(args.output).expanduser()

    try:
        if input_path.resolve() == output_path.resolve():
            print("Ошибка: путь отчёта не должен совпадать с исходным документом.", file=sys.stderr)
            return 2
    except OSError:
        print("Ошибка: не удалось проверить пути входного файла и отчёта.", file=sys.stderr)
        return 2

    loaded = load_document(input_path)
    if not loaded.success:
        print(f"Ошибка загрузки ({loaded.error_code}): {loaded.diagnostics[0]}", file=sys.stderr)
        return 2

    project_dir = Path(__file__).resolve().parents[1]
    try:
        analysis, model_name = analyze_document(loaded.text, project_dir=project_dir)
    except AnalyzerError as exc:
        if exc.retry_diagnostic is not None:
            try:
                diagnostic_report = build_diagnostic_report(
                    input_path=str(input_path),
                    diagnostic=exc.retry_diagnostic,
                    generated_at=datetime.now(timezone.utc),
                    version=get_project_version(project_dir),
                )
                _write_report_atomically(output_path, diagnostic_report)
            except OSError as write_error:
                print(
                    f"Не удалось сохранить диагностический отчёт ({type(write_error).__name__}). "
                    "Проверьте путь и права на запись.",
                    file=sys.stderr,
                )
                return 4
            print(f"Диагностический отчёт сохранён: {output_path}")
        print(f"Ошибка анализа: {exc}", file=sys.stderr)
        return 3

    try:
        report = build_report(
            analysis,
            ReportMetadata(
                input_path=str(input_path),
                model_name=model_name,
                generated_at=datetime.now(timezone.utc),
                version=get_project_version(project_dir),
            ),
        )
        _write_report_atomically(output_path, report)
    except OSError as exc:
        print(
            f"Не удалось сохранить отчёт ({type(exc).__name__}). "
            "Проверьте путь и права на запись.",
            file=sys.stderr,
        )
        return 4

    print(f"Проверка завершена. Отчёт сохранён: {output_path}")
    return 0


def _write_report_atomically(output_path: Path, report: str) -> None:
    parent = output_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_name = temp_file.name
            temp_file.write(report)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        Path(temp_name).replace(output_path)
    finally:
        if temp_name:
            try:
                Path(temp_name).unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())