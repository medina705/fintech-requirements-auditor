"""Safe text extraction for supported requirements-document formats."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path


SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf", ".docx"}


@dataclass(frozen=True)
class LoadResult:
    """A document load outcome with user-readable diagnostics."""

    success: bool
    path: str
    file_type: str | None
    text: str
    diagnostics: tuple[str, ...]
    error_code: str | None = None


def _failure(
    path: Path,
    code: str,
    diagnostic: str,
    file_type: str | None = None,
) -> LoadResult:
    return LoadResult(
        success=False,
        path=str(path),
        file_type=file_type,
        text="",
        diagnostics=(diagnostic,),
        error_code=code,
    )


def load_document(path: str | Path) -> LoadResult:
    """Read a supported document without letting file errors crash the caller."""

    try:
        source_path = Path(path).expanduser()
    except (TypeError, ValueError, OSError):
        return _failure(Path("."), "invalid_path", "Указан некорректный путь к файлу.")

    suffix = source_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        return _failure(
            source_path,
            "unsupported_format",
            "Неподдерживаемый формат. Используйте .md, .txt, .pdf или .docx.",
            suffix or None,
        )

    try:
        if not source_path.exists():
            return _failure(
                source_path,
                "file_not_found",
                "Файл не найден. Проверьте путь и повторите запуск.",
                suffix,
            )
        if not source_path.is_file():
            return _failure(
                source_path,
                "not_a_file",
                "Указанный путь не является обычным файлом.",
                suffix,
            )
        if source_path.stat().st_size == 0:
            return _failure(
                source_path,
                "empty_file",
                "Файл пустой: в нём нет текста для проверки.",
                suffix,
            )

        if suffix in {".md", ".txt"}:
            text = source_path.read_text(encoding="utf-8-sig")
        elif suffix == ".pdf":
            text = _read_pdf(source_path)
        else:
            text = _read_docx(source_path)
    except UnicodeDecodeError:
        return _failure(
            source_path,
            "invalid_encoding",
            "Не удалось прочитать текст в кодировке UTF-8. Сохраните документ как UTF-8 и повторите запуск.",
            suffix,
        )
    except PermissionError:
        return _failure(
            source_path,
            "permission_denied",
            "Нет разрешения на чтение файла.",
            suffix,
        )
    except OSError:
        return _failure(
            source_path,
            "read_error",
            "Операционная система не смогла прочитать файл.",
            suffix,
        )
    except Exception as exc:
        format_name = "PDF" if suffix == ".pdf" else "DOCX"
        return _failure(
            source_path,
            "corrupt_file",
            f"Не удалось разобрать файл {format_name}: {type(exc).__name__}. Проверьте, что файл не повреждён.",
            suffix,
        )

    normalized_text = text.strip()
    if not normalized_text:
        return _failure(
            source_path,
            "no_extractable_text",
            "В документе не найден текст для проверки. Для сканированного PDF сначала выполните распознавание текста (OCR).",
            suffix,
        )

    return LoadResult(
        success=True,
        path=str(source_path),
        file_type=suffix,
        text=normalized_text,
        diagnostics=("Текст успешно извлечён.",),
    )


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    pypdf_logger = logging.getLogger("pypdf")
    previous_log_level = pypdf_logger.level
    pypdf_logger.setLevel(logging.ERROR)
    try:
        reader = PdfReader(str(path), strict=False)
        if reader.is_encrypted:
            try:
                if reader.decrypt("") == 0:
                    raise ValueError("PDF защищён паролем")
            except Exception as exc:
                raise ValueError("PDF защищён паролем") from exc

        page_text: list[str] = []
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                page_text.append(extracted)
        return "\n\n".join(page_text)
    finally:
        pypdf_logger.setLevel(previous_log_level)


def _read_docx(path: Path) -> str:
    from docx import Document

    document = Document(str(path))
    pieces = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                pieces.append(" | ".join(cells))
    return "\n".join(pieces)