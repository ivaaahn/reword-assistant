import csv
import hashlib
import io
import re
from typing import TYPE_CHECKING, Self

from reword_assistant.models import CardPayload
from reword_assistant.text_matching import is_placeholder_translation

if TYPE_CHECKING:
    from collections.abc import Sequence

CSV_FIELD_COUNT = 7
_CSV_DELIMITER = ";"
_CSV_LINE_TERMINATOR = "\n"

PAYLOAD_FIELD_NAMES: tuple[str, ...] = (
    "study_form",
    "ipa",
    "translation_ru",
    "example1_en",
    "example1_ru",
    "example2_en",
    "example2_ru",
)

IPA_BRACKETS_RE = re.compile(r"\[.*\S.*\]")
IPA_TENSE_LABEL_RE = re.compile(
    r"\b(?:"
    r"(?:past|present|future)\s+(?:simple|continuous|progressive|perfect)"
    r"|(?:past|present)\s+participle"
    r"|(?:simple|continuous|perfect)\s+(?:past|present|future)"
    r"|conditional|subjunctive|tense"
    r")\b",
    re.IGNORECASE,
)
_IPA_PHONETIC_SYMBOLS = frozenset(
    "\u02c8\u02cc\u026a\u025b\u00e6\u0251\u0254\u028a\u028c\u0259"
    "\u025c\u025a\u025d\u0283\u0292\u03b8\u00f0\u014b\u0279\u027e\u02d0"
)
_MIN_ORTHOGRAPHY_IPA_LEN = 5


class CsvFormatError(ValueError):
    """Raised when a ReWord CSV payload or document violates the CSV contract."""

    def __init__(
        self,
        message: str,
        *,
        row_index: int | None = None,
        errors: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.row_index = row_index
        self.errors = errors

    @classmethod
    def for_payload(cls, row_index: int, errors: tuple[str, ...]) -> Self:
        detail = "; ".join(errors)
        return cls(
            f"Row {row_index} has invalid card payload: {detail}",
            row_index=row_index,
            errors=errors,
        )

    @classmethod
    def for_column_count(cls, row_index: int, actual_count: int) -> Self:
        message = (
            f"Row {row_index} has {actual_count} columns; expected {CSV_FIELD_COUNT}"
        )
        return cls(message, row_index=row_index, errors=(message,))

    @classmethod
    def from_csv_error(cls, exc: csv.Error) -> Self:
        message = f"Malformed CSV input: {exc}"
        return cls(message, errors=(message,))

    @classmethod
    def for_quoting_mismatch(cls) -> Self:
        message = "CSV does not match strict ReWord quoting and line-terminator format"
        return cls(message, errors=(message,))


def _is_orthography_as_ipa(study_form: str, ipa: str) -> bool:
    ipa_inner = " ".join(ipa.strip()[1:-1].split())
    study_norm = " ".join(study_form.split())
    if not study_norm or ipa_inner.lower() != study_norm.lower():
        return False
    has_ascii_alpha = any(ch.isascii() and ch.isalpha() for ch in study_norm)
    is_non_short = " " in study_norm or len(study_norm) >= _MIN_ORTHOGRAPHY_IPA_LEN
    has_phonetic_symbols = any(ch in _IPA_PHONETIC_SYMBOLS for ch in ipa_inner)
    return has_ascii_alpha and is_non_short and not has_phonetic_symbols


def validate_card_payload(payload: CardPayload) -> tuple[str, ...]:
    errors: list[str] = []
    values = payload.to_row()
    for field_name, value in zip(PAYLOAD_FIELD_NAMES, values, strict=True):
        if not value.strip():
            errors.append(f"{field_name} must not be empty")
        elif "\n" in value or "\r" in value:
            errors.append(f"{field_name} must not contain newline characters")

    if payload.ipa.strip():
        if IPA_BRACKETS_RE.fullmatch(payload.ipa) is None:
            errors.append(
                "ipa must be enclosed in square brackets with non-empty content"
            )
        elif IPA_TENSE_LABEL_RE.search(payload.ipa) is not None:
            errors.append("ipa must not contain tense or grammar labels")
        elif _is_orthography_as_ipa(payload.study_form, payload.ipa):
            errors.append(
                "ipa must contain phonetic transcription, not raw orthography"
            )

    if payload.translation_ru.strip() and is_placeholder_translation(
        payload.translation_ru
    ):
        errors.append("translation_ru must not be a placeholder")

    return tuple(errors)


def serialize_cards(payloads: Sequence[CardPayload]) -> str:
    if not payloads:
        return ""

    rows: list[tuple[str, str, str, str, str, str, str]] = []
    for row_index, payload in enumerate(payloads, start=1):
        errors = validate_card_payload(payload)
        if errors:
            raise CsvFormatError.for_payload(row_index, errors)
        rows.append(payload.to_row())

    buffer = io.StringIO()
    writer = csv.writer(
        buffer,
        delimiter=_CSV_DELIMITER,
        quoting=csv.QUOTE_ALL,
        lineterminator=_CSV_LINE_TERMINATOR,
    )
    writer.writerows(rows)
    return buffer.getvalue()


def parse_cards(
    csv_text: str, *, strict_quoting: bool = False
) -> tuple[CardPayload, ...]:
    if not csv_text.strip():
        return ()

    try:
        rows = list(
            csv.reader(io.StringIO(csv_text), delimiter=_CSV_DELIMITER, strict=True)
        )
    except csv.Error as exc:
        raise CsvFormatError.from_csv_error(exc) from exc

    payloads: list[CardPayload] = []
    for row_index, row in enumerate(rows, start=1):
        if len(row) != CSV_FIELD_COUNT:
            raise CsvFormatError.for_column_count(row_index, len(row))
        payload = CardPayload(
            study_form=row[0],
            ipa=row[1],
            translation_ru=row[2],
            example1_en=row[3],
            example1_ru=row[4],
            example2_en=row[5],
            example2_ru=row[6],
        )
        errors = validate_card_payload(payload)
        if errors:
            raise CsvFormatError.for_payload(row_index, errors)
        payloads.append(payload)

    result = tuple(payloads)
    if strict_quoting:
        canonical = serialize_cards(result)
        if csv_text.rstrip("\n") != canonical.rstrip("\n"):
            raise CsvFormatError.for_quoting_mismatch()

    return result


def compute_csv_sha256(csv_text: str) -> str:
    return hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
