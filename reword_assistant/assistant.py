from __future__ import annotations

import hashlib
import re
from dataclasses import KW_ONLY, dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from reword_assistant.csv_codec import (
    PAYLOAD_FIELD_NAMES,
    compute_csv_sha256,
    serialize_cards,
    validate_card_payload,
)
from reword_assistant.linguistics import (
    CardDraftRequest,
    DialogueTurn,
    MatchResult,
    PreparationStatus,
    PreparedCardResult,
    SenseOption,
    SourceDocument,
    SourceExtractionResult,
    canonicalize_unit_key,
    extract_from_dialogue,
    extract_from_source,
    find_matches,
    normalize_spelling_us,
    prepare_study_card,
    sanitize_context_text,
    sanitize_encounter_context,
)
from reword_assistant.models import (
    BatchOutcomeKind,
    CardMetadata,
    CardPayload,
    CardQueueState,
    CardVersion,
    Confidence,
    CsvSyncState,
    EncounterContext,
    ExportItem,
    ExportItemStatus,
    ExportRecord,
    HistoryAction,
    HistoryEntry,
    IgnoredSense,
    MatchDisposition,
    PartOfSpeech,
    Priority,
    QueueCard,
    ReviewDecisionStatus,
    ReviewFinding,
    Severity,
    SnapshotRecord,
    SpeechObservation,
)
from reword_assistant.review_analytics import (
    DEFAULT_REVIEW_PAGE_SIZE,
    MAX_REVIEW_PAGE_SIZE,
    MIN_REVIEW_PAGE_SIZE,
    ActivityReport,
    RecommendationsReport,
    ReviewDecisionResult,
    ReviewFilter,
    ReviewPage,
    analyze_active_speech,
    build_recommendations,
    compute_activity_report,
    decide_review_finding,
    paginate_review_findings,
    reconcile_review_decisions_with_snapshot,
    run_deep_review,
)
from reword_assistant.snapshots import (
    STALE_SNAPSHOT_DAYS,
    CorruptedSnapshotError,
    ReconcileResult,
    RotationProposal,
    SnapshotError,
    SnapshotIngestResult,
    apply_rotation_decision,
    check_snapshot_staleness,
    ingest_snapshot,
    load_sqlite_snapshot,
    reconcile_queue_with_snapshot,
)
from reword_assistant.storage import (
    AmbiguousWorkspaceError,
    CsvWriteError,
    DatabaseRecoveryRequiredError,
    DriveBackend,
    DriveResource,
    DriveUnavailableError,
    OptimisticLockError,
    PendingDisambiguation,
    WorkspaceError,
    WorkspaceSetupResult,
    WorkspaceState,
    WorkspaceStatus,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

CURRENT_QUEUE_EXPORT_ID = "current-queue"
_MAX_OPTIMISTIC_RETRIES = 6
_EXAMPLE_FIELDS: frozenset[str] = frozenset({
    "example1_en",
    "example1_ru",
    "example2_en",
    "example2_ru",
})
_SINGLE_DISAMBIGUATION_COUNT = 2
_MAX_DISAMBIGUATION_ITEMS = 5
_TOP_RECOMMENDATIONS_COUNT = 5
_REWORD_MENTION_CHECK_RE = re.compile(
    r"(?:@reword-assistant|\breword\b)", re.IGNORECASE
)
_LEADING_MENTION_RE = re.compile(r"^\s*@reword-assistant[\s,:\u2014-]*", re.IGNORECASE)
_RU_NUMBER_WORDS: dict[str, int] = {
    "ноль": 0,
    "нуль": 0,
    "ни одного": 0,
    "ни одной": 0,
    "ни одно": 0,
    "одно": 1,
    "один": 1,
    "одна": 1,
    "одну": 1,
    "одного": 1,
    "одной": 1,
    "последнее": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "три": 3,
    "трёх": 3,
    "трех": 3,
    "четыре": 4,
    "четырёх": 4,
    "четырех": 4,
    "пять": 5,
    "пяти": 5,
    "шесть": 6,
    "шести": 6,
    "семь": 7,
    "семи": 7,
    "восемь": 8,
    "восьми": 8,
    "девять": 9,
    "девяти": 9,
    "десять": 10,
    "десяти": 10,
    "одиннадцать": 11,
    "одиннадцати": 11,
    "двенадцать": 12,
    "двенадцати": 12,
    "тринадцать": 13,
    "тринадцати": 13,
    "четырнадцать": 14,
    "четырнадцати": 14,
    "пятнадцать": 15,
    "пятнадцати": 15,
    "шестнадцать": 16,
    "шестнадцати": 16,
    "семнадцать": 17,
    "семнадцати": 17,
    "восемнадцать": 18,
    "восемнадцати": 18,
    "девятнадцать": 19,
    "девятнадцати": 19,
    "двадцать": 20,
    "двадцати": 20,
}
_DIALOGUE_LAST_RE = re.compile(
    r"^\s*(?:закинь(?:те)?|добавь(?:те)?|добавить)\s+"
    r"(?:в\s+reword\s*[:\u2014-]?\s*)?"
    r"последн(?:и\u0435|их|\u0435\u0435|юю|ий)?\s+"
    r"(?:(?P<count>\d+|одну|одно|один|одна|два|две|три|четыре|пять|"
    r"шесть|семь|восемь|девять|десять)"
    r"(?:\s+(?:слов[\u0430\u043e]?|выражени[яей]|фраз[ыу]?))?|"
    r"(?:слов[\u0430\u043e]?|выражени[яей]|фраз[ыу]?))"
    r"(?:\s+из\s+диалога)?(?:\s+в\s+reword)?\s*[.!?]*$",
    re.IGNORECASE,
)
_DIALOGUE_ALL_RE = re.compile(
    r"^\s*(?:закинь(?:те)?|добавь(?:те)?|добавить)\s+"
    r"(?:в\s+reword\s*[:\u2014-]?\s*)?"
    r"вс[её]\s+(?:слов[\u0430]?|выражени[яй]|фраз[ы]?)\s+из\s+диалога"
    r"(?:\s+в\s+reword)?\s*[.!?]*$",
    re.IGNORECASE,
)
_ADD_WITH_REWORD_RE = re.compile(
    r"^\s*(?:добавь(?:те)?|добавить|закинь(?:те)?)\s+"
    r"(?:в\s+reword(?:\s*[:\u2014-]\s*|\s+|$)|[:\u2014-]\s*)?"
    r"(?P<expr>.*?)\s*$",
    re.IGNORECASE,
)
_TRAILING_IN_REWORD_RE = re.compile(r"(?:\s+|^)в\s+reword\s*[.!?]*$", re.IGNORECASE)
_GENERIC_ADD_RE = re.compile(
    r"^\s*(?:добавь(?:те)?|добавить|закинь(?:те)?)\b(?:\s*[:\u2014-]?\s*(?P<expr>.+))?",
    re.IGNORECASE,
)
_REMOVE_FROM_QUEUE_RE = re.compile(
    r"^\s*(?:убери|удали)\s+из\s+очереди\b(?:\s*[:\u2014-]?\s*(?P<expr>.+))?",
    re.IGNORECASE,
)
_EDIT_TRANSLATION_RE = re.compile(
    r"^\s*измени\s+перевод\b(?:\s+(?P<rest>.+))?", re.IGNORECASE
)
_EDIT_TRANSLATION_SPLIT_RE = re.compile(r"\s*(?::|->|\u2192)\s*")
_IGNORE_SENSE_RE = re.compile(
    r"^\s*больше\s+не\s+предлагай\b(?:\s*[:\u2014-]?\s*(?P<expr>.+))?", re.IGNORECASE
)
_ANALYZE_SPEECH_RE = re.compile(
    r"^\s*разбери\s+мои\s+ошибки\b(?:\s*[:\u2014-]?\s*(?P<utt>.+))?", re.IGNORECASE
)
_DISCUSSION_RE = re.compile(
    r"^\s*(?:что\s+значит|объясни|разница|почему|"
    r"переведи(?:те)?|как\s+(?:сказать|переводится|перевести|будет)|перевод)\b",
    re.IGNORECASE,
)
_QUOTED_SEGMENT_RE = re.compile(r"«[^»]*»|\"[^\"]*\"|(?<!\w)'[^']*'(?!\w)")
_IMPORT_NEGATION_RE = re.compile(
    r"(?:\bн\u0435\s+импортировал(?:\u0430|и)?\b|"
    r"ещ[её]\s+не\s+импортировал(?:\u0430|и)?\b|"
    r"пока\s+не\s+импортировал(?:\u0430|и)?\b|"
    r"ничего\s+не\s+импортировал(?:\u0430|и)?\b)",
    re.IGNORECASE,
)
_RU_NOM_ACC_NUM_ALT = (
    r"ноль|нуль|ни\s+одного|ни\s+одной|ни\s+одно|"
    r"один|одна|одно|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|"
    r"шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать"
)
_RU_GEN_NUM_ALT = (
    r"одного|одной|двух|тр[её]\u0445|четыр[её]\u0445|пяти|шести|семи|восьми|"
    r"девяти|десяти|одиннадцати|двенадцати|тринадцати|четырнадцати|пятнадцати|"
    r"шестнадцати|семнадцати|восемнадцати|девятнадцати|двадцати"
)
_IMPORT_PARTIAL_UNKNOWN_RE = re.compile(
    r"(?:импортировал(?:\u0430|и)?(?:\s+(?:пока|ещ[её]))?\s+не\s+вс[её]\b|"
    r"\bн\u0435\s+вс[её](?:\s+(?:пока|ещ[её]))?\s+импортировал(?:\u0430|и)?\b|"
    r"(?:,\s*|\bн\u043e\s+)н\u0435\s+вс[её]\b|"
    r"импортировал(?:\u0430|и)?(?:\s+(?:пока|ещ[её]))?\s+не\s*полностью\b|"
    r"импортировал(?:\u0430|и)?(?:\s+(?:пока|ещ[её]))?\s+"
    r"(?:(?:только|лишь|всего)\s+)?часть(?:\s+карточ\w*)?\b|"
    r"импортировал(?:\u0430|и)?\s+частично\b|"
    r"\b\u0447\u0430\u0441\u0442\u0438\u0447\u043d\u043e\s+импортировал(?:\u0430|и)?\b|"
    r"\bн\u0435\s+вс[её]\s+карточ\w*\b|"
    r"\b\u0447\u0430\u0441\u0442\u044c\s+карточ\w*\b|"
    r"импортировал(?:\u0430|и)?(?:\s+(?:пока|ещ[её]))?\s+"
    r"(?:только|лишь|всего)\s+(?:одну|одно|один|одна|пару|\d+)"
    r"(?:\s+(?:карточ\w*|слов\w*|шт\w*))?\b)",
    re.IGNORECASE,
)
_IMPORT_QUESTION_RE = re.compile(
    r"(?:\b\u0438\u043c\u043f\u043e\u0440\u0442\u0438\u0440\u043e\u0432\u0430\u043b"
    r"(?:\u0430|\u0438)?\s+\u043b\u0438\b|"
    r"\b\u043b\u0438\s+(?:\u044f\s+|\u043c\u044b\s+)?"
    r"\u0438\u043c\u043f\u043e\u0440\u0442\u0438\u0440\u043e\u0432\u0430\u043b"
    r"(?:\u0430|\u0438)?\b|"
    r"^\s*(?:\u044f\s+|\u043c\u044b\s+)?(?:\u0443\u0436\u0435\s+)?"
    r"\u0438\u043c\u043f\u043e\u0440\u0442\u0438\u0440\u043e\u0432\u0430\u043b"
    r"(?:\u0430|\u0438)?\s*\?)",
    re.IGNORECASE,
)
_IMPORT_ZERO_RE = re.compile(
    r"импортировал(?:\u0430|и)?"
    r"(?:\s+(?:пока|ещ[её]|только|лишь|всего))*"
    r"\s+(?:0|ноль|нуль|ни\s+одного|ни\s+одной|ни\s+одно)"
    r"(?:\s+(?:карточ\w*|слов\w*|штук\w*|фраз\w*|единиц\w*))?"
    r"(?:\s+из\s+\S+)?\b",
    re.IGNORECASE,
)
_IMPORT_PARTIAL_FRACTION_RE = re.compile(r"\b(?P<imported>\d+)\s*/\s*(?P<total>\d+)\b")
_IMPORT_ONLY_WITHOUT_EXCEPT_RE = re.compile(r"\b(?:только|лишь)\s+\S+", re.IGNORECASE)
_UNKNOWN_SKIPS_RE = re.compile(r"не\s+(?:знаю|помню)", re.IGNORECASE)
_DISAMBIG_EXPORT_ID_RE = re.compile(
    r"\b(?P<export_id>exp-[a-z0-9-]+|current-queue)\b", re.IGNORECASE
)
_EXPORT_INSPECT_GUARD_RE = re.compile(
    r"(?:\?|\b(?:покажи|содержимое|что\s+в|открой|посмотри|список|статус|проверь)\b)",
    re.IGNORECASE,
)
_RU_POSITIVE_COUNT_ALT = "|".join(
    sorted(
        (
            re.escape(word).replace(r"\ ", r"\s+")
            for word, val in _RU_NUMBER_WORDS.items()
            if val > 0 and word != "последнее"
        ),
        key=len,
        reverse=True,
    )
)
_COUNT_TOKEN_ALT = rf"(?:[1-9]\d*|{_RU_POSITIVE_COUNT_ALT})"
_STRICT_TARGET_ALT = (
    rf"(?:все|вс[её]|последн(?:ие|юю|яя|их)|нов(?:ую|ые|ая))\s+{_COUNT_TOKEN_ALT}(?:\s+карточ\w*)?"
    rf"|(?:предыдущ(?:ие|ую|ая|их)|перв(?:ые|ую|ая|ых)|стар(?:ую|ые|ая))\s+{_COUNT_TOKEN_ALT}(?:\s+карточ\w*)?"
    rf"|(?:последн(?:юю|яя|ие|\u0435\u0435)|нов(?:ую|ая|ые)|вс[её]|всю)"
    rf"|(?:предыдущ(?:ую|ая|ие)|перв(?:ую|ая|ые)|стар(?:ую|ая|ые))"
    rf"|v\d+"
    rf"|(?:(?:вс[её]\s+из|из)\s+)?(?:(?:выгрузк(?:\u0443|\u0430|и)|копи(?:ю|я|и)|вариант)\s+)?#?(?:exp-[a-z0-9-]+|current-queue)"
)
_ALLOWLIST_CONFIRM_ALL_RE = re.compile(
    r"^(?:я\s+)?(?:уже\s+)?импортировал(?:\u0430|и)?"
    r"(?:\s+(?:вс[её]|всю))?(?:\s+(?:файл|csv|выгрузку|карточки|слова|очередь))?\s*[.!]*$",
    re.IGNORECASE,
)
_ALLOWLIST_CONFIRM_WITH_SKIPS_RE = re.compile(
    r"^(?:я\s+)?(?:уже\s+)?импортировал(?:\u0430|и)?"
    rf"(?:\s+(?:(?:вс[её]|всю)(?:\s+(?:файл|csv|выгрузку|карточки|слова|очередь))?|(?P<target>{_STRICT_TARGET_ALT})))?"
    r"(?:\s*,\s*|\s+)\bк\u0440\u043eм\u0435\b(?:\s*[:\u2014-]?\s*(?P<skips>.*?))?\s*[.!]*$",
    re.IGNORECASE,
)
_ALLOWLIST_CONFIRM_TARGET_RE = re.compile(
    rf"^(?:я\s+)?(?:уже\s+)?импортировал(?:\u0430|и)?\s+(?P<target>{_STRICT_TARGET_ALT})\s*[.!]*$",
    re.IGNORECASE,
)
_ALLOWLIST_CONTEXTUAL_REPLY_RE = re.compile(
    rf"^(?P<target>{_STRICT_TARGET_ALT}|{_COUNT_TOKEN_ALT}(?:\s+карточ\w*)?)\s*[.!]*$",
    re.IGNORECASE,
)
_DISAMBIG_LATEST_COUNT_RE = re.compile(
    r"^\s*(?:все|вс[её]|последн(?:ие|юю|яя|их)|нов(?:ую|ые|ая))\s+"
    rf"(?P<count>{_COUNT_TOKEN_ALT})(?:\s+карточ\w*)?\s*[.!?]*$",
    re.IGNORECASE,
)
_DISAMBIG_PREVIOUS_COUNT_RE = re.compile(
    r"^\s*предыдущ(?:ие|ую|ая|их)\s+"
    rf"(?P<count>{_COUNT_TOKEN_ALT})(?:\s+карточ\w*)?\s*[.!?]*$",
    re.IGNORECASE,
)
_DISAMBIG_FIRST_COUNT_RE = re.compile(
    r"^\s*(?:перв(?:ые|ую|ая|ых)|стар(?:ую|ые|ая))\s+"
    rf"(?P<count>{_COUNT_TOKEN_ALT})(?:\s+карточ\w*)?\s*[.!?]*$",
    re.IGNORECASE,
)
_DISAMBIG_LATEST_ORD_RE = re.compile(
    r"^\s*(?:последн(?:юю|яя|ие|\u0435\u0435)|нов(?:ую|ая|ые)|вс[её]|всю)\s*[.!?]*$",
    re.IGNORECASE,
)
_DISAMBIG_PREVIOUS_ORD_RE = re.compile(
    r"^\s*предыдущ(?:ую|ая|ие)\s*[.!?]*$", re.IGNORECASE
)
_DISAMBIG_FIRST_ORD_RE = re.compile(
    r"^\s*(?:перв(?:ую|ая|ые)|стар(?:ую|ая|ые))\s*[.!?]*$", re.IGNORECASE
)
_DISAMBIG_BARE_COUNT_RE = re.compile(
    rf"^\s*(?P<count>{_COUNT_TOKEN_ALT})(?:\s+карточ\w*)?\s*[.!?]*$", re.IGNORECASE
)
_DISAMBIG_VERSION_RE = re.compile(r"^\s*v(?P<ver>\d+)\s*[.!?]*$", re.IGNORECASE)
_IMPORT_PARTIAL_COUNT_RE = re.compile(
    rf"импортировал(?:\u0430|и)?"
    rf"(?:\s+(?:пока|ещ[её]|только|лишь|всего|примерно|около))*"
    rf"\s+(?P<imported>\d+|{_RU_NOM_ACC_NUM_ALT})"
    rf"(?:\s+(?:карточ\w*|слов\w*|штук\w*|фраз\w*|единиц\w*))?"
    rf"\s+из\s+(?P<total>\d+|{_RU_GEN_NUM_ALT}|{_RU_NOM_ACC_NUM_ALT})\b",
    re.IGNORECASE,
)
_SKIP_SPLIT_RE = re.compile(r"\s*(?:[,;]+|\s+и\s+)\s*")
_REVIEW_PAGE_SIZE_RE = re.compile(r"\bп\u043e\s+(?P<size>\d+)\b", re.IGNORECASE)


class _ImportIntentKind(StrEnum):
    NONE = "none"
    QUESTION = "question"
    NEGATION = "negation"
    INSPECT_EXPORT = "inspect_export"
    PARTIAL_UNKNOWN = "partial_unknown"
    CONFIRM_ALL = "confirm_all"
    CONFIRM_TARGET = "confirm_target"
    CONFIRM_WITH_SKIPS = "confirm_with_skips"
    AMBIGUOUS_IMPORT_PHRASE = "ambiguous_import_phrase"


@dataclass(frozen=True, slots=True)
class _ImportIntent:
    kind: _ImportIntentKind
    target_text: str = ""
    skipped_expressions: tuple[str, ...] = ()
    unknown_skip_count: int | None = None
    inspect_export_id: str | None = None
    has_missing_skips: bool = False
    from_disambiguation_reply: bool = False


@dataclass(frozen=True, slots=True)
class AssistantResponse:
    """Unified user-facing response envelope from ReWordAssistant."""

    message: str
    _: KW_ONLY
    wrote_state: bool = False
    needs_clarification: bool = False
    needs_confirmation: bool = False
    queue_size: int | None = None
    csv_link: str | None = None
    csv_stale: bool = False
    emergency_csv: str | None = None
    warnings: tuple[str, ...] = ()
    snapshot_age_days: int | None = None
    snapshot_refresh_reminder: bool = False
    review_page: ReviewPage | None = None
    routed_to_review: tuple[ReviewFinding, ...] = ()


@dataclass(frozen=True, slots=True)
class AddCardResponse:
    """Result of processing a single card addition request."""

    response: AssistantResponse
    card: QueueCard | None = None
    match_result: MatchResult | None = None
    sense_options: tuple[SenseOption, ...] = ()
    typo_correction: tuple[str, str] | None = None
    p4_explanation: str = ""


@dataclass(frozen=True, slots=True)
class BatchItemOutcome:
    """Outcome for one expression inside a batch addition request."""

    raw_expression: str
    outcome: BatchOutcomeKind
    detail: str
    card_id: str | None = None
    sense_options: tuple[SenseOption, ...] = ()


@dataclass(frozen=True, slots=True)
class BatchAddResponse:
    """Result of processing a batch of card requests."""

    response: AssistantResponse
    outcomes: tuple[BatchItemOutcome, ...]
    added_count: int
    already_exists_count: int
    needs_clarification_count: int
    needs_p4_count: int
    failed_count: int


@dataclass(frozen=True, slots=True)
class ConfirmImportResponse:
    """Result of confirming a ReWord CSV import."""

    response: AssistantResponse
    confirmed_count: int
    remaining_count: int
    disambiguation_options: tuple[tuple[str, str], ...] = ()
    routed_to_review: tuple[ReviewFinding, ...] = ()
    unresolved_skips: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EditCardResponse:
    """Result of editing a queued card."""

    response: AssistantResponse
    card: QueueCard
    diff_lines: tuple[str, ...]
    routed_to_review: tuple[ReviewFinding, ...] = ()


@dataclass(frozen=True, slots=True)
class SnapshotUploadResponse:
    """Result of validating, indexing, and reconciling a SQLite snapshot."""

    response: AssistantResponse
    ingest_result: SnapshotIngestResult | None = None
    reconcile_result: ReconcileResult | None = None


@dataclass(frozen=True, slots=True)
class _PreparedCandidate:
    request: CardDraftRequest
    payload: CardPayload
    metadata: CardMetadata
    unit_key: str
    typo_correction: tuple[str, str] | None


@dataclass(frozen=True, slots=True)
class _StalenessInfo:
    should_remind: bool
    age_days: int | None
    active_snap_id: str | None


@dataclass(frozen=True, slots=True)
class _AddContext:
    op_id: str
    now: datetime
    confirm_specialized: bool
    should_remind: bool
    age_days: int | None
    active_snap_id: str | None


@dataclass(slots=True)
class _BatchAccumulator:
    working_cards: list[QueueCard]
    new_history: list[HistoryEntry]
    new_findings: list[ReviewFinding]
    new_payloads: list[CardPayload]
    outcomes: list[BatchItemOutcome]
    has_repeat_updates: bool = False


@dataclass(frozen=True, slots=True)
class _EvaluatedCandidate:
    outcome_kind: Literal[
        "added",
        "repeated",
        "non_queue_exact",
        "vocab_stop",
        "polysemous",
        "ambiguous",
        "unready",
    ]
    prepared: PreparedCardResult
    candidate: _PreparedCandidate | None = None
    match: MatchResult | None = None
    card: QueueCard | None = None
    updated_cards: tuple[QueueCard, ...] | None = None
    history_entry: HistoryEntry | None = None
    poly_finding: ReviewFinding | None = None


def _resolve_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(tz=UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def _new_op_id(prefix: str, operation_id: str | None) -> str:
    if operation_id is not None:
        return operation_id
    return f"{prefix}-{uuid4().hex[:12]}"


def _queued_cards(state: WorkspaceState) -> tuple[QueueCard, ...]:
    return tuple(c for c in state.cards if c.state is CardQueueState.QUEUED)


def _queue_size(state: WorkspaceState) -> int:
    return sum(1 for c in state.cards if c.state is CardQueueState.QUEUED)


def _serialize_queued(cards: Sequence[QueueCard]) -> str:
    payloads = [
        c.current_version.payload for c in cards if c.state is CardQueueState.QUEUED
    ]
    return serialize_cards(payloads)


def _known_vocabulary(state: WorkspaceState) -> tuple[str, ...]:
    return tuple(
        c.payload.study_form
        for c in state.vocabulary
        if c.has_history or c.is_custom or c.is_gpt
    )


def _active_snapshot(state: WorkspaceState) -> SnapshotRecord | None:
    active_id = state.settings.active_snapshot_id
    if active_id is None:
        return None
    return next(
        (s for s in reversed(state.snapshots) if s.snapshot_id == active_id), None
    )


def _require_active_snapshot(state: WorkspaceState) -> SnapshotRecord:
    snap = _active_snapshot(state)
    if snap is None:
        msg = "Active snapshot is required; upload a ReWord backup first"
        raise ValueError(msg)
    return snap


def _find_history_entry(
    state: WorkspaceState, operation_id: str
) -> HistoryEntry | None:
    for entry in reversed(state.history):
        if entry.operation_id == operation_id:
            return entry
    return None


def _build_export_items(cards: Sequence[QueueCard]) -> tuple[ExportItem, ...]:
    return tuple(
        ExportItem(
            card_id=card.card_id,
            version_id=card.current_version.version_id,
            version_number=card.current_version.version_number,
            study_form=card.current_version.payload.study_form,
            translation_ru=card.current_version.payload.translation_ru,
            payload=card.current_version.payload,
        )
        for card in cards
        if card.state is CardQueueState.QUEUED
    )


def _build_export_record(
    cards: Sequence[QueueCard],
    exports: Sequence[ExportRecord],
    csv_sha256: str,
    now: datetime,
) -> ExportRecord:
    items = _build_export_items(cards)
    item_statuses = tuple((item.version_id, ExportItemStatus.PENDING) for item in items)
    return ExportRecord(
        export_id=f"exp-{len(exports) + 1}-{uuid4().hex[:8]}",
        created_at=now,
        items=items,
        confirmed_version_ids=frozenset(),
        csv_sha256=csv_sha256,
        is_emergency=False,
        item_statuses=item_statuses,
    )


def _update_export_item_statuses(
    export: ExportRecord,
    updates: Mapping[str, ExportItemStatus],
    *,
    confirmed_additions: frozenset[str] = frozenset(),
) -> ExportRecord:
    if not updates and not confirmed_additions:
        return export
    existing_map: dict[str, ExportItemStatus] = dict(export.item_statuses)
    for item in export.items:
        if item.version_id not in existing_map:
            existing_map[item.version_id] = (
                ExportItemStatus.CONFIRMED
                if item.version_id in export.confirmed_version_ids
                else ExportItemStatus.PENDING
            )
    changed = False
    for item in export.items:
        if item.version_id in updates:
            new_status = updates[item.version_id]
            if existing_map.get(item.version_id) != new_status:
                existing_map[item.version_id] = new_status
                changed = True
    new_confirmed = export.confirmed_version_ids | confirmed_additions
    if not changed and new_confirmed == export.confirmed_version_ids:
        return export
    ordered_statuses = tuple(
        (item.version_id, existing_map[item.version_id]) for item in export.items
    )
    return replace(
        export, confirmed_version_ids=new_confirmed, item_statuses=ordered_statuses
    )


def _heal_csv_if_stale(backend: DriveBackend, state: WorkspaceState) -> WorkspaceState:
    if state.settings.csv_sync_state not in {
        CsvSyncState.STALE,
        CsvSyncState.UNVERIFIED,
    }:
        return state
    try:
        backend.rebuild_csv()
    except CsvWriteError:
        return state
    return backend.load_state()


def _write_csv_or_mark_stale(
    backend: DriveBackend, state: WorkspaceState
) -> tuple[str | None, bool, tuple[str, ...]]:
    csv_text = _serialize_queued(state.cards)
    try:
        link = backend.write_csv(csv_text, queue_revision=state.revision)
    except CsvWriteError as exc:
        for _ in range(_MAX_OPTIMISTIC_RETRIES):
            try:
                latest = backend.load_state()
            except WorkspaceError:
                break
            if latest.revision <= state.revision:
                break
            try:
                link = backend.rebuild_csv()
            except CsvWriteError:
                continue
            return link, False, ()
        warning = (
            f"Очередь сохранена, но файл ReWord.csv отстаёт ({exc}). "
            "Выполните «Пересобери CSV» или повторите запрос."
        )
        return None, True, (warning,)
    return link, False, ()


def _make_new_queue_card(
    candidate: _PreparedCandidate, *, operation_id: str, now: datetime
) -> QueueCard:
    card_id = f"card-{uuid4().hex[:12]}"
    version = CardVersion(
        version_id=f"{card_id}-v1",
        version_number=1,
        payload=candidate.payload,
        metadata=candidate.metadata,
        created_at=now,
        operation_id=operation_id,
    )
    return QueueCard(
        card_id=card_id,
        unit_key=candidate.unit_key,
        state=CardQueueState.QUEUED,
        current_version=version,
        versions=(version,),
        request_count=1,
        created_at=now,
        updated_at=now,
    )


def _merge_alternative_examples(
    existing: QueueCard, candidate_payload: CardPayload, candidate_meta: CardMetadata
) -> tuple[tuple[str, str], ...]:
    primary = existing.current_version.payload
    known_pairs: set[tuple[str, str]] = {
        (primary.example1_en, primary.example1_ru),
        (primary.example2_en, primary.example2_ru),
    }
    merged = list(existing.current_version.metadata.alternative_examples)
    seen = set(merged) | known_pairs

    candidate_pairs = [
        (candidate_payload.example1_en, candidate_payload.example1_ru),
        (candidate_payload.example2_en, candidate_payload.example2_ru),
        *candidate_meta.alternative_examples,
    ]
    for pair in candidate_pairs:
        if pair not in seen:
            seen.add(pair)
            merged.append(pair)
    return tuple(merged)


def _merge_extra_contexts(
    existing: QueueCard, context: EncounterContext | None
) -> tuple[EncounterContext, ...]:
    if context is None:
        return existing.extra_contexts
    primary_ctx = existing.current_version.metadata.context
    if primary_ctx == context or context in existing.extra_contexts:
        return existing.extra_contexts
    return (*existing.extra_contexts, context)


def _format_add_summary(
    card: QueueCard,
    queue_size: int,
    csv_link: str | None,
    *,
    typo_correction: tuple[str, str] | None,
    warnings: Sequence[str],
) -> str:
    payload = card.current_version.payload
    ling = card.current_version.metadata.linguistics
    lines = [
        f"**{payload.study_form}** · {ling.priority.value} · {ling.cefr.value}",
        payload.translation_ru,
    ]
    if typo_correction is not None:
        orig, fixed = typo_correction
        lines.append(f"Исправлена опечатка: «{orig}» → «{fixed}».")
    if csv_link is not None:
        lines.append(f"\u0412 очереди {queue_size} карточ. Скачать CSV: {csv_link}")
    else:
        lines.append(
            f"\u0412 очереди {queue_size} карточ. Файл CSV требует обновления."
        )
    lines.extend(warnings)
    return "\n".join(lines)


def _build_polysemous_finding(
    match: MatchResult, candidate: _PreparedCandidate, now: datetime
) -> ReviewFinding | None:
    if match.matched_card_id is None:
        return None
    return ReviewFinding(
        finding_id=f"polysemous-{match.matched_card_id}-{candidate.unit_key}",
        card_ref=match.matched_card_id,
        card_version_ref="snapshot-polysemous",
        field_name="translation_ru",
        original_text=match.existing_translation,
        suggested_text=(
            f"Разделить значения: выделить «{candidate.payload.study_form}» "
            f"({candidate.payload.translation_ru}) в отдельную карточку"
        ),
        reason=(
            match.review_suggestion
            or "Старая многозначная карточка лишь частично объясняет новый смысл."
        ),
        severity=Severity.MEDIUM,
        confidence=Confidence.MEDIUM,
        study_priority=candidate.metadata.linguistics.priority,
        category="polysemous_partial",
        decision=ReviewDecisionStatus.OPEN,
        manual_edit_text=candidate.payload.translation_ru,
        created_at=now,
    )


def _emergency_response_for_request(
    request: CardDraftRequest, *, snapshot_age_days: int | None = None
) -> AddCardResponse:
    prepared = prepare_study_card(request)
    if prepared.status is PreparationStatus.NEEDS_CLARIFICATION:
        return AddCardResponse(
            response=AssistantResponse(
                message="Уточните значение выражения перед сохранением.",
                wrote_state=False,
                needs_clarification=True,
                snapshot_age_days=snapshot_age_days,
            ),
            sense_options=prepared.sense_options,
            typo_correction=prepared.typo_correction,
        )
    if prepared.status is PreparationStatus.NEEDS_P4_CONFIRMATION:
        return AddCardResponse(
            response=AssistantResponse(
                message=prepared.p4_explanation,
                wrote_state=False,
                needs_confirmation=True,
                snapshot_age_days=snapshot_age_days,
            ),
            typo_correction=prepared.typo_correction,
            p4_explanation=prepared.p4_explanation,
        )
    if prepared.status is PreparationStatus.FAILED or prepared.payload is None:
        return AddCardResponse(
            response=AssistantResponse(
                message=(
                    prepared.error_reason
                    or "\u041d\u0435 удалось подготовить карточку."
                ),
                wrote_state=False,
                snapshot_age_days=snapshot_age_days,
            ),
            typo_correction=prepared.typo_correction,
        )

    emergency_csv = serialize_cards((prepared.payload,))
    warning = (
        "Google Диск недоступен: выдана аварийная выгрузка. "
        "Возможна коллизия \u0441 основной очередью при потере ответа записи; "
        "вторая очередь не создавалась."
    )
    return AddCardResponse(
        response=AssistantResponse(
            message=(
                f"Диск недоступен. Аварийная выгрузка для "
                f"«{prepared.payload.study_form}» готова.\n{warning}"
            ),
            wrote_state=False,
            csv_link=None,
            emergency_csv=emergency_csv,
            warnings=(warning,),
            snapshot_age_days=snapshot_age_days,
        ),
        typo_correction=prepared.typo_correction,
    )


def _emergency_batch_response(requests: Sequence[CardDraftRequest]) -> BatchAddResponse:
    payloads: list[CardPayload] = []
    outcomes: list[BatchItemOutcome] = []
    for req in requests:
        prep = prepare_study_card(req)
        if prep.status is PreparationStatus.READY and prep.payload is not None:
            payloads.append(prep.payload)
            outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.FAILED,
                    detail="Диск недоступен; включено \u0432 аварийную выгрузку.",
                )
            )
        elif prep.status is PreparationStatus.NEEDS_CLARIFICATION:
            outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.NEEDS_CLARIFICATION,
                    detail="Требуется уточнение значения.",
                    sense_options=prep.sense_options,
                )
            )
        elif prep.status is PreparationStatus.NEEDS_P4_CONFIRMATION:
            outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.NEEDS_P4_CONFIRMATION,
                    detail=prep.p4_explanation,
                )
            )
        else:
            outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.FAILED,
                    detail=prep.error_reason or "Ошибка подготовки.",
                )
            )

    emergency_csv = serialize_cards(payloads) if payloads else None
    warning = (
        "Google Диск недоступен: выдана аварийная выгрузка без записи \u0432 очередь."
    )
    clarify = sum(
        1 for o in outcomes if o.outcome is BatchOutcomeKind.NEEDS_CLARIFICATION
    )
    p4 = sum(1 for o in outcomes if o.outcome is BatchOutcomeKind.NEEDS_P4_CONFIRMATION)
    failed = sum(1 for o in outcomes if o.outcome is BatchOutcomeKind.FAILED)
    return BatchAddResponse(
        response=AssistantResponse(
            message=warning,
            wrote_state=False,
            emergency_csv=emergency_csv,
            warnings=(warning,),
        ),
        outcomes=tuple(outcomes),
        added_count=0,
        already_exists_count=0,
        needs_clarification_count=clarify,
        needs_p4_count=p4,
        failed_count=failed,
    )


def _match_skipped_expression(study_form: str, skipped: Sequence[str]) -> bool:
    norm_form = " ".join(study_form.strip().lower().split())
    us_form, _ = normalize_spelling_us(norm_form)
    bare_form = re.sub(r"^(?:to|a|an)\s+", "", us_form)

    for raw_skip in skipped:
        norm_skip = " ".join(raw_skip.strip().lower().split())
        if not norm_skip:
            continue
        us_skip, _ = normalize_spelling_us(norm_skip)
        bare_skip = re.sub(r"^(?:to|a|an)\s+", "", us_skip)
        if us_skip == us_form or bare_skip == bare_form:
            return True
    return False


def _export_active_signature(
    export: ExportRecord, cards_by_id: dict[str, QueueCard]
) -> frozenset[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for item in export.items:
        if export.status_for_version(item.version_id) is not ExportItemStatus.PENDING:
            continue
        card = cards_by_id.get(item.card_id)
        if card is not None and card.state is CardQueueState.QUEUED:
            pairs.append((item.card_id, item.version_id))
    return frozenset(pairs)


def _find_unconfirmed_exports(state: WorkspaceState) -> tuple[ExportRecord, ...]:
    cards_by_id = {c.card_id: c for c in state.cards}
    return tuple(
        exp
        for exp in state.exports
        if not exp.is_emergency and bool(_export_active_signature(exp, cards_by_id))
    )


def _deduplicate_export_snapshots(
    exports: Sequence[ExportRecord], cards_by_id: dict[str, QueueCard]
) -> tuple[ExportRecord, ...]:
    by_sig: dict[frozenset[tuple[str, str]], ExportRecord] = {}
    ordered_sigs: list[frozenset[tuple[str, str]]] = []
    for exp in exports:
        sig = _export_active_signature(exp, cards_by_id)
        if not sig:
            continue
        if sig not in by_sig:
            ordered_sigs.append(sig)
        by_sig[sig] = exp
    return tuple(by_sig[sig] for sig in ordered_sigs)


def _format_distinct_size_options(
    distinct: Sequence[ExportRecord], active_items_list: Sequence[Sequence[ExportItem]]
) -> tuple[tuple[tuple[str, str], ...], str]:
    options: list[tuple[str, str]] = []
    sizes: list[int] = []
    for exp, items in zip(distinct, active_items_list, strict=True):
        sizes.append(len(items))
        label = (
            f"Текущая очередь ({len(items)} карточ.)"
            if exp.export_id == CURRENT_QUEUE_EXPORT_ID
            else f"Выгрузка от {exp.created_at.isoformat()} ({len(items)} карточ.)"
        )
        options.append((exp.export_id, label))
    if len(sizes) == _SINGLE_DISAMBIGUATION_COUNT:
        high, low = max(sizes), min(sizes)
        msg = (
            f"Уточните, какую выгрузку вы импортировали: "
            f"все {high} или предыдущие {low}?"
        )
    else:
        size_labels = ", ".join(str(s) for s in sizes)
        msg = (
            f"Найдено несколько выгрузок ({size_labels}). "
            "Уточните, какую вы импортировали."
        )
    return tuple(options), msg


def _build_disambiguation_options(
    distinct: Sequence[ExportRecord], cards_by_id: dict[str, QueueCard]
) -> tuple[tuple[tuple[str, str], ...], str]:
    active_items_list = [
        [
            item
            for item in exp.items
            if exp.status_for_version(item.version_id) is ExportItemStatus.PENDING
            and (c := cards_by_id.get(item.card_id)) is not None
            and c.state is CardQueueState.QUEUED
        ]
        for exp in distinct
    ]
    sizes = [len(items) for items in active_items_list]
    if len(set(sizes)) == len(sizes):
        return _format_distinct_size_options(distinct, active_items_list)

    all_pairs = [
        {(item.study_form, item.version_number) for item in items}
        for items in active_items_list
    ]
    common = set.intersection(*all_pairs) if all_pairs else set()
    options: list[tuple[str, str]] = []
    descriptions: list[str] = []
    for exp, items, pair_set in zip(
        distinct, active_items_list, all_pairs, strict=True
    ):
        diff_only = sorted(pair_set - common)
        sample = diff_only or sorted(pair_set)
        summary = ", ".join(
            f"{form} (v{ver})" for form, ver in sample[:_MAX_DISAMBIGUATION_ITEMS]
        )
        desc = f"{len(items)} карточ.: {summary}"
        options.append((exp.export_id, desc))
        descriptions.append(desc)

    joined = " | ".join(descriptions)
    msg = f"Несколько выгрузок одинакового размера. Уточните копию: {joined}"
    return tuple(options), msg


def _build_live_queue_export(
    queued: Sequence[QueueCard], now: datetime
) -> ExportRecord:
    items = _build_export_items(queued)
    return ExportRecord(
        export_id=CURRENT_QUEUE_EXPORT_ID,
        created_at=now,
        items=items,
        confirmed_version_ids=frozenset(),
        csv_sha256=compute_csv_sha256(_serialize_queued(queued)),
        is_emergency=False,
        item_statuses=tuple(
            (item.version_id, ExportItemStatus.PENDING) for item in items
        ),
    )


def _stale_snapshot_warning(
    age_days: int | None, *, should_remind: bool
) -> tuple[str, ...]:
    if not should_remind or age_days is None:
        return ()
    return (
        f"Снимку базы ReWord уже {age_days} дн. — рекомендую загрузить свежий бэкап.",
    )


def _resolve_explicit_export(
    *,
    state: WorkspaceState,
    export_id: str,
    cards_by_id: dict[str, QueueCard],
    verified_link: str | None,
    now: datetime,
) -> ExportRecord | ConfirmImportResponse:
    q_size = _queue_size(state)
    if export_id == CURRENT_QUEUE_EXPORT_ID:
        queued = _queued_cards(state)
        if not queued:
            return ConfirmImportResponse(
                response=AssistantResponse(
                    message="\u041d\u0435т неподтверждённых выгрузок для закрытия.",
                    wrote_state=False,
                    queue_size=q_size,
                    csv_link=verified_link,
                ),
                confirmed_count=0,
                remaining_count=q_size,
            )
        return _build_live_queue_export(queued, now)

    target = next((e for e in state.exports if e.export_id == export_id), None)
    if target is None:
        msg = f"Export not found: {export_id}"
        raise ValueError(msg)
    if not _export_active_signature(target, cards_by_id):
        return ConfirmImportResponse(
            response=AssistantResponse(
                message="Эта выгрузка уже была подтверждена ранее.",
                wrote_state=False,
                queue_size=q_size,
                csv_link=verified_link,
            ),
            confirmed_count=0,
            remaining_count=q_size,
        )
    return target


def _collect_distinct_unconfirmed_exports(
    state: WorkspaceState, now: datetime
) -> tuple[list[ExportRecord], dict[str, QueueCard]]:
    cards_by_id = {c.card_id: c for c in state.cards}
    unconfirmed = _find_unconfirmed_exports(state)
    distinct = list(_deduplicate_export_snapshots(unconfirmed, cards_by_id))
    distinct_sigs = {_export_active_signature(exp, cards_by_id) for exp in distinct}
    queued = _queued_cards(state)
    live_sig = frozenset((c.card_id, c.current_version.version_id) for c in queued)
    if live_sig and live_sig not in distinct_sigs:
        distinct.append(_build_live_queue_export(queued, now))
    return distinct, cards_by_id


def _find_raw_export_id(text: str) -> str | None:
    id_match = _DISAMBIG_EXPORT_ID_RE.search(text)
    if id_match is None:
        return None
    start, end = id_match.span("export_id")
    return text[start:end] if start != -1 else None


def _parse_partial_counts(unquoted_lower: str) -> tuple[bool, int | None]:
    partial_match = _IMPORT_PARTIAL_COUNT_RE.search(unquoted_lower)
    if partial_match is not None:
        imported_count = _parse_ru_count(partial_match["imported"])
        total_count = _parse_ru_count(partial_match["total"])
        if imported_count == 0:
            return True, None
        if (
            imported_count is not None
            and total_count is not None
            and (
                total_count > imported_count
                or _UNKNOWN_SKIPS_RE.search(unquoted_lower) is not None
            )
        ):
            return False, max(1, total_count - imported_count)

    frac_match = _IMPORT_PARTIAL_FRACTION_RE.search(unquoted_lower)
    if frac_match is not None:
        imported_count = int(frac_match["imported"])
        total_count = int(frac_match["total"])
        if imported_count == 0:
            return True, None
        if total_count > imported_count:
            return False, total_count - imported_count

    return False, None


def _match_group_str(match: re.Match[str], name: str) -> str:
    start, end = match.span(name)
    return match.string[start:end] if start != -1 else ""


def _match_allowlist_confirmation(stripped: str) -> _ImportIntent | None:
    if _ALLOWLIST_CONFIRM_ALL_RE.match(stripped) is not None:
        return _ImportIntent(kind=_ImportIntentKind.CONFIRM_ALL)

    skip_match = _ALLOWLIST_CONFIRM_WITH_SKIPS_RE.match(stripped)
    if skip_match is not None:
        target_text = _match_group_str(skip_match, "target").strip()
        raw_skips = _match_group_str(skip_match, "skips").strip()
        skipped = tuple(
            cleaned
            for part in _SKIP_SPLIT_RE.split(raw_skips)
            if (cleaned := _clean_extracted_expr(part))
        )
        return _ImportIntent(
            kind=_ImportIntentKind.CONFIRM_WITH_SKIPS,
            target_text=target_text,
            skipped_expressions=skipped,
            has_missing_skips=not skipped,
        )

    target_match = _ALLOWLIST_CONFIRM_TARGET_RE.match(stripped)
    if target_match is not None:
        return _ImportIntent(
            kind=_ImportIntentKind.CONFIRM_TARGET,
            target_text=_match_group_str(target_match, "target").strip(),
        )

    return None


def _parse_explicit_import_phrase(stripped: str, unquoted_lower: str) -> _ImportIntent:
    if stripped.endswith("?") or _IMPORT_QUESTION_RE.search(unquoted_lower) is not None:
        return _ImportIntent(kind=_ImportIntentKind.QUESTION)

    is_zero, unknown_skip_count = _parse_partial_counts(unquoted_lower)
    if (
        is_zero
        or _IMPORT_NEGATION_RE.search(unquoted_lower) is not None
        or _IMPORT_ZERO_RE.search(unquoted_lower) is not None
    ):
        return _ImportIntent(kind=_ImportIntentKind.NEGATION)

    confirmed = _match_allowlist_confirmation(stripped)
    if confirmed is not None:
        return confirmed

    has_unknown_phrase = _UNKNOWN_SKIPS_RE.search(unquoted_lower) is not None
    has_only_without_except = (
        "кроме" not in unquoted_lower
        and _IMPORT_ONLY_WITHOUT_EXCEPT_RE.search(unquoted_lower) is not None
    )
    if (
        unknown_skip_count is not None
        or _IMPORT_PARTIAL_UNKNOWN_RE.search(unquoted_lower) is not None
        or has_only_without_except
        or has_unknown_phrase
    ):
        effective_skip_count = (
            unknown_skip_count
            if unknown_skip_count is not None
            else (1 if has_unknown_phrase else None)
        )
        return _ImportIntent(
            kind=_ImportIntentKind.PARTIAL_UNKNOWN,
            unknown_skip_count=effective_skip_count,
        )

    return _ImportIntent(kind=_ImportIntentKind.AMBIGUOUS_IMPORT_PHRASE)


def _parse_import_intent(
    normalized: str, *, awaiting_disambiguation: bool
) -> _ImportIntent:
    """Parse import-related user utterances using strict allowlists.

    Returns:
        Structured import intent classification for safe dispatch.

    """
    stripped = normalized.strip()
    if not stripped:
        return _ImportIntent(kind=_ImportIntentKind.NONE)

    if _EXPORT_INSPECT_GUARD_RE.search(stripped) is not None:
        raw_id = _find_raw_export_id(stripped)
        if raw_id is not None:
            return _ImportIntent(
                kind=_ImportIntentKind.INSPECT_EXPORT, inspect_export_id=raw_id
            )

    unquoted_lower = _QUOTED_SEGMENT_RE.sub(" ", stripped.lower())
    if "импортировал" in unquoted_lower:
        return _parse_explicit_import_phrase(stripped, unquoted_lower)

    if awaiting_disambiguation:
        ctx_match = _ALLOWLIST_CONTEXTUAL_REPLY_RE.match(stripped)
        if ctx_match is not None:
            return _ImportIntent(
                kind=_ImportIntentKind.CONFIRM_TARGET,
                target_text=_match_group_str(ctx_match, "target").strip(),
                from_disambiguation_reply=True,
            )

    return _ImportIntent(kind=_ImportIntentKind.NONE)


def _parse_ru_count(token: str) -> int | None:
    cleaned = " ".join(token.strip().lower().split())
    if not cleaned:
        return None
    if cleaned.isdigit():
        return int(cleaned)
    return _RU_NUMBER_WORDS.get(cleaned)


def _parse_contextual_disambiguation_choice(
    lower: str,
) -> tuple[str, int | None] | None:
    if _DISAMBIG_LATEST_ORD_RE.match(lower) is not None:
        return ("latest", None)
    if _DISAMBIG_PREVIOUS_ORD_RE.match(lower) is not None:
        return ("previous", None)
    if _DISAMBIG_FIRST_ORD_RE.match(lower) is not None:
        return ("first", None)
    ver_match = _DISAMBIG_VERSION_RE.match(lower)
    if ver_match is not None:
        ver_num = int(ver_match["ver"])
        return ("version", ver_num) if ver_num > 0 else None
    bare_match = _DISAMBIG_BARE_COUNT_RE.match(lower)
    if bare_match is not None:
        count = _parse_ru_count(bare_match["count"])
        return ("exact_count", count) if count is not None and count > 0 else None
    return None


def _parse_disambiguation_choice(
    text: str, *, allow_contextual: bool
) -> tuple[str, int | None] | None:
    lower = text.strip().lower()
    if not lower:
        return None

    for pattern, kind in (
        (_DISAMBIG_LATEST_COUNT_RE, "latest"),
        (_DISAMBIG_PREVIOUS_COUNT_RE, "previous"),
        (_DISAMBIG_FIRST_COUNT_RE, "first"),
    ):
        match = pattern.match(lower)
        if match is not None:
            count = _parse_ru_count(match["count"])
            if count is not None and count > 0:
                return (kind, count)

    if allow_contextual:
        return _parse_contextual_disambiguation_choice(lower)
    return None


def _match_version_disambiguation_export(
    distinct: Sequence[ExportRecord],
    cards_by_id: dict[str, QueueCard],
    version_number: int,
) -> ExportRecord | None:
    ver_matches = [
        exp
        for exp in distinct
        if any(
            exp.status_for_version(item.version_id) is ExportItemStatus.PENDING
            and (c := cards_by_id.get(item.card_id)) is not None
            and c.state is CardQueueState.QUEUED
            and item.version_number == version_number
            for item in exp.items
        )
    ]
    return ver_matches[-1] if len(ver_matches) == 1 else None


def _export_has_any_confirmed(exp: ExportRecord) -> bool:
    if exp.confirmed_version_ids:
        return True
    return any(
        exp.status_for_version(item.version_id) is ExportItemStatus.CONFIRMED
        for item in exp.items
    )


def _confirmed_export_overlaps_wave(
    state: WorkspaceState, confirmed_exp: ExportRecord, distinct: Sequence[ExportRecord]
) -> bool:
    distinct_card_ids = {item.card_id for exp in distinct for item in exp.items}
    exp_card_ids = {item.card_id for item in confirmed_exp.items}
    if exp_card_ids & distinct_card_ids:
        return True
    cards_by_id = {c.card_id: c for c in state.cards}
    confirmed_times = [
        cards_by_id[item.card_id].updated_at
        for item in confirmed_exp.items
        if item.card_id in cards_by_id
        and (
            item.version_id in confirmed_exp.confirmed_version_ids
            or confirmed_exp.status_for_version(item.version_id)
            is ExportItemStatus.CONFIRMED
        )
    ]
    if not confirmed_times:
        return False
    return distinct[0].created_at <= max(confirmed_times)


def _has_confirmed_export_relative_to_distinct(
    state: WorkspaceState,
    distinct: Sequence[ExportRecord],
    *,
    direction: Literal["earlier", "later"],
) -> bool:
    if not distinct:
        return False
    distinct_ids = {exp.export_id for exp in distinct}
    first_id = distinct[0].export_id
    last_id = distinct[-1].export_id
    first_idx = next(
        (i for i, e in enumerate(state.exports) if e.export_id == first_id),
        len(state.exports),
    )
    last_idx = next(
        (i for i, e in enumerate(state.exports) if e.export_id == last_id), -1
    )
    candidates = (
        state.exports[:first_idx]
        if direction == "earlier"
        else state.exports[last_idx + 1 :]
    )
    return any(
        exp.export_id not in distinct_ids
        and _export_has_any_confirmed(exp)
        and _confirmed_export_overlaps_wave(state, exp, distinct)
        for exp in candidates
    )


def _match_disambiguation_export(
    distinct: Sequence[ExportRecord],
    cards_by_id: dict[str, QueueCard],
    choice: tuple[str, int | None],
) -> ExportRecord | None:
    if not distinct:
        return None
    kind, count = choice
    if kind == "version" and count is not None:
        return _match_version_disambiguation_export(distinct, cards_by_id, count)
    if count is not None:
        pool = distinct[:-1] if kind == "previous" and len(distinct) > 1 else distinct
        size_matches = [
            exp
            for exp in pool
            if len(_export_active_signature(exp, cards_by_id)) == count
        ]
        if not size_matches:
            return None
        return size_matches[0] if kind == "first" else size_matches[-1]
    ordinal_targets: dict[str, ExportRecord | None] = {
        "first": distinct[0],
        "previous": distinct[-2] if len(distinct) > 1 else None,
        "latest": distinct[-1],
    }
    return ordinal_targets.get(kind)


def _match_skip_expressions_to_card_ids(
    active_items: Sequence[ExportItem],
    skipped_expressions: Sequence[str],
    seen: set[str],
) -> tuple[list[str], list[str]]:
    resolved: list[str] = []
    unresolved: list[str] = []
    for raw_skip in skipped_expressions:
        cleaned = raw_skip.strip()
        if not cleaned:
            continue
        matched_ids = [
            item.card_id
            for item in active_items
            if _match_skipped_expression(item.study_form, (cleaned,))
        ]
        if not matched_ids:
            unresolved.append(raw_skip)
            continue
        for cid in matched_ids:
            if cid not in seen:
                seen.add(cid)
                resolved.append(cid)
    return resolved, unresolved


def _resolve_skipped_card_ids(
    exports: Sequence[ExportRecord],
    cards_by_id: dict[str, QueueCard],
    *,
    skipped_expressions: Sequence[str],
    skipped_card_ids: Sequence[str] = (),
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    active_items = [
        item
        for exp in exports
        for item in exp.items
        if exp.status_for_version(item.version_id) is ExportItemStatus.PENDING
        and (c := cards_by_id.get(item.card_id)) is not None
        and c.state is CardQueueState.QUEUED
    ]
    active_ids = {item.card_id for item in active_items}
    resolved: list[str] = []
    seen: set[str] = set()
    unresolved: list[str] = []

    for cid in skipped_card_ids:
        cleaned = cid.strip()
        if not cleaned:
            continue
        if cleaned in active_ids:
            if cleaned not in seen:
                seen.add(cleaned)
                resolved.append(cleaned)
        elif (card := cards_by_id.get(cleaned)) is not None and (
            card.state is CardQueueState.QUEUED
        ):
            unresolved.append(card.current_version.payload.study_form)

    expr_resolved, expr_unresolved = _match_skip_expressions_to_card_ids(
        active_items, skipped_expressions, seen
    )
    resolved.extend(expr_resolved)
    unresolved.extend(expr_unresolved)
    return tuple(resolved), tuple(unresolved)


def _resolve_target_export(
    *,
    state: WorkspaceState,
    export_id: str | None,
    q_size: int,
    verified_link: str | None,
    now: datetime,
) -> ExportRecord | ConfirmImportResponse:
    if export_id is not None:
        cards_by_id = {c.card_id: c for c in state.cards}
        return _resolve_explicit_export(
            state=state,
            export_id=export_id,
            cards_by_id=cards_by_id,
            verified_link=verified_link,
            now=now,
        )

    distinct, cards_by_id = _collect_distinct_unconfirmed_exports(state, now)

    if not distinct:
        return ConfirmImportResponse(
            response=AssistantResponse(
                message="\u041d\u0435т неподтверждённых выгрузок для закрытия.",
                wrote_state=False,
                queue_size=q_size,
                csv_link=verified_link,
            ),
            confirmed_count=0,
            remaining_count=q_size,
        )
    if len(distinct) > 1:
        options, msg = _build_disambiguation_options(distinct, cards_by_id)
        return ConfirmImportResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=False,
                needs_clarification=True,
                queue_size=q_size,
                csv_link=verified_link,
            ),
            confirmed_count=0,
            remaining_count=q_size,
            disambiguation_options=options,
        )
    return distinct[0]


def _compute_edit_diff_and_warnings(
    reference_payload: CardPayload,
    new_payload: CardPayload,
    *,
    was_exported_unconfirmed: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    diff_lines: list[str] = []
    changed_fields: set[str] = set()
    for field_name, old_val, new_val in zip(
        PAYLOAD_FIELD_NAMES,
        reference_payload.to_row(),
        new_payload.to_row(),
        strict=True,
    ):
        if old_val != new_val:
            changed_fields.add(field_name)
            diff_lines.append(f"{field_name}: {old_val} -> {new_val}")

    warnings: list[str] = []
    if was_exported_unconfirmed and changed_fields:
        if "translation_ru" in changed_fields:
            warnings.append(
                "Карточка уже выгружалась: изменение перевода при повторном "
                "импорте может создать дубликат \u0432 ReWord."
            )
        elif changed_fields & _EXAMPLE_FIELDS:
            warnings.append(
                "Карточка уже выгружалась: если изменились только примеры, "
                "повторный импорт может сохранить прежний текст примеров \u0432 ReWord."
            )
        else:
            warnings.append(
                "Карточка уже выгружалась; ранее скачанная копия содержит "
                "прежнюю редакцию."
            )
    return tuple(diff_lines), tuple(warnings)


def _route_new_edit_findings(
    card: QueueCard, exported_item: ExportItem, *, now: datetime
) -> tuple[ReviewFinding, ...]:
    findings: list[ReviewFinding] = []
    for field_name, old_val, new_val in zip(
        PAYLOAD_FIELD_NAMES,
        exported_item.payload.to_row(),
        card.current_version.payload.to_row(),
        strict=True,
    ):
        if old_val == new_val:
            continue
        reason = (
            f"Импортирована прежняя редакция (v{exported_item.version_number}); "
            f"новая правка (v{card.current_version.version_number}) "
            "перенесена \u0432 ревизию без повторного импорта."
        )
        findings.append(
            ReviewFinding(
                finding_id=(
                    f"import-edit-{card.card_id}-"
                    f"{card.current_version.version_id}-{field_name}"
                ),
                card_ref=card.card_id,
                card_version_ref=card.current_version.version_id,
                field_name=field_name,
                original_text=old_val,
                suggested_text=new_val,
                reason=reason,
                severity=Severity.MEDIUM,
                confidence=Confidence.HIGH,
                study_priority=card.current_version.metadata.linguistics.priority,
                category="GPT",
                decision=ReviewDecisionStatus.OPEN,
                manual_edit_text=new_val,
                created_at=now,
            )
        )
    return tuple(findings)


def _find_latest_undoable_entry(history: Sequence[HistoryEntry]) -> HistoryEntry | None:
    undone_keys: set[tuple[str, str]] = {
        (entry.card_id, entry.version_id)
        for entry in history
        if entry.action is HistoryAction.UNDO
        and entry.card_id is not None
        and entry.version_id is not None
    }
    for entry in reversed(history):
        if entry.action not in {HistoryAction.ADD, HistoryAction.EDIT}:
            continue
        if entry.card_id is None or entry.version_id is None:
            continue
        if (entry.card_id, entry.version_id) in undone_keys:
            continue
        return entry
    return None


def _strip_reword_mention(text: str) -> str:
    return " ".join(_LEADING_MENTION_RE.sub("", text).split()).strip()


def _clean_extracted_expr(raw: str) -> str:
    cleaned = raw.strip().strip("«»\"'`.,;!?")
    return " ".join(cleaned.split())


def _latest_unconfirmed_export_item(
    state: WorkspaceState, card_id: str
) -> ExportItem | None:
    for exp in reversed(state.exports):
        if exp.is_emergency:
            continue
        for item in exp.items:
            if (
                item.card_id == card_id
                and exp.status_for_version(item.version_id) is ExportItemStatus.PENDING
            ):
                return item
    return None


def _validate_and_build_edit_payload(
    old_payload: CardPayload, edits: dict[str, str | None]
) -> CardPayload:
    new_payload = CardPayload(
        study_form=old_payload.study_form,
        ipa=edits["ipa"] if edits["ipa"] is not None else old_payload.ipa,
        translation_ru=(
            edits["translation_ru"]
            if edits["translation_ru"] is not None
            else old_payload.translation_ru
        ),
        example1_en=(
            edits["example1_en"]
            if edits["example1_en"] is not None
            else old_payload.example1_en
        ),
        example1_ru=(
            edits["example1_ru"]
            if edits["example1_ru"] is not None
            else old_payload.example1_ru
        ),
        example2_en=(
            edits["example2_en"]
            if edits["example2_en"] is not None
            else old_payload.example2_en
        ),
        example2_ru=(
            edits["example2_ru"]
            if edits["example2_ru"] is not None
            else old_payload.example2_ru
        ),
    )
    errors = validate_card_payload(new_payload)
    if errors:
        msg = f"Invalid edited card payload: {'; '.join(errors)}"
        raise ValueError(msg)
    return new_payload


class ReWordAssistant:  # ruff: ignore[too-many-public-methods]
    """Unified command orchestrator for ReWord Assistant across chats."""

    def __init__(
        self,
        backend: DriveBackend,
        *,
        chat_id: str = "chat-1",
        owner: str = "user@example.com",
    ) -> None:
        self.backend = backend
        self.chat_id = chat_id
        self.owner = owner
        self._chat_scope = hashlib.sha256(self.chat_id.encode("utf-8")).hexdigest()[:16]
        self._dialogue_turns: list[DialogueTurn] = []
        self._last_review_offset = 0
        self._last_review_filter: ReviewFilter | None = None

    def record_dialogue_turn(self, turn: DialogueTurn) -> None:
        self._dialogue_turns.append(turn)

    @staticmethod
    def _run_with_optimistic_retry[T](action: Callable[[], T]) -> T:
        for attempt in range(_MAX_OPTIMISTIC_RETRIES - 1):
            try:
                return action()
            except OptimisticLockError:
                _ = attempt
        return action()

    def setup(
        self, *, preferred_folder_id: str | None = None, now: datetime | None = None
    ) -> tuple[WorkspaceSetupResult, AssistantResponse]:
        ts = _resolve_now(now)

        def _attempt() -> tuple[WorkspaceSetupResult, WorkspaceState, bool]:
            setup_res = self.backend.setup_workspace(
                owner=self.owner, now=ts, preferred_folder_id=preferred_folder_id
            )
            state = self.backend.load_state()
            has_setup_history = any(
                entry.action is HistoryAction.SETUP for entry in state.history
            )
            wrote_state = bool(setup_res.created_resources)
            if not has_setup_history:
                entry = HistoryEntry(
                    operation_id=f"setup-{self.chat_id}-initial",
                    action=HistoryAction.SETUP,
                    timestamp=ts,
                    chat_id=self.chat_id,
                    summary="Первоначальная настройка рабочей области ReWord.",
                )
                state = self.backend.commit_state(
                    replace(state, history=(*state.history, entry)),
                    expected_revision=state.revision,
                )
                wrote_state = True
            return setup_res, state, wrote_state

        setup_res, state, wrote_state = self._run_with_optimistic_retry(_attempt)

        q_size = _queue_size(state)
        verified_link = (
            self.backend.get_verified_csv_link() if setup_res.csv_verified else None
        )
        csv_verified = (
            setup_res.csv_verified
            and verified_link is not None
            and verified_link == state.settings.csv_link
        )
        csv_link = verified_link if csv_verified else None
        warnings = (
            ()
            if csv_verified
            else (
                "\u041d\u0435 удалось проверить целостность ReWord.csv при настройке.",
            )
        )
        parts = [
            "Подключение \u043a Google Диску проверено.",
            f"Созданы: {', '.join(setup_res.created_resources) or 'нет'}.",
            f"Существующие: {', '.join(setup_res.existing_resources) or 'нет'}.",
            f"\u0412 очереди {q_size} карточ.",
        ]
        if setup_res.needs_snapshot_prompt:
            parts.append("Предлагаю загрузить свежий снимок базы ReWord (бэкап).")
        if csv_link is not None:
            parts.append(f"Ссылка на CSV: {csv_link}")

        response = AssistantResponse(
            message=" ".join(parts),
            wrote_state=wrote_state,
            queue_size=q_size,
            csv_link=csv_link,
            csv_stale=not csv_verified,
            warnings=warnings,
        )
        if csv_verified != setup_res.csv_verified:
            setup_res = replace(setup_res, csv_verified=csv_verified)
        return setup_res, response

    def status(
        self, *, now: datetime | None = None
    ) -> tuple[WorkspaceStatus, AssistantResponse]:
        ts = _resolve_now(now)
        ws_status = self.backend.get_status(now=ts)
        csv_stale = ws_status.csv_sync_state in {
            CsvSyncState.STALE,
            CsvSyncState.UNVERIFIED,
            CsvSyncState.MISSING,
        }
        snapshot_desc = (
            "снимок не загружен"
            if ws_status.snapshot_missing
            else f"снимок {ws_status.active_snapshot_id} "
            f"(возраст: {ws_status.snapshot_age_days} дн.)"
        )
        link_desc = (
            f"Ссылка: {ws_status.csv_link}"
            if ws_status.csv_link is not None
            else "Актуальная ссылка недоступна"
        )
        msg = (
            f"База: {'доступна' if ws_status.db_available else 'недоступна'}, "
            f"{snapshot_desc}, \u0432 очереди {ws_status.queue_size}, "
            f"CSV: {ws_status.csv_sync_state.value}. {link_desc}"
        )
        if ws_status.warnings:
            joined_warn = "; ".join(ws_status.warnings)
            msg = f"{msg}\n" + f"Предупреждения: {joined_warn}"
        reminder = (
            ws_status.snapshot_age_days is not None
            and ws_status.snapshot_age_days >= STALE_SNAPSHOT_DAYS
        )
        response = AssistantResponse(
            message=msg,
            wrote_state=False,
            queue_size=ws_status.queue_size if ws_status.db_available else None,
            csv_link=ws_status.csv_link,
            csv_stale=csv_stale,
            warnings=ws_status.warnings,
            snapshot_age_days=ws_status.snapshot_age_days,
            snapshot_refresh_reminder=reminder,
        )
        return ws_status, response

    def rebuild_csv(self, *, now: datetime | None = None) -> AssistantResponse:
        _ = _resolve_now(now)
        state = self.backend.load_state()
        q_size = _queue_size(state)
        try:
            link = self.backend.rebuild_csv()
        except CsvWriteError as exc:
            return AssistantResponse(
                message=f"\u041d\u0435 удалось пересобрать ReWord.csv: {exc}",
                wrote_state=False,
                queue_size=q_size,
                csv_link=None,
                csv_stale=True,
                warnings=(str(exc),),
            )
        return AssistantResponse(
            message=f"Файл ReWord.csv пересобран ({q_size} карточ.). Ссылка: {link}",
            wrote_state=False,
            queue_size=q_size,
            csv_link=link,
            csv_stale=False,
        )

    def restore_deleted_csv(
        self, *, confirmed: bool, now: datetime | None = None
    ) -> AssistantResponse:
        _ = _resolve_now(now)
        if not confirmed:
            return AssistantResponse(
                message=(
                    "Требуется явное подтверждение (confirmed=True) для "
                    "восстановления удалённого ReWord.csv."
                ),
                wrote_state=False,
                needs_confirmation=True,
            )
        link, link_changed = self.backend.restore_deleted_csv(confirmed=True)
        state = self.backend.load_state()
        q_size = _queue_size(state)
        link_changed_warn = (
            "Ссылка на ReWord.csv изменилась после восстановления файла."
        )
        warnings: tuple[str, ...] = (link_changed_warn,) if link_changed else ()
        msg = (
            f"Файл ReWord.csv восстановлен из очереди ({q_size} карточ.). "
            f"Ссылка: {link}"
        )
        if link_changed:
            msg = f"{msg}\n{link_changed_warn}"
        return AssistantResponse(
            message=msg,
            wrote_state=True,
            queue_size=q_size,
            csv_link=link,
            csv_stale=False,
            warnings=warnings,
        )

    def restore_database(
        self, *, version_index: int = -1, confirmed: bool, now: datetime | None = None
    ) -> AssistantResponse:
        _ = _resolve_now(now)
        if not confirmed:
            return AssistantResponse(
                message=(
                    "Требуется явное подтверждение (confirmed=True) для "
                    "восстановления базы ReWord Database."
                ),
                wrote_state=False,
                needs_confirmation=True,
            )
        restored = self.backend.restore_database_from_version(
            version_index, confirmed=True
        )
        q_size = _queue_size(restored)
        csv_link: str | None = None
        csv_stale = restored.settings.csv_sync_state is not CsvSyncState.SYNCED
        warnings: tuple[str, ...] = ()
        if restored.settings.csv_sync_state is CsvSyncState.STALE:
            csv_link, csv_stale, warnings = _write_csv_or_mark_stale(
                self.backend, restored
            )
        elif restored.settings.csv_sync_state is CsvSyncState.SYNCED:
            csv_link = restored.settings.csv_link
        else:
            missing_csv_warn = (
                "Файл ReWord.csv отсутствует; восстановите \u0435\u0433\u043e отдельно."
            )
            warnings = (missing_csv_warn,)

        return AssistantResponse(
            message=(
                f"База данных восстановлена (версия ревизии {restored.revision}, "
                f"\u0432 очереди {q_size} карточ.)."
            ),
            wrote_state=True,
            queue_size=q_size,
            csv_link=csv_link,
            csv_stale=csv_stale,
            warnings=warnings,
        )

    def handle_message(
        self,
        text: str,
        *,
        other_services_present: bool = False,
        dialogue_turns: Sequence[DialogueTurn] = (),
        now: datetime | None = None,
        operation_id: str | None = None,
    ) -> AssistantResponse:
        ts = _resolve_now(now)
        stripped = text.strip()
        if not stripped:
            return AssistantResponse(
                message="Напишите команду или выражение для разбора.", wrote_state=False
            )

        reword_mentioned = _REWORD_MENTION_CHECK_RE.search(stripped) is not None
        normalized = _strip_reword_mention(stripped)
        lower = normalized.lower()
        effective_turns = (
            tuple(dialogue_turns) if dialogue_turns else tuple(self._dialogue_turns)
        )

        if _DISCUSSION_RE.match(lower) is not None:
            return AssistantResponse(
                message=(
                    "Это обычный разбор лексики без добавления \u0432 очередь. "
                    "Если нужно сохранить выражение, напишите "
                    "«Добавь \u0432 ReWord: ...»."
                ),
                wrote_state=False,
            )

        if (
            other_services_present
            and not reword_mentioned
            and _GENERIC_ADD_RE.match(lower) is not None
        ):
            return AssistantResponse(
                message=(
                    "\u0412 чате подключено несколько сервисов. Уточните, куда "
                    "добавить выражение (например: «Добавь \u0432 ReWord: ...»)."
                ),
                wrote_state=False,
                needs_clarification=True,
            )

        return self._dispatch_command(
            normalized,
            lower,
            dialogue_turns=effective_turns,
            now=ts,
            operation_id=operation_id,
        )

    def _dispatch_dialogue_add(
        self,
        normalized: str,
        *,
        dialogue_turns: Sequence[DialogueTurn],
        now: datetime,
        operation_id: str | None,
    ) -> AssistantResponse | None:
        last_match = _DIALOGUE_LAST_RE.match(normalized)
        if last_match is not None:
            start, end = last_match.span("count")
            raw_count = (normalized[start:end] if start != -1 else "").strip().lower()
            if not raw_count:
                limit_last = 1
            elif raw_count.isdigit():
                limit_last = int(raw_count)
            else:
                limit_last = _RU_NUMBER_WORDS.get(raw_count, 0)
            return self._execute_dialogue_add(
                dialogue_turns=dialogue_turns,
                limit_last=limit_last,
                now=now,
                operation_id=operation_id,
            )

        if _DIALOGUE_ALL_RE.match(normalized) is not None:
            return self._execute_dialogue_add(
                dialogue_turns=dialogue_turns,
                limit_last=None,
                now=now,
                operation_id=operation_id,
            )
        return None

    def _execute_dialogue_add(
        self,
        *,
        dialogue_turns: Sequence[DialogueTurn],
        limit_last: int | None,
        now: datetime,
        operation_id: str | None,
    ) -> AssistantResponse:
        if limit_last is not None and limit_last <= 0:
            return AssistantResponse(
                message="Укажите положительное количество выражений из диалога.",
                wrote_state=False,
                needs_clarification=True,
            )
        expressions = extract_from_dialogue(dialogue_turns, limit_last=limit_last)
        if not expressions:
            state = self.backend.load_state()
            return AssistantResponse(
                message=(
                    "\u0412 диалоге не найдено разобранных выражений. "
                    "Укажите, какие выражения добавить в ReWord."
                ),
                wrote_state=False,
                needs_clarification=True,
                queue_size=_queue_size(state),
                csv_link=self.backend.get_verified_csv_link(),
            )
        return self.add_from_dialogue(
            dialogue_turns, limit_last=limit_last, operation_id=operation_id, now=now
        ).response

    def _dispatch_regex_command(
        self,
        normalized: str,
        *,
        dialogue_turns: Sequence[DialogueTurn],
        now: datetime,
        operation_id: str | None,
    ) -> AssistantResponse | None:
        dialogue_resp = self._dispatch_dialogue_add(
            normalized,
            dialogue_turns=dialogue_turns,
            now=now,
            operation_id=operation_id,
        )
        if dialogue_resp is not None:
            return dialogue_resp

        add_match = _ADD_WITH_REWORD_RE.match(normalized)
        if add_match is not None:
            raw_expr = _TRAILING_IN_REWORD_RE.sub("", add_match.group("expr"))
            expr = _clean_extracted_expr(raw_expr)
            if not expr:
                return AssistantResponse(
                    message="Укажите выражение после команды «Добавь \u0432 ReWord».",
                    wrote_state=False,
                    needs_clarification=True,
                )
            return self.add_expression(
                CardDraftRequest(raw_expression=expr),
                operation_id=operation_id,
                now=now,
            ).response

        patterns: tuple[
            tuple[re.Pattern[str], str, Callable[[str], AssistantResponse]], ...
        ] = (
            (
                _REMOVE_FROM_QUEUE_RE,
                "expr",
                lambda val: self._handle_remove_command(
                    val, operation_id=operation_id, now=now
                ),
            ),
            (
                _EDIT_TRANSLATION_RE,
                "rest",
                lambda val: self._handle_edit_translation_command(
                    val, operation_id=operation_id, now=now
                ),
            ),
            (
                _IGNORE_SENSE_RE,
                "expr",
                lambda val: self._handle_ignore_command(
                    val, operation_id=operation_id, now=now
                ),
            ),
            (
                _ANALYZE_SPEECH_RE,
                "utt",
                lambda val: self._handle_analyze_speech_command(
                    val, operation_id=operation_id, now=now
                ),
            ),
        )
        for pattern, group_name, handler in patterns:
            match = pattern.match(normalized)
            if match is not None:
                return handler(match.group(group_name) or "")
        return None

    def _dispatch_route_command(
        self, *, lower: str, now: datetime, operation_id: str | None
    ) -> AssistantResponse:
        routes: tuple[tuple[str, Callable[[], AssistantResponse]], ...] = (
            ("настрой", lambda: self._handle_setup_command(now=now)),
            ("покажи статус", lambda: self.status(now=now)[1]),
            ("что в очереди", self._handle_queue_summary),
            ("пересобери csv", lambda: self.rebuild_csv(now=now)),
            (
                "выгрузи",
                lambda: self.export_queue(operation_id=operation_id, now=now)[1],
            ),
            (
                "отмени последнее действие",
                lambda: self.undo_last_action(operation_id=operation_id, now=now),
            ),
            ("обнови базу", self._handle_update_db_command),
            (
                "проведи ревизию",
                lambda: self._handle_review_command(lower=lower, now=now),
            ),
            ("покажи прогресс", self._handle_progress_command),
            ("что повторить", lambda: self._handle_recommendations_command(now=now)),
        )
        for trigger, handler in routes:
            if trigger in lower:
                return handler()
        if "следующ" in lower and ("замечан" in lower or "ревиз" in lower):
            return self._handle_review_command(lower=lower, now=now)
        if lower == "статус":
            return self.status(now=now)[1]

        return AssistantResponse(
            message=(
                "Команда на запись не распознана; обсуждение не изменяет очередь "
                "и словарь ReWord."
            ),
            wrote_state=False,
        )

    def _dispatch_command(
        self,
        normalized: str,
        lower: str,
        *,
        dialogue_turns: Sequence[DialogueTurn],
        now: datetime,
        operation_id: str | None,
    ) -> AssistantResponse:
        regex_response = self._dispatch_regex_command(
            normalized,
            dialogue_turns=dialogue_turns,
            now=now,
            operation_id=operation_id,
        )
        if regex_response is not None:
            return regex_response

        awaiting = bool(self._load_pending_disambiguation())
        import_intent = _parse_import_intent(
            normalized, awaiting_disambiguation=awaiting
        )
        if import_intent.kind is not _ImportIntentKind.NONE:
            return self._execute_import_intent(
                import_intent, now=now, operation_id=operation_id
            )

        return self._dispatch_route_command(
            lower=lower, now=now, operation_id=operation_id
        )

    def _resolve_single_queued_card(
        self, expr: str
    ) -> tuple[QueueCard | None, AssistantResponse | None]:
        queued = self.get_queue()
        matches = tuple(
            card
            for card in queued
            if _match_skipped_expression(
                card.current_version.payload.study_form, (expr,)
            )
        )
        link = self.backend.get_verified_csv_link()
        if not matches:
            return None, AssistantResponse(
                message=f"Выражение «{expr}» не найдено в очереди.",
                wrote_state=False,
                queue_size=len(queued),
                csv_link=link,
            )
        if len(matches) > 1:
            forms = ", ".join(
                f"{c.current_version.payload.study_form} "
                f"({c.current_version.metadata.linguistics.sense_key})"
                for c in matches
            )
            return None, AssistantResponse(
                message=(
                    f"Найдено несколько карточек в очереди: {forms}. Уточните смысл."
                ),
                wrote_state=False,
                needs_clarification=True,
                queue_size=len(queued),
                csv_link=link,
            )
        return matches[0], None

    def _handle_remove_command(
        self, raw_expr: str, *, operation_id: str | None, now: datetime
    ) -> AssistantResponse:
        expr = _clean_extracted_expr(raw_expr)
        if not expr:
            return AssistantResponse(
                message="Укажите выражение, которое нужно убрать из очереди.",
                wrote_state=False,
                needs_clarification=True,
            )
        card, err_resp = self._resolve_single_queued_card(expr)
        if err_resp is not None or card is None:
            return err_resp or AssistantResponse(
                message=f"Выражение «{expr}» не найдено в очереди.", wrote_state=False
            )
        return self.remove_from_queue(card.card_id, operation_id=operation_id, now=now)

    def _handle_edit_translation_command(
        self, raw_rest: str, *, operation_id: str | None, now: datetime
    ) -> AssistantResponse:
        stripped = raw_rest.strip()
        split_match = _EDIT_TRANSLATION_SPLIT_RE.search(stripped)
        if split_match is None:
            return AssistantResponse(
                message=(
                    "Укажите выражение и новый перевод в формате: "
                    "«Измени перевод <выражение>: <новый перевод>»."
                ),
                wrote_state=False,
                needs_clarification=True,
            )
        expr = _clean_extracted_expr(stripped[: split_match.start()])
        new_translation = stripped[split_match.end() :].strip().strip("«»\"'")
        if not expr or not new_translation:
            return AssistantResponse(
                message="Укажите выражение и новый перевод для обновления карточки.",
                wrote_state=False,
                needs_clarification=True,
            )
        card, err_resp = self._resolve_single_queued_card(expr)
        if err_resp is not None or card is None:
            return err_resp or AssistantResponse(
                message=f"Выражение «{expr}» не найдено в очереди.", wrote_state=False
            )
        return self.edit_card(
            card.card_id,
            translation_ru=new_translation,
            operation_id=operation_id,
            now=now,
        ).response

    def _handle_ignore_command(
        self, raw_expr: str, *, operation_id: str | None, now: datetime
    ) -> AssistantResponse:
        expr = _clean_extracted_expr(raw_expr)
        if not expr:
            return AssistantResponse(
                message="Укажите выражение, которое больше не нужно предлагать.",
                wrote_state=False,
                needs_clarification=True,
            )
        prepared = prepare_study_card(
            CardDraftRequest(raw_expression=expr, confirm_p4=True)
        )
        if prepared.status is PreparationStatus.READY and prepared.metadata is not None:
            pos = prepared.metadata.linguistics.part_of_speech
            sense_key = prepared.metadata.linguistics.sense_key
            study_form = (
                prepared.payload.study_form if prepared.payload is not None else expr
            )
        else:
            pos = PartOfSpeech.EXPRESSION
            sense_key = "default"
            study_form = expr
        return self.ignore_sense(
            study_form, pos, sense_key, operation_id=operation_id, now=now
        )

    def _handle_analyze_speech_command(
        self, raw_utterance: str, *, operation_id: str | None, now: datetime
    ) -> AssistantResponse:
        utterance = raw_utterance.strip()
        if not utterance:
            return AssistantResponse(
                message=(
                    "Укажите реплику или фрагмент речи после команды "
                    "«Разбери мои ошибки»."
                ),
                wrote_state=False,
                needs_clarification=True,
            )
        state_before = self.backend.load_state()
        count_before = len(state_before.speech_observations)
        observations = self.analyze_speech(
            [utterance],
            topic="active speech",
            explicit_command=True,
            operation_id=operation_id,
            now=now,
        )
        state_after = self.backend.load_state()
        wrote_state = len(state_after.speech_observations) > count_before
        q_size = _queue_size(state_after)
        link = self.backend.get_verified_csv_link()
        if not observations:
            return AssistantResponse(
                message=(
                    "Выраженных ошибок грамматики или управления в реплике не найдено."
                ),
                wrote_state=False,
                queue_size=q_size,
                csv_link=link,
            )
        details = "; ".join(
            f"«{obs.user_pattern}» -> «{obs.natural_us_variant}»"
            for obs in observations
        )
        return AssistantResponse(
            message=f"Наблюдения \u043e\u0431 активной речи сохранены: {details}.",
            wrote_state=wrote_state,
            queue_size=q_size,
            csv_link=link,
        )

    @staticmethod
    def _handle_update_db_command() -> AssistantResponse:
        return AssistantResponse(
            message=(
                "Для обновления базы укажите путь к файлу резервной копии ReWord "
                "(.sqlite / .db) или загрузите бэкап через upload_snapshot."
            ),
            wrote_state=False,
            needs_clarification=True,
        )

    def _handle_setup_command(self, *, now: datetime) -> AssistantResponse:
        try:
            _, response = self.setup(now=now)
        except AmbiguousWorkspaceError as exc:
            return AssistantResponse(
                message=(
                    f"{exc}. Укажите идентификатор нужной папки ReWord для продолжения."
                ),
                wrote_state=False,
                needs_clarification=True,
            )
        except WorkspaceError as exc:
            return AssistantResponse(
                message=f"Ошибка настройки рабочей области: {exc}",
                wrote_state=False,
                warnings=(str(exc),),
            )
        return response

    def _handle_queue_summary(self) -> AssistantResponse:
        queued = self.get_queue()
        link = self.backend.get_verified_csv_link()
        if not queued:
            return AssistantResponse(
                message="Очередь на импорт пуста.",
                wrote_state=False,
                queue_size=0,
                csv_link=link,
            )
        items = ", ".join(c.current_version.payload.study_form for c in queued)
        return AssistantResponse(
            message=f"\u0412 очереди {len(queued)} карточ.: {items}.",
            wrote_state=False,
            queue_size=len(queued),
            csv_link=link,
        )

    def _load_pending_disambiguation_context(self) -> PendingDisambiguation:
        try:
            return self.backend.load_pending_disambiguation_context(
                chat_scope=self._chat_scope
            )
        except DatabaseRecoveryRequiredError:
            return PendingDisambiguation()

    def _load_pending_disambiguation(self) -> tuple[str, ...]:
        return self._load_pending_disambiguation_context().export_ids

    def _save_pending_disambiguation(
        self, export_ids: tuple[str, ...], *, skipped_card_ids: tuple[str, ...] = ()
    ) -> None:
        try:
            self.backend.save_pending_disambiguation(
                export_ids,
                chat_scope=self._chat_scope,
                skipped_card_ids=skipped_card_ids,
            )
        except DatabaseRecoveryRequiredError:
            return

    def _clear_disambiguation_state(self) -> None:
        self._save_pending_disambiguation(())

    @staticmethod
    def _match_export_id_in_state(raw_id: str, state: WorkspaceState) -> str | None:
        return next(
            (
                exp.export_id
                for exp in state.exports
                if exp.export_id.lower() == raw_id.lower()
            ),
            CURRENT_QUEUE_EXPORT_ID
            if raw_id.lower() == CURRENT_QUEUE_EXPORT_ID
            else None,
        )

    def _inspect_export_by_id(self, raw_id: str, *, now: datetime) -> AssistantResponse:
        state = self.backend.load_state()
        matched_id = self._match_export_id_in_state(raw_id, state)
        q_size = _queue_size(state)
        link = self.backend.get_verified_csv_link()
        if matched_id is None:
            return AssistantResponse(
                message=f"Выгрузка «{raw_id}» не найдена.",
                wrote_state=False,
                queue_size=q_size,
                csv_link=link,
            )
        if matched_id == CURRENT_QUEUE_EXPORT_ID:
            target = _build_live_queue_export(_queued_cards(state), now)
        else:
            target = next(e for e in state.exports if e.export_id == matched_id)
        if not target.items:
            return AssistantResponse(
                message=f"Выгрузка {target.export_id} пуста (0 карточ.).",
                wrote_state=False,
                queue_size=q_size,
                csv_link=link,
            )
        items_desc = "; ".join(
            f"{item.study_form} (v{item.version_number}, "
            f"{target.status_for_version(item.version_id).value})"
            for item in target.items
        )
        return AssistantResponse(
            message=(
                f"Содержимое выгрузки {target.export_id} "
                f"({len(target.items)} карточ.): {items_desc}."
            ),
            wrote_state=False,
            queue_size=q_size,
            csv_link=link,
        )

    def _refresh_stale_disambiguation_response(
        self,
        *,
        state: WorkspaceState,
        distinct: Sequence[ExportRecord],
        cards_by_id: dict[str, QueueCard],
        reason_prefix: str,
        skipped_card_ids: tuple[str, ...] = (),
    ) -> AssistantResponse:
        q_size = _queue_size(state)
        verified_link = self.backend.get_verified_csv_link()
        if len(distinct) > 1:
            _, options_msg = _build_disambiguation_options(distinct, cards_by_id)
            self._save_pending_disambiguation(
                tuple(exp.export_id for exp in distinct),
                skipped_card_ids=skipped_card_ids,
            )
            return AssistantResponse(
                message=f"{reason_prefix} {options_msg}".strip(),
                wrote_state=False,
                needs_clarification=True,
                queue_size=q_size,
                csv_link=verified_link,
            )
        if len(distinct) == 1:
            only_exp = distinct[0]
            only_count = len(_export_active_signature(only_exp, cards_by_id))
            if skipped_card_ids:
                self._save_pending_disambiguation(
                    (only_exp.export_id,), skipped_card_ids=skipped_card_ids
                )
            else:
                self._clear_disambiguation_state()
            return AssistantResponse(
                message=(
                    f"{reason_prefix} Осталась выгрузка {only_exp.export_id} "
                    f"({only_count} карточ.) — подтвердите её по ID или напишите "
                    "«Импортировал»."
                ).strip(),
                wrote_state=False,
                needs_clarification=True,
                queue_size=q_size,
                csv_link=verified_link,
            )
        self._clear_disambiguation_state()
        return AssistantResponse(
            message="Нет неподтверждённых выгрузок для закрытия.",
            wrote_state=False,
            needs_clarification=False,
            queue_size=q_size,
            csv_link=verified_link,
        )

    def _resolve_explicit_export_id_reply(  # ruff: ignore[too-many-parameters]
        self,
        text: str,
        *,
        now: datetime,
        operation_id: str | None,
        skipped_expressions: Sequence[str] = (),
        skipped_card_ids: Sequence[str] = (),
        error_on_missing: bool = False,
    ) -> AssistantResponse | None:
        raw_id = _find_raw_export_id(text)
        if raw_id is None:
            return None
        state = self.backend.load_state()
        matched_id = self._match_export_id_in_state(raw_id, state)
        if matched_id is None:
            if not error_on_missing:
                return None
            q_size = _queue_size(state)
            return AssistantResponse(
                message=(
                    f"Выгрузка «{raw_id}» не найдена. "
                    f"Очередь ({q_size} карточ.) сохранена без изменений."
                ),
                wrote_state=False,
                needs_clarification=True,
                queue_size=q_size,
                csv_link=self.backend.get_verified_csv_link(),
            )
        return self.confirm_import(
            export_id=matched_id,
            skipped_expressions=skipped_expressions,
            skipped_card_ids=skipped_card_ids,
            operation_id=operation_id,
            now=now,
        ).response

    def _missing_skips_clarification(self) -> AssistantResponse:
        state = self.backend.load_state()
        q_size = _queue_size(state)
        return AssistantResponse(
            message=(
                "Укажите, какие именно выражения были пропущены при "
                f"импорте. Очередь ({q_size} карточ.) сохранена без изменений."
            ),
            wrote_state=False,
            needs_clarification=True,
            queue_size=q_size,
            csv_link=self.backend.get_verified_csv_link(),
        )

    def _guard_relative_choice_repeat(
        self,
        *,
        state: WorkspaceState,
        distinct: Sequence[ExportRecord],
        cards_by_id: dict[str, QueueCard],
        choice: tuple[str, int | None],
        pending_ctx: PendingDisambiguation,
    ) -> AssistantResponse | None:
        kind = choice[0]
        presented = pending_ctx.export_ids
        preserved_card_ids = pending_ctx.skipped_card_ids
        if kind in {"first", "previous"}:
            if len(distinct) <= 1:
                reason = (
                    "Предыдущая выгрузка уже была подтверждена ранее."
                    if _has_confirmed_export_relative_to_distinct(
                        state, distinct, direction="earlier"
                    )
                    else "Нет предыдущей выгрузки для выбора."
                )
                return self._refresh_stale_disambiguation_response(
                    state=state,
                    distinct=distinct,
                    cards_by_id=cards_by_id,
                    reason_prefix=reason,
                    skipped_card_ids=preserved_card_ids,
                )
            if not presented and _has_confirmed_export_relative_to_distinct(
                state, distinct, direction="earlier"
            ):
                return self._refresh_stale_disambiguation_response(
                    state=state,
                    distinct=distinct,
                    cards_by_id=cards_by_id,
                    reason_prefix=(
                        "Предыдущая выгрузка уже была подтверждена ранее — "
                        "повтор не применяется к следующей выгрузке автоматически."
                    ),
                    skipped_card_ids=preserved_card_ids,
                )
        if (
            kind == "latest"
            and len(distinct) == 1
            and not presented
            and _has_confirmed_export_relative_to_distinct(
                state, distinct, direction="later"
            )
        ):
            return self._refresh_stale_disambiguation_response(
                state=state,
                distinct=distinct,
                cards_by_id=cards_by_id,
                reason_prefix="Последняя выгрузка уже была подтверждена ранее.",
                skipped_card_ids=preserved_card_ids,
            )
        return None

    def _match_disambiguation_considering_staleness(  # ruff: ignore[too-many-parameters]
        self,
        *,
        state: WorkspaceState,
        distinct: Sequence[ExportRecord],
        cards_by_id: dict[str, QueueCard],
        choice: tuple[str, int | None],
        preserved_card_ids: tuple[str, ...],
        from_disambiguation_reply: bool = False,
    ) -> tuple[ExportRecord | None, AssistantResponse | None]:
        presented = self._load_pending_disambiguation()
        current_ids = tuple(exp.export_id for exp in distinct)
        is_stale = bool(presented) and set(current_ids) != set(presented)
        if not is_stale:
            active_presented = presented if from_disambiguation_reply else ()
            repeat_guard = self._guard_relative_choice_repeat(
                state=state,
                distinct=distinct,
                cards_by_id=cards_by_id,
                choice=choice,
                pending_ctx=PendingDisambiguation(
                    export_ids=active_presented, skipped_card_ids=preserved_card_ids
                ),
            )
            if repeat_guard is not None:
                return None, repeat_guard
            return _match_disambiguation_export(distinct, cards_by_id, choice), None

        if choice[1] is None:
            return None, self._refresh_stale_disambiguation_response(
                state=state,
                distinct=distinct,
                cards_by_id=cards_by_id,
                reason_prefix=(
                    "После предыдущего вопроса появились новые карточки или "
                    "выгрузки, поэтому относительный ответ устарел."
                ),
                skipped_card_ids=preserved_card_ids,
            )
        presented_set = set(presented)
        presented_distinct = [exp for exp in distinct if exp.export_id in presented_set]
        matched = _match_disambiguation_export(presented_distinct, cards_by_id, choice)
        if matched is None:
            return None, self._refresh_stale_disambiguation_response(
                state=state,
                distinct=distinct,
                cards_by_id=cards_by_id,
                reason_prefix="После предыдущего вопроса состав очереди изменился.",
                skipped_card_ids=preserved_card_ids,
            )
        return matched, None

    def _confirm_disambiguation_choice(  # ruff: ignore[too-many-parameters]
        self,
        target_text: str,
        *,
        effective_skips: Sequence[str],
        effective_card_ids: Sequence[str],
        now: datetime,
        operation_id: str | None,
        from_disambiguation_reply: bool = False,
    ) -> AssistantResponse | None:
        choice = _parse_disambiguation_choice(target_text, allow_contextual=True)
        if choice is None:
            return None
        state = self.backend.load_state()
        distinct, cards_by_id = _collect_distinct_unconfirmed_exports(state, now)
        preserved_card_ids, unresolved = _resolve_skipped_card_ids(
            distinct,
            cards_by_id,
            skipped_expressions=effective_skips,
            skipped_card_ids=effective_card_ids,
        )
        if unresolved:
            q_size = _queue_size(state)
            return AssistantResponse(
                message=(
                    "\u041d\u0435 найдены в выгрузке пропущенные выражения: "
                    f"{', '.join(unresolved)}. Вся очередь ({q_size} карточ.) "
                    "сохранена без изменений."
                ),
                wrote_state=False,
                needs_clarification=True,
                queue_size=q_size,
                csv_link=self.backend.get_verified_csv_link(),
            )

        matched, stale_resp = self._match_disambiguation_considering_staleness(
            state=state,
            distinct=distinct,
            cards_by_id=cards_by_id,
            choice=choice,
            preserved_card_ids=preserved_card_ids,
            from_disambiguation_reply=from_disambiguation_reply,
        )
        if stale_resp is not None:
            return stale_resp
        if matched is not None:
            return self.confirm_import(
                export_id=matched.export_id,
                skipped_expressions=effective_skips,
                skipped_card_ids=effective_card_ids,
                operation_id=operation_id,
                now=now,
            ).response
        return self._refresh_stale_disambiguation_response(
            state=state,
            distinct=distinct,
            cards_by_id=cards_by_id,
            reason_prefix="",
            skipped_card_ids=preserved_card_ids,
        )

    def _handle_import_negation(self) -> AssistantResponse:
        self._clear_disambiguation_state()
        state = self.backend.load_state()
        q_size = _queue_size(state)
        return AssistantResponse(
            message=(
                "Понял, импорт ещё не выполнен. "
                f"Очередь ({q_size} карточ.) сохранена без изменений."
            ),
            wrote_state=False,
            queue_size=q_size,
            csv_link=self.backend.get_verified_csv_link(),
        )

    def _handle_import_question_status(self) -> AssistantResponse:
        state = self.backend.load_state()
        q_size = _queue_size(state)
        link = self.backend.get_verified_csv_link()
        if q_size == 0:
            return AssistantResponse(
                message=(
                    "Очередь на импорт пуста (0 карточ.): "
                    "неподтверждённых выгрузок нет."
                ),
                wrote_state=False,
                queue_size=0,
                csv_link=link,
            )
        items = ", ".join(
            c.current_version.payload.study_form for c in _queued_cards(state)
        )
        return AssistantResponse(
            message=(
                f"Импорт ещё не подтверждён: в очереди {q_size} карточ. ({items}). "
                "Напишите «Импортировал» без вопроса, чтобы подтвердить."
            ),
            wrote_state=False,
            queue_size=q_size,
            csv_link=link,
        )

    def _handle_partial_unknown_import(
        self, *, unknown_skip_count: int | None
    ) -> AssistantResponse:
        self._clear_disambiguation_state()
        state = self.backend.load_state()
        q_size = _queue_size(state)
        if unknown_skip_count is not None and unknown_skip_count > 0:
            message = (
                f"Вся очередь ({q_size} карточ.) сохранена без изменений: "
                f"назовите {unknown_skip_count} пропущенных карточек или "
                "загрузите свежий снимок ReWord для сверки."
            )
        else:
            message = (
                f"Вся очередь ({q_size} карточ.) сохранена без изменений: "
                "назовите пропущенные карточки (например: «Импортировал всё, "
                "кроме ...») или загрузите свежий снимок ReWord для сверки."
            )
        return AssistantResponse(
            message=message,
            wrote_state=False,
            needs_clarification=True,
            queue_size=q_size,
            csv_link=self.backend.get_verified_csv_link(),
        )

    def _handle_ambiguous_import_phrase(self) -> AssistantResponse:
        state = self.backend.load_state()
        q_size = _queue_size(state)
        return AssistantResponse(
            message=(
                f"Запрос \u043e\u0431 импорте неоднозначен — "
                f"очередь ({q_size} карточ.) "
                "сохранена без изменений. Подтвердите явно: «Импортировал», "
                "«Импортировал всё, кроме …» или укажите конкретную выгрузку."
            ),
            wrote_state=False,
            needs_clarification=True,
            queue_size=q_size,
            csv_link=self.backend.get_verified_csv_link(),
        )

    def _execute_confirm_target(
        self,
        *,
        target_text: str,
        skipped_expressions: Sequence[str],
        now: datetime,
        operation_id: str | None,
        from_disambiguation_reply: bool = False,
    ) -> AssistantResponse:
        effective_skips: tuple[str, ...] = tuple(skipped_expressions)
        effective_card_ids: tuple[str, ...] = ()
        if not effective_skips:
            pending_ctx = self._load_pending_disambiguation_context()
            if pending_ctx.skipped_card_ids:
                effective_card_ids = pending_ctx.skipped_card_ids
            if pending_ctx.legacy_skipped_expressions:
                effective_skips = pending_ctx.legacy_skipped_expressions

        id_resp = self._resolve_explicit_export_id_reply(
            target_text,
            now=now,
            operation_id=operation_id,
            skipped_expressions=effective_skips,
            skipped_card_ids=effective_card_ids,
            error_on_missing=True,
        )
        if id_resp is not None:
            return id_resp

        choice_resp = self._confirm_disambiguation_choice(
            target_text,
            effective_skips=effective_skips,
            effective_card_ids=effective_card_ids,
            now=now,
            operation_id=operation_id,
            from_disambiguation_reply=from_disambiguation_reply,
        )
        if choice_resp is not None:
            return choice_resp

        state = self.backend.load_state()
        q_size = _queue_size(state)
        return AssistantResponse(
            message=(
                f"\u041d\u0435 удалось определить выгрузку «{target_text}» — очередь "
                f"({q_size} карточ.) сохранена без изменений."
            ),
            wrote_state=False,
            needs_clarification=True,
            queue_size=q_size,
            csv_link=self.backend.get_verified_csv_link(),
        )

    def _execute_confirm_all(
        self, *, now: datetime, operation_id: str | None
    ) -> AssistantResponse:
        pending_ctx = self._load_pending_disambiguation_context()
        use_pending = not pending_ctx.is_empty
        preserved_card_ids = pending_ctx.skipped_card_ids if use_pending else ()
        preserved_legacy_skips = (
            pending_ctx.legacy_skipped_expressions if use_pending else ()
        )
        return self.confirm_import(
            skipped_expressions=preserved_legacy_skips,
            skipped_card_ids=preserved_card_ids,
            operation_id=operation_id,
            now=now,
        ).response

    def _execute_import_intent(
        self, intent: _ImportIntent, *, now: datetime, operation_id: str | None
    ) -> AssistantResponse:
        handlers: dict[_ImportIntentKind, Callable[[], AssistantResponse]] = {
            _ImportIntentKind.QUESTION: self._handle_import_question_status,
            _ImportIntentKind.NEGATION: self._handle_import_negation,
            _ImportIntentKind.INSPECT_EXPORT: lambda: self._inspect_export_by_id(
                intent.inspect_export_id or "", now=now
            ),
            _ImportIntentKind.PARTIAL_UNKNOWN: lambda: (
                self._handle_partial_unknown_import(
                    unknown_skip_count=intent.unknown_skip_count
                )
            ),
            _ImportIntentKind.CONFIRM_ALL: lambda: self._execute_confirm_all(
                now=now, operation_id=operation_id
            ),
            _ImportIntentKind.CONFIRM_TARGET: lambda: self._execute_confirm_target(
                target_text=intent.target_text,
                skipped_expressions=(),
                now=now,
                operation_id=operation_id,
                from_disambiguation_reply=intent.from_disambiguation_reply,
            ),
            _ImportIntentKind.CONFIRM_WITH_SKIPS: lambda: (
                self._missing_skips_clarification()
                if intent.has_missing_skips
                else (
                    self._execute_confirm_target(
                        target_text=intent.target_text,
                        skipped_expressions=intent.skipped_expressions,
                        now=now,
                        operation_id=operation_id,
                    )
                    if intent.target_text
                    else self.confirm_import(
                        skipped_expressions=intent.skipped_expressions,
                        operation_id=operation_id,
                        now=now,
                    ).response
                )
            ),
            _ImportIntentKind.AMBIGUOUS_IMPORT_PHRASE: (
                self._handle_ambiguous_import_phrase
            ),
        }
        handler = handlers.get(intent.kind)
        if handler is None:
            return self._handle_ambiguous_import_phrase()
        return handler()

    @staticmethod
    def _parse_review_filter_and_size(lower: str) -> tuple[ReviewFilter, int]:
        severity: Severity | None = None
        if "критич" in lower:
            severity = Severity.CRITICAL
        elif "высок" in lower:
            severity = Severity.HIGH
        elif "средн" in lower:
            severity = Severity.MEDIUM
        elif "низк" in lower:
            severity = Severity.LOW

        priority: Priority | None = None
        for prio in Priority:
            if re.search(rf"\b{prio.value.lower()}\b", lower) is not None:
                priority = prio
                break

        page_size = DEFAULT_REVIEW_PAGE_SIZE
        ps_match = _REVIEW_PAGE_SIZE_RE.search(lower)
        if ps_match is not None:
            requested = int(ps_match.group("size"))
            page_size = max(MIN_REVIEW_PAGE_SIZE, min(MAX_REVIEW_PAGE_SIZE, requested))

        return ReviewFilter(severity=severity, study_priority=priority), page_size

    @staticmethod
    def _format_review_page_message(
        *, findings: Sequence[ReviewFinding], page: ReviewPage, is_next_page: bool
    ) -> str:
        open_count = sum(1 for f in findings if f.decision is ReviewDecisionStatus.OPEN)
        prefix = "Следующая страница ревизии" if is_next_page else "Ревизия завершена"
        header = (
            f"{prefix}: всего замечаний {len(findings)}, открытых {open_count}, "
            f"показано {len(page.items)} из {page.total_matching} "
            f"(осталось {page.remaining})."
        )
        if not page.items:
            return (
                f"{header}\n"
                "\u0417\u0430\u043c\u0435\u0447\u0430\u043dий по выбранному "
                "фильтру не найдено."
            )
        lines = [header]
        for idx, finding in enumerate(page.items, start=page.offset + 1):
            lines.append(
                f"{idx}. [{finding.severity.value} | уверенность: "
                f"{finding.confidence.value} | приоритет: "
                f"{finding.study_priority.value}] карточка {finding.card_ref} "
                f"({finding.card_version_ref}), поле {finding.field_name}: "
                f"«{finding.original_text}» -> «{finding.suggested_text}» — "
                f"{finding.reason}"
            )
        return "\n".join(lines)

    def _handle_review_command(self, *, lower: str, now: datetime) -> AssistantResponse:
        state = self.backend.load_state()
        if _active_snapshot(state) is None:
            return AssistantResponse(
                message="Сначала загрузите снимок базы ReWord для проведения ревизии.",
                wrote_state=False,
                queue_size=_queue_size(state),
            )
        rev_filter, page_size = self._parse_review_filter_and_size(lower)
        is_next = "следующ" in lower
        if not is_next or not state.review_findings:
            findings = self.run_review(now=now)
            offset = 0
            wrote_state = True
        else:
            findings = state.review_findings
            offset = (
                self._last_review_offset
                if rev_filter == self._last_review_filter
                else 0
            )
            wrote_state = False

        page = self.get_review_page(
            offset=offset, page_size=page_size, filters=rev_filter
        )
        self._last_review_offset = page.offset + len(page.items)
        self._last_review_filter = rev_filter
        msg = self._format_review_page_message(
            findings=findings, page=page, is_next_page=is_next and not wrote_state
        )
        return AssistantResponse(
            message=msg,
            wrote_state=wrote_state,
            queue_size=_queue_size(state),
            csv_link=self.backend.get_verified_csv_link(),
            review_page=page,
        )

    def _handle_progress_command(self) -> AssistantResponse:
        state = self.backend.load_state()
        if _active_snapshot(state) is None:
            return AssistantResponse(
                message=(
                    "Сначала загрузите снимок базы ReWord для отчёта \u043e прогрессе."
                ),
                wrote_state=False,
                queue_size=_queue_size(state),
            )
        report = self.get_activity()
        return AssistantResponse(
            message=(
                f"Карточек \u0432 снимке: {report.unique_cards_total}, "
                f"подтверждённых событий: {report.total_events}, "
                f"активных дней: {len(report.active_days)}."
            ),
            wrote_state=False,
            queue_size=_queue_size(state),
        )

    def _handle_recommendations_command(self, *, now: datetime) -> AssistantResponse:
        state = self.backend.load_state()
        if _active_snapshot(state) is None:
            return AssistantResponse(
                message="Сначала загрузите снимок базы ReWord для подбора повторений.",
                wrote_state=False,
                queue_size=_queue_size(state),
            )
        recs = self.get_recommendations(now=now)
        top = (
            ", ".join(
                item.study_form
                for item in recs.due_for_review[:_TOP_RECOMMENDATIONS_COUNT]
            )
            or "нет"
        )
        return AssistantResponse(
            message=(
                f"Рекомендую повторить ({len(recs.due_for_review)}): {top}. "
                f"Пробелов рабочей лексики: {len(recs.work_call_gaps)}."
            ),
            wrote_state=False,
            queue_size=_queue_size(state),
        )

    def _persist_staleness_reminder(
        self, state: WorkspaceState, *, should_remind: bool, active_snap_id: str | None
    ) -> WorkspaceState:
        if not should_remind or active_snap_id is None:
            return state
        return self.backend.commit_state(
            replace(
                state,
                settings=replace(
                    state.settings, stale_snapshot_reminded_for=active_snap_id
                ),
            ),
            expected_revision=state.revision,
        )

    def _evaluate_candidate(  # ruff: ignore[too-many-parameters]
        self,
        *,
        req: CardDraftRequest,
        op_id: str,
        cards: Sequence[QueueCard],
        state: WorkspaceState,
        known_vocab: tuple[str, ...],
        now: datetime,
        confirm_specialized: bool,
    ) -> _EvaluatedCandidate:
        prepared = prepare_study_card(req, known_vocabulary=known_vocab)
        if (
            prepared.status is not PreparationStatus.READY
            or prepared.payload is None
            or prepared.metadata is None
            or prepared.unit_key is None
        ):
            return _EvaluatedCandidate(outcome_kind="unready", prepared=prepared)

        candidate = _PreparedCandidate(
            request=req,
            payload=prepared.payload,
            metadata=prepared.metadata,
            unit_key=prepared.unit_key,
            typo_correction=prepared.typo_correction,
        )
        match = find_matches(
            candidate.payload,
            candidate.metadata,
            candidate.unit_key,
            queue_cards=cards,
            exports=state.exports,
            vocabulary=state.vocabulary,
            ignored=state.ignored,
        )
        return self._classify_matched_candidate(
            prepared=prepared,
            candidate=candidate,
            match=match,
            op_id=op_id,
            cards=cards,
            now=now,
            confirm_specialized=confirm_specialized,
        )

    def _classify_matched_candidate(  # ruff: ignore[too-many-parameters]
        self,
        *,
        prepared: PreparedCardResult,
        candidate: _PreparedCandidate,
        match: MatchResult,
        op_id: str,
        cards: Sequence[QueueCard],
        now: datetime,
        confirm_specialized: bool,
    ) -> _EvaluatedCandidate:
        if match.disposition is MatchDisposition.EXACT_UNIT:
            if match.matched_source == "queue" and match.matched_card_id is not None:
                target_card, updated_cards = self._apply_repeat_to_cards(
                    cards, target_id=match.matched_card_id, candidate=candidate, now=now
                )
                study_form = target_card.current_version.payload.study_form
                repeat_entry = HistoryEntry(
                    operation_id=op_id,
                    action=HistoryAction.REPEAT_REQUEST,
                    timestamp=now,
                    chat_id=self.chat_id,
                    summary=f"Повторный запрос выражения «{study_form}».",
                    card_id=target_card.card_id,
                    version_id=target_card.current_version.version_id,
                )
                return _EvaluatedCandidate(
                    outcome_kind="repeated",
                    prepared=prepared,
                    candidate=candidate,
                    match=match,
                    card=target_card,
                    updated_cards=updated_cards,
                    history_entry=repeat_entry,
                )
            return _EvaluatedCandidate(
                outcome_kind="non_queue_exact",
                prepared=prepared,
                candidate=candidate,
                match=match,
            )

        stop_kind_map: dict[MatchDisposition, Literal["vocab_stop", "ambiguous"]] = {
            MatchDisposition.BUILT_IN_RECOMMEND_STUDY: "vocab_stop",
            MatchDisposition.STUDIED_OK: "vocab_stop",
            MatchDisposition.STUDIED_NEEDS_REVIEW: "vocab_stop",
            MatchDisposition.AMBIGUOUS: "ambiguous",
        }
        stop_kind = stop_kind_map.get(match.disposition)
        if stop_kind is not None:
            return _EvaluatedCandidate(
                outcome_kind=stop_kind,
                prepared=prepared,
                candidate=candidate,
                match=match,
            )

        poly_finding: ReviewFinding | None = None
        if match.disposition is MatchDisposition.POLYSEMOUS_PARTIAL:
            poly_finding = _build_polysemous_finding(match, candidate, now)
            if not confirm_specialized:
                return _EvaluatedCandidate(
                    outcome_kind="polysemous",
                    prepared=prepared,
                    candidate=candidate,
                    match=match,
                    poly_finding=poly_finding,
                )

        new_card = _make_new_queue_card(candidate, operation_id=op_id, now=now)
        add_entry = HistoryEntry(
            operation_id=op_id,
            action=HistoryAction.ADD,
            timestamp=now,
            chat_id=self.chat_id,
            summary=f"Добавлена карточка «{candidate.payload.study_form}».",
            card_id=new_card.card_id,
            version_id=new_card.current_version.version_id,
        )
        return _EvaluatedCandidate(
            outcome_kind="added",
            prepared=prepared,
            candidate=candidate,
            match=match,
            card=new_card,
            updated_cards=(*cards, new_card),
            history_entry=add_entry,
            poly_finding=poly_finding,
        )

    def add_expression(
        self,
        request: CardDraftRequest,
        *,
        operation_id: str | None = None,
        now: datetime | None = None,
        confirm_specialized: bool = False,
    ) -> AddCardResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("add", operation_id)

        def _attempt() -> AddCardResponse:
            try:
                state = self.backend.load_state()
            except DriveUnavailableError:
                return _emergency_response_for_request(request)

            if operation_id is not None:
                existing_entry = _find_history_entry(state, operation_id)
                if existing_entry is not None and existing_entry.card_id is not None:
                    return self._handle_idempotent_add_retry(
                        state, existing_entry.card_id
                    )

            state = _heal_csv_if_stale(self.backend, state)
            active_snap = _active_snapshot(state)
            should_remind, age_days = check_snapshot_staleness(
                active_snap,
                now=ts,
                already_reminded_for=state.settings.stale_snapshot_reminded_for,
            )
            staleness = _StalenessInfo(
                should_remind=should_remind,
                age_days=age_days,
                active_snap_id=active_snap.snapshot_id if active_snap else None,
            )
            ctx = _AddContext(
                op_id=op_id,
                now=ts,
                confirm_specialized=confirm_specialized,
                should_remind=should_remind,
                age_days=age_days,
                active_snap_id=staleness.active_snap_id,
            )
            evaluated = self._evaluate_candidate(
                req=request,
                op_id=op_id,
                cards=state.cards,
                state=state,
                known_vocab=_known_vocabulary(state),
                now=ts,
                confirm_specialized=confirm_specialized,
            )
            return self._resolve_evaluated_single_add(
                state=state, evaluated=evaluated, staleness=staleness, ctx=ctx
            )

        return self._run_with_optimistic_retry(_attempt)

    def _resolve_evaluated_single_add(
        self,
        *,
        state: WorkspaceState,
        evaluated: _EvaluatedCandidate,
        staleness: _StalenessInfo,
        ctx: _AddContext,
    ) -> AddCardResponse:
        if evaluated.outcome_kind == "unready":
            return self._build_unready_add_response(
                evaluated.prepared, state=state, staleness=staleness
            )

        candidate = evaluated.candidate
        match = evaluated.match
        if candidate is None or match is None:
            msg = "Evaluated candidate missing candidate or match"
            raise ValueError(msg)

        if evaluated.outcome_kind == "repeated":
            return self._commit_repeated_single_add(
                state=state,
                candidate=candidate,
                match=match,
                evaluated=evaluated,
                ctx=ctx,
            )
        if evaluated.outcome_kind == "non_queue_exact":
            return self._handle_non_queue_exact_match(
                state=state, candidate=candidate, match=match, ctx=ctx
            )
        if evaluated.outcome_kind in {"vocab_stop", "ambiguous"}:
            return self._handle_vocab_stop_disposition(
                state=state, match=match, candidate=candidate, ctx=ctx
            )
        if evaluated.outcome_kind == "polysemous":
            poly_resp, _ = self._handle_polysemous_partial(
                state=state,
                candidate=candidate,
                match=match,
                extra_findings=state.review_findings,
                ctx=ctx,
            )
            if poly_resp is not None:
                return poly_resp

        return self._commit_new_card(
            state=state, candidate=candidate, match=match, evaluated=evaluated, ctx=ctx
        )

    def _handle_idempotent_add_retry(
        self, state: WorkspaceState, card_id: str
    ) -> AddCardResponse:
        card = next((c for c in state.cards if c.card_id == card_id), None)
        if self.backend.get_verified_csv_link() is None:
            try:
                self.backend.rebuild_csv()
                state = self.backend.load_state()
            except CsvWriteError:
                pass
        link = self.backend.get_verified_csv_link()
        q_size = _queue_size(state)
        msg = (
            f"Операция уже выполнена ранее: карточка "
            f"«{card.current_version.payload.study_form}» \u0432 очереди ({q_size})."
            if card is not None
            else f"Операция уже выполнена ранее; \u0432 очереди {q_size} карточ."
        )
        return AddCardResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=False,
                queue_size=q_size,
                csv_link=link,
                csv_stale=link is None,
            ),
            card=card,
        )

    def _build_unready_add_response(
        self,
        prepared: PreparedCardResult,
        *,
        state: WorkspaceState,
        staleness: _StalenessInfo,
    ) -> AddCardResponse:
        state = self._persist_staleness_reminder(
            state,
            should_remind=staleness.should_remind,
            active_snap_id=staleness.active_snap_id,
        )
        stale_warnings = _stale_snapshot_warning(
            staleness.age_days, should_remind=staleness.should_remind
        )
        q_size = _queue_size(state)
        link = self.backend.get_verified_csv_link()
        suffix = f"\n{stale_warnings[0]}" if stale_warnings else ""
        if prepared.status is PreparationStatus.NEEDS_CLARIFICATION:
            opts = ", ".join(
                f"{opt.sense_key}: {opt.translation_ru}"
                for opt in prepared.sense_options
            )
            return AddCardResponse(
                response=AssistantResponse(
                    message=f"Уточните значение: {opts}{suffix}",
                    wrote_state=False,
                    needs_clarification=True,
                    queue_size=q_size,
                    csv_link=link,
                    warnings=stale_warnings,
                    snapshot_age_days=staleness.age_days,
                    snapshot_refresh_reminder=staleness.should_remind,
                ),
                sense_options=prepared.sense_options,
                typo_correction=prepared.typo_correction,
            )
        if prepared.status is PreparationStatus.NEEDS_P4_CONFIRMATION:
            return AddCardResponse(
                response=AssistantResponse(
                    message=f"{prepared.p4_explanation}{suffix}",
                    wrote_state=False,
                    needs_confirmation=True,
                    queue_size=q_size,
                    csv_link=link,
                    warnings=stale_warnings,
                    snapshot_age_days=staleness.age_days,
                    snapshot_refresh_reminder=staleness.should_remind,
                ),
                typo_correction=prepared.typo_correction,
                p4_explanation=prepared.p4_explanation,
            )
        base_msg = prepared.error_reason or "\u041d\u0435 удалось подготовить карточку."
        return AddCardResponse(
            response=AssistantResponse(
                message=f"{base_msg}{suffix}",
                wrote_state=False,
                queue_size=q_size,
                csv_link=link,
                warnings=stale_warnings,
                snapshot_age_days=staleness.age_days,
                snapshot_refresh_reminder=staleness.should_remind,
            ),
            typo_correction=prepared.typo_correction,
        )

    def _handle_non_queue_exact_match(
        self,
        *,
        state: WorkspaceState,
        candidate: _PreparedCandidate,
        match: MatchResult,
        ctx: _AddContext,
    ) -> AddCardResponse:
        if match.matched_source == "pending_export":
            msg = (
                f"Выражение «{match.existing_form}» уже есть в выгрузке, "
                "но \u0435\u0433\u043e импорт в ReWord ещё не подтверждён."
            )
        elif match.matched_source == "confirmed_export":
            msg = (
                f"Импорт выражения «{match.existing_form}» в ReWord "
                "уже подтверждён ранее."
            )
        else:
            msg = (
                f"Выражение «{match.existing_form}» уже зафиксировано "
                f"({match.matched_source})."
            )
        return self._non_writing_match_response(
            state=state, match=match, candidate=candidate, message=msg, ctx=ctx
        )

    def _handle_polysemous_partial(
        self,
        *,
        state: WorkspaceState,
        candidate: _PreparedCandidate,
        match: MatchResult,
        extra_findings: tuple[ReviewFinding, ...],
        ctx: _AddContext,
    ) -> tuple[AddCardResponse | None, tuple[ReviewFinding, ...]]:
        poly_finding = _build_polysemous_finding(match, candidate, ctx.now)
        if poly_finding is not None and not any(
            f.finding_id == poly_finding.finding_id for f in extra_findings
        ):
            extra_findings = (*extra_findings, poly_finding)
        if ctx.confirm_specialized:
            return None, extra_findings

        new_settings = (
            replace(state.settings, stale_snapshot_reminded_for=ctx.active_snap_id)
            if ctx.should_remind and ctx.active_snap_id is not None
            else state.settings
        )
        if extra_findings != state.review_findings or new_settings != state.settings:
            state = self.backend.commit_state(
                replace(state, settings=new_settings, review_findings=extra_findings),
                expected_revision=state.revision,
            )
        stale_warnings = _stale_snapshot_warning(
            ctx.age_days, should_remind=ctx.should_remind
        )
        msg = (
            f"Карточка «{match.existing_form}» многозначна и частично "
            f"совпадает \u0441\u043e смыслом "
            f"«{candidate.payload.translation_ru}». "
            "Старая карточка отмечена для ревизии; подтвердите "
            "добавление отдельной специализированной карточки "
            "(confirm_specialized=True)."
        )
        if stale_warnings:
            msg = f"{msg}\n{stale_warnings[0]}"
        return (
            AddCardResponse(
                response=AssistantResponse(
                    message=msg,
                    wrote_state=False,
                    needs_confirmation=True,
                    queue_size=_queue_size(state),
                    csv_link=self.backend.get_verified_csv_link(),
                    warnings=stale_warnings,
                    snapshot_age_days=ctx.age_days,
                    snapshot_refresh_reminder=ctx.should_remind,
                ),
                match_result=match,
                typo_correction=candidate.typo_correction,
            ),
            extra_findings,
        )

    def _non_writing_match_response(  # ruff: ignore[too-many-parameters]
        self,
        *,
        state: WorkspaceState,
        match: MatchResult,
        candidate: _PreparedCandidate,
        message: str,
        ctx: _AddContext,
        needs_clarification: bool = False,
    ) -> AddCardResponse:
        state = self._persist_staleness_reminder(
            state, should_remind=ctx.should_remind, active_snap_id=ctx.active_snap_id
        )
        stale_warnings = _stale_snapshot_warning(
            ctx.age_days, should_remind=ctx.should_remind
        )
        full_msg = f"{message}\n{stale_warnings[0]}" if stale_warnings else message
        return AddCardResponse(
            response=AssistantResponse(
                message=full_msg,
                wrote_state=False,
                needs_clarification=needs_clarification,
                queue_size=_queue_size(state),
                csv_link=self.backend.get_verified_csv_link(),
                warnings=stale_warnings,
                snapshot_age_days=ctx.age_days,
                snapshot_refresh_reminder=ctx.should_remind,
            ),
            match_result=match,
            typo_correction=candidate.typo_correction,
        )

    def _handle_vocab_stop_disposition(
        self,
        *,
        state: WorkspaceState,
        match: MatchResult,
        candidate: _PreparedCandidate,
        ctx: _AddContext,
    ) -> AddCardResponse:
        if match.disposition is MatchDisposition.BUILT_IN_RECOMMEND_STUDY:
            msg = (
                f"\u0412 ReWord уже есть подходящая встроенная карточка "
                f"«{match.existing_form}» ({match.existing_translation}) без истории "
                "— начните её изучение \u0432 ReWord."
            )
            return self._non_writing_match_response(
                state=state, match=match, candidate=candidate, message=msg, ctx=ctx
            )
        if match.disposition is MatchDisposition.STUDIED_OK:
            msg = (
                f"Карточка «{match.existing_form}» ({match.existing_translation}) "
                "уже изучается \u0432 ReWord."
            )
            return self._non_writing_match_response(
                state=state, match=match, candidate=candidate, message=msg, ctx=ctx
            )
        if match.disposition is MatchDisposition.STUDIED_NEEDS_REVIEW:
            msg = (
                f"Карточка «{match.existing_form}» уже изучается \u0432 ReWord. "
                f"Дубликат не создаётся: {match.review_suggestion}"
            )
            return self._non_writing_match_response(
                state=state, match=match, candidate=candidate, message=msg, ctx=ctx
            )
        return self._non_writing_match_response(
            state=state,
            match=match,
            candidate=candidate,
            message=match.question
            or f"Уточните, отличается ли смысл от «{match.existing_form}».",
            ctx=ctx,
            needs_clarification=True,
        )

    def _commit_repeated_single_add(
        self,
        *,
        state: WorkspaceState,
        candidate: _PreparedCandidate,
        match: MatchResult,
        evaluated: _EvaluatedCandidate,
        ctx: _AddContext,
    ) -> AddCardResponse:
        target_card = evaluated.card
        updated_cards = evaluated.updated_cards
        entry = evaluated.history_entry
        if target_card is None or updated_cards is None or entry is None:
            msg = "Evaluated repeat add missing card state"
            raise ValueError(msg)

        new_settings = (
            replace(state.settings, stale_snapshot_reminded_for=ctx.active_snap_id)
            if ctx.should_remind and ctx.active_snap_id is not None
            else state.settings
        )
        study_form = target_card.current_version.payload.study_form
        new_state = replace(
            state,
            settings=new_settings,
            cards=updated_cards,
            history=(*state.history, entry),
        )
        try:
            committed = self.backend.commit_state(
                new_state, expected_revision=state.revision
            )
        except DriveUnavailableError:
            return _emergency_response_for_request(
                candidate.request, snapshot_age_days=ctx.age_days
            )

        csv_link, csv_stale, csv_warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        warnings = list(csv_warnings)
        if ctx.should_remind and ctx.age_days is not None:
            warnings.append(
                f"Снимку базы ReWord уже {ctx.age_days} дн. "
                "— рекомендую загрузить свежий бэкап."
            )
        q_size = _queue_size(committed)
        msg = (
            f"Выражение «{study_form}» уже \u0432 очереди "
            f"(запросов: {target_card.request_count}). "
            "Контекст и примеры дополнены без дубликата.\n"
            + _format_add_summary(
                target_card,
                q_size,
                csv_link,
                typo_correction=candidate.typo_correction,
                warnings=warnings,
            )
        )
        return AddCardResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                queue_size=q_size,
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=tuple(warnings),
                snapshot_age_days=ctx.age_days,
                snapshot_refresh_reminder=ctx.should_remind,
            ),
            card=target_card,
            match_result=match,
            typo_correction=candidate.typo_correction,
        )

    @staticmethod
    def _apply_repeat_to_cards(
        cards: Sequence[QueueCard],
        *,
        target_id: str,
        candidate: _PreparedCandidate,
        now: datetime,
    ) -> tuple[QueueCard, tuple[QueueCard, ...]]:
        updated_cards: list[QueueCard] = []
        target_card: QueueCard | None = None
        for card in cards:
            if card.card_id != target_id:
                updated_cards.append(card)
                continue
            merged_alts = _merge_alternative_examples(
                card, candidate.payload, candidate.metadata
            )
            merged_ctx = _merge_extra_contexts(card, candidate.metadata.context)
            new_meta = replace(
                card.current_version.metadata, alternative_examples=merged_alts
            )
            updated_ver = replace(card.current_version, metadata=new_meta)
            updated_versions = tuple(
                updated_ver if v.version_id == updated_ver.version_id else v
                for v in card.versions
            )
            target_card = replace(
                card,
                current_version=updated_ver,
                versions=updated_versions,
                request_count=card.request_count + 1,
                updated_at=now,
                extra_contexts=merged_ctx,
            )
            updated_cards.append(target_card)
        if target_card is None:
            msg = f"Queued card not found: {target_id}"
            raise ValueError(msg)
        return target_card, tuple(updated_cards)

    def _commit_new_card(
        self,
        *,
        state: WorkspaceState,
        candidate: _PreparedCandidate,
        match: MatchResult,
        evaluated: _EvaluatedCandidate,
        ctx: _AddContext,
    ) -> AddCardResponse:
        new_card = evaluated.card
        all_cards = evaluated.updated_cards
        entry = evaluated.history_entry
        if new_card is None or all_cards is None or entry is None:
            msg = "Evaluated new card missing card state"
            raise ValueError(msg)

        extra_findings = state.review_findings
        if evaluated.poly_finding is not None and not any(
            f.finding_id == evaluated.poly_finding.finding_id for f in extra_findings
        ):
            extra_findings = (*extra_findings, evaluated.poly_finding)

        export_rec = _build_export_record(
            all_cards,
            state.exports,
            compute_csv_sha256(_serialize_queued(all_cards)),
            ctx.now,
        )
        new_settings = (
            replace(state.settings, stale_snapshot_reminded_for=ctx.active_snap_id)
            if ctx.should_remind and ctx.active_snap_id is not None
            else state.settings
        )
        new_state = replace(
            state,
            settings=new_settings,
            cards=all_cards,
            exports=(*state.exports, export_rec),
            history=(*state.history, entry),
            review_findings=extra_findings,
        )
        try:
            committed = self.backend.commit_state(
                new_state, expected_revision=state.revision
            )
        except DriveUnavailableError:
            return _emergency_response_for_request(
                candidate.request, snapshot_age_days=ctx.age_days
            )

        csv_link, csv_stale, csv_warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        warnings = (
            *csv_warnings,
            *_stale_snapshot_warning(ctx.age_days, should_remind=ctx.should_remind),
        )
        q_size = _queue_size(committed)
        msg = _format_add_summary(
            new_card,
            q_size,
            csv_link,
            typo_correction=candidate.typo_correction,
            warnings=warnings,
        )
        return AddCardResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                queue_size=q_size,
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=warnings,
                snapshot_age_days=ctx.age_days,
                snapshot_refresh_reminder=ctx.should_remind,
            ),
            card=new_card,
            match_result=match,
            typo_correction=candidate.typo_correction,
        )

    def add_batch(
        self,
        requests: Sequence[CardDraftRequest],
        *,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> BatchAddResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("batch", operation_id)

        def _attempt() -> BatchAddResponse:
            try:
                state = self.backend.load_state()
            except DriveUnavailableError:
                return _emergency_batch_response(requests)

            if operation_id is not None and any(
                e.operation_id == operation_id
                or e.operation_id.startswith(f"{operation_id}:")
                for e in state.history
            ):
                q_size = _queue_size(state)
                link = self.backend.get_verified_csv_link()
                return BatchAddResponse(
                    response=AssistantResponse(
                        message=(
                            f"Пакетная операция уже выполнена ранее. "
                            f"\u0412 очереди {q_size} карточ."
                        ),
                        wrote_state=False,
                        queue_size=q_size,
                        csv_link=link,
                        csv_stale=link is None,
                    ),
                    outcomes=(),
                    added_count=0,
                    already_exists_count=0,
                    needs_clarification_count=0,
                    needs_p4_count=0,
                    failed_count=0,
                )

            state = _heal_csv_if_stale(self.backend, state)
            active_snap = _active_snapshot(state)
            should_remind, age_days = check_snapshot_staleness(
                active_snap,
                now=ts,
                already_reminded_for=state.settings.stale_snapshot_reminded_for,
            )
            staleness = _StalenessInfo(
                should_remind=should_remind,
                age_days=age_days,
                active_snap_id=active_snap.snapshot_id if active_snap else None,
            )
            acc = _BatchAccumulator(
                working_cards=list(state.cards),
                new_history=[],
                new_findings=list(state.review_findings),
                new_payloads=[],
                outcomes=[],
            )
            known_vocab = _known_vocabulary(state)
            for idx, req in enumerate(requests):
                self._process_batch_item(
                    req=req,
                    item_op_id=f"{op_id}:{idx}",
                    state=state,
                    known_vocab=known_vocab,
                    now=ts,
                    acc=acc,
                )

            return self._finalize_batch(
                state=state, acc=acc, staleness=staleness, now=ts
            )

        return self._run_with_optimistic_retry(_attempt)

    def _process_batch_item(  # ruff: ignore[too-many-parameters]
        self,
        *,
        req: CardDraftRequest,
        item_op_id: str,
        state: WorkspaceState,
        known_vocab: tuple[str, ...],
        now: datetime,
        acc: _BatchAccumulator,
    ) -> None:
        evaluated = self._evaluate_candidate(
            req=req,
            op_id=item_op_id,
            cards=acc.working_cards,
            state=state,
            known_vocab=known_vocab,
            now=now,
            confirm_specialized=False,
        )
        if evaluated.outcome_kind == "unready":
            acc.outcomes.append(self._unready_batch_outcome(req, evaluated.prepared))
            return

        candidate = evaluated.candidate
        match = evaluated.match
        if candidate is None or match is None:
            msg = "Evaluated batch item missing candidate or match"
            raise ValueError(msg)

        if evaluated.outcome_kind == "added":
            if (
                evaluated.updated_cards is None
                or evaluated.history_entry is None
                or evaluated.card is None
            ):
                msg = "Evaluated batch add missing card state"
                raise ValueError(msg)
            acc.working_cards = list(evaluated.updated_cards)
            acc.new_payloads.append(candidate.payload)
            acc.new_history.append(evaluated.history_entry)
            acc.outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.ADDED,
                    detail=f"Добавлено: {candidate.payload.study_form}",
                    card_id=evaluated.card.card_id,
                )
            )
            return

        if evaluated.outcome_kind == "repeated":
            if (
                evaluated.updated_cards is None
                or evaluated.history_entry is None
                or evaluated.card is None
            ):
                msg = "Evaluated batch repeat missing card state"
                raise ValueError(msg)
            acc.working_cards = list(evaluated.updated_cards)
            acc.new_history.append(evaluated.history_entry)
            acc.has_repeat_updates = True
            acc.outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.ALREADY_EXISTS,
                    detail=f"Уже есть (queue): {match.existing_form}",
                    card_id=evaluated.card.card_id,
                )
            )
            return

        if evaluated.outcome_kind in {"polysemous", "ambiguous"}:
            if evaluated.poly_finding is not None and not any(
                f.finding_id == evaluated.poly_finding.finding_id
                for f in acc.new_findings
            ):
                acc.new_findings.append(evaluated.poly_finding)
            acc.outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.NEEDS_CLARIFICATION,
                    detail=(
                        match.question
                        or match.review_suggestion
                        or "Требуется уточнение."
                    ),
                    card_id=match.matched_card_id,
                )
            )
            return

        acc.outcomes.append(
            BatchItemOutcome(
                raw_expression=req.raw_expression,
                outcome=BatchOutcomeKind.ALREADY_EXISTS,
                detail=f"Уже есть ({match.matched_source}): {match.existing_form}",
                card_id=match.matched_card_id,
            )
        )

    @staticmethod
    def _unready_batch_outcome(
        req: CardDraftRequest, prepared: PreparedCardResult
    ) -> BatchItemOutcome:
        if prepared.status is PreparationStatus.NEEDS_CLARIFICATION:
            return BatchItemOutcome(
                raw_expression=req.raw_expression,
                outcome=BatchOutcomeKind.NEEDS_CLARIFICATION,
                detail="Требуется уточнение значения.",
                sense_options=prepared.sense_options,
            )
        if prepared.status is PreparationStatus.NEEDS_P4_CONFIRMATION:
            return BatchItemOutcome(
                raw_expression=req.raw_expression,
                outcome=BatchOutcomeKind.NEEDS_P4_CONFIRMATION,
                detail=prepared.p4_explanation,
            )
        return BatchItemOutcome(
            raw_expression=req.raw_expression,
            outcome=BatchOutcomeKind.FAILED,
            detail=(
                prepared.error_reason or "\u041d\u0435 удалось подготовить карточку."
            ),
        )

    def _commit_batch_state(
        self,
        *,
        state: WorkspaceState,
        acc: _BatchAccumulator,
        staleness: _StalenessInfo,
        record_export: bool,
        now: datetime,
    ) -> WorkspaceState:
        new_settings = (
            replace(
                state.settings, stale_snapshot_reminded_for=staleness.active_snap_id
            )
            if staleness.should_remind and staleness.active_snap_id is not None
            else state.settings
        )
        new_exports = state.exports
        if record_export:
            export_rec = _build_export_record(
                acc.working_cards,
                state.exports,
                compute_csv_sha256(_serialize_queued(acc.working_cards)),
                now,
            )
            new_exports = (*state.exports, export_rec)
        return self.backend.commit_state(
            replace(
                state,
                settings=new_settings,
                cards=tuple(acc.working_cards),
                exports=new_exports,
                history=(*state.history, *acc.new_history),
                review_findings=tuple(acc.new_findings),
            ),
            expected_revision=state.revision,
        )

    def _finalize_batch(
        self,
        *,
        state: WorkspaceState,
        acc: _BatchAccumulator,
        staleness: _StalenessInfo,
        now: datetime,
    ) -> BatchAddResponse:
        outcomes = tuple(acc.outcomes)
        added, exists, clarify, p4, failed = self._count_batch_outcomes(outcomes)

        if added == 0 and not acc.has_repeat_updates:
            return self._build_empty_batch_response(
                state=state,
                outcomes=outcomes,
                counts=(added, exists, clarify, p4, failed),
                staleness=staleness,
            )

        try:
            committed = self._commit_batch_state(
                state=state,
                acc=acc,
                staleness=staleness,
                record_export=added > 0,
                now=now,
            )
        except DriveUnavailableError:
            warning = (
                "Google Диск недоступен: выдана аварийная выгрузка новых карточек. "
                "Возможна коллизия \u0441 основной очередью."
            )
            return BatchAddResponse(
                response=AssistantResponse(
                    message=warning,
                    wrote_state=False,
                    emergency_csv=serialize_cards(acc.new_payloads)
                    if acc.new_payloads
                    else None,
                    warnings=(warning,),
                    snapshot_age_days=staleness.age_days,
                ),
                outcomes=outcomes,
                added_count=0,
                already_exists_count=exists,
                needs_clarification_count=clarify,
                needs_p4_count=p4,
                failed_count=added + failed,
            )

        csv_link, csv_stale, csv_warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        stale_warnings = _stale_snapshot_warning(
            staleness.age_days, should_remind=staleness.should_remind
        )
        q_size = _queue_size(committed)
        msg = (
            f"Пакет обработан ({len(outcomes)}): добавлено {added}, уже есть {exists}, "
            f"требуют уточнения {clarify}, ждут подтверждения P4 {p4}, "
            f"ошибок {failed}. \u0412 очереди {q_size} карточ."
        )
        if csv_link is not None:
            msg = f"{msg} Ссылка на CSV: {csv_link}"
        if stale_warnings:
            msg = f"{msg}\n{stale_warnings[0]}"
        return BatchAddResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                needs_clarification=clarify > 0,
                needs_confirmation=p4 > 0,
                queue_size=q_size,
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=(*csv_warnings, *stale_warnings),
                snapshot_age_days=staleness.age_days,
                snapshot_refresh_reminder=staleness.should_remind,
            ),
            outcomes=outcomes,
            added_count=added,
            already_exists_count=exists,
            needs_clarification_count=clarify,
            needs_p4_count=p4,
            failed_count=failed,
        )

    def _build_empty_batch_response(
        self,
        *,
        state: WorkspaceState,
        outcomes: tuple[BatchItemOutcome, ...],
        counts: tuple[int, int, int, int, int],
        staleness: _StalenessInfo,
    ) -> BatchAddResponse:
        state = self._persist_staleness_reminder(
            state,
            should_remind=staleness.should_remind,
            active_snap_id=staleness.active_snap_id,
        )
        stale_warnings = _stale_snapshot_warning(
            staleness.age_days, should_remind=staleness.should_remind
        )
        added, exists, clarify, p4, failed = counts
        msg = (
            f"Пакет обработан ({len(outcomes)}): добавлено {added}, "
            f"уже есть {exists}, уточнение {clarify}, "
            f"P4 {p4}, ошибок {failed}."
        )
        if stale_warnings:
            msg = f"{msg}\n{stale_warnings[0]}"
        return BatchAddResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=False,
                needs_clarification=clarify > 0,
                needs_confirmation=p4 > 0,
                queue_size=_queue_size(state),
                csv_link=self.backend.get_verified_csv_link(),
                warnings=stale_warnings,
                snapshot_age_days=staleness.age_days,
                snapshot_refresh_reminder=staleness.should_remind,
            ),
            outcomes=outcomes,
            added_count=added,
            already_exists_count=exists,
            needs_clarification_count=clarify,
            needs_p4_count=p4,
            failed_count=failed,
        )

    @staticmethod
    def _count_batch_outcomes(
        outcomes: Sequence[BatchItemOutcome],
    ) -> tuple[int, int, int, int, int]:
        return (
            sum(1 for o in outcomes if o.outcome is BatchOutcomeKind.ADDED),
            sum(1 for o in outcomes if o.outcome is BatchOutcomeKind.ALREADY_EXISTS),
            sum(
                1 for o in outcomes if o.outcome is BatchOutcomeKind.NEEDS_CLARIFICATION
            ),
            sum(
                1
                for o in outcomes
                if o.outcome is BatchOutcomeKind.NEEDS_P4_CONFIRMATION
            ),
            sum(1 for o in outcomes if o.outcome is BatchOutcomeKind.FAILED),
        )

    def add_from_dialogue(
        self,
        turns: Sequence[DialogueTurn],
        *,
        limit_last: int | None = None,
        include_synonyms_and_aux: bool = False,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> BatchAddResponse:
        expressions = extract_from_dialogue(
            turns,
            limit_last=limit_last,
            include_synonyms_and_aux=include_synonyms_and_aux,
        )
        requests = [
            CardDraftRequest(
                raw_expression=expr,
                context=sanitize_encounter_context("dialogue", expr, self.chat_id),
            )
            for expr in expressions
        ]
        return self.add_batch(requests, operation_id=operation_id, now=now)

    def add_from_source(
        self,
        doc: SourceDocument,
        *,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> tuple[SourceExtractionResult, BatchAddResponse | None]:
        extraction = extract_from_source(doc)
        if not doc.explicit_save_requested or not extraction.save_allowed:
            return extraction, None

        requests = [
            CardDraftRequest(
                raw_expression=expr,
                context=sanitize_encounter_context(doc.title, expr, self.chat_id),
            )
            for expr in extraction.expressions
        ]
        batch_resp = self.add_batch(requests, operation_id=operation_id, now=now)
        enriched_msg = (
            f"{extraction.read_summary} {extraction.unread_summary}\n"
            f"{batch_resp.response.message}"
        )
        enriched = replace(
            batch_resp, response=replace(batch_resp.response, message=enriched_msg)
        )
        return extraction, enriched

    def get_queue(self) -> tuple[QueueCard, ...]:
        state = self.backend.load_state()
        return _queued_cards(state)

    def export_queue(
        self, *, operation_id: str | None = None, now: datetime | None = None
    ) -> tuple[ExportRecord, AssistantResponse]:
        ts = _resolve_now(now)
        op_id = _new_op_id("export", operation_id)

        def _attempt() -> tuple[ExportRecord, AssistantResponse]:
            state = self.backend.load_state()
            if operation_id is not None and (
                existing_entry := _find_history_entry(state, operation_id)
            ):
                original_export = next(
                    (
                        exp
                        for exp in state.exports
                        if exp.export_id == existing_entry.version_id
                    ),
                    state.exports[-1],
                )
                q_size = _queue_size(state)
                link = self.backend.get_verified_csv_link()
                return original_export, AssistantResponse(
                    message=(
                        "Выгрузка уже зафиксирована "
                        f"({len(original_export.items)} карточ.)."
                    ),
                    wrote_state=False,
                    queue_size=q_size,
                    csv_link=link,
                    csv_stale=link is None,
                )

            state = _heal_csv_if_stale(self.backend, state)
            queued = _queued_cards(state)
            export_rec = _build_export_record(
                queued, state.exports, compute_csv_sha256(_serialize_queued(queued)), ts
            )
            entry = HistoryEntry(
                operation_id=op_id,
                action=HistoryAction.EXPORT,
                timestamp=ts,
                chat_id=self.chat_id,
                summary=f"Выгрузка очереди ({len(queued)} карточ.).",
                version_id=export_rec.export_id,
            )
            committed = self.backend.commit_state(
                replace(
                    state,
                    exports=(*state.exports, export_rec),
                    history=(*state.history, entry),
                ),
                expected_revision=state.revision,
            )
            csv_link, csv_stale, warnings = _write_csv_or_mark_stale(
                self.backend, committed
            )
            msg = (
                f"Подготовлена актуальная выгрузка: {len(queued)} карточ. "
                "Очередь сохранена до подтверждения импорта."
            )
            if csv_link is not None:
                msg = f"{msg} Ссылка: {csv_link}"
            return export_rec, AssistantResponse(
                message=msg,
                wrote_state=True,
                queue_size=len(queued),
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=warnings,
            )

        return self._run_with_optimistic_retry(_attempt)

    def confirm_import(  # ruff: ignore[too-many-parameters]
        self,
        *,
        export_id: str | None = None,
        skipped_expressions: Sequence[str] = (),
        skipped_card_ids: Sequence[str] = (),
        unknown_skip_count: int | None = None,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> ConfirmImportResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("confirm", operation_id)
        pending_skipped_card_ids: tuple[str, ...] = ()

        def _attempt() -> ConfirmImportResponse:
            nonlocal pending_skipped_card_ids
            pending_skipped_card_ids = ()
            state = self.backend.load_state()
            q_size = _queue_size(state)
            verified_link = self.backend.get_verified_csv_link()

            if operation_id is not None and _find_history_entry(state, operation_id):
                return ConfirmImportResponse(
                    response=AssistantResponse(
                        message="Подтверждение импорта уже выполнено ранее.",
                        wrote_state=False,
                        queue_size=q_size,
                        csv_link=verified_link,
                    ),
                    confirmed_count=0,
                    remaining_count=q_size,
                )

            if (
                unknown_skip_count is not None
                and unknown_skip_count > 0
                and not skipped_expressions
                and not skipped_card_ids
            ):
                return ConfirmImportResponse(
                    response=AssistantResponse(
                        message=(
                            f"Вся очередь ({q_size} карточ.) сохранена без изменений: "
                            f"назовите {unknown_skip_count} пропущенных карточек или "
                            "загрузите свежий снимок ReWord для сверки."
                        ),
                        wrote_state=False,
                        needs_clarification=True,
                        queue_size=q_size,
                        csv_link=verified_link,
                    ),
                    confirmed_count=0,
                    remaining_count=q_size,
                )

            target_or_resp = _resolve_target_export(
                state=state,
                export_id=export_id,
                q_size=q_size,
                verified_link=verified_link,
                now=ts,
            )
            if isinstance(target_or_resp, ConfirmImportResponse):
                if target_or_resp.disambiguation_options and (
                    skipped_expressions or skipped_card_ids
                ):
                    distinct, cards_by_id = _collect_distinct_unconfirmed_exports(
                        state, ts
                    )
                    resolved_ids, unresolved = _resolve_skipped_card_ids(
                        distinct,
                        cards_by_id,
                        skipped_expressions=skipped_expressions,
                        skipped_card_ids=skipped_card_ids,
                    )
                    if unresolved:
                        return ConfirmImportResponse(
                            response=AssistantResponse(
                                message=(
                                    "\u041d\u0435 найдены в выгрузке пропущенные "
                                    f"выражения: {', '.join(unresolved)}. "
                                    f"Вся очередь ({q_size} карточ.) сохранена "
                                    "без изменений."
                                ),
                                wrote_state=False,
                                needs_clarification=True,
                                queue_size=q_size,
                                csv_link=verified_link,
                            ),
                            confirmed_count=0,
                            remaining_count=q_size,
                            unresolved_skips=unresolved,
                        )
                    pending_skipped_card_ids = resolved_ids
                return target_or_resp

            return self._apply_export_confirmation(
                state=state,
                target=target_or_resp,
                skipped_expressions=skipped_expressions,
                skipped_card_ids=skipped_card_ids,
                verified_link=verified_link,
                op_id=op_id,
                now=ts,
            )

        result = self._run_with_optimistic_retry(_attempt)
        if result.response.needs_clarification and result.disambiguation_options:
            self._save_pending_disambiguation(
                tuple(opt[0] for opt in result.disambiguation_options),
                skipped_card_ids=pending_skipped_card_ids,
            )
        elif result.response.wrote_state or not result.response.needs_clarification:
            self._clear_disambiguation_state()
        return result

    @staticmethod
    def _update_exports_after_confirm(
        exports: Sequence[ExportRecord],
        target: ExportRecord,
        *,
        confirmed_set: frozenset[str],
        skipped_set: frozenset[str],
        superseded_set: frozenset[str],
    ) -> tuple[str, tuple[ExportRecord, ...]]:
        target_updates: dict[str, ExportItemStatus] = {
            **dict.fromkeys(confirmed_set, ExportItemStatus.CONFIRMED),
            **dict.fromkeys(skipped_set, ExportItemStatus.SKIPPED),
        }
        if target.export_id == CURRENT_QUEUE_EXPORT_ID:
            if not confirmed_set:
                return target.export_id, tuple(exports)
            persisted_id = f"exp-{len(exports) + 1}-{uuid4().hex[:8]}"
            persisted_export = _update_export_item_statuses(
                replace(target, export_id=persisted_id),
                target_updates,
                confirmed_additions=confirmed_set,
            )
            working_exports: tuple[ExportRecord, ...] = (*exports, persisted_export)
        else:
            persisted_id = target.export_id
            working_exports = tuple(
                _update_export_item_statuses(
                    exp, target_updates, confirmed_additions=confirmed_set
                )
                if exp.export_id == target.export_id
                else exp
                for exp in exports
            )

        if superseded_set:
            superseded_updates: dict[str, ExportItemStatus] = dict.fromkeys(
                superseded_set, ExportItemStatus.SUPERSEDED_TO_REVIEW
            )
            working_exports = tuple(
                _update_export_item_statuses(exp, superseded_updates)
                for exp in working_exports
            )
        return persisted_id, working_exports

    @staticmethod
    def _collect_confirmation_changes(
        active_items: Sequence[ExportItem],
        card_map: dict[str, QueueCard],
        skipped_card_ids: frozenset[str],
        now: datetime,
    ) -> tuple[
        tuple[QueueCard, ...],
        frozenset[str],
        frozenset[str],
        frozenset[str],
        tuple[ReviewFinding, ...],
    ]:
        newly_confirmed_vids: set[str] = set()
        skipped_vids: set[str] = set()
        superseded_vids: set[str] = set()
        routed_findings: list[ReviewFinding] = []
        updated_map = dict(card_map)

        for item in active_items:
            card = updated_map[item.card_id]
            if item.card_id in skipped_card_ids:
                skipped_vids.add(item.version_id)
                continue
            newly_confirmed_vids.add(item.version_id)
            if card.current_version.version_id != item.version_id:
                superseded_vids.add(card.current_version.version_id)
                routed_findings.extend(_route_new_edit_findings(card, item, now=now))
            updated_map[card.card_id] = replace(
                card, state=CardQueueState.IMPORTED, updated_at=now
            )

        return (
            tuple(updated_map.values()),
            frozenset(newly_confirmed_vids),
            frozenset(skipped_vids),
            frozenset(superseded_vids),
            tuple(routed_findings),
        )

    def _apply_export_confirmation(  # ruff: ignore[too-many-parameters]
        self,
        *,
        state: WorkspaceState,
        target: ExportRecord,
        skipped_expressions: Sequence[str],
        skipped_card_ids: Sequence[str],
        verified_link: str | None,
        op_id: str,
        now: datetime,
    ) -> ConfirmImportResponse:
        card_map = {c.card_id: c for c in state.cards}
        active_items = tuple(
            item
            for item in target.items
            if target.status_for_version(item.version_id) is ExportItemStatus.PENDING
            and (c := card_map.get(item.card_id)) is not None
            and c.state is CardQueueState.QUEUED
        )
        resolved_skip_ids, unresolved = _resolve_skipped_card_ids(
            (target,),
            card_map,
            skipped_expressions=skipped_expressions,
            skipped_card_ids=skipped_card_ids,
        )
        if unresolved:
            q_size = _queue_size(state)
            return ConfirmImportResponse(
                response=AssistantResponse(
                    message=(
                        "\u041d\u0435 найдены в выгрузке пропущенные выражения: "
                        f"{', '.join(unresolved)}. Вся очередь ({q_size} карточ.) "
                        "сохранена без изменений."
                    ),
                    wrote_state=False,
                    needs_clarification=True,
                    queue_size=q_size,
                    csv_link=verified_link,
                ),
                confirmed_count=0,
                remaining_count=q_size,
                unresolved_skips=unresolved,
            )

        changes = self._collect_confirmation_changes(
            active_items, card_map, frozenset(resolved_skip_ids), now
        )
        updated_cards, confirmed_set, skipped_set, superseded_set, routed = changes
        persisted_id, updated_exports = self._update_exports_after_confirm(
            state.exports,
            target,
            confirmed_set=confirmed_set,
            skipped_set=skipped_set,
            superseded_set=superseded_set,
        )
        committed = self.backend.commit_state(
            replace(
                state,
                cards=updated_cards,
                exports=updated_exports,
                history=(
                    *state.history,
                    HistoryEntry(
                        operation_id=op_id,
                        action=HistoryAction.CONFIRM_IMPORT,
                        timestamp=now,
                        chat_id=self.chat_id,
                        summary=(
                            f"Подтверждён импорт {len(confirmed_set)} карточ. "
                            f"из выгрузки {persisted_id}."
                        ),
                    ),
                ),
                review_findings=(*state.review_findings, *routed),
            ),
            expected_revision=state.revision,
        )
        return self._build_confirm_success_response(
            committed=committed, confirmed_count=len(confirmed_set), routed=routed
        )

    def _build_confirm_success_response(
        self,
        *,
        committed: WorkspaceState,
        confirmed_count: int,
        routed: tuple[ReviewFinding, ...],
    ) -> ConfirmImportResponse:
        csv_link, csv_stale, warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        remaining_count = _queue_size(committed)
        msg = (
            f"Подтверждён импорт {confirmed_count} карточ. "
            f"\u0412 очереди осталось {remaining_count}."
        )
        if routed:
            msg = f"{msg} Изменённые после выгрузки правки переданы \u0432 ревизию."
        if csv_link is not None:
            msg = f"{msg} Ссылка: {csv_link}"
        return ConfirmImportResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                queue_size=remaining_count,
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=warnings,
                routed_to_review=routed,
            ),
            confirmed_count=confirmed_count,
            remaining_count=remaining_count,
            routed_to_review=routed,
        )

    def edit_card(  # ruff: ignore[too-many-parameters]
        self,
        card_id: str,
        *,
        translation_ru: str | None = None,
        example1_en: str | None = None,
        example1_ru: str | None = None,
        example2_en: str | None = None,
        example2_ru: str | None = None,
        ipa: str | None = None,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> EditCardResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("edit", operation_id)

        def _attempt() -> EditCardResponse:
            state = self.backend.load_state()
            card = next((c for c in state.cards if c.card_id == card_id), None)
            if card is None:
                msg = f"Card not found: {card_id}"
                raise ValueError(msg)

            if operation_id is not None and _find_history_entry(state, operation_id):
                return EditCardResponse(
                    response=AssistantResponse(
                        message=(
                            f"Правка карточки "
                            f"«{card.current_version.payload.study_form}» "
                            "уже применена."
                        ),
                        wrote_state=False,
                        queue_size=_queue_size(state),
                        csv_link=self.backend.get_verified_csv_link(),
                    ),
                    card=card,
                    diff_lines=(),
                )

            if card.state is CardQueueState.REMOVED:
                msg = "Cannot edit a removed card"
                raise ValueError(msg)

            new_payload = _validate_and_build_edit_payload(
                card.current_version.payload,
                {
                    "translation_ru": translation_ru,
                    "example1_en": example1_en,
                    "example1_ru": example1_ru,
                    "example2_en": example2_en,
                    "example2_ru": example2_ru,
                    "ipa": ipa,
                },
            )
            if card.state is CardQueueState.IMPORTED:
                return self._route_imported_card_edit(
                    state=state, card=card, new_payload=new_payload, op_id=op_id, now=ts
                )
            return self._commit_card_edit(
                state=state, card=card, new_payload=new_payload, op_id=op_id, now=ts
            )

        return self._run_with_optimistic_retry(_attempt)

    def _route_imported_card_edit(
        self,
        *,
        state: WorkspaceState,
        card: QueueCard,
        new_payload: CardPayload,
        op_id: str,
        now: datetime,
    ) -> EditCardResponse:
        old_ver = card.current_version
        diff_lines, _ = _compute_edit_diff_and_warnings(
            old_ver.payload, new_payload, was_exported_unconfirmed=False
        )
        new_findings: list[ReviewFinding] = []
        for field_name, old_val, new_val in zip(
            PAYLOAD_FIELD_NAMES,
            old_ver.payload.to_row(),
            new_payload.to_row(),
            strict=True,
        ):
            if old_val == new_val:
                continue
            new_findings.append(
                ReviewFinding(
                    finding_id=f"manual-edit-{card.card_id}-{op_id}-{field_name}",
                    card_ref=card.card_id,
                    card_version_ref=old_ver.version_id,
                    field_name=field_name,
                    original_text=old_val,
                    suggested_text=new_val,
                    reason=(
                        f"Карточка «{old_ver.payload.study_form}» уже импортирована "
                        "в ReWord; предложенная правка сохранена в ревизию для "
                        "ручного применения."
                    ),
                    severity=Severity.MEDIUM,
                    confidence=Confidence.HIGH,
                    study_priority=old_ver.metadata.linguistics.priority,
                    category="GPT",
                    decision=ReviewDecisionStatus.OPEN,
                    manual_edit_text=new_val,
                    created_at=now,
                )
            )
        findings_tuple = tuple(new_findings)
        if not findings_tuple:
            return EditCardResponse(
                response=AssistantResponse(
                    message=(
                        f"Карточка «{old_ver.payload.study_form}» уже импортирована "
                        "в ReWord; изменений относительно текущей редакции не найдено."
                    ),
                    wrote_state=False,
                    queue_size=_queue_size(state),
                    csv_link=self.backend.get_verified_csv_link(),
                ),
                card=card,
                diff_lines=(),
            )

        entry = HistoryEntry(
            operation_id=op_id,
            action=HistoryAction.REVIEW_DECISION,
            timestamp=now,
            chat_id=self.chat_id,
            summary=(
                f"Правка уже импортированной карточки "
                f"«{old_ver.payload.study_form}» передана в ревизию."
            ),
            card_id=card.card_id,
            version_id=old_ver.version_id,
        )
        committed = self.backend.commit_state(
            replace(
                state,
                review_findings=(*state.review_findings, *findings_tuple),
                history=(*state.history, entry),
            ),
            expected_revision=state.revision,
        )
        manual_lines = "\n".join(
            f"- {f.field_name}: {f.manual_edit_text}" for f in findings_tuple
        )
        msg = (
            f"Карточка «{old_ver.payload.study_form}» уже импортирована в ReWord, "
            "поэтому версия в очереди не изменена. Правка сохранена в ревизию "
            "для ручного переноса в приложение:\n"
            f"{manual_lines}"
        )
        return EditCardResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                queue_size=_queue_size(committed),
                csv_link=self.backend.get_verified_csv_link(),
                routed_to_review=findings_tuple,
            ),
            card=card,
            diff_lines=diff_lines,
            routed_to_review=findings_tuple,
        )

    def _commit_card_edit(
        self,
        *,
        state: WorkspaceState,
        card: QueueCard,
        new_payload: CardPayload,
        op_id: str,
        now: datetime,
    ) -> EditCardResponse:
        old_ver = card.current_version
        exported_ref = _latest_unconfirmed_export_item(state, card.card_id)
        ref_payload = (
            exported_ref.payload if exported_ref is not None else old_ver.payload
        )
        diff_lines, export_warnings = _compute_edit_diff_and_warnings(
            ref_payload, new_payload, was_exported_unconfirmed=exported_ref is not None
        )
        next_num = old_ver.version_number + 1
        new_ver = CardVersion(
            version_id=f"{card.card_id}-v{next_num}-{uuid4().hex[:6]}",
            version_number=next_num,
            payload=new_payload,
            metadata=old_ver.metadata,
            created_at=now,
            operation_id=op_id,
        )
        updated_card = replace(
            card,
            current_version=new_ver,
            versions=(*card.versions, new_ver),
            updated_at=now,
        )
        entry = HistoryEntry(
            operation_id=op_id,
            action=HistoryAction.EDIT,
            timestamp=now,
            chat_id=self.chat_id,
            summary=(
                f"Отредактирована карточка «{new_payload.study_form}» "
                f"(v{new_ver.version_number})."
            ),
            card_id=card.card_id,
            version_id=new_ver.version_id,
            previous_version_id=old_ver.version_id,
            previous_state=card.state,
        )
        committed = self.backend.commit_state(
            replace(
                state,
                cards=tuple(
                    updated_card if c.card_id == card.card_id else c
                    for c in state.cards
                ),
                history=(*state.history, entry),
            ),
            expected_revision=state.revision,
        )
        csv_link, csv_stale, csv_warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        all_warnings = (*export_warnings, *csv_warnings)
        msg = (
            f"Карточка «{new_payload.study_form}» обновлена "
            f"(v{new_ver.version_number})."
        )
        if all_warnings:
            msg = f"{msg}\n" + "\n".join(all_warnings)
        return EditCardResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                queue_size=_queue_size(committed),
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=all_warnings,
            ),
            card=updated_card,
            diff_lines=diff_lines,
        )

    def remove_from_queue(
        self,
        card_id: str,
        *,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> AssistantResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("remove", operation_id)

        def _attempt() -> AssistantResponse:
            state = self.backend.load_state()
            if operation_id is not None and _find_history_entry(state, operation_id):
                return AssistantResponse(
                    message="Удаление уже было обработано ранее.",
                    wrote_state=False,
                    queue_size=_queue_size(state),
                    csv_link=self.backend.get_verified_csv_link(),
                )

            card = next((c for c in state.cards if c.card_id == card_id), None)
            if card is None:
                msg = f"Card not found: {card_id}"
                raise ValueError(msg)

            study_form = card.current_version.payload.study_form
            if card.state is CardQueueState.IMPORTED:
                entry = HistoryEntry(
                    operation_id=op_id,
                    action=HistoryAction.REMOVE,
                    timestamp=ts,
                    chat_id=self.chat_id,
                    summary=(
                        f"Запрос удаления уже импортированной карточки "
                        f"«{study_form}»; выдана ручная инструкция."
                    ),
                    card_id=card.card_id,
                    version_id=card.current_version.version_id,
                    previous_state=CardQueueState.IMPORTED,
                )
                committed = self.backend.commit_state(
                    replace(state, history=(*state.history, entry)),
                    expected_revision=state.revision,
                )
                return AssistantResponse(
                    message=(
                        f"Карточка «{study_form}» уже импортирована \u0432 ReWord "
                        "и не удаляется автоматически. Откройте приложение ReWord "
                        f"на iPhone, найдите карточку «{study_form}» и удалите её "
                        "вручную."
                    ),
                    wrote_state=True,
                    queue_size=_queue_size(committed),
                    csv_link=self.backend.get_verified_csv_link(),
                )

            if card.state is CardQueueState.REMOVED:
                return AssistantResponse(
                    message=f"Карточка «{study_form}» уже убрана из очереди.",
                    wrote_state=False,
                    queue_size=_queue_size(state),
                    csv_link=self.backend.get_verified_csv_link(),
                )

            updated_cards = tuple(
                replace(c, state=CardQueueState.REMOVED, updated_at=ts)
                if c.card_id == card_id
                else c
                for c in state.cards
            )
            entry = HistoryEntry(
                operation_id=op_id,
                action=HistoryAction.REMOVE,
                timestamp=ts,
                chat_id=self.chat_id,
                summary=f"Убрана из очереди карточка «{study_form}».",
                card_id=card.card_id,
                version_id=card.current_version.version_id,
                previous_state=CardQueueState.QUEUED,
            )
            committed = self.backend.commit_state(
                replace(state, cards=updated_cards, history=(*state.history, entry)),
                expected_revision=state.revision,
            )
            csv_link, csv_stale, csv_warnings = _write_csv_or_mark_stale(
                self.backend, committed
            )
            copy_warn = (
                "Уже скачанная копия CSV на устройстве не изменилась; при импорте "
                "используйте обновлённый файл."
            )
            q_size = _queue_size(committed)
            return AssistantResponse(
                message=(
                    f"Карточка «{study_form}» убрана из очереди (осталось {q_size}).\n"
                    f"{copy_warn}"
                ),
                wrote_state=True,
                queue_size=q_size,
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=(copy_warn, *csv_warnings),
            )

        return self._run_with_optimistic_retry(_attempt)

    def undo_last_action(
        self, *, operation_id: str | None = None, now: datetime | None = None
    ) -> AssistantResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("undo", operation_id)

        def _attempt() -> AssistantResponse:
            state = self.backend.load_state()
            if operation_id is not None and _find_history_entry(state, operation_id):
                return AssistantResponse(
                    message="Отмена уже была выполнена ранее.",
                    wrote_state=False,
                    queue_size=_queue_size(state),
                    csv_link=self.backend.get_verified_csv_link(),
                )

            target_entry = _find_latest_undoable_entry(state.history)
            if target_entry is None or target_entry.card_id is None:
                return AssistantResponse(
                    message="\u041d\u0435т доступных действий для отмены.",
                    wrote_state=False,
                    queue_size=_queue_size(state),
                    csv_link=self.backend.get_verified_csv_link(),
                )

            card = next(
                (c for c in state.cards if c.card_id == target_entry.card_id), None
            )
            if card is None:
                return AssistantResponse(
                    message="Целевая карточка для отмены не найдена.",
                    wrote_state=False,
                    queue_size=_queue_size(state),
                    csv_link=self.backend.get_verified_csv_link(),
                )

            study_form = card.current_version.payload.study_form
            if card.state is CardQueueState.IMPORTED:
                undo_entry = HistoryEntry(
                    operation_id=op_id,
                    action=HistoryAction.UNDO,
                    timestamp=ts,
                    chat_id=self.chat_id,
                    summary=(
                        f"Запрос отмены после импорта для «{study_form}»; "
                        "выдана ручная инструкция."
                    ),
                    card_id=card.card_id,
                    version_id=target_entry.version_id,
                    previous_state=CardQueueState.IMPORTED,
                )
                committed = self.backend.commit_state(
                    replace(state, history=(*state.history, undo_entry)),
                    expected_revision=state.revision,
                )
                return AssistantResponse(
                    message=(
                        f"Карточка «{study_form}» уже импортирована \u0432 ReWord, "
                        "поэтому история и факт импорта сохранены. Откройте ReWord на "
                        f"iPhone и удалите или исправьте карточку «{study_form}» "
                        "вручную."
                    ),
                    wrote_state=True,
                    queue_size=_queue_size(committed),
                    csv_link=self.backend.get_verified_csv_link(),
                )

            return self._undo_queued_entry(
                state=state, card=card, target_entry=target_entry, op_id=op_id, now=ts
            )

        return self._run_with_optimistic_retry(_attempt)

    def _undo_queued_entry(
        self,
        *,
        state: WorkspaceState,
        card: QueueCard,
        target_entry: HistoryEntry,
        op_id: str,
        now: datetime,
    ) -> AssistantResponse:
        study_form = card.current_version.payload.study_form
        if target_entry.action is HistoryAction.ADD:
            updated_card = replace(card, state=CardQueueState.REMOVED, updated_at=now)
            desc = f"Отменено добавление карточки «{study_form}»."
        else:
            prev_ver = next(
                (
                    v
                    for v in card.versions
                    if v.version_id == target_entry.previous_version_id
                ),
                None,
            )
            if prev_ver is None:
                return AssistantResponse(
                    message="Предыдущая редакция карточки не найдена для отката.",
                    wrote_state=False,
                    queue_size=_queue_size(state),
                    csv_link=self.backend.get_verified_csv_link(),
                )
            updated_card = replace(card, current_version=prev_ver, updated_at=now)
            desc = (
                f"Отменена правка карточки «{study_form}»; "
                f"восстановлена редакция v{prev_ver.version_number}."
            )

        updated_cards = tuple(
            updated_card if c.card_id == card.card_id else c for c in state.cards
        )
        undo_entry = HistoryEntry(
            operation_id=op_id,
            action=HistoryAction.UNDO,
            timestamp=now,
            chat_id=self.chat_id,
            summary=desc,
            card_id=card.card_id,
            version_id=target_entry.version_id,
            previous_version_id=target_entry.previous_version_id,
            previous_state=card.state,
        )
        committed = self.backend.commit_state(
            replace(state, cards=updated_cards, history=(*state.history, undo_entry)),
            expected_revision=state.revision,
        )
        csv_link, csv_stale, csv_warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        copy_warn = (
            "Уже скачанная копия CSV не изменилась; используйте обновлённую выгрузку."
        )
        return AssistantResponse(
            message=f"{desc}\n{copy_warn}",
            wrote_state=True,
            queue_size=_queue_size(committed),
            csv_link=csv_link,
            csv_stale=csv_stale,
            warnings=(copy_warn, *csv_warnings),
        )

    def upload_snapshot(
        self,
        db_path: Path,
        *,
        snapshot_id: str,
        chronology_choice: str | None = None,
        now: datetime | None = None,
    ) -> SnapshotUploadResponse:
        ts = _resolve_now(now)
        try:
            loaded_candidate = load_sqlite_snapshot(
                db_path, snapshot_id=snapshot_id, file_id=f"pending-{snapshot_id}"
            )
        except (CorruptedSnapshotError, SnapshotError) as exc:
            state = self.backend.load_state()
            return SnapshotUploadResponse(
                response=AssistantResponse(
                    message=f"\u041d\u0435 удалось прочитать снимок: {exc}",
                    wrote_state=False,
                    queue_size=_queue_size(state),
                    csv_link=self.backend.get_verified_csv_link(),
                    warnings=(str(exc),),
                )
            )

        cached_backup: list[DriveResource] = []

        def _attempt() -> SnapshotUploadResponse:
            state = self.backend.load_state()
            q_size = _queue_size(state)
            verified_link = self.backend.get_verified_csv_link()
            current_active = _active_snapshot(state)
            candidate = loaded_candidate
            if any(
                s.snapshot_id == candidate.snapshot_id and s.sha256 != candidate.sha256
                for s in state.snapshots
            ):
                disambiguated_id = f"{snapshot_id}-{candidate.sha256[:8]}"
                candidate = replace(
                    candidate,
                    snapshot_id=disambiguated_id,
                    file_id=f"pending-{disambiguated_id}",
                )
            try:
                ingest_result = ingest_snapshot(
                    candidate,
                    current_active=current_active,
                    stored_backups=state.snapshots,
                    chronology_choice=chronology_choice,
                )
            except SnapshotError as exc:
                return SnapshotUploadResponse(
                    response=AssistantResponse(
                        message=str(exc),
                        wrote_state=False,
                        queue_size=q_size,
                        csv_link=verified_link,
                        warnings=(str(exc),),
                    )
                )

            if ingest_result.needs_chronology_choice:
                return SnapshotUploadResponse(
                    response=AssistantResponse(
                        message=ingest_result.reason,
                        wrote_state=False,
                        needs_clarification=True,
                        queue_size=q_size,
                        csv_link=verified_link,
                    ),
                    ingest_result=ingest_result,
                )

            if not ingest_result.accepted:
                return SnapshotUploadResponse(
                    response=AssistantResponse(
                        message=ingest_result.reason,
                        wrote_state=False,
                        queue_size=q_size,
                        csv_link=verified_link,
                    ),
                    ingest_result=ingest_result,
                )

            if current_active is not None and candidate.sha256 == current_active.sha256:
                return SnapshotUploadResponse(
                    response=AssistantResponse(
                        message=(
                            f"Снимок {current_active.snapshot_id} совпадает \u0441 "
                            "текущим активным снимком; повторная индексация не "
                            "требуется."
                        ),
                        wrote_state=False,
                        queue_size=q_size,
                        csv_link=verified_link,
                    ),
                    ingest_result=ingest_result,
                )

            return self._commit_accepted_snapshot(
                state=state,
                db_path=db_path,
                candidate=candidate,
                ingest_result=ingest_result,
                cached_backup=cached_backup,
                now=ts,
            )

        return self._run_with_optimistic_retry(_attempt)

    @staticmethod
    def _reconcile_exports_with_snapshot(
        exports: Sequence[ExportRecord],
        *,
        pre_cards: Sequence[QueueCard],
        reconcile_result: ReconcileResult,
    ) -> tuple[ExportRecord, ...]:
        cards_by_id = {c.card_id: c for c in pre_cards}
        reconciled_vids: set[str] = set()
        superseded_vids: set[str] = set()

        for card_id in reconcile_result.matched_card_ids:
            card = cards_by_id.get(card_id)
            if card is not None:
                reconciled_vids.add(card.current_version.version_id)

        for card_id, old_vid in reconcile_result.old_version_matched_routed_to_review:
            reconciled_vids.add(old_vid)
            card = cards_by_id.get(card_id)
            if card is not None and card.current_version.version_id != old_vid:
                superseded_vids.add(card.current_version.version_id)

        if not reconciled_vids and not superseded_vids:
            return tuple(exports)

        updated: list[ExportRecord] = []
        for exp in exports:
            updates: dict[str, ExportItemStatus] = {}
            for item in exp.items:
                vid = item.version_id
                if vid in superseded_vids:
                    updates[vid] = ExportItemStatus.SUPERSEDED_TO_REVIEW
                elif (
                    vid in reconciled_vids
                    and exp.status_for_version(vid) is not ExportItemStatus.CONFIRMED
                ):
                    updates[vid] = ExportItemStatus.RECONCILED_BY_SNAPSHOT
            updated.append(_update_export_item_statuses(exp, updates))
        return tuple(updated)

    @staticmethod
    def _merge_snapshot_findings(
        state: WorkspaceState,
        accepted_snap: SnapshotRecord,
        reconcile_result: ReconcileResult,
    ) -> tuple[ReviewFinding, ...]:
        reconciled_findings = reconcile_review_decisions_with_snapshot(
            state.review_findings, accepted_snap, queue_cards=state.cards
        )
        existing_fids = {f.finding_id for f in reconciled_findings}
        return (
            *reconciled_findings,
            *(
                f
                for f in reconcile_result.new_review_findings
                if f.finding_id not in existing_fids
            ),
        )

    def _commit_accepted_snapshot(  # ruff: ignore[too-many-parameters]
        self,
        *,
        state: WorkspaceState,
        db_path: Path,
        candidate: SnapshotRecord,
        ingest_result: SnapshotIngestResult,
        cached_backup: list[DriveResource],
        now: datetime,
    ) -> SnapshotUploadResponse:
        accepted_snap, new_snapshots = self._persist_snapshot_backup(
            state, db_path, candidate, cached_backup=cached_backup
        )
        final_ingest = self._rebind_ingest_snapshot(ingest_result, accepted_snap)
        reconcile_result = reconcile_queue_with_snapshot(
            state.cards, state.exports, accepted_snap, now=now
        )
        updated_exports = self._reconcile_exports_with_snapshot(
            state.exports, pre_cards=state.cards, reconcile_result=reconcile_result
        )
        merged_findings = self._merge_snapshot_findings(
            state, accepted_snap, reconcile_result
        )
        entry = HistoryEntry(
            operation_id=f"snap-{accepted_snap.snapshot_id}-{uuid4().hex[:8]}",
            action=HistoryAction.SNAPSHOT_IMPORT,
            timestamp=now,
            chat_id=self.chat_id,
            summary=(
                f"Индексирован снимок {accepted_snap.snapshot_id}; "
                f"подтверждено из очереди: {len(reconcile_result.matched_card_ids)}."
            ),
        )
        committed = self.backend.commit_state(
            replace(
                state,
                settings=replace(
                    state.settings,
                    active_snapshot_id=accepted_snap.snapshot_id,
                    stale_snapshot_reminded_for=None,
                ),
                cards=reconcile_result.updated_cards,
                vocabulary=accepted_snap.cards,
                exports=updated_exports,
                history=(*state.history, entry),
                review_findings=merged_findings,
                snapshots=new_snapshots,
            ),
            expected_revision=state.revision,
        )
        csv_link, csv_stale, warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        remaining_q = _queue_size(committed)
        proposal = final_ingest.rotation_proposal
        msg = (
            f"Снимок {accepted_snap.snapshot_id} принят. "
            f"Сверка очереди: закрыто {len(reconcile_result.matched_card_ids)}, "
            f"конфликтов {len(reconcile_result.conflicts)}, осталось {remaining_q}."
        )
        if proposal is not None:
            msg = f"{msg}\n{proposal.message}"
        return SnapshotUploadResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                needs_confirmation=proposal is not None,
                queue_size=remaining_q,
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=warnings,
            ),
            ingest_result=final_ingest,
            reconcile_result=reconcile_result,
        )

    def _persist_snapshot_backup(
        self,
        state: WorkspaceState,
        db_path: Path,
        candidate: SnapshotRecord,
        *,
        cached_backup: list[DriveResource],
    ) -> tuple[SnapshotRecord, tuple[SnapshotRecord, ...]]:
        existing_same = next(
            (s for s in state.snapshots if s.sha256 == candidate.sha256), None
        )
        if existing_same is not None:
            return existing_same, state.snapshots
        if not cached_backup:
            cached_backup.append(
                self.backend.save_backup_copy(
                    db_path.name, db_path.read_bytes(), owner=self.owner
                )
            )
        backup_res = cached_backup[0]
        accepted = replace(candidate, file_id=backup_res.resource_id)
        return accepted, (*state.snapshots, accepted)

    @staticmethod
    def _rebind_ingest_snapshot(
        ingest_result: SnapshotIngestResult, accepted_snap: SnapshotRecord
    ) -> SnapshotIngestResult:
        proposal = ingest_result.rotation_proposal
        if proposal is not None:
            updated_kept = tuple(
                accepted_snap if b.snapshot_id == accepted_snap.snapshot_id else b
                for b in proposal.kept_backups
            )
            proposal = replace(proposal, kept_backups=updated_kept)
        return replace(
            ingest_result, active_snapshot=accepted_snap, rotation_proposal=proposal
        )

    def confirm_backup_rotation(
        self,
        proposal: RotationProposal,
        *,
        confirmed: bool,
        now: datetime | None = None,
    ) -> AssistantResponse:
        ts = _resolve_now(now)
        trashed_done = False

        def _attempt() -> AssistantResponse:
            nonlocal trashed_done
            state = self.backend.load_state()
            q_size = _queue_size(state)
            link = self.backend.get_verified_csv_link()
            remaining, trashed = apply_rotation_decision(
                state.snapshots, proposal, confirmed=confirmed
            )
            if not confirmed or trashed is None:
                return AssistantResponse(
                    message="Ротация бэкапов отменена; все резервные копии сохранены.",
                    wrote_state=False,
                    queue_size=q_size,
                    csv_link=link,
                )

            if not trashed_done:
                self.backend.trash_backup_copy(trashed.file_id, confirmed=True)
                trashed_done = True
            entry = HistoryEntry(
                operation_id=f"rotate-{trashed.snapshot_id}-{uuid4().hex[:8]}",
                action=HistoryAction.SNAPSHOT_ROTATE,
                timestamp=ts,
                chat_id=self.chat_id,
                summary=(
                    f"Перемещена \u0432 корзину старая резервная копия "
                    f"{trashed.filename}."
                ),
            )
            self.backend.commit_state(
                replace(state, snapshots=remaining, history=(*state.history, entry)),
                expected_revision=state.revision,
            )
            return AssistantResponse(
                message=(
                    f"Резервная копия «{trashed.filename}» перемещена \u0432 корзину; "
                    f"сохранено {len(remaining)} копий."
                ),
                wrote_state=True,
                queue_size=q_size,
                csv_link=link,
            )

        return self._run_with_optimistic_retry(_attempt)

    def run_review(self, *, now: datetime | None = None) -> tuple[ReviewFinding, ...]:
        ts = _resolve_now(now)

        def _attempt() -> tuple[ReviewFinding, ...]:
            state = self.backend.load_state()
            active_snap = _require_active_snapshot(state)
            findings = run_deep_review(
                active_snap, existing_findings=state.review_findings, now=ts
            )
            snap_ids = {c.reword_id for c in active_snap.cards}
            carried_external = tuple(
                f for f in state.review_findings if f.card_ref not in snap_ids
            )
            merged = (*carried_external, *findings)
            self.backend.commit_state(
                replace(state, review_findings=merged), expected_revision=state.revision
            )
            return merged

        return self._run_with_optimistic_retry(_attempt)

    def get_review_page(
        self,
        *,
        offset: int = 0,
        page_size: int = DEFAULT_REVIEW_PAGE_SIZE,
        filters: ReviewFilter | None = None,
    ) -> ReviewPage:
        state = self.backend.load_state()
        return paginate_review_findings(
            state.review_findings, offset=offset, page_size=page_size, filters=filters
        )

    def decide_review(
        self,
        finding_id: str,
        *,
        decision: ReviewDecisionStatus,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> ReviewDecisionResult:
        ts = _resolve_now(now)
        op_id = _new_op_id("review-decision", operation_id)

        def _attempt() -> ReviewDecisionResult:
            state = self.backend.load_state()
            if operation_id is not None and _find_history_entry(state, operation_id):
                existing_f = next(
                    (f for f in state.review_findings if f.finding_id == finding_id),
                    None,
                )
                if existing_f is not None:
                    return ReviewDecisionResult(
                        finding=existing_f,
                        updated_findings=state.review_findings,
                        manual_edit_instruction=None,
                        applied_in_reword=False,
                    )

            result = decide_review_finding(
                state.review_findings, finding_id, decision=decision
            )
            entry = HistoryEntry(
                operation_id=op_id,
                action=HistoryAction.REVIEW_DECISION,
                timestamp=ts,
                chat_id=self.chat_id,
                summary=f"Решение по замечанию {finding_id}: {decision.value}.",
                card_id=result.finding.card_ref,
                version_id=result.finding.card_version_ref,
            )
            self.backend.commit_state(
                replace(
                    state,
                    review_findings=result.updated_findings,
                    history=(*state.history, entry),
                ),
                expected_revision=state.revision,
            )
            return result

        return self._run_with_optimistic_retry(_attempt)

    def get_activity(self) -> ActivityReport:
        state = self.backend.load_state()
        active_snap = _require_active_snapshot(state)
        previous_snap: SnapshotRecord | None = None
        for idx, snap in enumerate(state.snapshots):
            if snap.snapshot_id == active_snap.snapshot_id and idx > 0:
                previous_snap = state.snapshots[idx - 1]
                break
        return compute_activity_report(active_snap, previous_snapshot=previous_snap)

    def get_recommendations(
        self,
        *,
        oxford_categories: Sequence[str] = ("Oxford B1",),
        now: datetime | None = None,
    ) -> RecommendationsReport:
        ts = _resolve_now(now)
        state = self.backend.load_state()
        active_snap = _require_active_snapshot(state)
        return build_recommendations(
            active_snap,
            ignored=state.ignored,
            speech_observations=state.speech_observations,
            now=ts,
            oxford_categories=oxford_categories,
        )

    def ignore_sense(  # ruff: ignore[too-many-parameters]
        self,
        expression: str,
        part_of_speech: PartOfSpeech,
        sense_key: str,
        *,
        reason: str = "",
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> AssistantResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("ignore", operation_id)

        def _attempt() -> AssistantResponse:
            state = self.backend.load_state()
            q_size = _queue_size(state)
            link = self.backend.get_verified_csv_link()
            if operation_id is not None and _find_history_entry(state, operation_id):
                return AssistantResponse(
                    message="Исключение значения уже сохранено ранее.",
                    wrote_state=False,
                    queue_size=q_size,
                    csv_link=link,
                )

            unit_key = canonicalize_unit_key(expression, part_of_speech, sense_key)
            if any(ign.unit_key == unit_key for ign in state.ignored):
                return AssistantResponse(
                    message=f"Значение «{expression}» ({sense_key}) уже исключено.",
                    wrote_state=False,
                    queue_size=q_size,
                    csv_link=link,
                )

            ignored_item = IgnoredSense(
                unit_key=unit_key,
                expression=expression.strip(),
                sense_key=sense_key.strip(),
                reason=sanitize_context_text(reason)
                or "Исключено по просьбе пользователя",
                created_at=ts,
            )
            entry = HistoryEntry(
                operation_id=op_id,
                action=HistoryAction.IGNORE,
                timestamp=ts,
                chat_id=self.chat_id,
                summary=f"Исключено из рекомендаций «{expression}» ({sense_key}).",
            )
            self.backend.commit_state(
                replace(
                    state,
                    ignored=(*state.ignored, ignored_item),
                    history=(*state.history, entry),
                ),
                expected_revision=state.revision,
            )
            return AssistantResponse(
                message=(
                    f"Значение «{expression}» ({sense_key}) исключено из "
                    "будущих рекомендаций."
                ),
                wrote_state=True,
                queue_size=q_size,
                csv_link=link,
            )

        return self._run_with_optimistic_retry(_attempt)

    def analyze_speech(
        self,
        utterances: Sequence[str],
        *,
        topic: str,
        explicit_command: bool = True,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> tuple[SpeechObservation, ...]:
        ts = _resolve_now(now)
        observations = analyze_active_speech(
            utterances,
            topic=topic,
            chat_id=self.chat_id,
            now=ts,
            explicit_command=explicit_command,
        )
        if not explicit_command or not observations:
            return observations

        op_id = _new_op_id("speech", operation_id)

        def _attempt() -> tuple[SpeechObservation, ...]:
            state = self.backend.load_state()
            if operation_id is not None and _find_history_entry(state, operation_id):
                return observations

            existing_ids = {obs.observation_id for obs in state.speech_observations}
            new_obs = tuple(
                obs for obs in observations if obs.observation_id not in existing_ids
            )
            if not new_obs:
                return observations

            entry = HistoryEntry(
                operation_id=op_id,
                action=HistoryAction.SPEECH_OBSERVATION,
                timestamp=ts,
                chat_id=self.chat_id,
                summary=(
                    f"Сохранены наблюдения \u043e\u0431 активной речи ({len(new_obs)})."
                ),
            )
            self.backend.commit_state(
                replace(
                    state,
                    speech_observations=(*state.speech_observations, *new_obs),
                    history=(*state.history, entry),
                ),
                expected_revision=state.revision,
            )
            return observations

        return self._run_with_optimistic_retry(_attempt)
