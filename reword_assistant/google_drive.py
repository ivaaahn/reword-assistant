import contextlib
import http.client
import os
import threading
import urllib.parse
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from http import HTTPStatus
from json import dumps as json_dumps
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

from reword_assistant.csv_codec import compute_csv_sha256, serialize_cards
from reword_assistant.json_codec import (
    JsonSyntaxError,
    JsonValue,
    expect_array,
    expect_int,
    expect_object,
    expect_str,
    parse_json,
)
from reword_assistant.models import (
    CardLinguistics,
    CardMetadata,
    CardPayload,
    CardQueueState,
    CardVersion,
    CefrLevel,
    Confidence,
    CsvSyncState,
    DailyGoalRecord,
    DriveResourceKind,
    EncounterContext,
    ExportItem,
    ExportItemStatus,
    ExportRecord,
    HistoryAction,
    HistoryEntry,
    IgnoredSense,
    PartOfSpeech,
    Priority,
    QueueCard,
    ReviewDecisionStatus,
    ReviewFinding,
    ReWordCard,
    Severity,
    SnapshotRecord,
    SpeechObservation,
    StudyEvent,
    WorkspaceSettings,
)
from reword_assistant.storage import (
    SHEET_NAMES,
    AmbiguousWorkspaceError,
    CsvWriteError,
    DatabaseRecoveryRequiredError,
    DestructiveConfirmationRequiredError,
    DriveFaultConfig,
    DriveResource,
    DriveUnavailableError,
    LostWriteResponseError,
    OptimisticLockError,
    PendingDisambiguation,
    ResourceIntegrityError,
    WorkspaceError,
    WorkspaceSetupResult,
    WorkspaceState,
    WorkspaceStatus,
    build_sheet_rows,
)

_DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
_DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
_SHEETS_BASE_URL = "https://sheets.googleapis.com/v4/spreadsheets"

_FOLDER_MIME = "application/vnd.google-apps.folder"
_SPREADSHEET_MIME = "application/vnd.google-apps.spreadsheet"
_CSV_MIME = "text/csv"
_BACKUP_MIME = "application/octet-stream"

_FILE_FIELDS = "id,name,mimeType,owners(emailAddress),parents,trashed"
_LIST_FIELDS = f"files({_FILE_FIELDS})"
_CSV_LINK_PREFIX = "https://drive.google.com/uc?export=download&id="

_WORKSPACE_FOLDER_NAME = "ReWord"
_BACKUP_FOLDER_NAME = "backup"
_ARCHIVE_FOLDER_NAME = "archive"
_DATABASE_NAME = "ReWord Database"
_CSV_NAME = "ReWord.csv"
_STALE_SNAPSHOT_DAYS = 30
_STATE_CHUNK_LIMIT = 45_000
_MIN_SETTINGS_ROW_LEN = 2
_COMMIT_LOG_COLS = 6
_COMMIT_LOG_RANGE = "Settings!E:J"
_PENDING_LOG_RANGE = "Settings!L:N"
_PENDING_LOG_MIN_COLS = 2
_CSV_RESTORE_TMP_PREFIX = ".ReWord.csv.restore-"
_PENDING_DISAMBIGUATION_BY_SCOPE_KEY = "pending_disambiguation_by_scope"
_LEGACY_PENDING_DISAMBIGUATION_KEY = "pending_disambiguation_export_ids"
_ALLOWED_CLIENT_CLASSES: frozenset[str] = frozenset({
    "chatgpt-ios",
    "chatgpt-web",
    "engl-project",
    "codex-desktop",
})

_TRANSIENT_HTTP_STATUSES = frozenset({
    HTTPStatus.TOO_MANY_REQUESTS,
    HTTPStatus.INTERNAL_SERVER_ERROR,
    HTTPStatus.BAD_GATEWAY,
    HTTPStatus.SERVICE_UNAVAILABLE,
    HTTPStatus.GATEWAY_TIMEOUT,
})

_SHEET_COLUMNS: dict[str, tuple[str, ...]] = {
    "Cards": (
        "card_id",
        "study_form",
        "pos",
        "sense_key",
        "ipa_us",
        "translation_ru",
        "example_1_en",
        "example_1_ru",
        "example_2_en",
        "example_2_ru",
        "priority",
        "cefr_approx",
        "status",
        "current_revision",
        "request_count",
        "uk_variant",
        "context_topic",
        "context_snippet_anon",
        "alt_examples_json",
        "notes_meta_json",
        "created_at",
        "updated_at",
    ),
    "Vocabulary": (
        "vocab_id",
        "snapshot_id",
        "reword_card_id",
        "study_form",
        "translation_ru",
        "ipa_us",
        "examples_json",
        "categories_json",
        "origin_type",
        "has_history",
        "event_count",
        "last_event_at",
        "raw_flags_json",
        "in_active_snapshot",
    ),
    "Exports": (
        "export_item_id",
        "export_id",
        "export_seq",
        "card_id",
        "card_revision",
        "exported_row_json",
        "export_kind",
        "confirmation_status",
        "confirmed_at",
        "created_at",
    ),
    "History": (
        "operation_id",
        "action_type",
        "target_type",
        "target_id",
        "source_client",
        "before_json",
        "after_json",
        "reverted_by_op_id",
        "status",
        "created_at",
    ),
    "Review": (
        "review_id",
        "entry_kind",
        "card_ref_id",
        "card_version_ref",
        "field_name",
        "severity",
        "confidence",
        "study_priority",
        "original_text",
        "suggested_text",
        "reason",
        "decision",
        "created_at",
        "updated_at",
    ),
    "Ignored": ("ignore_id", "study_form", "pos", "sense_key", "reason", "created_at"),
    "Settings": ("setting_key", "setting_value", "updated_at"),
}


@dataclass(frozen=True, slots=True)
class HttpRequest:
    """HTTP request descriptor for pluggable Drive/Sheets transport."""

    method: str
    url: str
    headers: Mapping[str, str] = field(default_factory=dict)
    body: bytes = b""


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """HTTP response returned by an HttpTransport implementation."""

    status_code: int
    headers: Mapping[str, str] = field(default_factory=dict)
    body: bytes = b""


class HttpTransport(Protocol):
    """Transport abstraction enabling stdlib HTTP calls and fake test doubles."""

    def send(self, request: HttpRequest) -> HttpResponse: ...


def _default_token_provider() -> str:
    return os.environ.get("REWORD_GOOGLE_ACCESS_TOKEN", "").strip()


class UrllibHttpTransport:
    """Stdlib HTTPS transport for Google Drive v3 and Sheets v4."""

    def __init__(
        self,
        *,
        token_provider: Callable[[], str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._token_provider = token_provider or _default_token_provider
        self._timeout_seconds = timeout_seconds

    def send(self, request: HttpRequest) -> HttpResponse:
        parsed = urllib.parse.urlsplit(request.url)
        if parsed.scheme != "https" or parsed.hostname is None or not parsed.hostname:
            msg = f"Unsupported URL scheme or host: {request.url!r}"
            raise WorkspaceError(msg)

        headers = dict(request.headers)
        if "Authorization" not in headers:
            token = self._token_provider()
            if not token:
                raise DriveUnavailableError.unavailable()
            headers["Authorization"] = f"Bearer {token}"

        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"

        conn = http.client.HTTPSConnection(
            parsed.hostname, port=parsed.port, timeout=self._timeout_seconds
        )
        try:
            body: bytes | None = request.body or None
            conn.request(request.method, target, body=body, headers=headers)
            resp = conn.getresponse()
            resp_headers = dict(resp.getheaders())
            return HttpResponse(
                status_code=resp.status, headers=resp_headers, body=resp.read()
            )
        except (http.client.HTTPException, OSError, TimeoutError) as exc:
            raise DriveUnavailableError.unavailable() from exc
        finally:
            conn.close()


@dataclass(frozen=True, slots=True)
class _DriveFileMeta:
    file_id: str
    name: str
    mime_type: str
    owner: str
    parents: tuple[str, ...]
    trashed: bool


def _expect_bool(value: JsonValue, *, context: str) -> bool:
    if not isinstance(value, bool):
        msg = f"{context} must be a JSON boolean"
        raise JsonSyntaxError(msg)
    return value


def _expect_opt_str(value: JsonValue, *, context: str) -> str | None:
    if value is None:
        return None
    return expect_str(value, context=context)


def _parse_dt(value: JsonValue, *, context: str) -> datetime:
    raw = expect_str(value, context=context)
    return datetime.fromisoformat(raw)


def _parse_opt_dt(value: JsonValue, *, context: str) -> datetime | None:
    raw = _expect_opt_str(value, context=context)
    return datetime.fromisoformat(raw) if raw is not None else None


def _encode_payload(payload: CardPayload) -> dict[str, str]:
    return {
        "study_form": payload.study_form,
        "ipa": payload.ipa,
        "translation_ru": payload.translation_ru,
        "example1_en": payload.example1_en,
        "example1_ru": payload.example1_ru,
        "example2_en": payload.example2_en,
        "example2_ru": payload.example2_ru,
    }


def _decode_payload(raw: JsonValue) -> CardPayload:
    obj = expect_object(raw, context="payload")
    return CardPayload(
        study_form=expect_str(obj["study_form"], context="study_form"),
        ipa=expect_str(obj["ipa"], context="ipa"),
        translation_ru=expect_str(obj["translation_ru"], context="translation_ru"),
        example1_en=expect_str(obj["example1_en"], context="example1_en"),
        example1_ru=expect_str(obj["example1_ru"], context="example1_ru"),
        example2_en=expect_str(obj["example2_en"], context="example2_en"),
        example2_ru=expect_str(obj["example2_ru"], context="example2_ru"),
    )


def _sanitize_client_class(chat_id: str) -> str:
    return chat_id if chat_id in _ALLOWED_CLIENT_CLASSES else ""


def _encode_context(ctx: EncounterContext | None) -> dict[str, str] | None:
    if ctx is None:
        return None
    return {"topic": ctx.topic, "phrase": ctx.phrase}


def _decode_context(raw: JsonValue) -> EncounterContext | None:
    if raw is None:
        return None
    obj = expect_object(raw, context="context")
    return EncounterContext(
        topic=expect_str(obj["topic"], context="topic"),
        phrase=expect_str(obj["phrase"], context="phrase"),
        chat_id="",
    )


def _encode_linguistics(ling: CardLinguistics) -> dict[str, object]:
    return {
        "priority": str(ling.priority),
        "cefr": str(ling.cefr),
        "part_of_speech": str(ling.part_of_speech),
        "sense_key": ling.sense_key,
        "sense_gloss": ling.sense_gloss,
        "frequency_note": ling.frequency_note,
        "explanation": ling.explanation,
        "grammar_rule": ling.grammar_rule,
        "synonyms": list(ling.synonyms),
        "antonyms": list(ling.antonyms),
        "common_mistakes": list(ling.common_mistakes),
        "british_variant": ling.british_variant,
    }


def _decode_linguistics(raw: JsonValue) -> CardLinguistics:
    obj = expect_object(raw, context="linguistics")
    return CardLinguistics(
        priority=Priority(expect_str(obj["priority"], context="priority")),
        cefr=CefrLevel(expect_str(obj["cefr"], context="cefr")),
        part_of_speech=PartOfSpeech(
            expect_str(obj["part_of_speech"], context="part_of_speech")
        ),
        sense_key=expect_str(obj["sense_key"], context="sense_key"),
        sense_gloss=expect_str(obj["sense_gloss"], context="sense_gloss"),
        frequency_note=expect_str(obj["frequency_note"], context="frequency_note"),
        explanation=expect_str(obj["explanation"], context="explanation"),
        grammar_rule=expect_str(obj["grammar_rule"], context="grammar_rule"),
        synonyms=tuple(
            expect_str(item, context="synonym")
            for item in expect_array(obj["synonyms"], context="synonyms")
        ),
        antonyms=tuple(
            expect_str(item, context="antonym")
            for item in expect_array(obj["antonyms"], context="antonyms")
        ),
        common_mistakes=tuple(
            expect_str(item, context="common_mistake")
            for item in expect_array(obj["common_mistakes"], context="common_mistakes")
        ),
        british_variant=_expect_opt_str(
            obj["british_variant"], context="british_variant"
        ),
    )


def _encode_version(ver: CardVersion) -> dict[str, object]:
    return {
        "version_id": ver.version_id,
        "version_number": ver.version_number,
        "payload": _encode_payload(ver.payload),
        "metadata": {
            "linguistics": _encode_linguistics(ver.metadata.linguistics),
            "context": _encode_context(ver.metadata.context),
            "alternative_examples": [
                [pair[0], pair[1]] for pair in ver.metadata.alternative_examples
            ],
        },
        "created_at": ver.created_at.isoformat(),
        "operation_id": ver.operation_id,
    }


def _decode_version(raw: JsonValue) -> CardVersion:
    obj = expect_object(raw, context="version")
    meta_obj = expect_object(obj["metadata"], context="metadata")
    alt_pairs: list[tuple[str, str]] = []
    for item in expect_array(
        meta_obj["alternative_examples"], context="alternative_examples"
    ):
        pair = expect_array(item, context="alt_pair")
        alt_pairs.append((
            expect_str(pair[0], context="alt_en"),
            expect_str(pair[1], context="alt_ru"),
        ))
    return CardVersion(
        version_id=expect_str(obj["version_id"], context="version_id"),
        version_number=expect_int(obj["version_number"], context="version_number"),
        payload=_decode_payload(obj["payload"]),
        metadata=CardMetadata(
            linguistics=_decode_linguistics(meta_obj["linguistics"]),
            context=_decode_context(meta_obj["context"]),
            alternative_examples=tuple(alt_pairs),
        ),
        created_at=_parse_dt(obj["created_at"], context="created_at"),
        operation_id=expect_str(obj["operation_id"], context="operation_id"),
    )


def _encode_card(card: QueueCard) -> dict[str, object]:
    return {
        "card_id": card.card_id,
        "unit_key": card.unit_key,
        "state": str(card.state),
        "current_version": _encode_version(card.current_version),
        "versions": [_encode_version(ver) for ver in card.versions],
        "request_count": card.request_count,
        "created_at": card.created_at.isoformat(),
        "updated_at": card.updated_at.isoformat(),
        "extra_contexts": [
            {"topic": ctx.topic, "phrase": ctx.phrase} for ctx in card.extra_contexts
        ],
    }


def _decode_card(raw: JsonValue) -> QueueCard:
    obj = expect_object(raw, context="card")
    extra_ctxs: list[EncounterContext] = []
    for item in expect_array(obj["extra_contexts"], context="extra_contexts"):
        ctx = _decode_context(item)
        if ctx is not None:
            extra_ctxs.append(ctx)
    return QueueCard(
        card_id=expect_str(obj["card_id"], context="card_id"),
        unit_key=expect_str(obj["unit_key"], context="unit_key"),
        state=CardQueueState(expect_str(obj["state"], context="state")),
        current_version=_decode_version(obj["current_version"]),
        versions=tuple(
            _decode_version(ver)
            for ver in expect_array(obj["versions"], context="versions")
        ),
        request_count=expect_int(obj["request_count"], context="request_count"),
        created_at=_parse_dt(obj["created_at"], context="created_at"),
        updated_at=_parse_dt(obj["updated_at"], context="updated_at"),
        extra_contexts=tuple(extra_ctxs),
    )


def _encode_reword_card(card: ReWordCard) -> dict[str, object]:
    return {
        "reword_id": card.reword_id,
        "payload": _encode_payload(card.payload),
        "categories": sorted(card.categories),
        "is_custom": card.is_custom,
        "is_gpt": card.is_gpt,
        "has_history": card.has_history,
        "event_count": card.event_count,
        "last_event_at": (
            card.last_event_at.isoformat() if card.last_event_at is not None else None
        ),
        "raw_flags": [[k, v] for k, v in card.raw_flags],
    }


def _decode_reword_card(raw: JsonValue) -> ReWordCard:
    obj = expect_object(raw, context="reword_card")
    flags: list[tuple[str, str]] = []
    for item in expect_array(obj["raw_flags"], context="raw_flags"):
        pair = expect_array(item, context="raw_flag")
        flags.append((
            expect_str(pair[0], context="flag_k"),
            expect_str(pair[1], context="flag_v"),
        ))
    return ReWordCard(
        reword_id=expect_str(obj["reword_id"], context="reword_id"),
        payload=_decode_payload(obj["payload"]),
        categories=frozenset(
            expect_str(item, context="category")
            for item in expect_array(obj["categories"], context="categories")
        ),
        is_custom=_expect_bool(obj["is_custom"], context="is_custom"),
        is_gpt=_expect_bool(obj["is_gpt"], context="is_gpt"),
        has_history=_expect_bool(obj["has_history"], context="has_history"),
        event_count=expect_int(obj["event_count"], context="event_count"),
        last_event_at=_parse_opt_dt(obj["last_event_at"], context="last_event_at"),
        raw_flags=tuple(flags),
    )


def _encode_export(exp: ExportRecord) -> dict[str, object]:
    return {
        "export_id": exp.export_id,
        "created_at": exp.created_at.isoformat(),
        "items": [
            {
                "card_id": item.card_id,
                "version_id": item.version_id,
                "version_number": item.version_number,
                "study_form": item.study_form,
                "translation_ru": item.translation_ru,
                "payload": _encode_payload(item.payload),
            }
            for item in exp.items
        ],
        "confirmed_version_ids": sorted(exp.confirmed_version_ids),
        "csv_sha256": exp.csv_sha256,
        "is_emergency": exp.is_emergency,
        "item_statuses": [[vid, str(status)] for vid, status in exp.item_statuses],
    }


def _decode_export(raw: JsonValue) -> ExportRecord:
    obj = expect_object(raw, context="export")
    items: list[ExportItem] = []
    for raw_item in expect_array(obj["items"], context="items"):
        item_obj = expect_object(raw_item, context="export_item")
        items.append(
            ExportItem(
                card_id=expect_str(item_obj["card_id"], context="card_id"),
                version_id=expect_str(item_obj["version_id"], context="version_id"),
                version_number=expect_int(
                    item_obj["version_number"], context="version_number"
                ),
                study_form=expect_str(item_obj["study_form"], context="study_form"),
                translation_ru=expect_str(
                    item_obj["translation_ru"], context="translation_ru"
                ),
                payload=_decode_payload(item_obj["payload"]),
            )
        )
    statuses: list[tuple[str, ExportItemStatus]] = []
    for raw_status in expect_array(obj["item_statuses"], context="item_statuses"):
        pair = expect_array(raw_status, context="item_status")
        statuses.append((
            expect_str(pair[0], context="vid"),
            ExportItemStatus(expect_str(pair[1], context="status")),
        ))
    return ExportRecord(
        export_id=expect_str(obj["export_id"], context="export_id"),
        created_at=_parse_dt(obj["created_at"], context="created_at"),
        items=tuple(items),
        confirmed_version_ids=frozenset(
            expect_str(v, context="confirmed_vid")
            for v in expect_array(
                obj["confirmed_version_ids"], context="confirmed_version_ids"
            )
        ),
        csv_sha256=expect_str(obj["csv_sha256"], context="csv_sha256"),
        is_emergency=_expect_bool(obj["is_emergency"], context="is_emergency"),
        item_statuses=tuple(statuses),
    )


def _encode_history_entry(entry: HistoryEntry) -> dict[str, object]:
    return {
        "operation_id": entry.operation_id,
        "action": str(entry.action),
        "timestamp": entry.timestamp.isoformat(),
        "chat_id": _sanitize_client_class(entry.chat_id),
        "summary": entry.summary,
        "card_id": entry.card_id,
        "version_id": entry.version_id,
        "previous_version_id": entry.previous_version_id,
        "previous_state": (
            str(entry.previous_state) if entry.previous_state is not None else None
        ),
    }


def _decode_history_entry(raw: JsonValue) -> HistoryEntry:
    obj = expect_object(raw, context="history_entry")
    prev_state_raw = _expect_opt_str(obj["previous_state"], context="previous_state")
    return HistoryEntry(
        operation_id=expect_str(obj["operation_id"], context="operation_id"),
        action=HistoryAction(expect_str(obj["action"], context="action")),
        timestamp=_parse_dt(obj["timestamp"], context="timestamp"),
        chat_id=_expect_opt_str(obj.get("chat_id"), context="chat_id") or "",
        summary=expect_str(obj["summary"], context="summary"),
        card_id=_expect_opt_str(obj["card_id"], context="card_id"),
        version_id=_expect_opt_str(obj["version_id"], context="version_id"),
        previous_version_id=_expect_opt_str(
            obj["previous_version_id"], context="previous_version_id"
        ),
        previous_state=(
            CardQueueState(prev_state_raw) if prev_state_raw is not None else None
        ),
    )


def _encode_review_finding(finding: ReviewFinding) -> dict[str, object]:
    return {
        "finding_id": finding.finding_id,
        "card_ref": finding.card_ref,
        "card_version_ref": finding.card_version_ref,
        "field_name": finding.field_name,
        "original_text": finding.original_text,
        "suggested_text": finding.suggested_text,
        "reason": finding.reason,
        "severity": str(finding.severity),
        "confidence": str(finding.confidence),
        "study_priority": str(finding.study_priority),
        "category": finding.category,
        "decision": str(finding.decision),
        "manual_edit_text": finding.manual_edit_text,
        "created_at": finding.created_at.isoformat(),
    }


def _decode_review_finding(raw: JsonValue) -> ReviewFinding:
    obj = expect_object(raw, context="review_finding")
    return ReviewFinding(
        finding_id=expect_str(obj["finding_id"], context="finding_id"),
        card_ref=expect_str(obj["card_ref"], context="card_ref"),
        card_version_ref=expect_str(
            obj["card_version_ref"], context="card_version_ref"
        ),
        field_name=expect_str(obj["field_name"], context="field_name"),
        original_text=expect_str(obj["original_text"], context="original_text"),
        suggested_text=expect_str(obj["suggested_text"], context="suggested_text"),
        reason=expect_str(obj["reason"], context="reason"),
        severity=Severity(expect_str(obj["severity"], context="severity")),
        confidence=Confidence(expect_str(obj["confidence"], context="confidence")),
        study_priority=Priority(
            expect_str(obj["study_priority"], context="study_priority")
        ),
        category=expect_str(obj["category"], context="category"),
        decision=ReviewDecisionStatus(expect_str(obj["decision"], context="decision")),
        manual_edit_text=expect_str(
            obj["manual_edit_text"], context="manual_edit_text"
        ),
        created_at=_parse_dt(obj["created_at"], context="created_at"),
    )


def _encode_speech_observation(obs: SpeechObservation) -> dict[str, object]:
    return {
        "observation_id": obs.observation_id,
        "topic": obs.topic,
        "difficulty_summary": obs.difficulty_summary,
        "user_pattern": obs.user_pattern,
        "natural_us_variant": obs.natural_us_variant,
        "recorded_at": obs.recorded_at.isoformat(),
        "source_chat_id": _sanitize_client_class(obs.source_chat_id),
    }


def _decode_speech_observation(raw: JsonValue) -> SpeechObservation:
    obj = expect_object(raw, context="speech_observation")
    return SpeechObservation(
        observation_id=expect_str(obj["observation_id"], context="observation_id"),
        topic=expect_str(obj["topic"], context="topic"),
        difficulty_summary=expect_str(
            obj["difficulty_summary"], context="difficulty_summary"
        ),
        user_pattern=expect_str(obj["user_pattern"], context="user_pattern"),
        natural_us_variant=expect_str(
            obj["natural_us_variant"], context="natural_us_variant"
        ),
        recorded_at=_parse_dt(obj["recorded_at"], context="recorded_at"),
        source_chat_id=(
            _expect_opt_str(obj.get("source_chat_id"), context="source_chat_id") or ""
        ),
    )


def _encode_ignored(item: IgnoredSense) -> dict[str, object]:
    return {
        "unit_key": item.unit_key,
        "expression": item.expression,
        "sense_key": item.sense_key,
        "reason": item.reason,
        "created_at": item.created_at.isoformat(),
    }


def _decode_ignored(raw: JsonValue) -> IgnoredSense:
    obj = expect_object(raw, context="ignored")
    return IgnoredSense(
        unit_key=expect_str(obj["unit_key"], context="unit_key"),
        expression=expect_str(obj["expression"], context="expression"),
        sense_key=expect_str(obj["sense_key"], context="sense_key"),
        reason=expect_str(obj["reason"], context="reason"),
        created_at=_parse_dt(obj["created_at"], context="created_at"),
    )


def _encode_snapshot(snap: SnapshotRecord) -> dict[str, object]:
    return {
        "snapshot_id": snap.snapshot_id,
        "file_id": snap.file_id,
        "filename": snap.filename,
        "captured_at": (
            snap.captured_at.isoformat() if snap.captured_at is not None else None
        ),
        "sha256": snap.sha256,
        "cards": [_encode_reword_card(c) for c in snap.cards],
        "events": [
            {
                "event_id": ev.event_id,
                "reword_id": ev.reword_id,
                "occurred_at": ev.occurred_at.isoformat(),
                "raw_outcome": ev.raw_outcome,
            }
            for ev in snap.events
        ],
        "daily_goals": [
            {"goal_date": g.goal_date.isoformat(), "target_count": g.target_count}
            for g in snap.daily_goals
        ],
        "chronology_known": snap.chronology_known,
        "verified_flag_semantics": sorted(snap.verified_flag_semantics),
    }


def _decode_snapshot(raw: JsonValue) -> SnapshotRecord:
    obj = expect_object(raw, context="snapshot")
    events: list[StudyEvent] = []
    for raw_ev in expect_array(obj["events"], context="events"):
        ev_obj = expect_object(raw_ev, context="event")
        events.append(
            StudyEvent(
                event_id=expect_str(ev_obj["event_id"], context="event_id"),
                reword_id=expect_str(ev_obj["reword_id"], context="reword_id"),
                occurred_at=_parse_dt(ev_obj["occurred_at"], context="occurred_at"),
                raw_outcome=expect_str(ev_obj["raw_outcome"], context="raw_outcome"),
            )
        )
    goals: list[DailyGoalRecord] = []
    for raw_g in expect_array(obj["daily_goals"], context="daily_goals"):
        g_obj = expect_object(raw_g, context="daily_goal")
        goals.append(
            DailyGoalRecord(
                goal_date=date.fromisoformat(
                    expect_str(g_obj["goal_date"], context="goal_date")
                ),
                target_count=expect_int(g_obj["target_count"], context="target_count"),
            )
        )
    return SnapshotRecord(
        snapshot_id=expect_str(obj["snapshot_id"], context="snapshot_id"),
        file_id=expect_str(obj["file_id"], context="file_id"),
        filename=expect_str(obj["filename"], context="filename"),
        captured_at=_parse_opt_dt(obj["captured_at"], context="captured_at"),
        sha256=expect_str(obj["sha256"], context="sha256"),
        cards=tuple(
            _decode_reword_card(c)
            for c in expect_array(obj["cards"], context="snap_cards")
        ),
        events=tuple(events),
        daily_goals=tuple(goals),
        chronology_known=_expect_bool(
            obj["chronology_known"], context="chronology_known"
        ),
        verified_flag_semantics=frozenset(
            expect_str(f, context="flag")
            for f in expect_array(
                obj["verified_flag_semantics"], context="verified_flag_semantics"
            )
        ),
    )


def _encode_settings(settings: WorkspaceSettings) -> dict[str, object]:
    return {
        "folder_id": settings.folder_id,
        "folder_owner": settings.folder_owner,
        "database_id": settings.database_id,
        "csv_file_id": settings.csv_file_id,
        "csv_link": settings.csv_link,
        "backup_folder_id": settings.backup_folder_id,
        "archive_folder_id": settings.archive_folder_id,
        "active_snapshot_id": settings.active_snapshot_id,
        "csv_sync_state": str(settings.csv_sync_state),
        "last_synced_queue_hash": settings.last_synced_queue_hash,
        "stale_snapshot_reminded_for": settings.stale_snapshot_reminded_for,
        "schema_version": settings.schema_version,
    }


def _decode_settings(raw: JsonValue) -> WorkspaceSettings:
    obj = expect_object(raw, context="settings")
    return WorkspaceSettings(
        folder_id=expect_str(obj["folder_id"], context="folder_id"),
        folder_owner=expect_str(obj["folder_owner"], context="folder_owner"),
        database_id=expect_str(obj["database_id"], context="database_id"),
        csv_file_id=expect_str(obj["csv_file_id"], context="csv_file_id"),
        csv_link=expect_str(obj["csv_link"], context="csv_link"),
        backup_folder_id=expect_str(
            obj["backup_folder_id"], context="backup_folder_id"
        ),
        archive_folder_id=expect_str(
            obj["archive_folder_id"], context="archive_folder_id"
        ),
        active_snapshot_id=_expect_opt_str(
            obj["active_snapshot_id"], context="active_snapshot_id"
        ),
        csv_sync_state=CsvSyncState(
            expect_str(obj["csv_sync_state"], context="csv_sync_state")
        ),
        last_synced_queue_hash=expect_str(
            obj["last_synced_queue_hash"], context="last_synced_queue_hash"
        ),
        stale_snapshot_reminded_for=_expect_opt_str(
            obj["stale_snapshot_reminded_for"], context="stale_snapshot_reminded_for"
        ),
        schema_version=expect_str(obj["schema_version"], context="schema_version"),
    )


def _serialize_workspace_state(state: WorkspaceState) -> str:
    envelope: dict[str, object] = {
        "settings": _encode_settings(state.settings),
        "cards": [_encode_card(c) for c in state.cards],
        "vocabulary": [_encode_reword_card(v) for v in state.vocabulary],
        "exports": [_encode_export(e) for e in state.exports],
        "history": [_encode_history_entry(h) for h in state.history],
        "review_findings": [_encode_review_finding(r) for r in state.review_findings],
        "speech_observations": [
            _encode_speech_observation(s) for s in state.speech_observations
        ],
        "ignored": [_encode_ignored(i) for i in state.ignored],
        "snapshots": [_encode_snapshot(s) for s in state.snapshots],
        "revision": state.revision,
    }
    return json_dumps(envelope, ensure_ascii=False, sort_keys=True)


def _deserialize_workspace_state(text: str) -> WorkspaceState:
    try:
        root = expect_object(parse_json(text), context="workspace_state")
        return WorkspaceState(
            settings=_decode_settings(root["settings"]),
            cards=tuple(
                _decode_card(item)
                for item in expect_array(root["cards"], context="cards")
            ),
            vocabulary=tuple(
                _decode_reword_card(item)
                for item in expect_array(root["vocabulary"], context="vocabulary")
            ),
            exports=tuple(
                _decode_export(item)
                for item in expect_array(root["exports"], context="exports")
            ),
            history=tuple(
                _decode_history_entry(item)
                for item in expect_array(root["history"], context="history")
            ),
            review_findings=tuple(
                _decode_review_finding(item)
                for item in expect_array(
                    root["review_findings"], context="review_findings"
                )
            ),
            speech_observations=tuple(
                _decode_speech_observation(item)
                for item in expect_array(
                    root["speech_observations"], context="speech_observations"
                )
            ),
            ignored=tuple(
                _decode_ignored(item)
                for item in expect_array(root["ignored"], context="ignored")
            ),
            snapshots=tuple(
                _decode_snapshot(item)
                for item in expect_array(root["snapshots"], context="snapshots")
            ),
            revision=expect_int(root["revision"], context="revision"),
        )
    except (JsonSyntaxError, KeyError, TypeError, ValueError) as exc:
        raise DatabaseRecoveryRequiredError.corrupted() from exc


def _make_csv_link(csv_file_id: str) -> str:
    return f"{_CSV_LINK_PREFIX}{csv_file_id}"


def _serialize_queue(state: WorkspaceState) -> str:
    payloads: list[CardPayload] = [
        card.current_version.payload
        for card in state.cards
        if card.state == CardQueueState.QUEUED
    ]
    return serialize_cards(payloads)


def _compute_age_days(now: datetime, captured_at: datetime) -> int:
    if (now.tzinfo is None) != (captured_at.tzinfo is None):
        now_naive = now.replace(tzinfo=None)
        cap_naive = captured_at.replace(tzinfo=None)
        return max(0, (now_naive - cap_naive).days)
    return max(0, (now - captured_at).days)


def _compute_snapshot_status(
    state: WorkspaceState, now: datetime
) -> tuple[bool, int | None, list[str]]:
    warnings: list[str] = []
    active_id = state.settings.active_snapshot_id
    if active_id is None:
        warnings.append(
            "No ReWord backup snapshot loaded; upload a snapshot to enable revision"
        )
        return True, None, warnings

    snap = next(
        (item for item in state.snapshots if item.snapshot_id == active_id), None
    )
    if snap is None:
        warnings.append(f"Active snapshot '{active_id}' is missing from state")
        return True, None, warnings

    if snap.captured_at is None:
        return False, None, warnings

    age_days = _compute_age_days(now, snap.captured_at)
    if age_days >= _STALE_SNAPSHOT_DAYS:
        warnings.append(
            f"Active snapshot is {age_days} days old; consider uploading a newer backup"
        )
    return False, age_days, warnings


def _parse_drive_file_meta(raw: JsonValue) -> _DriveFileMeta:
    obj = expect_object(raw, context="drive_file")
    owners_val = obj.get("owners")
    owner_email = ""
    if owners_val is not None:
        owners_list = expect_array(owners_val, context="owners")
        if owners_list:
            first_owner = expect_object(owners_list[0], context="owner")
            owner_email = expect_str(
                first_owner.get("emailAddress", ""), context="emailAddress"
            )
    parents_val = obj.get("parents")
    parents: tuple[str, ...] = ()
    if parents_val is not None:
        parents = tuple(
            expect_str(p, context="parent")
            for p in expect_array(parents_val, context="parents")
        )
    trashed_val = obj.get("trashed", False)
    return _DriveFileMeta(
        file_id=expect_str(obj["id"], context="id"),
        name=expect_str(obj["name"], context="name"),
        mime_type=expect_str(obj.get("mimeType", ""), context="mimeType"),
        owner=owner_email,
        parents=parents,
        trashed=_expect_bool(trashed_val, context="trashed"),
    )


def _kind_for_mime(mime_type: str) -> DriveResourceKind:
    if mime_type == _FOLDER_MIME:
        return DriveResourceKind.FOLDER
    if mime_type == _SPREADSHEET_MIME:
        return DriveResourceKind.SPREADSHEET
    if mime_type == _CSV_MIME:
        return DriveResourceKind.CSV_FILE
    return DriveResourceKind.BACKUP_FILE


def _to_drive_resource(meta: _DriveFileMeta) -> DriveResource:
    return DriveResource(
        resource_id=meta.file_id,
        name=meta.name,
        kind=_kind_for_mime(meta.mime_type),
        owner=meta.owner,
        parent_id=meta.parents[0] if meta.parents else None,
        trashed=meta.trashed,
    )


def _row_counts_for_state(state: WorkspaceState) -> dict[str, int]:
    sheet_rows = build_sheet_rows(state)
    return {name: 1 + len(sheet_rows[name]) for name in SHEET_NAMES}


def _max_row_counts(versions: Sequence[WorkspaceState]) -> dict[str, int]:
    merged: dict[str, int] = {}
    for ver in versions:
        for name, count in _row_counts_for_state(ver).items():
            merged[name] = max(merged.get(name, 0), count)
    return merged


@dataclass(frozen=True, slots=True)
class _CommitLogResult:
    """Parsed append-only commit log from Settings!E:J."""

    versions: tuple[WorkspaceState, ...]
    latest_rev: int
    winners_by_rev: dict[int, str]
    had_rows: bool


def _parse_commit_log_row(row: list[str]) -> tuple[int, int, str, int, int, str]:
    if len(row) < _COMMIT_LOG_COLS:
        raise DatabaseRecoveryRequiredError.corrupted()
    try:
        base_rev = int(row[0])
        target_rev = int(row[1])
        claim_id = row[2]
        chunk_index = int(row[3])
        chunk_count = int(row[4])
    except ValueError as exc:
        raise DatabaseRecoveryRequiredError.corrupted() from exc
    if not claim_id or base_rev < -1 or target_rev < 0 or target_rev <= base_rev:
        raise DatabaseRecoveryRequiredError.corrupted()
    if chunk_count < 1 or chunk_index < 0 or chunk_index >= chunk_count:
        raise DatabaseRecoveryRequiredError.corrupted()
    return base_rev, target_rev, claim_id, chunk_index, chunk_count, row[5]


def _collect_commit_claims(
    raw_values: Sequence[JsonValue],
) -> tuple[list[str], dict[str, tuple[int, int, int]], dict[str, dict[int, str]]]:
    claims_order: list[str] = []
    claim_meta: dict[str, tuple[int, int, int]] = {}
    claim_chunks: dict[str, dict[int, str]] = {}

    for row_val in raw_values:
        row = [
            expect_str(cell, context="log_cell")
            for cell in expect_array(row_val, context="log_row")
        ]
        if not row or all(not cell for cell in row) or row[0] == "base_rev":
            continue
        base_rev, target_rev, claim_id, chunk_idx, chunk_count, payload_chunk = (
            _parse_commit_log_row(row)
        )
        if claim_id not in claim_chunks:
            claims_order.append(claim_id)
            claim_meta[claim_id] = (base_rev, target_rev, chunk_count)
            claim_chunks[claim_id] = {}
        elif claim_meta[claim_id] != (base_rev, target_rev, chunk_count):
            raise DatabaseRecoveryRequiredError.corrupted()
        if chunk_idx in claim_chunks[claim_id]:
            raise DatabaseRecoveryRequiredError.corrupted()
        claim_chunks[claim_id][chunk_idx] = payload_chunk
    return claims_order, claim_meta, claim_chunks


def _deserialize_for_rev(payload_json: str, target_rev: int) -> WorkspaceState:
    state = _deserialize_workspace_state(payload_json)
    if state.revision != target_rev:
        return replace(state, revision=target_rev)
    return state


def _assemble_commit_log(raw_values: Sequence[JsonValue]) -> _CommitLogResult:
    claims_order, claim_meta, claim_chunks = _collect_commit_claims(raw_values)
    if not claims_order:
        return _CommitLogResult(
            versions=(), latest_rev=-1, winners_by_rev={}, had_rows=False
        )

    current_rev = -1
    versions: list[WorkspaceState] = []
    winners_by_rev: dict[int, str] = {}
    for claim_id in claims_order:
        base_rev, target_rev, chunk_count = claim_meta[claim_id]
        chunks_map = claim_chunks[claim_id]
        if len(chunks_map) != chunk_count or any(
            idx not in chunks_map for idx in range(chunk_count)
        ):
            raise DatabaseRecoveryRequiredError.corrupted()
        is_genesis = current_rev == -1 and base_rev == -1 and target_rev >= 0
        is_next = (
            current_rev >= 0
            and base_rev == current_rev
            and target_rev == current_rev + 1
        )
        if is_genesis or is_next:
            payload_json = "".join(chunks_map[idx] for idx in range(chunk_count))
            state = _deserialize_for_rev(payload_json, target_rev)
            current_rev = target_rev
            winners_by_rev[target_rev] = claim_id
            versions.append(state)

    if not versions:
        raise DatabaseRecoveryRequiredError.corrupted()
    if any(
        target_rev > current_rev or base_rev > current_rev
        for base_rev, target_rev, _ in claim_meta.values()
    ):
        raise DatabaseRecoveryRequiredError.corrupted()
    return _CommitLogResult(
        versions=tuple(versions),
        latest_rev=current_rev,
        winners_by_rev=winners_by_rev,
        had_rows=True,
    )


def _try_parse_prefix_row(
    row_val: JsonValue,
) -> tuple[int, int, str, int, int, str] | None:
    if not isinstance(row_val, list) or any(
        not isinstance(cell, str) for cell in row_val
    ):
        raise DatabaseRecoveryRequiredError.corrupted()
    row = [str(cell) for cell in row_val]
    if not row or all(not cell for cell in row) or row[0] == "base_rev":
        return None
    return _parse_commit_log_row(row)


def _assemble_prefix_claim(
    *,
    current_rev: int,
    base_rev: int,
    target_rev: int,
    chunks_map: Mapping[int, str],
    chunk_count: int,
) -> tuple[bool, int, WorkspaceState | None]:
    if any(idx not in chunks_map for idx in range(chunk_count)):
        return False, current_rev, None
    payload_json = "".join(chunks_map[idx] for idx in range(chunk_count))
    is_genesis = current_rev == -1 and base_rev == -1 and target_rev >= 0
    is_next = (
        current_rev >= 0 and base_rev == current_rev and target_rev == current_rev + 1
    )
    if is_genesis or is_next:
        try:
            state = _deserialize_for_rev(payload_json, target_rev)
        except DatabaseRecoveryRequiredError:
            return False, current_rev, None
        return True, target_rev, state
    if target_rev > current_rev or base_rev > current_rev:
        return False, current_rev, None
    return True, current_rev, None


def _collect_recoverable_prefix(
    raw_values: Sequence[JsonValue],
) -> tuple[WorkspaceState, ...]:
    current_rev = -1
    versions: list[WorkspaceState] = []
    claim_meta: dict[str, tuple[int, int, int]] = {}
    claim_chunks: dict[str, dict[int, str]] = {}

    for row_val in raw_values:
        try:
            parsed = _try_parse_prefix_row(row_val)
        except DatabaseRecoveryRequiredError:
            break
        if parsed is None:
            continue
        base_rev, target_rev, claim_id, chunk_idx, chunk_count, payload_chunk = parsed
        if claim_id not in claim_chunks:
            claim_meta[claim_id] = (base_rev, target_rev, chunk_count)
            claim_chunks[claim_id] = {}
        elif claim_meta[claim_id] != (base_rev, target_rev, chunk_count):
            break
        if chunk_idx in claim_chunks[claim_id]:
            break
        claim_chunks[claim_id][chunk_idx] = payload_chunk
        chunks_map = claim_chunks[claim_id]
        if len(chunks_map) < chunk_count:
            continue
        ok, current_rev, maybe_state = _assemble_prefix_claim(
            current_rev=current_rev,
            base_rev=base_rev,
            target_rev=target_rev,
            chunks_map=chunks_map,
            chunk_count=chunk_count,
        )
        if not ok:
            break
        if maybe_state is not None:
            versions.append(maybe_state)
    return tuple(versions)


def _parse_materialized_revision(settings_map: Mapping[str, str]) -> int | None:
    raw_mat_rev = settings_map.get("state_revision")
    if raw_mat_rev is None or not raw_mat_rev:
        return None
    try:
        return int(raw_mat_rev)
    except ValueError as exc:
        raise DatabaseRecoveryRequiredError.corrupted() from exc


def _merge_live_settings_fields(
    base: WorkspaceSettings,
    settings_map: Mapping[str, str],
    *,
    expected_materialized: WorkspaceSettings | None = None,
    apply_sync_fields: bool = True,
) -> WorkspaceSettings:
    expected = expected_materialized if expected_materialized is not None else base
    live_folder_id = settings_map.get("workspace_folder_id", "")
    if live_folder_id and live_folder_id != expected.folder_id:
        raise ResourceIntegrityError.id_swapped(_WORKSPACE_FOLDER_NAME)
    live_db_id = settings_map.get("spreadsheet_id", "")
    if live_db_id and live_db_id != expected.database_id:
        raise ResourceIntegrityError.id_swapped(_DATABASE_NAME)
    live_csv_id = settings_map.get("csv_file_id", "")
    if live_csv_id and live_csv_id != expected.csv_file_id:
        raise ResourceIntegrityError.id_swapped(_CSV_NAME)
    if not apply_sync_fields:
        return base
    try:
        csv_sync_state = (
            CsvSyncState(settings_map["csv_sync_state"])
            if "csv_sync_state" in settings_map
            else base.csv_sync_state
        )
    except ValueError as exc:
        raise DatabaseRecoveryRequiredError.corrupted() from exc
    csv_hash = settings_map.get("csv_hash", base.last_synced_queue_hash)
    return replace(base, csv_sync_state=csv_sync_state, last_synced_queue_hash=csv_hash)


def _parse_pending_entry_object(obj: Mapping[str, JsonValue]) -> PendingDisambiguation:
    raw_ids = expect_array(obj.get("export_ids", []), context="export_ids")
    export_ids = tuple(
        val for item in raw_ids if (val := expect_str(item, context="export_id"))
    )
    raw_card_ids = expect_array(
        obj.get("skipped_card_ids", []), context="skipped_card_ids"
    )
    skipped_card_ids = tuple(
        val.strip()
        for item in raw_card_ids
        if (val := expect_str(item, context="skipped_card_id")).strip()
    )
    raw_legacy_skips = expect_array(
        obj.get("skipped_expressions", []), context="skipped_expressions"
    )
    legacy_skipped_expressions = tuple(
        val.strip()
        for item in raw_legacy_skips
        if (val := expect_str(item, context="skipped_expression")).strip()
    )
    return PendingDisambiguation(
        export_ids=export_ids,
        skipped_card_ids=skipped_card_ids,
        legacy_skipped_expressions=legacy_skipped_expressions,
    )


def _parse_pending_payload_json(raw_json: str) -> PendingDisambiguation:
    if not raw_json:
        return PendingDisambiguation()
    obj = expect_object(parse_json(raw_json), context="pending_disambiguation_payload")
    return _parse_pending_entry_object(obj)


def _parse_pending_scope_entries(raw_json: str) -> dict[str, PendingDisambiguation]:
    obj = expect_object(
        parse_json(raw_json), context=_PENDING_DISAMBIGUATION_BY_SCOPE_KEY
    )
    parsed: dict[str, PendingDisambiguation] = {}
    for scope, raw_entry in obj.items():
        if isinstance(raw_entry, dict):
            entry = _parse_pending_entry_object(raw_entry)
        else:
            arr = expect_array(raw_entry, context="pending_export_ids")
            cleaned_ids = tuple(
                val for item in arr if (val := expect_str(item, context="export_id"))
            )
            entry = PendingDisambiguation(export_ids=cleaned_ids)
        if entry.export_ids:
            parsed[scope] = entry
    return parsed


def _parse_pending_disambiguation_by_scope(
    settings_map: Mapping[str, str],
) -> dict[str, PendingDisambiguation]:
    raw_json = settings_map.get(_PENDING_DISAMBIGUATION_BY_SCOPE_KEY, "")
    if raw_json:
        try:
            return _parse_pending_scope_entries(raw_json)
        except JsonSyntaxError as exc:
            raise DatabaseRecoveryRequiredError.corrupted() from exc

    legacy_raw = settings_map.get(_LEGACY_PENDING_DISAMBIGUATION_KEY, "")
    if legacy_raw:
        legacy_cleaned = tuple(part for part in legacy_raw.split("|") if part)
        if legacy_cleaned:
            return {"": PendingDisambiguation(export_ids=legacy_cleaned)}
    return {}


class _GoogleApiClient:  # ruff: ignore[too-many-public-methods]
    """Low-level Google Drive v3 and Sheets v4 JSON/media HTTP helper."""

    def __init__(self, transport: HttpTransport) -> None:
        self._transport = transport
        self._row_counts_lock = threading.RLock()
        self._sheet_row_counts: dict[str, dict[str, int]] = {}

    def record_row_counts(self, spreadsheet_id: str, counts: Mapping[str, int]) -> None:
        with self._row_counts_lock:
            existing = self._sheet_row_counts.setdefault(spreadsheet_id, {})
            for name, count in counts.items():
                existing[name] = max(existing.get(name, 0), count)

    def send_checked(
        self, request: HttpRequest, *, resource_label: str = "resource"
    ) -> HttpResponse:
        try:
            response = self._transport.send(request)
        except WorkspaceError:
            raise
        except OSError as exc:
            raise DriveUnavailableError.unavailable() from exc

        if response.status_code in _TRANSIENT_HTTP_STATUSES:
            raise DriveUnavailableError.unavailable()
        if response.status_code in {HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN}:
            raise ResourceIntegrityError.owner_changed(resource_label)
        if response.status_code == HTTPStatus.NOT_FOUND:
            raise DatabaseRecoveryRequiredError.missing()
        if response.status_code >= HTTPStatus.BAD_REQUEST:
            msg = (
                f"Google API request failed ({response.status_code}) "
                f"for {resource_label}"
            )
            raise WorkspaceError(msg)
        return response

    def send_json(
        self,
        method: str,
        url: str,
        *,
        payload: dict[str, object] | None = None,
        resource_label: str = "resource",
    ) -> dict[str, JsonValue]:
        body = (
            json_dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else b""
        )
        headers = {"Content-Type": "application/json; charset=utf-8"} if body else {}
        resp = self.send_checked(
            HttpRequest(method=method, url=url, headers=headers, body=body),
            resource_label=resource_label,
        )
        text = resp.body.decode("utf-8") if resp.body else "{}"
        return expect_object(parse_json(text), context="api_response")

    def drive_list(self, query: str) -> list[_DriveFileMeta]:
        params = urllib.parse.urlencode({
            "q": query,
            "fields": _LIST_FIELDS,
            "spaces": "drive",
            "pageSize": "100",
        })
        data = self.send_json("GET", f"{_DRIVE_FILES_URL}?{params}")
        raw_files = expect_array(data.get("files", []), context="files")
        return [_parse_drive_file_meta(item) for item in raw_files]

    def drive_get_meta(
        self, file_id: str, *, allow_not_found: bool, resource_label: str
    ) -> _DriveFileMeta | None:
        params = urllib.parse.urlencode({"fields": _FILE_FIELDS})
        url = f"{_DRIVE_FILES_URL}/{urllib.parse.quote(file_id, safe='')}?{params}"
        req = HttpRequest(method="GET", url=url)
        try:
            resp = self._transport.send(req)
        except WorkspaceError:
            raise
        except OSError as exc:
            raise DriveUnavailableError.unavailable() from exc
        if resp.status_code in _TRANSIENT_HTTP_STATUSES:
            raise DriveUnavailableError.unavailable()
        if resp.status_code in {HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN}:
            raise ResourceIntegrityError.owner_changed(resource_label)
        if resp.status_code == HTTPStatus.NOT_FOUND:
            if allow_not_found:
                return None
            raise DatabaseRecoveryRequiredError.missing()
        if resp.status_code >= HTTPStatus.BAD_REQUEST:
            msg = f"Drive metadata lookup failed ({resp.status_code})"
            raise WorkspaceError(msg)
        return _parse_drive_file_meta(parse_json(resp.body.decode("utf-8")))

    def drive_create_metadata(
        self, *, name: str, mime_type: str, parents: tuple[str, ...]
    ) -> _DriveFileMeta:
        params = urllib.parse.urlencode({"fields": _FILE_FIELDS})
        payload: dict[str, object] = {"name": name, "mimeType": mime_type}
        if parents:
            payload["parents"] = list(parents)
        raw = self.send_json(
            "POST", f"{_DRIVE_FILES_URL}?{params}", payload=payload, resource_label=name
        )
        return _parse_drive_file_meta(raw)

    def drive_patch_metadata(
        self, file_id: str, payload: dict[str, object], *, resource_label: str
    ) -> _DriveFileMeta:
        params = urllib.parse.urlencode({"fields": _FILE_FIELDS})
        url = f"{_DRIVE_FILES_URL}/{urllib.parse.quote(file_id, safe='')}?{params}"
        raw = self.send_json(
            "PATCH", url, payload=payload, resource_label=resource_label
        )
        return _parse_drive_file_meta(raw)

    def drive_upload_multipart(
        self, *, name: str, mime_type: str, parent_id: str, content: bytes
    ) -> _DriveFileMeta:
        boundary = f"reword_{uuid4().hex}"
        meta_payload: dict[str, object] = {
            "name": name,
            "mimeType": mime_type,
            "parents": [parent_id],
        }
        meta_bytes = json_dumps(meta_payload).encode("utf-8")
        body = (
            (
                f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n"
            ).encode()
            + meta_bytes
            + (f"\r\n--{boundary}\r\nContent-Type: {mime_type}\r\n\r\n").encode()
            + content
            + f"\r\n--{boundary}--\r\n".encode()
        )
        params = urllib.parse.urlencode({
            "uploadType": "multipart",
            "fields": _FILE_FIELDS,
        })
        resp = self.send_checked(
            HttpRequest(
                method="POST",
                url=f"{_DRIVE_UPLOAD_URL}?{params}",
                headers={"Content-Type": f"multipart/related; boundary={boundary}"},
                body=body,
            ),
            resource_label=name,
        )
        return _parse_drive_file_meta(parse_json(resp.body.decode("utf-8")))

    def drive_upload_media(
        self, file_id: str, *, mime_type: str, content: bytes, resource_label: str
    ) -> _DriveFileMeta:
        params = urllib.parse.urlencode({"uploadType": "media", "fields": _FILE_FIELDS})
        url = f"{_DRIVE_UPLOAD_URL}/{urllib.parse.quote(file_id, safe='')}?{params}"
        resp = self.send_checked(
            HttpRequest(
                method="PATCH",
                url=url,
                headers={"Content-Type": mime_type},
                body=content,
            ),
            resource_label=resource_label,
        )
        return _parse_drive_file_meta(parse_json(resp.body.decode("utf-8")))

    def drive_download_media(self, file_id: str, *, resource_label: str) -> bytes:
        url = f"{_DRIVE_FILES_URL}/{urllib.parse.quote(file_id, safe='')}?alt=media"
        resp = self.send_checked(
            HttpRequest(method="GET", url=url), resource_label=resource_label
        )
        return resp.body

    def sheets_ensure_tabs(self, spreadsheet_id: str) -> None:
        encoded_id = urllib.parse.quote(spreadsheet_id, safe="")
        params = urllib.parse.urlencode({
            "fields": "spreadsheetId,properties.title,sheets.properties"
        })
        meta = self.send_json(
            "GET",
            f"{_SHEETS_BASE_URL}/{encoded_id}?{params}",
            resource_label=_DATABASE_NAME,
        )
        existing_titles: set[str] = set()
        for raw_sheet in expect_array(meta.get("sheets", []), context="sheets"):
            sheet_obj = expect_object(raw_sheet, context="sheet")
            props = expect_object(sheet_obj.get("properties", {}), context="properties")
            title = props.get("title")
            if isinstance(title, str):
                existing_titles.add(title)

        missing = [name for name in SHEET_NAMES if name not in existing_titles]
        if not missing:
            return
        requests = [{"addSheet": {"properties": {"title": name}}} for name in missing]
        self.send_json(
            "POST",
            f"{_SHEETS_BASE_URL}/{encoded_id}:batchUpdate",
            payload={"requests": requests},
            resource_label=_DATABASE_NAME,
        )

    def sheets_read_settings(self, spreadsheet_id: str) -> dict[str, str]:
        encoded_id = urllib.parse.quote(spreadsheet_id, safe="")
        range_path = urllib.parse.quote("Settings!A:C", safe="")
        data = self.send_json(
            "GET",
            f"{_SHEETS_BASE_URL}/{encoded_id}/values/{range_path}",
            resource_label=_DATABASE_NAME,
        )
        raw_values = expect_array(data.get("values", []), context="values")
        settings: dict[str, str] = {}
        for row_val in raw_values:
            row = expect_array(row_val, context="settings_row")
            if len(row) < _MIN_SETTINGS_ROW_LEN:
                continue
            key = expect_str(row[0], context="setting_key")
            val = expect_str(row[1], context="setting_value")
            if (key == "setting_key" and val == "setting_value") or not key:
                continue
            settings[key] = val
        self.record_row_counts(spreadsheet_id, {"Settings": len(raw_values)})
        return settings

    def sheets_read_commit_log_raw(self, spreadsheet_id: str) -> list[JsonValue]:
        encoded_id = urllib.parse.quote(spreadsheet_id, safe="")
        range_path = urllib.parse.quote(_COMMIT_LOG_RANGE, safe="")
        data = self.send_json(
            "GET",
            f"{_SHEETS_BASE_URL}/{encoded_id}/values/{range_path}",
            resource_label=_DATABASE_NAME,
        )
        return expect_array(data.get("values", []), context="values")

    def sheets_read_commit_log(self, spreadsheet_id: str) -> _CommitLogResult:
        return _assemble_commit_log(self.sheets_read_commit_log_raw(spreadsheet_id))

    def sheets_read_sheet_row_counts(self, spreadsheet_id: str) -> dict[str, int]:
        encoded_id = urllib.parse.quote(spreadsheet_id, safe="")
        counts: dict[str, int] = {}
        for name in SHEET_NAMES:
            range_path = urllib.parse.quote(f"{name}!A:A", safe="")
            data = self.send_json(
                "GET",
                f"{_SHEETS_BASE_URL}/{encoded_id}/values/{range_path}",
                resource_label=_DATABASE_NAME,
            )
            counts[name] = len(expect_array(data.get("values", []), context="values"))
        self.record_row_counts(spreadsheet_id, counts)
        return counts

    @staticmethod
    def _build_commit_log_rows(
        commits: Sequence[tuple[int, int, str, WorkspaceState]],
    ) -> list[list[str]]:
        rows: list[list[str]] = []
        for base_rev, target_rev, claim_id, state in commits:
            serialized = _serialize_workspace_state(state)
            chunks = (
                [
                    serialized[idx : idx + _STATE_CHUNK_LIMIT]
                    for idx in range(0, len(serialized), _STATE_CHUNK_LIMIT)
                ]
                if serialized
                else [""]
            )
            chunk_count = len(chunks)
            rows.extend(
                [
                    str(base_rev),
                    str(target_rev),
                    claim_id,
                    str(idx),
                    str(chunk_count),
                    chunk,
                ]
                for idx, chunk in enumerate(chunks)
            )
        return rows

    def sheets_append_commits(
        self,
        spreadsheet_id: str,
        commits: Sequence[tuple[int, int, str, WorkspaceState]],
    ) -> None:
        encoded_id = urllib.parse.quote(spreadsheet_id, safe="")
        range_path = urllib.parse.quote(_COMMIT_LOG_RANGE, safe="")
        rows = self._build_commit_log_rows(commits)
        params = urllib.parse.urlencode({
            "valueInputOption": "RAW",
            "insertDataOption": "INSERT_ROWS",
        })
        payload: dict[str, object] = {"majorDimension": "ROWS", "values": rows}
        self.send_json(
            "POST",
            f"{_SHEETS_BASE_URL}/{encoded_id}/values/{range_path}:append?{params}",
            payload=payload,
            resource_label=_DATABASE_NAME,
        )

    def sheets_append_pending_disambiguation(
        self, spreadsheet_id: str, *, chat_scope: str, context: PendingDisambiguation
    ) -> None:
        encoded_id = urllib.parse.quote(spreadsheet_id, safe="")
        range_path = urllib.parse.quote(_PENDING_LOG_RANGE, safe="")
        pending_payload: dict[str, list[str]] = {
            "export_ids": list(context.export_ids),
            "skipped_card_ids": list(context.skipped_card_ids),
        }
        serialized = (
            json_dumps(pending_payload, ensure_ascii=False, separators=(",", ":"))
            if context.export_ids
            else ""
        )
        params = urllib.parse.urlencode({
            "valueInputOption": "RAW",
            "insertDataOption": "INSERT_ROWS",
        })
        payload: dict[str, object] = {
            "majorDimension": "ROWS",
            "values": [[chat_scope, serialized, f"pend-{uuid4().hex[:12]}"]],
        }
        self.send_json(
            "POST",
            f"{_SHEETS_BASE_URL}/{encoded_id}/values/{range_path}:append?{params}",
            payload=payload,
            resource_label=_DATABASE_NAME,
        )

    def sheets_read_pending_disambiguation_log(
        self, spreadsheet_id: str
    ) -> dict[str, PendingDisambiguation]:
        encoded_id = urllib.parse.quote(spreadsheet_id, safe="")
        range_path = urllib.parse.quote(_PENDING_LOG_RANGE, safe="")
        data = self.send_json(
            "GET",
            f"{_SHEETS_BASE_URL}/{encoded_id}/values/{range_path}",
            resource_label=_DATABASE_NAME,
        )
        raw_values = expect_array(data.get("values", []), context="values")
        latest_by_scope: dict[str, PendingDisambiguation] = {}
        for raw_row in raw_values:
            row = expect_array(raw_row, context="pending_log_row")
            if not row:
                continue
            scope = expect_str(row[0], context="chat_scope")
            raw_payload = (
                expect_str(row[1], context="pending_payload")
                if len(row) >= _PENDING_LOG_MIN_COLS
                else ""
            )
            if not scope and not raw_payload and len(row) < _PENDING_LOG_MIN_COLS:
                continue
            try:
                latest_by_scope[scope] = _parse_pending_payload_json(raw_payload)
            except JsonSyntaxError as exc:
                raise DatabaseRecoveryRequiredError.corrupted() from exc
        return latest_by_scope

    @staticmethod
    def _build_sheet_value_range(
        name: str,
        rows_data: Sequence[Mapping[str, str]],
        merged_prev: Mapping[str, int],
    ) -> tuple[dict[str, object], int]:
        columns = _SHEET_COLUMNS[name]
        values: list[list[str]] = [list(columns)]
        values.extend([row[col] for col in columns] for row in rows_data)
        actual_rows = len(values)
        prev_rows = merged_prev.get(name, 0)
        if prev_rows > actual_rows:
            empty_row = [""] * len(columns)
            values.extend(list(empty_row) for _ in range(prev_rows - actual_rows))
        target_range = (
            f"Settings!A1:C{len(values)}" if name == "Settings" else f"{name}!A1"
        )
        return (
            {"range": target_range, "majorDimension": "ROWS", "values": values},
            actual_rows,
        )

    def _merged_prev_counts(
        self, spreadsheet_id: str, previous_row_counts: Mapping[str, int] | None
    ) -> dict[str, int]:
        with self._row_counts_lock:
            merged_prev: dict[str, int] = dict(
                self._sheet_row_counts.get(spreadsheet_id, {})
            )
        if previous_row_counts is not None:
            for name, count in previous_row_counts.items():
                merged_prev[name] = max(merged_prev.get(name, 0), count)
        return merged_prev

    def _settings_rows_with_pending(
        self, spreadsheet_id: str, base_settings_rows: Sequence[dict[str, str]]
    ) -> list[dict[str, str]]:
        existing = self.sheets_read_settings(spreadsheet_id)
        rows = list(base_settings_rows)
        updated_at = rows[0]["updated_at"] if rows else ""
        by_scope_raw = existing.get(_PENDING_DISAMBIGUATION_BY_SCOPE_KEY, "")
        if by_scope_raw:
            rows.append({
                "setting_key": _PENDING_DISAMBIGUATION_BY_SCOPE_KEY,
                "setting_value": by_scope_raw,
                "updated_at": updated_at,
            })
        elif legacy_raw := existing.get(_LEGACY_PENDING_DISAMBIGUATION_KEY, ""):
            rows.append({
                "setting_key": _LEGACY_PENDING_DISAMBIGUATION_KEY,
                "setting_value": legacy_raw,
                "updated_at": updated_at,
            })
        return rows

    def _build_materialize_value_ranges(
        self,
        spreadsheet_id: str,
        state: WorkspaceState,
        *,
        previous_row_counts: Mapping[str, int] | None,
    ) -> tuple[list[dict[str, object]], dict[str, int]]:
        sheet_rows = build_sheet_rows(state)
        sheet_rows["Settings"] = self._settings_rows_with_pending(
            spreadsheet_id, sheet_rows["Settings"]
        )
        merged_prev = self._merged_prev_counts(spreadsheet_id, previous_row_counts)
        value_ranges: list[dict[str, object]] = []
        new_row_counts: dict[str, int] = {}
        for name in SHEET_NAMES:
            vr, actual_rows = self._build_sheet_value_range(
                name, sheet_rows[name], merged_prev
            )
            value_ranges.append(vr)
            new_row_counts[name] = actual_rows
        return value_ranges, new_row_counts

    def sheets_materialize_state(
        self,
        spreadsheet_id: str,
        state: WorkspaceState,
        *,
        previous_row_counts: Mapping[str, int] | None = None,
    ) -> None:
        encoded_id = urllib.parse.quote(spreadsheet_id, safe="")
        value_ranges, new_row_counts = self._build_materialize_value_ranges(
            spreadsheet_id, state, previous_row_counts=previous_row_counts
        )
        payload: dict[str, object] = {"valueInputOption": "RAW", "data": value_ranges}
        self.send_json(
            "POST",
            f"{_SHEETS_BASE_URL}/{encoded_id}/values:batchUpdate",
            payload=payload,
            resource_label=_DATABASE_NAME,
        )
        with self._row_counts_lock:
            self._sheet_row_counts[spreadsheet_id] = new_row_counts

    def sheets_repair_commit_log_and_materialize(
        self,
        spreadsheet_id: str,
        *,
        claim_id: str,
        state: WorkspaceState,
        existing_log_rows: int,
        previous_row_counts: Mapping[str, int] | None,
    ) -> None:
        encoded_id = urllib.parse.quote(spreadsheet_id, safe="")
        value_ranges, new_row_counts = self._build_materialize_value_ranges(
            spreadsheet_id, state, previous_row_counts=previous_row_counts
        )
        log_rows = self._build_commit_log_rows([(-1, state.revision, claim_id, state)])
        if existing_log_rows > len(log_rows):
            blank = [""] * _COMMIT_LOG_COLS
            log_rows.extend(
                list(blank) for _ in range(existing_log_rows - len(log_rows))
            )
        log_vr: dict[str, object] = {
            "range": f"Settings!E1:J{len(log_rows)}",
            "majorDimension": "ROWS",
            "values": log_rows,
        }
        value_ranges.append(log_vr)
        payload: dict[str, object] = {"valueInputOption": "RAW", "data": value_ranges}
        self.send_json(
            "POST",
            f"{_SHEETS_BASE_URL}/{encoded_id}/values:batchUpdate",
            payload=payload,
            resource_label=_DATABASE_NAME,
        )
        with self._row_counts_lock:
            self._sheet_row_counts[spreadsheet_id] = new_row_counts

    def sheets_write_settings_rows(
        self, spreadsheet_id: str, state: WorkspaceState
    ) -> None:
        encoded_id = urllib.parse.quote(spreadsheet_id, safe="")
        sheet_rows = build_sheet_rows(state)
        settings_rows = self._settings_rows_with_pending(
            spreadsheet_id, sheet_rows["Settings"]
        )
        merged_prev = self._merged_prev_counts(spreadsheet_id, None)
        vr, actual_rows = self._build_sheet_value_range(
            "Settings", settings_rows, merged_prev
        )
        payload: dict[str, object] = {"valueInputOption": "RAW", "data": [vr]}
        self.send_json(
            "POST",
            f"{_SHEETS_BASE_URL}/{encoded_id}/values:batchUpdate",
            payload=payload,
            resource_label=_DATABASE_NAME,
        )
        with self._row_counts_lock:
            existing = self._sheet_row_counts.setdefault(spreadsheet_id, {})
            existing["Settings"] = actual_rows


def _extract_serialized_state(settings_map: Mapping[str, str]) -> str | None:
    direct = settings_map.get("state_snapshot_json")
    if direct is not None:
        return direct
    chunk_count_raw = settings_map.get("state_snapshot_json_chunks")
    if chunk_count_raw is None:
        return None
    try:
        chunk_count = int(chunk_count_raw)
    except ValueError as exc:
        raise DatabaseRecoveryRequiredError.corrupted() from exc
    parts: list[str] = []
    for idx in range(chunk_count):
        chunk = settings_map.get(f"state_snapshot_json_{idx}")
        if chunk is None:
            raise DatabaseRecoveryRequiredError.corrupted()
        parts.append(chunk)
    return "".join(parts)


class GoogleDriveSheetsBackend:  # ruff: ignore[too-many-public-methods]
    """Real stdlib Google Drive API v3 + Google Sheets API v4 backend."""

    def __init__(
        self,
        transport: HttpTransport | None = None,
        *,
        settings: WorkspaceSettings | None = None,
        before_commit_hook: Callable[[WorkspaceState], None] | None = None,
    ) -> None:
        self.faults = DriveFaultConfig()
        self._lock = threading.RLock()
        self.before_commit_hook: Callable[[WorkspaceState], None] | None = (
            before_commit_hook
        )
        self._transport: HttpTransport = transport or UrllibHttpTransport()
        self._api = _GoogleApiClient(self._transport)
        self._settings: WorkspaceSettings | None = settings
        self._root_parents: tuple[str, ...] | None = None
        self._ignored_ambiguous_folder_ids: set[str] = set()
        self._version_history: list[WorkspaceState] = []
        self._pending_delayed_csv: tuple[str, int] | None = None

    def set_before_commit_hook(
        self, hook: Callable[[WorkspaceState], None] | None
    ) -> None:
        self.before_commit_hook = hook

    def _require_available(self) -> None:
        if self.faults.drive_unavailable:
            raise DriveUnavailableError.unavailable()

    def _require_settings(self) -> WorkspaceSettings:
        if self._settings is None:
            raise DatabaseRecoveryRequiredError.uninitialized()
        return self._settings

    def _check_root_folder_id_swap(self, expected_folder_id: str) -> None:
        root_query = (
            f"name = '{_WORKSPACE_FOLDER_NAME}' and mimeType = '{_FOLDER_MIME}' "
            "and 'root' in parents and trashed = false"
        )
        for candidate in self._api.drive_list(root_query):
            if (
                candidate.file_id != expected_folder_id
                and candidate.file_id not in self._ignored_ambiguous_folder_ids
            ):
                raise ResourceIntegrityError.id_swapped(_WORKSPACE_FOLDER_NAME)

    def _verify_child_meta(
        self,
        *,
        resource_id: str,
        name: str,
        settings: WorkspaceSettings,
        children_by_name: Mapping[str, Sequence[_DriveFileMeta]],
        allow_missing: bool,
    ) -> _DriveFileMeta | None:
        for sibling in children_by_name.get(name, ()):
            if sibling.file_id != resource_id:
                raise ResourceIntegrityError.id_swapped(name)
        meta = self._api.drive_get_meta(
            resource_id, allow_not_found=True, resource_label=name
        )
        if meta is None or meta.trashed:
            if allow_missing:
                return None
            raise DatabaseRecoveryRequiredError.missing()
        if meta.owner != settings.folder_owner:
            raise ResourceIntegrityError.owner_changed(name)
        if settings.folder_id not in meta.parents:
            raise ResourceIntegrityError.moved_outside_workspace(name)
        return meta

    def _verify_non_csv_guards_unlocked(
        self, settings: WorkspaceSettings
    ) -> tuple[dict[str, list[_DriveFileMeta]], _DriveFileMeta | None]:
        self._check_root_folder_id_swap(settings.folder_id)
        folder = self._api.drive_get_meta(
            settings.folder_id,
            allow_not_found=True,
            resource_label=_WORKSPACE_FOLDER_NAME,
        )
        if folder is None or folder.trashed:
            raise DatabaseRecoveryRequiredError.missing()
        if folder.owner != settings.folder_owner:
            raise ResourceIntegrityError.owner_changed(_WORKSPACE_FOLDER_NAME)
        if self._root_parents is not None and folder.parents != self._root_parents:
            raise ResourceIntegrityError.moved_outside_workspace(_WORKSPACE_FOLDER_NAME)

        if self.faults.database_corrupted:
            raise DatabaseRecoveryRequiredError.corrupted()

        children = self._api.drive_list(
            f"'{settings.folder_id}' in parents and trashed = false"
        )
        by_name: dict[str, list[_DriveFileMeta]] = {}
        for child in children:
            by_name.setdefault(child.name, []).append(child)

        self._verify_child_meta(
            resource_id=settings.database_id,
            name=_DATABASE_NAME,
            settings=settings,
            children_by_name=by_name,
            allow_missing=False,
        )
        self._verify_child_meta(
            resource_id=settings.backup_folder_id,
            name=_BACKUP_FOLDER_NAME,
            settings=settings,
            children_by_name=by_name,
            allow_missing=True,
        )
        self._verify_child_meta(
            resource_id=settings.archive_folder_id,
            name=_ARCHIVE_FOLDER_NAME,
            settings=settings,
            children_by_name=by_name,
            allow_missing=True,
        )
        csv_meta = self._api.drive_get_meta(
            settings.csv_file_id, allow_not_found=True, resource_label=_CSV_NAME
        )
        return by_name, csv_meta

    def _sync_settings_csv_from_log_if_needed(
        self,
        settings: WorkspaceSettings,
        by_name: Mapping[str, Sequence[_DriveFileMeta]],
    ) -> WorkspaceSettings:
        csv_siblings = by_name.get(_CSV_NAME, ())
        if csv_siblings and all(
            c.file_id == settings.csv_file_id for c in csv_siblings
        ):
            return settings
        log, _ = self._read_remote_log_and_settings(settings.database_id)
        if log is not None and log.versions:
            tip_settings = log.versions[-1].settings
            if (
                tip_settings.folder_id == settings.folder_id
                and tip_settings.database_id == settings.database_id
                and tip_settings.csv_file_id != settings.csv_file_id
            ):
                self._settings = tip_settings
                return tip_settings
        return settings

    def verify_resource_guards(self) -> None:
        with self._lock:
            self._require_available()
            settings = self._require_settings()
            by_name, _ = self._verify_non_csv_guards_unlocked(settings)
            active_settings = self._sync_settings_csv_from_log_if_needed(
                settings, by_name
            )
            self._verify_child_meta(
                resource_id=active_settings.csv_file_id,
                name=_CSV_NAME,
                settings=active_settings,
                children_by_name=by_name,
                allow_missing=True,
            )

    def _find_existing_root_folder(
        self, *, owner: str | None, preferred_folder_id: str | None
    ) -> _DriveFileMeta | None:
        query = (
            f"name = '{_WORKSPACE_FOLDER_NAME}' and mimeType = '{_FOLDER_MIME}' "
            "and 'root' in parents and trashed = false"
        )
        if preferred_folder_id is not None:
            meta = self._api.drive_get_meta(
                preferred_folder_id,
                allow_not_found=True,
                resource_label=_WORKSPACE_FOLDER_NAME,
            )
            if meta is None or meta.trashed or meta.mime_type != _FOLDER_MIME:
                raise ResourceIntegrityError.invalid_preferred_folder()
            if owner is not None and meta.owner != owner:
                raise ResourceIntegrityError.owner_changed(_WORKSPACE_FOLDER_NAME)
            self._ignored_ambiguous_folder_ids = {
                c.file_id
                for c in self._api.drive_list(query)
                if c.file_id != preferred_folder_id
            }
            return meta

        candidates = self._api.drive_list(query)
        if len(candidates) > 1:
            raise AmbiguousWorkspaceError.multiple_folders()
        if len(candidates) == 1:
            folder = candidates[0]
            if owner is not None and folder.owner != owner:
                raise ResourceIntegrityError.owner_changed(_WORKSPACE_FOLDER_NAME)
            return folder
        return None

    def _resolve_root_folder(
        self, *, owner: str, preferred_folder_id: str | None
    ) -> tuple[_DriveFileMeta, bool]:
        existing = self._find_existing_root_folder(
            owner=owner, preferred_folder_id=preferred_folder_id
        )
        if existing is not None:
            return existing, False

        created = self._api.drive_create_metadata(
            name=_WORKSPACE_FOLDER_NAME, mime_type=_FOLDER_MIME, parents=()
        )
        return created, True

    @staticmethod
    def _find_settings_for_revision(
        versions: Sequence[WorkspaceState], target_rev: int | None
    ) -> WorkspaceSettings | None:
        if target_rev is None:
            return None
        return next(
            (ver.settings for ver in versions if ver.revision == target_rev), None
        )

    def _read_remote_log_and_settings(
        self, spreadsheet_id: str
    ) -> tuple[_CommitLogResult | None, dict[str, str]]:
        # Always read Settings!A:C before Settings!E:J: every writer appends
        # E:J prior to materializing A:C, so log.latest_rev >= mat_rev holds
        # under all concurrent interleavings unless E:J was genuinely truncated.
        settings_map = self._api.sheets_read_settings(spreadsheet_id)
        log = self._api.sheets_read_commit_log(spreadsheet_id)
        if log.versions:
            if (
                "workspace_folder_id" not in settings_map
                or "csv_sync_state" not in settings_map
            ):
                raise DatabaseRecoveryRequiredError.corrupted()
            mat_rev = _parse_materialized_revision(settings_map)
            if mat_rev is not None and mat_rev > log.latest_rev:
                raise DatabaseRecoveryRequiredError.corrupted()
            tip = log.versions[-1]
            expected_mat = (
                self._find_settings_for_revision(log.versions, mat_rev)
                if mat_rev is not None and mat_rev < log.latest_rev
                else None
            )
            merged = replace(
                tip,
                settings=_merge_live_settings_fields(
                    tip.settings,
                    settings_map,
                    expected_materialized=expected_mat,
                    apply_sync_fields=(mat_rev is None or mat_rev == log.latest_rev),
                ),
            )
            versions = (*log.versions[:-1], merged)
            self._api.record_row_counts(spreadsheet_id, _max_row_counts(versions))
            return (
                _CommitLogResult(
                    versions=versions,
                    latest_rev=log.latest_rev,
                    winners_by_rev=log.winners_by_rev,
                    had_rows=log.had_rows,
                ),
                settings_map,
            )

        serialized = _extract_serialized_state(settings_map)
        if serialized is not None:
            legacy = _deserialize_workspace_state(serialized)
            mat_rev = _parse_materialized_revision(settings_map)
            if mat_rev is not None:
                if mat_rev < legacy.revision:
                    raise DatabaseRecoveryRequiredError.corrupted()
                if mat_rev > legacy.revision:
                    legacy = replace(legacy, revision=mat_rev)
            legacy = replace(
                legacy,
                settings=_merge_live_settings_fields(legacy.settings, settings_map),
            )
            self._api.record_row_counts(spreadsheet_id, _row_counts_for_state(legacy))
            return (
                _CommitLogResult(
                    versions=(legacy,),
                    latest_rev=legacy.revision,
                    winners_by_rev={},
                    had_rows=False,
                ),
                settings_map,
            )
        return None, settings_map

    def _validate_discovered_database(
        self, db_meta: _DriveFileMeta, state: WorkspaceState, *, folder_id: str
    ) -> None:
        if state.settings.database_id != db_meta.file_id:
            raise ResourceIntegrityError.id_swapped(_DATABASE_NAME)
        if self._settings is not None and self._settings.database_id != db_meta.file_id:
            raise ResourceIntegrityError.id_swapped(_DATABASE_NAME)
        if state.settings.folder_id != folder_id:
            raise ResourceIntegrityError.id_swapped(_DATABASE_NAME)
        if state.settings.folder_owner != db_meta.owner:
            raise ResourceIntegrityError.owner_changed(_DATABASE_NAME)

    def _discover_named_database(
        self, *, named: Sequence[_DriveFileMeta], folder_id: str, owner: str | None
    ) -> tuple[_DriveFileMeta, WorkspaceState]:
        if len(named) > 1:
            raise AmbiguousWorkspaceError.multiple_resources(_DATABASE_NAME)
        db_meta = named[0]
        if owner is not None and db_meta.owner != owner:
            raise ResourceIntegrityError.owner_changed(_DATABASE_NAME)
        log, _ = self._read_remote_log_and_settings(db_meta.file_id)
        if log is None or not log.versions:
            raise DatabaseRecoveryRequiredError.corrupted()
        state = log.versions[-1]
        self._validate_discovered_database(db_meta, state, folder_id=folder_id)
        return db_meta, state

    def _read_matching_renamed_database(
        self, candidate: _DriveFileMeta, *, folder_id: str, owner: str | None
    ) -> tuple[_DriveFileMeta, WorkspaceState] | None:
        try:
            settings_map = self._api.sheets_read_settings(candidate.file_id)
        except (
            DriveUnavailableError,
            ResourceIntegrityError,
            DatabaseRecoveryRequiredError,
        ):
            raise
        except WorkspaceError:
            return None
        if settings_map.get("workspace_folder_id") != folder_id:
            return None
        if owner is not None and candidate.owner != owner:
            raise ResourceIntegrityError.owner_changed(_DATABASE_NAME)
        log, _ = self._read_remote_log_and_settings(candidate.file_id)
        if log is None or not log.versions:
            raise DatabaseRecoveryRequiredError.corrupted()
        state = log.versions[-1]
        self._validate_discovered_database(candidate, state, folder_id=folder_id)
        return candidate, state

    def _discover_database_spreadsheet(
        self, *, folder_id: str, owner: str | None, children: Sequence[_DriveFileMeta]
    ) -> tuple[_DriveFileMeta, WorkspaceState] | None:
        spreadsheets = [
            item
            for item in children
            if not item.trashed and item.mime_type == _SPREADSHEET_MIME
        ]
        if not spreadsheets:
            return None

        named = [item for item in spreadsheets if item.name == _DATABASE_NAME]
        if named:
            return self._discover_named_database(
                named=named, folder_id=folder_id, owner=owner
            )

        matches = [
            found
            for candidate in spreadsheets
            if (
                found := self._read_matching_renamed_database(
                    candidate, folder_id=folder_id, owner=owner
                )
            )
            is not None
        ]
        if len(matches) > 1:
            raise AmbiguousWorkspaceError.multiple_resources(_DATABASE_NAME)
        return matches[0] if matches else None

    def _connect_existing_unlocked(
        self, *, owner: str | None, preferred_folder_id: str | None
    ) -> WorkspaceState | None:
        self._require_available()
        if self.faults.database_corrupted:
            raise DatabaseRecoveryRequiredError.corrupted()

        folder = self._find_existing_root_folder(
            owner=owner, preferred_folder_id=preferred_folder_id
        )
        if folder is None:
            return None

        children = self._api.drive_list(
            f"'{folder.file_id}' in parents and trashed = false"
        )
        discovered = self._discover_database_spreadsheet(
            folder_id=folder.file_id, owner=owner, children=children
        )
        if discovered is None:
            return None
        _, loaded = discovered

        self._root_parents = folder.parents
        self._settings = loaded.settings
        self.verify_resource_guards()
        return loaded

    def connect_existing(
        self, *, owner: str = "user@example.com", preferred_folder_id: str | None = None
    ) -> WorkspaceState | None:
        """Discover an existing workspace in read-only mode without creating files.

        Returns:
            Loaded workspace state when found, or None when no workspace exists yet.

        """
        with self._lock:
            return self._connect_existing_unlocked(
                owner=owner, preferred_folder_id=preferred_folder_id
            )

    def _resolve_or_create_child(
        self,
        *,
        folder_id: str,
        name: str,
        mime_type: str,
        owner: str,
        children: Sequence[_DriveFileMeta],
    ) -> tuple[_DriveFileMeta, bool]:
        matches = [
            item
            for item in children
            if not item.trashed and item.name == name and item.mime_type == mime_type
        ]
        if len(matches) > 1:
            raise AmbiguousWorkspaceError.multiple_resources(name)
        if len(matches) == 1:
            child = matches[0]
            if child.owner != owner:
                raise ResourceIntegrityError.owner_changed(name)
            return child, False

        if mime_type == _CSV_MIME:
            created = self._api.drive_upload_multipart(
                name=name, mime_type=mime_type, parent_id=folder_id, content=b""
            )
        else:
            created = self._api.drive_create_metadata(
                name=name, mime_type=mime_type, parents=(folder_id,)
            )
        return created, True

    def _heal_materialized_sheets_if_needed(
        self,
        spreadsheet_id: str,
        log: _CommitLogResult,
        settings_map: Mapping[str, str],
    ) -> None:
        if not log.had_rows or not log.versions:
            return
        mat_rev = _parse_materialized_revision(settings_map)
        materialized_rev = mat_rev if mat_rev is not None else -1
        if log.latest_rev > materialized_rev:
            self._api.sheets_materialize_state(
                spreadsheet_id,
                log.versions[-1],
                previous_row_counts=_max_row_counts(log.versions),
            )

    def _ensure_commit_log_migrated_unlocked(
        self, spreadsheet_id: str
    ) -> _CommitLogResult:
        log, _ = self._read_remote_log_and_settings(spreadsheet_id)
        if log is None or not log.versions:
            raise DatabaseRecoveryRequiredError.corrupted()
        if not log.had_rows:
            legacy = log.versions[-1]
            seed_id = f"seed-{uuid4().hex[:12]}"
            self._api.sheets_append_commits(
                spreadsheet_id, [(-1, legacy.revision, seed_id, legacy)]
            )
            migrated = self._api.sheets_read_commit_log(spreadsheet_id)
            if not migrated.versions or not migrated.had_rows:
                raise DatabaseRecoveryRequiredError.corrupted()
            return migrated
        return log

    def _load_state_unlocked(self, *, heal: bool = False) -> WorkspaceState:
        settings = self._require_settings()
        log, settings_map = self._read_remote_log_and_settings(settings.database_id)
        if log is None or not log.versions:
            raise DatabaseRecoveryRequiredError.corrupted()
        if heal:
            self._heal_materialized_sheets_if_needed(
                settings.database_id, log, settings_map
            )
        tip = log.versions[-1]
        self._settings = tip.settings
        return tip

    def _persist_csv_sync_in_place(
        self,
        *,
        expected_revision: int,
        expected_csv_file_id: str,
        csv_sync_state: CsvSyncState,
        last_synced_queue_hash: str | None = None,
    ) -> WorkspaceState | None:
        database_id = self._require_settings().database_id
        self._ensure_commit_log_migrated_unlocked(database_id)
        current = self._load_state_unlocked(heal=True)
        if (
            current.revision != expected_revision
            or current.settings.csv_file_id != expected_csv_file_id
        ):
            return None
        updated_settings = replace(
            current.settings,
            csv_sync_state=csv_sync_state,
            last_synced_queue_hash=(
                last_synced_queue_hash
                if last_synced_queue_hash is not None
                else current.settings.last_synced_queue_hash
            ),
        )
        updated = replace(current, settings=updated_settings)
        self._api.sheets_write_settings_rows(database_id, updated)
        post_log, post_settings_map = self._read_remote_log_and_settings(database_id)
        if post_log is not None and post_log.versions:
            post_tip = post_log.versions[-1]
            if (
                post_tip.revision != expected_revision
                or post_tip.settings.csv_file_id != expected_csv_file_id
            ):
                self._heal_materialized_sheets_if_needed(
                    database_id, post_log, post_settings_map
                )
                self._settings = post_tip.settings
                self._version_history = list(post_log.versions)
                return None
        self._settings = updated_settings
        if self._version_history:
            self._version_history[-1] = updated
        else:
            self._version_history.append(updated)
        return updated

    def _verify_or_sync_csv_during_setup(self, state: WorkspaceState) -> bool:
        csv_meta = self._api.drive_get_meta(
            state.settings.csv_file_id, allow_not_found=True, resource_label=_CSV_NAME
        )
        if csv_meta is None or csv_meta.trashed:
            self._try_persist_csv_sync_in_place(
                state=state, csv_sync_state=CsvSyncState.MISSING
            )
            return False

        expected_csv = _serialize_queue(state)
        try:
            current_csv = self._api.drive_download_media(
                state.settings.csv_file_id, resource_label=_CSV_NAME
            ).decode("utf-8")
        except WorkspaceError, UnicodeDecodeError:
            current_csv = None
        if (
            current_csv is not None
            and state.settings.csv_sync_state == CsvSyncState.SYNCED
            and compute_csv_sha256(current_csv) == compute_csv_sha256(expected_csv)
        ):
            return True
        try:
            self.write_csv(expected_csv, queue_revision=state.revision)
        except CsvWriteError:
            return False
        return True

    def _resolve_child_by_id_or_name(
        self,
        *,
        folder_id: str,
        owner: str,
        spec: tuple[str, str, str | None],
        children_by_id: Mapping[str, _DriveFileMeta],
    ) -> tuple[_DriveFileMeta, bool]:
        name, mime_type, known_id = spec
        if known_id is not None:
            for sibling in children_by_id.values():
                if (
                    not sibling.trashed
                    and sibling.name == name
                    and sibling.file_id != known_id
                ):
                    raise ResourceIntegrityError.id_swapped(name)
            known = children_by_id.get(known_id)
            if known is not None and not known.trashed and known.mime_type == mime_type:
                if known.owner != owner:
                    raise ResourceIntegrityError.owner_changed(name)
                return known, False
        return self._resolve_or_create_child(
            folder_id=folder_id,
            name=name,
            mime_type=mime_type,
            owner=owner,
            children=tuple(children_by_id.values()),
        )

    @staticmethod
    def _ensure_no_orphaned_workspace_artifacts_when_db_missing(
        children: Sequence[_DriveFileMeta],
    ) -> None:
        for child in children:
            if child.trashed:
                continue
            is_csv = child.mime_type == _CSV_MIME or child.name == _CSV_NAME
            is_sub_folder = child.mime_type == _FOLDER_MIME and child.name in {
                _BACKUP_FOLDER_NAME,
                _ARCHIVE_FOLDER_NAME,
            }
            if is_csv or is_sub_folder:
                raise DatabaseRecoveryRequiredError.missing()

    def _resolve_existing_workspace_csv(
        self,
        *,
        folder_id: str,
        owner: str,
        db_id: str,
        known_csv_id: str,
        children_by_id: Mapping[str, _DriveFileMeta],
    ) -> tuple[str, bool]:
        def _lookup(
            target_id: str, current_children: Mapping[str, _DriveFileMeta]
        ) -> tuple[_DriveFileMeta | None, bool]:
            has_foreign_sibling = any(
                not sibling.trashed
                and sibling.name == _CSV_NAME
                and sibling.file_id != target_id
                for sibling in current_children.values()
            )
            known = current_children.get(target_id)
            if (
                not has_foreign_sibling
                and known is not None
                and not known.trashed
                and known.mime_type == _CSV_MIME
            ):
                if known.owner != owner:
                    raise ResourceIntegrityError.owner_changed(_CSV_NAME)
                return known, False
            return None, has_foreign_sibling

        matched, _ = _lookup(known_csv_id, children_by_id)
        if matched is not None:
            return matched.file_id, True

        # Re-read authoritative commit log & folder listing once to handle a
        # concurrent restore_deleted_csv commit without creating a second CSV.
        fresh_log, _ = self._read_remote_log_and_settings(db_id)
        fresh_csv_id = (
            fresh_log.versions[-1].settings.csv_file_id
            if fresh_log is not None and fresh_log.versions
            else known_csv_id
        )
        fresh_children = {
            c.file_id: c
            for c in self._api.drive_list(
                f"'{folder_id}' in parents and trashed = false"
            )
            if not c.trashed
        }
        matched, has_foreign_sibling = _lookup(fresh_csv_id, fresh_children)
        if has_foreign_sibling:
            raise ResourceIntegrityError.id_swapped(_CSV_NAME)
        if matched is not None:
            return matched.file_id, True
        csv_meta = self._api.drive_get_meta(
            fresh_csv_id, allow_not_found=True, resource_label=_CSV_NAME
        )
        if csv_meta is not None and not csv_meta.trashed:
            if csv_meta.owner != owner:
                raise ResourceIntegrityError.owner_changed(_CSV_NAME)
            if folder_id not in csv_meta.parents:
                raise ResourceIntegrityError.moved_outside_workspace(_CSV_NAME)
        return fresh_csv_id, False

    def _resolve_workspace_csv_entry(
        self,
        *,
        folder_id: str,
        owner: str,
        db_id: str,
        known_settings: WorkspaceSettings | None,
        children: Sequence[_DriveFileMeta],
    ) -> tuple[str, bool, bool]:
        if known_settings is not None:
            children_by_id = {c.file_id: c for c in children if not c.trashed}
            csv_id, csv_present = self._resolve_existing_workspace_csv(
                folder_id=folder_id,
                owner=owner,
                db_id=db_id,
                known_csv_id=known_settings.csv_file_id,
                children_by_id=children_by_id,
            )
            return csv_id, False, csv_present
        csv_meta, csv_created = self._resolve_or_create_child(
            folder_id=folder_id,
            name=_CSV_NAME,
            mime_type=_CSV_MIME,
            owner=owner,
            children=children,
        )
        return csv_meta.file_id, csv_created, not csv_created

    def _resolve_workspace_children(
        self, *, folder_id: str, owner: str
    ) -> tuple[dict[str, str], dict[str, bool], list[str], list[str]]:
        children = self._api.drive_list(f"'{folder_id}' in parents and trashed = false")
        children_by_id = {c.file_id: c for c in children if not c.trashed}
        discovered = self._discover_database_spreadsheet(
            folder_id=folder_id, owner=owner, children=children
        )
        known_settings = discovered[1].settings if discovered is not None else None
        if discovered is None:
            self._ensure_no_orphaned_workspace_artifacts_when_db_missing(children)

        resolved_ids: dict[str, str] = {}
        created_flags: dict[str, bool] = {}
        created: list[str] = []
        existing: list[str] = []

        if discovered is not None:
            resolved_ids[_DATABASE_NAME] = discovered[0].file_id
            created_flags[_DATABASE_NAME] = False
            existing.append(_DATABASE_NAME)
        else:
            db_meta, db_created = self._resolve_or_create_child(
                folder_id=folder_id,
                name=_DATABASE_NAME,
                mime_type=_SPREADSHEET_MIME,
                owner=owner,
                children=children,
            )
            resolved_ids[_DATABASE_NAME] = db_meta.file_id
            created_flags[_DATABASE_NAME] = db_created
            (created if db_created else existing).append(_DATABASE_NAME)

        for spec in (
            (
                _BACKUP_FOLDER_NAME,
                _FOLDER_MIME,
                known_settings.backup_folder_id if known_settings else None,
            ),
            (
                _ARCHIVE_FOLDER_NAME,
                _FOLDER_MIME,
                known_settings.archive_folder_id if known_settings else None,
            ),
        ):
            child_meta, was_created = self._resolve_child_by_id_or_name(
                folder_id=folder_id,
                owner=owner,
                spec=spec,
                children_by_id=children_by_id,
            )
            resolved_ids[spec[0]] = child_meta.file_id
            created_flags[spec[0]] = was_created
            (created if was_created else existing).append(spec[0])

        csv_id, csv_created, csv_existing = self._resolve_workspace_csv_entry(
            folder_id=folder_id,
            owner=owner,
            db_id=resolved_ids[_DATABASE_NAME],
            known_settings=known_settings,
            children=children,
        )
        resolved_ids[_CSV_NAME] = csv_id
        created_flags[_CSV_NAME] = csv_created
        if csv_created:
            created.append(_CSV_NAME)
        elif csv_existing:
            existing.append(_CSV_NAME)
        return resolved_ids, created_flags, created, existing

    def setup_workspace(
        self,
        *,
        owner: str = "user@example.com",
        now: datetime,
        preferred_folder_id: str | None = None,
    ) -> WorkspaceSetupResult:
        with self._lock:
            self._require_available()
            _ = now.tzinfo
            if self.faults.database_corrupted:
                raise DatabaseRecoveryRequiredError.corrupted()

            if self._settings is not None:
                if (
                    preferred_folder_id is not None
                    and preferred_folder_id != self._settings.folder_id
                ):
                    raise ResourceIntegrityError.workspace_folder_mismatch()
                self.verify_resource_guards()

            folder, folder_created = self._resolve_root_folder(
                owner=owner, preferred_folder_id=preferred_folder_id
            )
            self._root_parents = folder.parents
            resolved_ids, child_created_flags, created, existing = (
                self._resolve_workspace_children(folder_id=folder.file_id, owner=owner)
            )
            (created if folder_created else existing).insert(0, _WORKSPACE_FOLDER_NAME)

            db_id = resolved_ids[_DATABASE_NAME]
            self._api.sheets_ensure_tabs(db_id)
            csv_id = resolved_ids[_CSV_NAME]
            settings = WorkspaceSettings(
                folder_id=folder.file_id,
                folder_owner=owner,
                database_id=db_id,
                csv_file_id=csv_id,
                csv_link=_make_csv_link(csv_id),
                backup_folder_id=resolved_ids[_BACKUP_FOLDER_NAME],
                archive_folder_id=resolved_ids[_ARCHIVE_FOLDER_NAME],
                csv_sync_state=CsvSyncState.SYNCED,
                last_synced_queue_hash=compute_csv_sha256(""),
            )
            self._settings = settings
            state = self._init_or_reuse_remote_state(
                db_id=db_id,
                settings=settings,
                db_created=child_created_flags[_DATABASE_NAME],
            )
            self.verify_resource_guards()
            self._finalize_staged_csv_name_if_needed(state.settings)
            csv_verified = self._verify_or_sync_csv_during_setup(state)
            final_state = self._load_state_unlocked(heal=True)
            if csv_verified and (
                final_state.revision != state.revision
                or final_state.settings.csv_file_id != state.settings.csv_file_id
                or final_state.settings.csv_sync_state != CsvSyncState.SYNCED
                or final_state.settings.last_synced_queue_hash
                != compute_csv_sha256(_serialize_queue(final_state))
            ):
                csv_verified = self._verify_or_sync_csv_during_setup(final_state)
                final_state = self._load_state_unlocked(heal=True)
                if csv_verified and (
                    final_state.settings.csv_sync_state != CsvSyncState.SYNCED
                    or final_state.settings.last_synced_queue_hash
                    != compute_csv_sha256(_serialize_queue(final_state))
                ):
                    csv_verified = False
            return WorkspaceSetupResult(
                settings=final_state.settings,
                created_resources=tuple(created),
                existing_resources=tuple(existing),
                csv_verified=csv_verified,
                needs_snapshot_prompt=final_state.settings.active_snapshot_id is None,
            )

    def _materialize_latest_chain(
        self,
        spreadsheet_id: str,
        initial_log: _CommitLogResult,
        *,
        previous_row_counts: Mapping[str, int] | None,
    ) -> _CommitLogResult:
        current_log = initial_log
        materialized_rev = current_log.latest_rev
        self._api.sheets_materialize_state(
            spreadsheet_id,
            current_log.versions[-1],
            previous_row_counts=previous_row_counts,
        )
        while True:
            recheck_log = self._api.sheets_read_commit_log(spreadsheet_id)
            if not recheck_log.versions or recheck_log.latest_rev <= materialized_rev:
                break
            self._api.sheets_materialize_state(
                spreadsheet_id,
                recheck_log.versions[-1],
                previous_row_counts=_row_counts_for_state(current_log.versions[-1]),
            )
            current_log = recheck_log
            materialized_rev = recheck_log.latest_rev
        return current_log

    def _append_and_materialize_commit(
        self,
        *,
        spreadsheet_id: str,
        base_rev: int,
        target_rev: int,
        state: WorkspaceState,
        previous_row_counts: Mapping[str, int] | None,
    ) -> _CommitLogResult:
        committed = replace(state, revision=target_rev)
        claim_id = f"claim-{uuid4().hex[:12]}"
        self._api.sheets_append_commits(
            spreadsheet_id, [(base_rev, target_rev, claim_id, committed)]
        )
        post_log = self._api.sheets_read_commit_log(spreadsheet_id)
        if post_log.winners_by_rev.get(target_rev) != claim_id:
            raise OptimisticLockError.conflict(max(0, base_rev), post_log.latest_rev)
        return self._materialize_latest_chain(
            spreadsheet_id, post_log, previous_row_counts=previous_row_counts
        )

    def _init_or_reuse_remote_state(
        self, *, db_id: str, settings: WorkspaceSettings, db_created: bool
    ) -> WorkspaceState:
        if not db_created:
            self._ensure_commit_log_migrated_unlocked(db_id)
            log, settings_map = self._read_remote_log_and_settings(db_id)
            if log is None or not log.versions:
                raise DatabaseRecoveryRequiredError.corrupted()
            loaded = log.versions[-1]
            prev_counts = _max_row_counts(log.versions)
            merged_settings = replace(
                loaded.settings,
                folder_id=loaded.settings.folder_id or settings.folder_id,
                folder_owner=loaded.settings.folder_owner or settings.folder_owner,
                database_id=loaded.settings.database_id or settings.database_id,
                csv_file_id=loaded.settings.csv_file_id or settings.csv_file_id,
                csv_link=loaded.settings.csv_link or settings.csv_link,
                backup_folder_id=settings.backup_folder_id,
                archive_folder_id=settings.archive_folder_id,
            )
            state = replace(loaded, settings=merged_settings)
            if merged_settings != loaded.settings:
                base_rev = loaded.revision if log.had_rows else -1
                target_rev = loaded.revision + 1 if log.had_rows else loaded.revision
                final_log = self._append_and_materialize_commit(
                    spreadsheet_id=db_id,
                    base_rev=base_rev,
                    target_rev=target_rev,
                    state=state,
                    previous_row_counts=prev_counts,
                )
                self._settings = final_log.versions[-1].settings
                self._version_history = list(final_log.versions)
                return final_log.versions[-1]
            self._heal_materialized_sheets_if_needed(db_id, log, settings_map)
            self._settings = state.settings
            self._version_history = list(log.versions)
            return state

        initial = WorkspaceState(settings=settings, revision=0)
        final_log = self._append_and_materialize_commit(
            spreadsheet_id=db_id,
            base_rev=-1,
            target_rev=0,
            state=initial,
            previous_row_counts=None,
        )
        self._settings = settings
        self._version_history = list(final_log.versions)
        return final_log.versions[-1]

    def load_state(self) -> WorkspaceState:
        with self._lock:
            self.verify_resource_guards()
            return self._load_state_unlocked(heal=True)

    def load_pending_disambiguation_context(
        self, *, chat_scope: str = ""
    ) -> PendingDisambiguation:
        with self._lock:
            if self._settings is None:
                return PendingDisambiguation()
            self.verify_resource_guards()
            db_id = self._require_settings().database_id
            log_entries = self._api.sheets_read_pending_disambiguation_log(db_id)
            if chat_scope in log_entries:
                return log_entries[chat_scope]
            settings_map = self._api.sheets_read_settings(db_id)
            if settings_map.get(_PENDING_DISAMBIGUATION_BY_SCOPE_KEY, ""):
                pending_map = _parse_pending_disambiguation_by_scope(settings_map)
                return pending_map.get(chat_scope, PendingDisambiguation())
            if not chat_scope:
                raw = settings_map.get(_LEGACY_PENDING_DISAMBIGUATION_KEY, "")
                if not raw:
                    return PendingDisambiguation()
                return PendingDisambiguation(
                    export_ids=tuple(part for part in raw.split("|") if part)
                )
            return PendingDisambiguation()

    def load_pending_disambiguation(self, *, chat_scope: str = "") -> tuple[str, ...]:
        return self.load_pending_disambiguation_context(
            chat_scope=chat_scope
        ).export_ids

    def save_pending_disambiguation(
        self,
        export_ids: tuple[str, ...],
        *,
        chat_scope: str = "",
        skipped_card_ids: tuple[str, ...] = (),
    ) -> None:
        with self._lock:
            cleaned = tuple(item for item in export_ids if item)
            cleaned_skips = tuple(s.strip() for s in skipped_card_ids if s.strip())
            if self._settings is None:
                if not cleaned:
                    return
                raise DatabaseRecoveryRequiredError.uninitialized()
            self.verify_resource_guards()
            db_id = self._require_settings().database_id
            self._ensure_commit_log_migrated_unlocked(db_id)
            context = (
                PendingDisambiguation(
                    export_ids=cleaned, skipped_card_ids=cleaned_skips
                )
                if cleaned
                else PendingDisambiguation()
            )
            self._api.sheets_append_pending_disambiguation(
                db_id, chat_scope=chat_scope, context=context
            )

    def _discover_uninitialized_db_id(self) -> str | None:
        try:
            folder = self._find_existing_root_folder(
                owner=None, preferred_folder_id=None
            )
            if folder is None:
                return None
            children = self._api.drive_list(
                f"'{folder.file_id}' in parents and trashed = false"
            )
        except WorkspaceError:
            return None
        spreadsheets = [
            item
            for item in children
            if not item.trashed and item.mime_type == _SPREADSHEET_MIME
        ]
        named = [item for item in spreadsheets if item.name == _DATABASE_NAME]
        if len(named) == 1:
            return named[0].file_id
        for candidate in spreadsheets:
            try:
                settings_map = self._api.sheets_read_settings(candidate.file_id)
            except WorkspaceError:
                continue
            if settings_map.get("workspace_folder_id") == folder.file_id:
                return candidate.file_id
        return None

    def _read_recoverable_prefix_from_remote(
        self, database_id: str
    ) -> tuple[WorkspaceState, ...]:
        try:
            raw_values = self._api.sheets_read_commit_log_raw(database_id)
        except DatabaseRecoveryRequiredError:
            return ()
        return _collect_recoverable_prefix(raw_values)

    def list_database_versions(self) -> tuple[WorkspaceState, ...]:
        with self._lock:
            self._require_available()
            database_id = (
                self._settings.database_id
                if self._settings is not None
                else self._discover_uninitialized_db_id()
            )
            if database_id is not None and not self.faults.database_corrupted:
                try:
                    log, _ = self._read_remote_log_and_settings(database_id)
                except DatabaseRecoveryRequiredError:
                    log = None
                if log is not None and log.versions:
                    self._version_history = list(log.versions)
                    return log.versions
                prefix = self._read_recoverable_prefix_from_remote(database_id)
                if len(prefix) > len(self._version_history):
                    return prefix
            return tuple(self._version_history)

    def commit_state(
        self, state: WorkspaceState, *, expected_revision: int | None = None
    ) -> WorkspaceState:
        hook = self.before_commit_hook
        if hook is not None:
            hook(state)
        with self._lock:
            self.verify_resource_guards()
            settings = self._require_settings()
            log, settings_map = self._read_remote_log_and_settings(settings.database_id)
            if log is None or not log.versions:
                raise DatabaseRecoveryRequiredError.corrupted()

            self._heal_materialized_sheets_if_needed(
                settings.database_id, log, settings_map
            )
            remote_revision = log.latest_rev
            expected = (
                state.revision if expected_revision is None else expected_revision
            )
            if expected != remote_revision:
                raise OptimisticLockError.conflict(expected, remote_revision)

            prev_counts = _max_row_counts(log.versions)
            if not log.had_rows:
                legacy = log.versions[-1]
                committed = replace(state, revision=expected + 1)
                seed_id = f"seed-{uuid4().hex[:12]}"
                claim_id = f"claim-{uuid4().hex[:12]}"
                self._api.sheets_append_commits(
                    settings.database_id,
                    [
                        (-1, expected, seed_id, legacy),
                        (expected, expected + 1, claim_id, committed),
                    ],
                )
                post_log = self._api.sheets_read_commit_log(settings.database_id)
                if post_log.winners_by_rev.get(expected + 1) != claim_id:
                    raise OptimisticLockError.conflict(
                        max(0, expected), post_log.latest_rev
                    )
                final_log = self._materialize_latest_chain(
                    settings.database_id, post_log, previous_row_counts=prev_counts
                )
            else:
                final_log = self._append_and_materialize_commit(
                    spreadsheet_id=settings.database_id,
                    base_rev=expected,
                    target_rev=expected + 1,
                    state=state,
                    previous_row_counts=prev_counts,
                )
                committed = replace(state, revision=expected + 1)
            self._settings = committed.settings
            self._version_history = list(final_log.versions)
            if self.faults.fail_after_state_commit:
                self.faults.fail_after_state_commit = False
                raise LostWriteResponseError.after_commit(committed.revision)
            return committed

    def _try_persist_csv_sync_in_place(
        self,
        *,
        state: WorkspaceState,
        csv_sync_state: CsvSyncState,
        last_synced_queue_hash: str | None = None,
    ) -> None:
        with contextlib.suppress(OptimisticLockError):
            self._persist_csv_sync_in_place(
                expected_revision=state.revision,
                expected_csv_file_id=state.settings.csv_file_id,
                csv_sync_state=csv_sync_state,
                last_synced_queue_hash=last_synced_queue_hash,
            )

    def _finalize_csv_write_sync(
        self,
        *,
        written_csv_file_id: str,
        downloaded: str,
        expected_hash: str,
        queue_revision: int,
    ) -> str:
        latest_state = self._load_state_unlocked()
        if latest_state.settings.csv_file_id != written_csv_file_id:
            raise CsvWriteError.stale_revision(queue_revision, latest_state.revision)
        latest_queue_hash = compute_csv_sha256(_serialize_queue(latest_state))
        if (
            queue_revision < latest_state.revision
            or compute_csv_sha256(downloaded) != latest_queue_hash
        ):
            self._try_persist_csv_sync_in_place(
                state=latest_state, csv_sync_state=CsvSyncState.STALE
            )
            raise CsvWriteError.stale_revision(queue_revision, latest_state.revision)

        persisted = self._persist_csv_sync_in_place(
            expected_revision=latest_state.revision,
            expected_csv_file_id=latest_state.settings.csv_file_id,
            csv_sync_state=CsvSyncState.SYNCED,
            last_synced_queue_hash=expected_hash,
        )
        if persisted is None:
            current = self._load_state_unlocked()
            raise CsvWriteError.stale_revision(queue_revision, current.revision)
        return persisted.settings.csv_link

    def write_csv(self, csv_text: str, *, queue_revision: int) -> str:
        with self._lock:
            self.verify_resource_guards()
            self._ensure_commit_log_migrated_unlocked(
                self._require_settings().database_id
            )
            state = self._load_state_unlocked(heal=True)
            csv_meta = self._api.drive_get_meta(
                state.settings.csv_file_id,
                allow_not_found=True,
                resource_label=_CSV_NAME,
            )
            if csv_meta is None or csv_meta.trashed:
                self._try_persist_csv_sync_in_place(
                    state=state, csv_sync_state=CsvSyncState.MISSING
                )
                raise CsvWriteError.missing()

            if csv_meta.name.startswith(_CSV_RESTORE_TMP_PREFIX):
                self._api.drive_patch_metadata(
                    csv_meta.file_id, {"name": _CSV_NAME}, resource_label=_CSV_NAME
                )

            if self.faults.fail_csv_write:
                self._try_persist_csv_sync_in_place(
                    state=state, csv_sync_state=CsvSyncState.STALE
                )
                raise CsvWriteError.write_failed()

            if self.faults.delay_next_csv_write:
                self.faults.delay_next_csv_write = False
                self._pending_delayed_csv = (csv_text, queue_revision)
                self._try_persist_csv_sync_in_place(
                    state=state, csv_sync_state=CsvSyncState.UNVERIFIED
                )
                raise CsvWriteError.delayed_unverified()

            if queue_revision < state.revision:
                self._try_persist_csv_sync_in_place(
                    state=state, csv_sync_state=CsvSyncState.STALE
                )
                raise CsvWriteError.stale_revision(queue_revision, state.revision)

            expected_hash = compute_csv_sha256(csv_text)
            try:
                self._api.drive_upload_media(
                    state.settings.csv_file_id,
                    mime_type=_CSV_MIME,
                    content=csv_text.encode("utf-8"),
                    resource_label=_CSV_NAME,
                )
                downloaded = self._api.drive_download_media(
                    state.settings.csv_file_id, resource_label=_CSV_NAME
                ).decode("utf-8")
            except WorkspaceError as exc:
                self._try_persist_csv_sync_in_place(
                    state=state, csv_sync_state=CsvSyncState.STALE
                )
                raise CsvWriteError.write_failed() from exc

            if compute_csv_sha256(downloaded) != expected_hash:
                self._try_persist_csv_sync_in_place(
                    state=state, csv_sync_state=CsvSyncState.UNVERIFIED
                )
                raise CsvWriteError.verification_mismatch()

            return self._finalize_csv_write_sync(
                written_csv_file_id=state.settings.csv_file_id,
                downloaded=downloaded,
                expected_hash=expected_hash,
                queue_revision=queue_revision,
            )

    def rebuild_csv(self) -> str:
        with self._lock:
            state = self.load_state()
            return self.write_csv(
                _serialize_queue(state), queue_revision=state.revision
            )

    def _finalize_staged_csv_name_if_needed(self, settings: WorkspaceSettings) -> bool:
        csv_meta = self._api.drive_get_meta(
            settings.csv_file_id, allow_not_found=True, resource_label=_CSV_NAME
        )
        if csv_meta is None or csv_meta.trashed:
            return False
        if csv_meta.owner != settings.folder_owner:
            raise ResourceIntegrityError.owner_changed(_CSV_NAME)
        if settings.folder_id not in csv_meta.parents:
            raise ResourceIntegrityError.moved_outside_workspace(_CSV_NAME)
        if csv_meta.name.startswith(_CSV_RESTORE_TMP_PREFIX):
            self._api.drive_patch_metadata(
                csv_meta.file_id, {"name": _CSV_NAME}, resource_label=_CSV_NAME
            )
            return True
        return False

    def _trash_staged_csv_if_definitely_uncommitted(
        self, *, database_id: str, staged_file_id: str
    ) -> None:
        with contextlib.suppress(WorkspaceError):
            log, _ = self._read_remote_log_and_settings(database_id)
            if log is None or not log.versions:
                return
            committed_ids = {ver.settings.csv_file_id for ver in log.versions}
            if staged_file_id in committed_ids:
                self._settings = log.versions[-1].settings
                return
            self._api.drive_patch_metadata(
                staged_file_id, {"trashed": True}, resource_label=_CSV_NAME
            )

    def _commit_staged_csv_restore(self, initial_state: WorkspaceState) -> None:
        state = initial_state
        max_attempts = 6
        for _ in range(max_attempts):
            staged = self._api.drive_upload_multipart(
                name=f"{_CSV_RESTORE_TMP_PREFIX}{uuid4().hex[:12]}.tmp",
                mime_type=_CSV_MIME,
                parent_id=state.settings.folder_id,
                content=b"",
            )
            new_settings = replace(
                state.settings,
                csv_file_id=staged.file_id,
                csv_link=_make_csv_link(staged.file_id),
            )
            previous_settings = self._settings
            self._settings = new_settings
            try:
                self.commit_state(
                    replace(state, settings=new_settings),
                    expected_revision=state.revision,
                )
            except OptimisticLockError:
                self._settings = previous_settings
                latest = self._load_state_unlocked(heal=True)
                if latest.settings.csv_file_id != staged.file_id:
                    with contextlib.suppress(WorkspaceError):
                        self._api.drive_patch_metadata(
                            staged.file_id, {"trashed": True}, resource_label=_CSV_NAME
                        )
                if latest.settings.csv_file_id != state.settings.csv_file_id:
                    self._finalize_staged_csv_name_if_needed(latest.settings)
                    return
                state = latest
                continue
            except Exception:
                self._settings = previous_settings
                self._trash_staged_csv_if_definitely_uncommitted(
                    database_id=state.settings.database_id,
                    staged_file_id=staged.file_id,
                )
                raise

            self._api.drive_patch_metadata(
                staged.file_id, {"name": _CSV_NAME}, resource_label=_CSV_NAME
            )
            return

        raise OptimisticLockError.conflict(state.revision, state.revision)

    def restore_deleted_csv(self, *, confirmed: bool) -> tuple[str, bool]:
        with self._lock:
            self._require_available()
            if not confirmed:
                raise DestructiveConfirmationRequiredError.csv_restore()

            self.verify_resource_guards()
            state = self._load_state_unlocked(heal=True)
            csv_meta = self._api.drive_get_meta(
                state.settings.csv_file_id,
                allow_not_found=True,
                resource_label=_CSV_NAME,
            )

            link_changed = False
            if csv_meta is None:
                self._commit_staged_csv_restore(state)
                link_changed = True
            elif csv_meta.trashed:
                patch_payload: dict[str, object] = {"trashed": False}
                if csv_meta.name.startswith(_CSV_RESTORE_TMP_PREFIX):
                    patch_payload["name"] = _CSV_NAME
                self._api.drive_patch_metadata(
                    csv_meta.file_id, patch_payload, resource_label=_CSV_NAME
                )
            elif csv_meta.name.startswith(_CSV_RESTORE_TMP_PREFIX):
                self._api.drive_patch_metadata(
                    csv_meta.file_id, {"name": _CSV_NAME}, resource_label=_CSV_NAME
                )
                link_changed = True

            link = self.rebuild_csv()
            return link, link_changed

    def _collect_repair_row_counts(
        self, database_id: str, states: Sequence[WorkspaceState]
    ) -> dict[str, int]:
        merged = _max_row_counts([*states, *self._version_history])
        try:
            live_counts = self._api.sheets_read_sheet_row_counts(database_id)
        except WorkspaceError:
            return merged
        for name, count in live_counts.items():
            merged[name] = max(merged.get(name, 0), count)
        return merged

    def _read_restore_log_info(
        self, database_id: str
    ) -> tuple[dict[str, int] | None, int, bool, int, int]:
        try:
            settings_map = self._api.sheets_read_settings(database_id)
            raw_values = self._api.sheets_read_commit_log_raw(database_id)
        except WorkspaceError:
            return None, -1, False, 0, -1

        existing_log_rows = len(raw_values)
        try:
            log = _assemble_commit_log(raw_values)
            mat_rev = _parse_materialized_revision(settings_map)
        except DatabaseRecoveryRequiredError:
            prefix = _collect_recoverable_prefix(raw_values)
            prev_counts = self._collect_repair_row_counts(database_id, prefix)
            prefix_rev = prefix[-1].revision if prefix else -1
            return prev_counts, -1, True, existing_log_rows, prefix_rev

        if not log.versions:
            return None, -1, False, existing_log_rows, -1
        if mat_rev is not None and mat_rev > log.latest_rev:
            prev_counts = self._collect_repair_row_counts(database_id, log.versions)
            return (
                prev_counts,
                -1,
                True,
                existing_log_rows,
                max(log.latest_rev, mat_rev),
            )
        return (
            _max_row_counts(log.versions),
            log.latest_rev,
            False,
            existing_log_rows,
            log.latest_rev,
        )

    def _verify_restore_targets(
        self, target: WorkspaceState
    ) -> tuple[_DriveFileMeta | None, dict[str, int] | None, int, bool, int, int]:
        self._check_root_folder_id_swap(target.settings.folder_id)
        folder_meta = self._api.drive_get_meta(
            target.settings.folder_id,
            allow_not_found=True,
            resource_label=_WORKSPACE_FOLDER_NAME,
        )
        if folder_meta is None or folder_meta.trashed:
            raise DatabaseRecoveryRequiredError.missing()
        if folder_meta.owner != target.settings.folder_owner:
            raise ResourceIntegrityError.owner_changed(_WORKSPACE_FOLDER_NAME)
        if self._root_parents is not None and folder_meta.parents != self._root_parents:
            raise ResourceIntegrityError.moved_outside_workspace(_WORKSPACE_FOLDER_NAME)

        children = self._api.drive_list(
            f"'{target.settings.folder_id}' in parents and trashed = false"
        )
        for child in children:
            if (
                child.name == _DATABASE_NAME
                and child.file_id != target.settings.database_id
            ):
                raise ResourceIntegrityError.id_swapped(_DATABASE_NAME)

        db_meta = self._api.drive_get_meta(
            target.settings.database_id,
            allow_not_found=True,
            resource_label=_DATABASE_NAME,
        )
        if db_meta is None:
            return None, None, -1, False, 0, -1
        if db_meta.owner != target.settings.folder_owner:
            raise ResourceIntegrityError.owner_changed(_DATABASE_NAME)
        if target.settings.folder_id not in db_meta.parents:
            raise ResourceIntegrityError.moved_outside_workspace(_DATABASE_NAME)

        prev_counts, latest_rev, log_corrupted, existing_log_rows, prefix_rev = (
            self._read_restore_log_info(target.settings.database_id)
        )
        return (
            db_meta,
            prev_counts,
            latest_rev,
            log_corrupted,
            existing_log_rows,
            prefix_rev,
        )

    def _csv_sync_state_for_restored(self, target: WorkspaceState) -> CsvSyncState:
        expected_csv = _serialize_queue(target)
        csv_meta = self._api.drive_get_meta(
            target.settings.csv_file_id, allow_not_found=True, resource_label=_CSV_NAME
        )
        if csv_meta is None or csv_meta.trashed:
            return CsvSyncState.MISSING
        try:
            actual_csv = self._api.drive_download_media(
                target.settings.csv_file_id, resource_label=_CSV_NAME
            ).decode("utf-8")
        except WorkspaceError, UnicodeDecodeError:
            return CsvSyncState.UNVERIFIED
        if compute_csv_sha256(actual_csv) == compute_csv_sha256(expected_csv):
            return CsvSyncState.SYNCED
        return CsvSyncState.STALE

    def restore_database_from_version(
        self, version_index: int = -1, *, confirmed: bool
    ) -> WorkspaceState:
        with self._lock:
            self._require_available()
            if not confirmed:
                raise DestructiveConfirmationRequiredError.database_restore()
            versions = self.list_database_versions()
            try:
                target = versions[version_index]
            except IndexError as exc:
                raise DatabaseRecoveryRequiredError.no_version(version_index) from exc

            (
                db_meta,
                prev_counts,
                latest_rev,
                log_corrupted,
                existing_log_rows,
                prefix_rev,
            ) = self._verify_restore_targets(target)
            db_id = target.settings.database_id
            if db_meta is None:
                recreated = self._api.drive_create_metadata(
                    name=_DATABASE_NAME,
                    mime_type=_SPREADSHEET_MIME,
                    parents=(target.settings.folder_id,),
                )
                db_id = recreated.file_id
            elif db_meta.trashed:
                self._api.drive_patch_metadata(
                    db_id, {"trashed": False}, resource_label=_DATABASE_NAME
                )

            self.faults.database_corrupted = False
            self._api.sheets_ensure_tabs(db_id)
            sync_state = self._csv_sync_state_for_restored(target)
            if log_corrupted:
                new_rev = max(target.revision, prefix_rev, 0) + 1
                restored = replace(
                    target,
                    settings=replace(
                        target.settings, database_id=db_id, csv_sync_state=sync_state
                    ),
                    revision=new_rev,
                )
                claim_id = f"claim-{uuid4().hex[:12]}"
                self._api.sheets_repair_commit_log_and_materialize(
                    db_id,
                    claim_id=claim_id,
                    state=restored,
                    existing_log_rows=existing_log_rows,
                    previous_row_counts=prev_counts,
                )
                self._settings = restored.settings
                self._version_history = [restored]
                return restored

            new_rev = latest_rev + 1
            restored = replace(
                target,
                settings=replace(
                    target.settings, database_id=db_id, csv_sync_state=sync_state
                ),
                revision=new_rev,
            )
            final_log = self._append_and_materialize_commit(
                spreadsheet_id=db_id,
                base_rev=latest_rev,
                target_rev=new_rev,
                state=restored,
                previous_row_counts=prev_counts,
            )
            self._settings = restored.settings
            self._version_history = list(final_log.versions)
            return restored

    def read_csv(self) -> str:
        with self._lock:
            self.verify_resource_guards()
            state = self._load_state_unlocked()
            csv_meta = self._api.drive_get_meta(
                state.settings.csv_file_id,
                allow_not_found=True,
                resource_label=_CSV_NAME,
            )
            if csv_meta is None or csv_meta.trashed:
                self._try_persist_csv_sync_in_place(
                    state=state, csv_sync_state=CsvSyncState.MISSING
                )
                raise CsvWriteError.missing()
            return self._api.drive_download_media(
                state.settings.csv_file_id, resource_label=_CSV_NAME
            ).decode("utf-8")

    def get_verified_csv_link(self) -> str | None:
        with self._lock:
            try:
                self.verify_resource_guards()
                state = self._load_state_unlocked()
            except WorkspaceError:
                return None
            csv_meta = self._api.drive_get_meta(
                state.settings.csv_file_id,
                allow_not_found=True,
                resource_label=_CSV_NAME,
            )
            if csv_meta is None or csv_meta.trashed:
                return None
            if state.settings.csv_sync_state != CsvSyncState.SYNCED:
                return None
            expected_csv = _serialize_queue(state)
            try:
                current_csv = self._api.drive_download_media(
                    state.settings.csv_file_id, resource_label=_CSV_NAME
                ).decode("utf-8")
            except WorkspaceError, UnicodeDecodeError:
                return None
            if compute_csv_sha256(current_csv) != compute_csv_sha256(expected_csv):
                return None
            return state.settings.csv_link

    def get_status(self, *, now: datetime) -> WorkspaceStatus:
        with self._lock:
            if self.faults.drive_unavailable:
                return WorkspaceStatus(
                    db_available=False,
                    csv_sync_state=CsvSyncState.UNVERIFIED,
                    csv_link=None,
                    queue_size=0,
                    active_snapshot_id=None,
                    snapshot_age_days=None,
                    snapshot_missing=True,
                    warnings=("Google Drive is unavailable",),
                )
            if self._settings is None:
                try:
                    discovered = self._connect_existing_unlocked(
                        owner=None, preferred_folder_id=None
                    )
                except WorkspaceError as exc:
                    return WorkspaceStatus(
                        db_available=False,
                        csv_sync_state=CsvSyncState.UNVERIFIED,
                        csv_link=None,
                        queue_size=0,
                        active_snapshot_id=None,
                        snapshot_age_days=None,
                        snapshot_missing=True,
                        warnings=(str(exc),),
                    )
                if discovered is None:
                    return WorkspaceStatus(
                        db_available=False,
                        csv_sync_state=CsvSyncState.MISSING,
                        csv_link=None,
                        queue_size=0,
                        active_snapshot_id=None,
                        snapshot_age_days=None,
                        snapshot_missing=True,
                        warnings=("Workspace is not initialized",),
                    )
            settings = self._settings
            if settings is None:
                return WorkspaceStatus(
                    db_available=False,
                    csv_sync_state=CsvSyncState.MISSING,
                    csv_link=None,
                    queue_size=0,
                    active_snapshot_id=None,
                    snapshot_age_days=None,
                    snapshot_missing=True,
                    warnings=("Workspace is not initialized",),
                )
            try:
                self.verify_resource_guards()
                state = self._load_state_unlocked()
            except WorkspaceError as exc:
                return WorkspaceStatus(
                    db_available=False,
                    csv_sync_state=CsvSyncState.UNVERIFIED,
                    csv_link=None,
                    queue_size=0,
                    active_snapshot_id=settings.active_snapshot_id,
                    snapshot_age_days=None,
                    snapshot_missing=settings.active_snapshot_id is None,
                    warnings=(str(exc),),
                )

            return self._build_live_status(state, now=now)

    def _build_live_status(
        self, state: WorkspaceState, *, now: datetime
    ) -> WorkspaceStatus:
        queue_size = sum(
            1 for card in state.cards if card.state == CardQueueState.QUEUED
        )
        snapshot_missing, snapshot_age_days, warnings = _compute_snapshot_status(
            state, now
        )
        csv_meta = self._api.drive_get_meta(
            state.settings.csv_file_id, allow_not_found=True, resource_label=_CSV_NAME
        )
        if csv_meta is None or csv_meta.trashed:
            csv_sync_state = CsvSyncState.MISSING
            csv_link: str | None = None
            warnings.append("ReWord.csv is missing; restore or rebuild from queue")
        else:
            csv_sync_state = state.settings.csv_sync_state
            expected_csv = _serialize_queue(state)
            try:
                actual_csv = self._api.drive_download_media(
                    state.settings.csv_file_id, resource_label=_CSV_NAME
                ).decode("utf-8")
            except WorkspaceError, UnicodeDecodeError:
                actual_csv = ""
                csv_sync_state = CsvSyncState.UNVERIFIED
            if csv_sync_state == CsvSyncState.SYNCED and (
                compute_csv_sha256(actual_csv) != compute_csv_sha256(expected_csv)
            ):
                csv_sync_state = CsvSyncState.STALE
            csv_link = (
                state.settings.csv_link
                if csv_sync_state == CsvSyncState.SYNCED
                else None
            )
            if csv_sync_state == CsvSyncState.STALE:
                warnings.append("ReWord.csv is stale; run rebuild_csv to resync")
            elif csv_sync_state == CsvSyncState.UNVERIFIED:
                warnings.append("ReWord.csv write is unverified; run rebuild_csv")

        return WorkspaceStatus(
            db_available=True,
            csv_sync_state=csv_sync_state,
            csv_link=csv_link,
            queue_size=queue_size,
            active_snapshot_id=state.settings.active_snapshot_id,
            snapshot_age_days=snapshot_age_days,
            snapshot_missing=snapshot_missing,
            warnings=tuple(warnings),
        )

    def save_backup_copy(
        self, filename: str, content: bytes, *, owner: str
    ) -> DriveResource:
        with self._lock:
            self.verify_resource_guards()
            settings = self._require_settings()
            if owner != settings.folder_owner:
                raise ResourceIntegrityError.owner_changed(_BACKUP_FOLDER_NAME)
            backup_folder = self._api.drive_get_meta(
                settings.backup_folder_id,
                allow_not_found=True,
                resource_label=_BACKUP_FOLDER_NAME,
            )
            if (
                backup_folder is None
                or backup_folder.trashed
                or settings.folder_id not in backup_folder.parents
                or backup_folder.owner != settings.folder_owner
            ):
                raise ResourceIntegrityError.backup_folder_invalid()

            uploaded = self._api.drive_upload_multipart(
                name=filename,
                mime_type=_BACKUP_MIME,
                parent_id=backup_folder.file_id,
                content=content,
            )
            return _to_drive_resource(uploaded)

    def trash_backup_copy(self, file_id: str, *, confirmed: bool) -> DriveResource:
        with self._lock:
            self._require_available()
            if not confirmed:
                raise DestructiveConfirmationRequiredError.backup_trash()
            self.verify_resource_guards()
            settings = self._require_settings()

            target = self._api.drive_get_meta(
                file_id, allow_not_found=True, resource_label=file_id
            )
            if target is None:
                raise ResourceIntegrityError.backup_not_found(file_id)
            if (
                target.mime_type == _FOLDER_MIME
                or settings.backup_folder_id not in target.parents
                or target.owner != settings.folder_owner
            ):
                raise ResourceIntegrityError.outside_backup_folder()

            trashed = self._api.drive_patch_metadata(
                file_id, {"trashed": True}, resource_label=target.name
            )
            return _to_drive_resource(trashed)

    def flush_delayed_csv_write(self) -> CsvSyncState | None:
        with self._lock:
            self._require_available()
            if self._pending_delayed_csv is None:
                return None

            delayed_text, delayed_revision = self._pending_delayed_csv
            self._pending_delayed_csv = None
            self.verify_resource_guards()
            state = self._load_state_unlocked()
            csv_meta = self._api.drive_get_meta(
                state.settings.csv_file_id,
                allow_not_found=True,
                resource_label=_CSV_NAME,
            )
            if csv_meta is None or csv_meta.trashed:
                self._try_persist_csv_sync_in_place(
                    state=state, csv_sync_state=CsvSyncState.MISSING
                )
                raise CsvWriteError.missing()

            if csv_meta.name.startswith(_CSV_RESTORE_TMP_PREFIX):
                self._api.drive_patch_metadata(
                    csv_meta.file_id, {"name": _CSV_NAME}, resource_label=_CSV_NAME
                )

            self._api.drive_upload_media(
                state.settings.csv_file_id,
                mime_type=_CSV_MIME,
                content=delayed_text.encode("utf-8"),
                resource_label=_CSV_NAME,
            )
            downloaded = self._api.drive_download_media(
                state.settings.csv_file_id, resource_label=_CSV_NAME
            ).decode("utf-8")
            expected_csv = _serialize_queue(state)
            is_stale = delayed_revision < state.revision or compute_csv_sha256(
                downloaded
            ) != compute_csv_sha256(expected_csv)
            if is_stale:
                self._try_persist_csv_sync_in_place(
                    state=state, csv_sync_state=CsvSyncState.STALE
                )
                return CsvSyncState.STALE

            self._try_persist_csv_sync_in_place(
                state=state,
                csv_sync_state=CsvSyncState.SYNCED,
                last_synced_queue_hash=compute_csv_sha256(downloaded),
            )
            return CsvSyncState.SYNCED

    @staticmethod
    def export_sheet_rows(state: WorkspaceState) -> dict[str, list[dict[str, str]]]:
        return build_sheet_rows(state)


__all__ = [
    "GoogleDriveSheetsBackend",
    "HttpRequest",
    "HttpResponse",
    "HttpTransport",
    "UrllibHttpTransport",
]
