import json
import threading
from dataclasses import KW_ONLY, dataclass, replace
from typing import TYPE_CHECKING, Protocol

from reword_assistant.csv_codec import compute_csv_sha256, serialize_cards
from reword_assistant.models import (
    CardPayload,
    CardQueueState,
    CsvSyncState,
    DriveResourceKind,
    ExportRecord,
    HistoryAction,
    HistoryEntry,
    IgnoredSense,
    QueueCard,
    ReviewDecisionStatus,
    ReviewFinding,
    ReWordCard,
    SnapshotRecord,
    SpeechObservation,
    WorkspaceSettings,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from datetime import datetime

_WORKSPACE_FOLDER_NAME = "ReWord"
_BACKUP_FOLDER_NAME = "backup"
_ARCHIVE_FOLDER_NAME = "archive"
_DATABASE_NAME = "ReWord Database"
_CSV_NAME = "ReWord.csv"
_STALE_SNAPSHOT_DAYS = 30
_CSV_LINK_PREFIX = "https://drive.google.com/uc?export=download&id="

SHEET_NAMES: tuple[str, ...] = (
    "Cards",
    "Vocabulary",
    "Exports",
    "History",
    "Review",
    "Ignored",
    "Settings",
)


class WorkspaceError(RuntimeError):
    """Base error for Google Drive / Google Sheets workspace operations."""


class DriveUnavailableError(WorkspaceError):
    """Raised when Google Drive cannot be reached."""

    @classmethod
    def unavailable(cls) -> DriveUnavailableError:
        return cls("Google Drive is unavailable")


class LostWriteResponseError(WorkspaceError):
    """Raised when state was committed remotely but the response was lost."""

    @classmethod
    def after_commit(cls, revision: int) -> LostWriteResponseError:
        return cls(
            f"State revision {revision} was committed, but the response was lost; "
            "check History by operation_id before retrying"
        )


class OptimisticLockError(WorkspaceError):
    """Raised when committing a stale workspace revision."""

    def __init__(
        self, message: str, *, expected_revision: int, actual_revision: int
    ) -> None:
        super().__init__(message)
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision

    @classmethod
    def conflict(
        cls, expected_revision: int, actual_revision: int
    ) -> OptimisticLockError:
        return cls(
            f"Optimistic lock conflict: expected revision {expected_revision}, "
            f"actual revision is {actual_revision}",
            expected_revision=expected_revision,
            actual_revision=actual_revision,
        )


class CsvWriteError(WorkspaceError):
    """Raised when updating or reading the single ReWord.csv fails or is stale."""

    @classmethod
    def missing(cls) -> CsvWriteError:
        return cls("ReWord.csv is missing or trashed; rebuild or restore from queue")

    @classmethod
    def write_failed(cls) -> CsvWriteError:
        return cls("Queue was saved, but updating ReWord.csv failed")

    @classmethod
    def delayed_unverified(cls) -> CsvWriteError:
        return cls("CSV write was delayed and remains unverified")

    @classmethod
    def stale_revision(
        cls, queue_revision: int, current_revision: int
    ) -> CsvWriteError:
        return cls(
            f"Stale CSV write for queue revision {queue_revision} "
            f"(current revision is {current_revision})"
        )

    @classmethod
    def verification_mismatch(cls) -> CsvWriteError:
        return cls("Written CSV content hash did not match expected queue output")


class ResourceIntegrityError(WorkspaceError):
    """Raised on ID substitution, owner change, or move outside ReWord folder."""

    @classmethod
    def id_swapped(cls, name: str) -> ResourceIntegrityError:
        return cls(f"Resource '{name}' has an unexpected ID; writes stopped")

    @classmethod
    def owner_changed(cls, name: str) -> ResourceIntegrityError:
        return cls(f"Owner of '{name}' changed; writes stopped")

    @classmethod
    def moved_outside_workspace(cls, name: str) -> ResourceIntegrityError:
        return cls(f"Resource '{name}' moved outside ReWord folder; writes stopped")

    @classmethod
    def invalid_preferred_folder(cls) -> ResourceIntegrityError:
        return cls("Preferred ReWord folder is missing or invalid")

    @classmethod
    def workspace_folder_mismatch(cls) -> ResourceIntegrityError:
        return cls("Selected folder does not match initialized workspace")

    @classmethod
    def backup_folder_invalid(cls) -> ResourceIntegrityError:
        return cls("Backup folder is missing or outside ReWord workspace")

    @classmethod
    def backup_not_found(cls, file_id: str) -> ResourceIntegrityError:
        return cls(f"Backup file '{file_id}' does not exist")

    @classmethod
    def outside_backup_folder(cls) -> ResourceIntegrityError:
        return cls("Refusing to trash resource outside ReWord/backup")


class AmbiguousWorkspaceError(WorkspaceError):
    """Raised when multiple candidate ReWord folders or resources exist."""

    @classmethod
    def multiple_folders(cls) -> AmbiguousWorkspaceError:
        return cls(
            "Multiple 'ReWord' folders found in Drive root; "
            "explicit selection is required"
        )

    @classmethod
    def multiple_resources(cls, name: str) -> AmbiguousWorkspaceError:
        return cls(f"Multiple '{name}' resources found in ReWord workspace folder")


class DatabaseRecoveryRequiredError(WorkspaceError):
    """Raised when ReWord Database is deleted, missing, or corrupted."""

    @classmethod
    def uninitialized(cls) -> DatabaseRecoveryRequiredError:
        return cls("Workspace database is not initialized")

    @classmethod
    def missing(cls) -> DatabaseRecoveryRequiredError:
        return cls(
            "ReWord Database is missing or trashed; "
            "recover from an available version instead of creating an empty DB"
        )

    @classmethod
    def corrupted(cls) -> DatabaseRecoveryRequiredError:
        return cls(
            "ReWord Database is corrupted or unexpectedly altered; "
            "recover from an available version"
        )

    @classmethod
    def no_version(cls, version_index: int) -> DatabaseRecoveryRequiredError:
        return cls(f"No database recovery version available at index {version_index}")


class DestructiveConfirmationRequiredError(WorkspaceError):
    """Raised when a destructive or recovery action lacks confirmed=True."""

    @classmethod
    def csv_restore(cls) -> DestructiveConfirmationRequiredError:
        return cls("Explicit confirmation (confirmed=True) is required for CSV restore")

    @classmethod
    def database_restore(cls) -> DestructiveConfirmationRequiredError:
        return cls(
            "Explicit confirmation (confirmed=True) is required for database restore"
        )

    @classmethod
    def backup_trash(cls) -> DestructiveConfirmationRequiredError:
        return cls(
            "Explicit confirmation (confirmed=True) is required for backup trash"
        )


@dataclass(frozen=True, slots=True)
class DriveResource:
    resource_id: str
    name: str
    kind: DriveResourceKind
    owner: str
    parent_id: str | None
    _: KW_ONLY
    trashed: bool = False


@dataclass(slots=True)
class DriveFaultConfig:
    drive_unavailable: bool = False
    fail_after_state_commit: bool = False
    fail_csv_write: bool = False
    delay_next_csv_write: bool = False
    database_corrupted: bool = False


@dataclass(frozen=True, slots=True)
class WorkspaceState:
    settings: WorkspaceSettings
    cards: tuple[QueueCard, ...] = ()
    vocabulary: tuple[ReWordCard, ...] = ()
    exports: tuple[ExportRecord, ...] = ()
    history: tuple[HistoryEntry, ...] = ()
    review_findings: tuple[ReviewFinding, ...] = ()
    speech_observations: tuple[SpeechObservation, ...] = ()
    ignored: tuple[IgnoredSense, ...] = ()
    snapshots: tuple[SnapshotRecord, ...] = ()
    revision: int = 0


@dataclass(frozen=True, slots=True)
class WorkspaceSetupResult:
    settings: WorkspaceSettings
    created_resources: tuple[str, ...]
    existing_resources: tuple[str, ...]
    _: KW_ONLY
    csv_verified: bool
    needs_snapshot_prompt: bool


@dataclass(frozen=True, slots=True)
class WorkspaceStatus:
    db_available: bool
    csv_sync_state: CsvSyncState
    csv_link: str | None
    queue_size: int
    active_snapshot_id: str | None
    snapshot_age_days: int | None
    _: KW_ONLY
    snapshot_missing: bool
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ChildSpec:
    name: str
    kind: DriveResourceKind
    prefix: str


@dataclass(frozen=True, slots=True)
class PendingDisambiguation:
    """Per-chat pending import disambiguation context persisted across calls."""

    export_ids: tuple[str, ...] = ()
    skipped_card_ids: tuple[str, ...] = ()
    legacy_skipped_expressions: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.export_ids


class DriveBackend(Protocol):
    faults: DriveFaultConfig

    def setup_workspace(
        self,
        *,
        owner: str = "user@example.com",
        now: datetime,
        preferred_folder_id: str | None = None,
    ) -> WorkspaceSetupResult: ...

    def verify_resource_guards(self) -> None: ...

    def load_state(self) -> WorkspaceState: ...

    def load_pending_disambiguation(
        self, *, chat_scope: str = ""
    ) -> tuple[str, ...]: ...

    def load_pending_disambiguation_context(
        self, *, chat_scope: str = ""
    ) -> PendingDisambiguation: ...

    def save_pending_disambiguation(
        self,
        export_ids: tuple[str, ...],
        *,
        chat_scope: str = "",
        skipped_card_ids: tuple[str, ...] = (),
    ) -> None: ...

    def list_database_versions(self) -> tuple[WorkspaceState, ...]: ...

    def commit_state(
        self, state: WorkspaceState, *, expected_revision: int | None = None
    ) -> WorkspaceState: ...

    def write_csv(self, csv_text: str, *, queue_revision: int) -> str: ...

    def rebuild_csv(self) -> str: ...

    def restore_deleted_csv(self, *, confirmed: bool) -> tuple[str, bool]: ...

    def restore_database_from_version(
        self, version_index: int = -1, *, confirmed: bool
    ) -> WorkspaceState: ...

    def read_csv(self) -> str: ...

    def get_verified_csv_link(self) -> str | None: ...

    def get_status(self, *, now: datetime) -> WorkspaceStatus: ...

    def save_backup_copy(
        self, filename: str, content: bytes, *, owner: str
    ) -> DriveResource: ...

    def trash_backup_copy(self, file_id: str, *, confirmed: bool) -> DriveResource: ...

    def export_sheet_rows(
        self, state: WorkspaceState
    ) -> dict[str, list[dict[str, str]]]: ...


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


def _format_dt(value: datetime | None) -> str:
    return value.isoformat() if value is not None else ""


def _card_row(card: QueueCard) -> dict[str, str]:
    version = card.current_version
    payload = version.payload
    ling = version.metadata.linguistics
    ctx = version.metadata.context
    sanitized_extra_contexts: list[dict[str, str]] = [
        {"topic": c.topic, "phrase": c.phrase} for c in card.extra_contexts
    ]
    alt_examples: list[list[str] | dict[str, str]] = [
        *(list(pair) for pair in version.metadata.alternative_examples),
        *sanitized_extra_contexts,
    ]
    notes_meta: dict[str, object] = {
        "unit_key": card.unit_key,
        "current_version_id": version.version_id,
        "versions_count": len(card.versions),
        "sense_gloss": ling.sense_gloss,
        "frequency_note": ling.frequency_note,
        "explanation": ling.explanation,
        "grammar_rule": ling.grammar_rule,
        "synonyms": list(ling.synonyms),
        "antonyms": list(ling.antonyms),
        "common_mistakes": list(ling.common_mistakes),
        "extra_contexts": sanitized_extra_contexts,
    }
    return {
        "card_id": card.card_id,
        "study_form": payload.study_form,
        "pos": str(ling.part_of_speech),
        "sense_key": ling.sense_key,
        "ipa_us": payload.ipa,
        "translation_ru": payload.translation_ru,
        "example_1_en": payload.example1_en,
        "example_1_ru": payload.example1_ru,
        "example_2_en": payload.example2_en,
        "example_2_ru": payload.example2_ru,
        "priority": str(ling.priority),
        "cefr_approx": str(ling.cefr),
        "status": str(card.state),
        "current_revision": str(version.version_number),
        "request_count": str(card.request_count),
        "uk_variant": ling.british_variant or "",
        "context_topic": ctx.topic if ctx is not None else "",
        "context_snippet_anon": ctx.phrase if ctx is not None else "",
        "alt_examples_json": json.dumps(alt_examples, ensure_ascii=False),
        "notes_meta_json": json.dumps(notes_meta, ensure_ascii=False, sort_keys=True),
        "created_at": card.created_at.isoformat(),
        "updated_at": card.updated_at.isoformat(),
    }


def _vocab_origin_type(card: ReWordCard) -> str:
    if card.is_gpt:
        return "gpt_imported"
    if card.is_custom:
        return "user_custom"
    if card.has_history:
        return "builtin_with_history"
    return "builtin_no_history"


def _vocabulary_row(card: ReWordCard, *, snapshot_id: str) -> dict[str, str]:
    payload = card.payload
    raw_flags = dict(card.raw_flags)
    examples: list[dict[str, str]] = [
        {"en": payload.example1_en, "ru": payload.example1_ru},
        {"en": payload.example2_en, "ru": payload.example2_ru},
    ]
    categories: list[str] = sorted(card.categories)
    return {
        "vocab_id": (
            f"{snapshot_id}:{card.reword_id}" if snapshot_id else card.reword_id
        ),
        "snapshot_id": snapshot_id,
        "reword_card_id": card.reword_id,
        "study_form": payload.study_form,
        "translation_ru": payload.translation_ru,
        "ipa_us": payload.ipa,
        "examples_json": json.dumps(examples, ensure_ascii=False),
        "categories_json": json.dumps(categories, ensure_ascii=False),
        "origin_type": _vocab_origin_type(card),
        "has_history": str(card.has_history).lower(),
        "event_count": str(card.event_count),
        "last_event_at": _format_dt(card.last_event_at),
        "raw_flags_json": json.dumps(raw_flags, ensure_ascii=False, sort_keys=True),
        "in_active_snapshot": "true",
    }


def _export_item_rows(state: WorkspaceState) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for seq, exp in enumerate(state.exports, start=1):
        export_kind = "emergency_csv" if exp.is_emergency else "primary_csv"
        for item in exp.items:
            conf_status = str(exp.status_for_version(item.version_id))
            exported_row: list[str] = list(item.payload.to_row())
            rows.append({
                "export_item_id": f"{exp.export_id}:{item.version_id}",
                "export_id": exp.export_id,
                "export_seq": str(seq),
                "card_id": item.card_id,
                "card_revision": str(item.version_number),
                "exported_row_json": json.dumps(exported_row, ensure_ascii=False),
                "export_kind": export_kind,
                "confirmation_status": conf_status,
                "confirmed_at": "",
                "created_at": exp.created_at.isoformat(),
            })
    return rows


def _history_target_type(action: HistoryAction, *, has_card: bool) -> str:
    if has_card:
        return "card"
    if action in {
        HistoryAction.EXPORT,
        HistoryAction.EMERGENCY_EXPORT,
        HistoryAction.CONFIRM_IMPORT,
        HistoryAction.RECONCILE,
    }:
        return "export"
    if action in {HistoryAction.SNAPSHOT_IMPORT, HistoryAction.SNAPSHOT_ROTATE}:
        return "snapshot"
    if action in {HistoryAction.REVIEW_DECISION, HistoryAction.SPEECH_OBSERVATION}:
        return "review_item"
    if action is HistoryAction.IGNORE:
        return "ignored_item"
    return "workspace"


def _history_rows(history: Sequence[HistoryEntry]) -> list[dict[str, str]]:
    reverted_by: dict[tuple[str, str], str] = {
        (entry.card_id, entry.version_id): entry.operation_id
        for entry in history
        if entry.action is HistoryAction.UNDO
        and entry.card_id is not None
        and entry.version_id is not None
    }
    rows: list[dict[str, str]] = []
    for entry in history:
        before_data: dict[str, str] = {
            "version_id": entry.previous_version_id or "",
            "state": (
                str(entry.previous_state) if entry.previous_state is not None else ""
            ),
        }
        before_json = (
            json.dumps(before_data, ensure_ascii=False, sort_keys=True)
            if entry.previous_version_id is not None or entry.previous_state is not None
            else ""
        )
        after_data: dict[str, str] = {
            "version_id": entry.version_id or "",
            "summary": entry.summary,
        }
        after_json = json.dumps(after_data, ensure_ascii=False, sort_keys=True)
        rev_op = (
            reverted_by.get((entry.card_id, entry.version_id), "")
            if entry.action in {HistoryAction.ADD, HistoryAction.EDIT}
            and entry.card_id is not None
            and entry.version_id is not None
            else ""
        )
        rows.append({
            "operation_id": entry.operation_id,
            "action_type": str(entry.action),
            "target_type": _history_target_type(
                entry.action, has_card=entry.card_id is not None
            ),
            "target_id": entry.card_id or entry.version_id or entry.operation_id,
            "source_client": entry.chat_id,
            "before_json": before_json,
            "after_json": after_json,
            "reverted_by_op_id": rev_op,
            "status": "reverted" if rev_op else "committed",
            "created_at": entry.timestamp.isoformat(),
        })
    return rows


_REVIEW_DECISION_LABELS: dict[ReviewDecisionStatus, str] = {
    ReviewDecisionStatus.OPEN: "pending",
    ReviewDecisionStatus.APPROVED: "approved",
    ReviewDecisionStatus.REJECTED: "rejected",
    ReviewDecisionStatus.APPLIED: "applied_in_reword",
}


def _finding_row(finding: ReviewFinding) -> dict[str, str]:
    entry_kind = (
        "pending_manual_edit"
        if finding.decision is ReviewDecisionStatus.APPROVED
        and finding.manual_edit_text
        else "card_issue"
    )
    created_iso = finding.created_at.isoformat()
    return {
        "review_id": finding.finding_id,
        "entry_kind": entry_kind,
        "card_ref_id": finding.card_ref,
        "card_version_ref": finding.card_version_ref,
        "field_name": finding.field_name,
        "severity": str(finding.severity),
        "confidence": str(finding.confidence),
        "study_priority": str(finding.study_priority),
        "original_text": finding.original_text,
        "suggested_text": finding.suggested_text,
        "reason": finding.reason,
        "decision": _REVIEW_DECISION_LABELS.get(
            finding.decision, str(finding.decision)
        ),
        "created_at": created_iso,
        "updated_at": created_iso,
    }


def _speech_observation_row(obs: SpeechObservation) -> dict[str, str]:
    recorded_iso = obs.recorded_at.isoformat()
    return {
        "review_id": obs.observation_id,
        "entry_kind": "active_speech_observation",
        "card_ref_id": "",
        "card_version_ref": "",
        "field_name": "active_speech",
        "severity": "",
        "confidence": "",
        "study_priority": "",
        "original_text": obs.user_pattern,
        "suggested_text": obs.natural_us_variant,
        "reason": obs.difficulty_summary,
        "decision": "approved",
        "created_at": recorded_iso,
        "updated_at": recorded_iso,
    }


def _ignored_row(item: IgnoredSense) -> dict[str, str]:
    parts = item.unit_key.split("|")
    pos = parts[1] if len(parts) > 1 else ""
    return {
        "ignore_id": item.unit_key,
        "study_form": item.expression,
        "pos": pos,
        "sense_key": item.sense_key,
        "reason": item.reason,
        "created_at": item.created_at.isoformat(),
    }


def _latest_state_timestamp(state: WorkspaceState) -> str:
    timestamps: list[datetime] = [
        *(entry.timestamp for entry in state.history),
        *(card.updated_at for card in state.cards),
        *(exp.created_at for exp in state.exports),
        *(finding.created_at for finding in state.review_findings),
        *(obs.recorded_at for obs in state.speech_observations),
        *(ign.created_at for ign in state.ignored),
        *(snap.captured_at for snap in state.snapshots if snap.captured_at is not None),
    ]
    if not timestamps:
        return "1970-01-01T00:00:00+00:00"
    return max(timestamps).isoformat()


def _settings_rows(state: WorkspaceState) -> list[dict[str, str]]:
    settings = state.settings
    active_snap = next(
        (s for s in state.snapshots if s.snapshot_id == settings.active_snapshot_id),
        None,
    )
    updated_at = _latest_state_timestamp(state)
    backup_ids: list[str] = [s.snapshot_id for s in state.snapshots]
    verified_flags: list[str] = (
        sorted(active_snap.verified_flag_semantics) if active_snap is not None else []
    )
    pairs: tuple[tuple[str, str], ...] = (
        ("workspace_folder_id", settings.folder_id),
        ("spreadsheet_id", settings.database_id),
        ("csv_file_id", settings.csv_file_id),
        ("csv_permanent_url", settings.csv_link),
        ("backup_folder_id", settings.backup_folder_id),
        ("archive_folder_id", settings.archive_folder_id),
        ("owner_account", settings.folder_owner),
        ("last_snapshot_id", settings.active_snapshot_id or ""),
        (
            "last_snapshot_at",
            _format_dt(active_snap.captured_at) if active_snap is not None else "",
        ),
        ("csv_sync_state", str(settings.csv_sync_state)),
        ("csv_hash", settings.last_synced_queue_hash),
        ("snapshot_30d_reminded_for", settings.stale_snapshot_reminded_for or ""),
        ("verified_backups_json", json.dumps(backup_ids, ensure_ascii=False)),
        ("reword_flags_verified", json.dumps(verified_flags, ensure_ascii=False)),
        ("schema_version", settings.schema_version),
        ("state_revision", str(state.revision)),
    )
    return [
        {"setting_key": key, "setting_value": value, "updated_at": updated_at}
        for key, value in pairs
    ]


def build_sheet_rows(state: WorkspaceState) -> dict[str, list[dict[str, str]]]:
    snapshot_id = state.settings.active_snapshot_id or ""
    cards_rows = [_card_row(card) for card in state.cards]
    vocab_rows = [
        _vocabulary_row(card, snapshot_id=snapshot_id) for card in state.vocabulary
    ]
    export_rows = _export_item_rows(state)
    history_rows = _history_rows(state.history)
    review_rows = [_finding_row(finding) for finding in state.review_findings] + [
        _speech_observation_row(obs) for obs in state.speech_observations
    ]
    ignored_rows = [_ignored_row(item) for item in state.ignored]
    settings_rows = _settings_rows(state)
    return {
        "Cards": cards_rows,
        "Vocabulary": vocab_rows,
        "Exports": export_rows,
        "History": history_rows,
        "Review": review_rows,
        "Ignored": ignored_rows,
        "Settings": settings_rows,
    }


class _InMemoryStorageBase:
    """Internal state, guards, and simulation helpers for InMemoryDriveBackend."""

    def __init__(
        self,
        *,
        initial_resources: Sequence[DriveResource] = (),
        before_commit_hook: Callable[[WorkspaceState], None] | None = None,
    ) -> None:
        self.faults = DriveFaultConfig()
        self._lock = threading.RLock()
        self.before_commit_hook: Callable[[WorkspaceState], None] | None = (
            before_commit_hook
        )
        self._resources: dict[str, DriveResource] = {
            res.resource_id: res for res in initial_resources
        }
        self._csv_contents: dict[str, str] = {}
        self._backup_contents: dict[str, bytes] = {}
        self._state: WorkspaceState | None = None
        self._version_history: list[WorkspaceState] = []
        self._pending_delayed_csv: tuple[str, int] | None = None
        self._pending_disambiguation_by_scope: dict[str, PendingDisambiguation] = {}
        self._id_counter = 0

    def set_before_commit_hook(
        self, hook: Callable[[WorkspaceState], None] | None
    ) -> None:
        self.before_commit_hook = hook

    def _next_id(self, prefix: str) -> str:
        while True:
            self._id_counter += 1
            candidate = f"{prefix}-{self._id_counter}"
            if candidate not in self._resources:
                return candidate

    def _require_available(self) -> None:
        if self.faults.drive_unavailable:
            raise DriveUnavailableError.unavailable()

    def _require_state(self) -> WorkspaceState:
        if self._state is None:
            raise DatabaseRecoveryRequiredError.uninitialized()
        return self._state

    def _update_settings(self, settings: WorkspaceSettings) -> WorkspaceState:
        state = self._require_state()
        updated = replace(state, settings=settings)
        self._state = updated
        if self._version_history:
            self._version_history[-1] = updated
        return updated

    def _check_id_swap(
        self,
        expected_id: str,
        familiar_name: str,
        kind: DriveResourceKind,
        parent_id: str | None,
    ) -> None:
        for res in self._resources.values():
            if (
                not res.trashed
                and res.kind == kind
                and res.parent_id == parent_id
                and res.name == familiar_name
                and res.resource_id != expected_id
            ):
                raise ResourceIntegrityError.id_swapped(familiar_name)

    def _verify_owned_workspace_child(
        self,
        resource_id: str,
        familiar_name: str,
        kind: DriveResourceKind,
        settings: WorkspaceSettings,
        *,
        allow_missing: bool,
    ) -> DriveResource | None:
        self._check_id_swap(resource_id, familiar_name, kind, settings.folder_id)
        res = self._resources.get(resource_id)
        if res is None or res.trashed:
            if allow_missing:
                return None
            raise DatabaseRecoveryRequiredError.missing()
        if res.owner != settings.folder_owner:
            raise ResourceIntegrityError.owner_changed(familiar_name)
        if res.parent_id != settings.folder_id:
            raise ResourceIntegrityError.moved_outside_workspace(familiar_name)
        return res

    def _create_workspace_child(
        self, folder_id: str, spec: _ChildSpec, owner: str
    ) -> DriveResource:
        res = DriveResource(
            resource_id=self._next_id(spec.prefix),
            name=spec.name,
            kind=spec.kind,
            owner=owner,
            parent_id=folder_id,
        )
        self._resources[res.resource_id] = res
        return res

    def _resolve_root_folder(
        self, *, owner: str, preferred_folder_id: str | None
    ) -> tuple[DriveResource, bool]:
        root_candidates = [
            res
            for res in self._resources.values()
            if not res.trashed
            and res.kind == DriveResourceKind.FOLDER
            and res.parent_id is None
            and res.name == _WORKSPACE_FOLDER_NAME
        ]
        if preferred_folder_id is None and len(root_candidates) > 1:
            raise AmbiguousWorkspaceError.multiple_folders()

        if preferred_folder_id is not None:
            target = self._resources.get(preferred_folder_id)
            if (
                target is None
                or target.trashed
                or target.kind != DriveResourceKind.FOLDER
                or target.parent_id is not None
            ):
                raise ResourceIntegrityError.invalid_preferred_folder()
            if target.owner != owner:
                raise ResourceIntegrityError.owner_changed(_WORKSPACE_FOLDER_NAME)
            return target, False

        if len(root_candidates) == 1:
            folder = root_candidates[0]
            if folder.owner != owner:
                raise ResourceIntegrityError.owner_changed(_WORKSPACE_FOLDER_NAME)
            return folder, False

        folder = DriveResource(
            resource_id=self._next_id("folder"),
            name=_WORKSPACE_FOLDER_NAME,
            kind=DriveResourceKind.FOLDER,
            owner=owner,
            parent_id=None,
        )
        self._resources[folder.resource_id] = folder
        return folder, True

    def _resolve_or_create_child(
        self, *, folder_id: str, spec: _ChildSpec, owner: str
    ) -> tuple[DriveResource, bool]:
        matches = [
            res
            for res in self._resources.values()
            if not res.trashed
            and res.parent_id == folder_id
            and res.kind == spec.kind
            and res.name == spec.name
        ]
        if len(matches) > 1:
            raise AmbiguousWorkspaceError.multiple_resources(spec.name)
        if len(matches) == 1:
            child = matches[0]
            if child.owner != owner:
                raise ResourceIntegrityError.owner_changed(spec.name)
            return child, False

        return self._create_workspace_child(folder_id, spec, owner), True

    def rename_resource(self, resource_id: str, new_name: str) -> DriveResource:
        with self._lock:
            res = self._resources[resource_id]
            updated = replace(res, name=new_name)
            self._resources[resource_id] = updated
            return updated

    def swap_resource_with_new_id(
        self, resource_id: str, new_id: str | None = None
    ) -> DriveResource:
        with self._lock:
            res = self._resources.pop(resource_id)
            replacement_id = new_id or self._next_id("swapped")
            swapped = replace(res, resource_id=replacement_id)
            self._resources[replacement_id] = swapped
            if resource_id in self._csv_contents:
                self._csv_contents[replacement_id] = self._csv_contents.pop(resource_id)
            return swapped

    def change_resource_owner(self, resource_id: str, new_owner: str) -> DriveResource:
        with self._lock:
            res = self._resources[resource_id]
            updated = replace(res, owner=new_owner)
            self._resources[resource_id] = updated
            return updated

    def move_resource_outside_workspace(
        self, resource_id: str, new_parent_id: str = "external-folder"
    ) -> DriveResource:
        with self._lock:
            res = self._resources[resource_id]
            updated = replace(res, parent_id=new_parent_id)
            self._resources[resource_id] = updated
            return updated

    def delete_resource(self, resource_id: str, *, permanent: bool = True) -> None:
        with self._lock:
            if permanent:
                self._resources.pop(resource_id, None)
                self._csv_contents.pop(resource_id, None)
                self._backup_contents.pop(resource_id, None)
                return
            res = self._resources.get(resource_id)
            if res is not None:
                self._resources[resource_id] = replace(res, trashed=True)

    def corrupt_database(self) -> None:
        with self._lock:
            self.faults.database_corrupted = True

    def add_ambiguous_folder(
        self, *, owner: str = "user@example.com", name: str = "ReWord"
    ) -> DriveResource:
        with self._lock:
            folder = DriveResource(
                resource_id=self._next_id("folder"),
                name=name,
                kind=DriveResourceKind.FOLDER,
                owner=owner,
                parent_id=None,
            )
            self._resources[folder.resource_id] = folder
            return folder

    def list_resources(self) -> tuple[DriveResource, ...]:
        with self._lock:
            return tuple(self._resources.values())

    def get_resource(self, resource_id: str) -> DriveResource | None:
        with self._lock:
            return self._resources.get(resource_id)


class InMemoryDriveBackend(_InMemoryStorageBase):
    """In-memory Drive/Sheets gateway simulating resource guards and faults."""

    def verify_resource_guards(self) -> None:
        with self._lock:
            self._require_available()
            state = self._require_state()
            settings = state.settings

            self._check_id_swap(
                settings.folder_id,
                _WORKSPACE_FOLDER_NAME,
                DriveResourceKind.FOLDER,
                None,
            )
            folder = self._resources.get(settings.folder_id)
            if folder is None or folder.trashed:
                raise DatabaseRecoveryRequiredError.missing()
            if folder.owner != settings.folder_owner:
                raise ResourceIntegrityError.owner_changed(_WORKSPACE_FOLDER_NAME)
            if folder.parent_id is not None:
                raise ResourceIntegrityError.moved_outside_workspace(
                    _WORKSPACE_FOLDER_NAME
                )

            if self.faults.database_corrupted:
                raise DatabaseRecoveryRequiredError.corrupted()

            self._verify_owned_workspace_child(
                settings.database_id,
                _DATABASE_NAME,
                DriveResourceKind.SPREADSHEET,
                settings,
                allow_missing=False,
            )
            self._verify_owned_workspace_child(
                settings.csv_file_id,
                _CSV_NAME,
                DriveResourceKind.CSV_FILE,
                settings,
                allow_missing=True,
            )
            self._verify_owned_workspace_child(
                settings.backup_folder_id,
                _BACKUP_FOLDER_NAME,
                DriveResourceKind.FOLDER,
                settings,
                allow_missing=True,
            )
            self._verify_owned_workspace_child(
                settings.archive_folder_id,
                _ARCHIVE_FOLDER_NAME,
                DriveResourceKind.FOLDER,
                settings,
                allow_missing=True,
            )

    def _ensure_existing_child(
        self, *, resource_id: str, folder_id: str, spec: _ChildSpec, owner: str
    ) -> tuple[DriveResource, bool]:
        res = self._resources.get(resource_id)
        if res is None or res.trashed:
            return self._create_workspace_child(folder_id, spec, owner), True
        return res, False

    def _setup_existing_workspace(
        self, *, preferred_folder_id: str | None
    ) -> WorkspaceSetupResult:
        state = self._require_state()
        root_candidates = [
            res
            for res in self._resources.values()
            if not res.trashed
            and res.kind == DriveResourceKind.FOLDER
            and res.parent_id is None
            and res.name == _WORKSPACE_FOLDER_NAME
        ]
        if preferred_folder_id is None and len(root_candidates) > 1:
            raise AmbiguousWorkspaceError.multiple_folders()
        if (
            preferred_folder_id is not None
            and preferred_folder_id != state.settings.folder_id
        ):
            raise ResourceIntegrityError.workspace_folder_mismatch()

        self.verify_resource_guards()
        settings = state.settings
        existing = [_WORKSPACE_FOLDER_NAME, _DATABASE_NAME]
        created: list[str] = []

        backup_res, backup_created = self._ensure_existing_child(
            resource_id=settings.backup_folder_id,
            folder_id=settings.folder_id,
            spec=_ChildSpec(_BACKUP_FOLDER_NAME, DriveResourceKind.FOLDER, "backup"),
            owner=settings.folder_owner,
        )
        (created if backup_created else existing).append(_BACKUP_FOLDER_NAME)

        archive_res, archive_created = self._ensure_existing_child(
            resource_id=settings.archive_folder_id,
            folder_id=settings.folder_id,
            spec=_ChildSpec(_ARCHIVE_FOLDER_NAME, DriveResourceKind.FOLDER, "archive"),
            owner=settings.folder_owner,
        )
        (created if archive_created else existing).append(_ARCHIVE_FOLDER_NAME)

        csv_res, csv_created = self._ensure_existing_child(
            resource_id=settings.csv_file_id,
            folder_id=settings.folder_id,
            spec=_ChildSpec(_CSV_NAME, DriveResourceKind.CSV_FILE, "csv"),
            owner=settings.folder_owner,
        )
        if csv_created:
            self._csv_contents[csv_res.resource_id] = ""
            created.append(_CSV_NAME)
            new_csv_link = _make_csv_link(csv_res.resource_id)
        else:
            existing.append(_CSV_NAME)
            new_csv_link = settings.csv_link

        new_settings = replace(
            settings,
            backup_folder_id=backup_res.resource_id,
            archive_folder_id=archive_res.resource_id,
            csv_file_id=csv_res.resource_id,
            csv_link=new_csv_link,
        )
        if new_settings != settings:
            state = self._update_settings(new_settings)

        csv_verified = self._verify_or_sync_csv_during_setup(state)
        state = self._require_state()
        return WorkspaceSetupResult(
            settings=state.settings,
            created_resources=tuple(created),
            existing_resources=tuple(existing),
            csv_verified=csv_verified,
            needs_snapshot_prompt=state.settings.active_snapshot_id is None,
        )

    def _verify_or_sync_csv_during_setup(self, state: WorkspaceState) -> bool:
        expected_csv = _serialize_queue(state)
        current_csv = self._csv_contents.get(state.settings.csv_file_id)
        if (
            state.settings.csv_sync_state == CsvSyncState.SYNCED
            and current_csv == expected_csv
        ):
            return True
        try:
            self.write_csv(expected_csv, queue_revision=state.revision)
        except CsvWriteError:
            return False
        return True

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
            if self._state is not None:
                return self._setup_existing_workspace(
                    preferred_folder_id=preferred_folder_id
                )
            if self.faults.database_corrupted:
                raise DatabaseRecoveryRequiredError.corrupted()

            created: list[str] = []
            existing: list[str] = []
            folder, folder_created = self._resolve_root_folder(
                owner=owner, preferred_folder_id=preferred_folder_id
            )
            (created if folder_created else existing).append(_WORKSPACE_FOLDER_NAME)

            specs = (
                _ChildSpec(_BACKUP_FOLDER_NAME, DriveResourceKind.FOLDER, "backup"),
                _ChildSpec(_ARCHIVE_FOLDER_NAME, DriveResourceKind.FOLDER, "archive"),
                _ChildSpec(_DATABASE_NAME, DriveResourceKind.SPREADSHEET, "db"),
                _ChildSpec(_CSV_NAME, DriveResourceKind.CSV_FILE, "csv"),
            )
            resolved: dict[str, DriveResource] = {}
            for spec in specs:
                child, was_created = self._resolve_or_create_child(
                    folder_id=folder.resource_id, spec=spec, owner=owner
                )
                resolved[spec.name] = child
                (created if was_created else existing).append(spec.name)

            csv_file = resolved[_CSV_NAME]
            self._csv_contents.setdefault(csv_file.resource_id, "")
            settings = WorkspaceSettings(
                folder_id=folder.resource_id,
                folder_owner=owner,
                database_id=resolved[_DATABASE_NAME].resource_id,
                csv_file_id=csv_file.resource_id,
                csv_link=_make_csv_link(csv_file.resource_id),
                backup_folder_id=resolved[_BACKUP_FOLDER_NAME].resource_id,
                archive_folder_id=resolved[_ARCHIVE_FOLDER_NAME].resource_id,
                csv_sync_state=CsvSyncState.SYNCED,
                last_synced_queue_hash=compute_csv_sha256(""),
            )
            initial_state = WorkspaceState(settings=settings, revision=0)
            self._state = initial_state
            self._version_history.append(initial_state)

            csv_verified = self._verify_or_sync_csv_during_setup(initial_state)
            final_state = self._require_state()
            return WorkspaceSetupResult(
                settings=final_state.settings,
                created_resources=tuple(created),
                existing_resources=tuple(existing),
                csv_verified=csv_verified,
                needs_snapshot_prompt=final_state.settings.active_snapshot_id is None,
            )

    def load_state(self) -> WorkspaceState:
        with self._lock:
            self.verify_resource_guards()
            return self._require_state()

    def load_pending_disambiguation_context(
        self, *, chat_scope: str = ""
    ) -> PendingDisambiguation:
        with self._lock:
            if self._state is not None:
                self.verify_resource_guards()
            return self._pending_disambiguation_by_scope.get(
                chat_scope, PendingDisambiguation()
            )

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
            if self._state is not None:
                self.verify_resource_guards()
            cleaned = tuple(item for item in export_ids if item)
            cleaned_skips = tuple(s.strip() for s in skipped_card_ids if s.strip())
            if cleaned:
                self._pending_disambiguation_by_scope[chat_scope] = (
                    PendingDisambiguation(
                        export_ids=cleaned, skipped_card_ids=cleaned_skips
                    )
                )
            else:
                self._pending_disambiguation_by_scope.pop(chat_scope, None)

    def list_database_versions(self) -> tuple[WorkspaceState, ...]:
        with self._lock:
            self._require_available()
            return tuple(self._version_history)

    def commit_state(
        self, state: WorkspaceState, *, expected_revision: int | None = None
    ) -> WorkspaceState:
        hook = self.before_commit_hook
        if hook is not None:
            hook(state)
        with self._lock:
            self.verify_resource_guards()
            current = self._require_state()
            expected = (
                state.revision if expected_revision is None else expected_revision
            )
            if expected != current.revision:
                raise OptimisticLockError.conflict(expected, current.revision)
            committed = replace(state, revision=current.revision + 1)
            self._state = committed
            self._version_history.append(committed)
            if self.faults.fail_after_state_commit:
                self.faults.fail_after_state_commit = False
                raise LostWriteResponseError.after_commit(committed.revision)
            return committed

    def write_csv(self, csv_text: str, *, queue_revision: int) -> str:
        with self._lock:
            self.verify_resource_guards()
            state = self._require_state()
            csv_res = self._resources.get(state.settings.csv_file_id)
            if csv_res is None or csv_res.trashed:
                self._update_settings(
                    replace(state.settings, csv_sync_state=CsvSyncState.MISSING)
                )
                raise CsvWriteError.missing()

            if self.faults.fail_csv_write:
                self._update_settings(
                    replace(state.settings, csv_sync_state=CsvSyncState.STALE)
                )
                raise CsvWriteError.write_failed()

            if self.faults.delay_next_csv_write:
                self.faults.delay_next_csv_write = False
                self._pending_delayed_csv = (csv_text, queue_revision)
                self._update_settings(
                    replace(state.settings, csv_sync_state=CsvSyncState.UNVERIFIED)
                )
                raise CsvWriteError.delayed_unverified()

            if queue_revision < state.revision:
                self._update_settings(
                    replace(state.settings, csv_sync_state=CsvSyncState.STALE)
                )
                raise CsvWriteError.stale_revision(queue_revision, state.revision)

            expected_hash = compute_csv_sha256(csv_text)
            self._csv_contents[csv_res.resource_id] = csv_text
            written = self._csv_contents.get(csv_res.resource_id, "")
            if compute_csv_sha256(written) != expected_hash:
                self._update_settings(
                    replace(state.settings, csv_sync_state=CsvSyncState.UNVERIFIED)
                )
                raise CsvWriteError.verification_mismatch()

            self._update_settings(
                replace(
                    state.settings,
                    csv_sync_state=CsvSyncState.SYNCED,
                    last_synced_queue_hash=expected_hash,
                )
            )
            return state.settings.csv_link

    def rebuild_csv(self) -> str:
        with self._lock:
            state = self.load_state()
            csv_text = _serialize_queue(state)
            return self.write_csv(csv_text, queue_revision=state.revision)

    def restore_deleted_csv(self, *, confirmed: bool) -> tuple[str, bool]:
        with self._lock:
            self._require_available()
            if not confirmed:
                raise DestructiveConfirmationRequiredError.csv_restore()

            state = self.load_state()
            csv_res = self._resources.get(state.settings.csv_file_id)
            link_changed = False

            if csv_res is None:
                new_csv = self._create_workspace_child(
                    state.settings.folder_id,
                    _ChildSpec(_CSV_NAME, DriveResourceKind.CSV_FILE, "csv"),
                    state.settings.folder_owner,
                )
                self._csv_contents[new_csv.resource_id] = ""
                updated_settings = replace(
                    state.settings,
                    csv_file_id=new_csv.resource_id,
                    csv_link=_make_csv_link(new_csv.resource_id),
                )
                self._update_settings(updated_settings)
                link_changed = True
            elif csv_res.trashed:
                self._resources[csv_res.resource_id] = replace(csv_res, trashed=False)

            link = self.rebuild_csv()
            return link, link_changed

    def _verify_and_ensure_restore_targets(self, target: WorkspaceState) -> None:
        folder = self._resources.get(target.settings.folder_id)
        if folder is not None:
            if folder.owner != target.settings.folder_owner:
                raise ResourceIntegrityError.owner_changed(_WORKSPACE_FOLDER_NAME)
            if folder.parent_id is not None:
                raise ResourceIntegrityError.moved_outside_workspace(
                    _WORKSPACE_FOLDER_NAME
                )
        if folder is None or folder.trashed:
            self._resources[target.settings.folder_id] = DriveResource(
                resource_id=target.settings.folder_id,
                name=_WORKSPACE_FOLDER_NAME,
                kind=DriveResourceKind.FOLDER,
                owner=target.settings.folder_owner,
                parent_id=None,
            )

        db_res = self._resources.get(target.settings.database_id)
        if db_res is not None:
            if db_res.owner != target.settings.folder_owner:
                raise ResourceIntegrityError.owner_changed(_DATABASE_NAME)
            if db_res.parent_id != target.settings.folder_id:
                raise ResourceIntegrityError.moved_outside_workspace(_DATABASE_NAME)
        if db_res is None or db_res.trashed:
            self._resources[target.settings.database_id] = DriveResource(
                resource_id=target.settings.database_id,
                name=_DATABASE_NAME,
                kind=DriveResourceKind.SPREADSHEET,
                owner=target.settings.folder_owner,
                parent_id=target.settings.folder_id,
            )

    def restore_database_from_version(
        self, version_index: int = -1, *, confirmed: bool
    ) -> WorkspaceState:
        with self._lock:
            self._require_available()
            if not confirmed:
                raise DestructiveConfirmationRequiredError.database_restore()

            try:
                target = self._version_history[version_index]
            except IndexError as exc:
                raise DatabaseRecoveryRequiredError.no_version(version_index) from exc

            self._verify_and_ensure_restore_targets(target)

            self.faults.database_corrupted = False
            expected_csv = _serialize_queue(target)
            csv_res = self._resources.get(target.settings.csv_file_id)
            if csv_res is None or csv_res.trashed:
                sync_state = CsvSyncState.MISSING
            elif self._csv_contents.get(csv_res.resource_id) == expected_csv:
                sync_state = CsvSyncState.SYNCED
            else:
                sync_state = CsvSyncState.STALE

            restored = replace(
                target, settings=replace(target.settings, csv_sync_state=sync_state)
            )
            self._state = restored
            self._version_history.append(restored)
            return restored

    def read_csv(self) -> str:
        with self._lock:
            self.verify_resource_guards()
            state = self._require_state()
            csv_res = self._resources.get(state.settings.csv_file_id)
            if csv_res is None or csv_res.trashed:
                self._update_settings(
                    replace(state.settings, csv_sync_state=CsvSyncState.MISSING)
                )
                raise CsvWriteError.missing()
            return self._csv_contents.get(csv_res.resource_id, "")

    def get_verified_csv_link(self) -> str | None:
        with self._lock:
            try:
                self.verify_resource_guards()
            except WorkspaceError:
                return None
            state = self._state
            if state is None:
                return None
            csv_res = self._resources.get(state.settings.csv_file_id)
            if csv_res is None or csv_res.trashed:
                return None
            if state.settings.csv_sync_state != CsvSyncState.SYNCED:
                return None
            expected_csv = _serialize_queue(state)
            if self._csv_contents.get(csv_res.resource_id) != expected_csv:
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
            if self._state is None:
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
            except WorkspaceError as exc:
                return WorkspaceStatus(
                    db_available=False,
                    csv_sync_state=CsvSyncState.UNVERIFIED,
                    csv_link=None,
                    queue_size=0,
                    active_snapshot_id=self._state.settings.active_snapshot_id,
                    snapshot_age_days=None,
                    snapshot_missing=self._state.settings.active_snapshot_id is None,
                    warnings=(str(exc),),
                )

            state = self._state
            queue_size = sum(
                1 for card in state.cards if card.state == CardQueueState.QUEUED
            )
            snapshot_missing, snapshot_age_days, warnings = _compute_snapshot_status(
                state, now
            )
            csv_res = self._resources.get(state.settings.csv_file_id)
            if csv_res is None or csv_res.trashed:
                csv_sync_state = CsvSyncState.MISSING
                csv_link: str | None = None
                warnings.append("ReWord.csv is missing; restore or rebuild from queue")
            else:
                csv_sync_state = state.settings.csv_sync_state
                expected_csv = _serialize_queue(state)
                if (
                    csv_sync_state == CsvSyncState.SYNCED
                    and self._csv_contents.get(csv_res.resource_id) != expected_csv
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
            state = self._require_state()
            settings = state.settings
            if owner != settings.folder_owner:
                raise ResourceIntegrityError.owner_changed(_BACKUP_FOLDER_NAME)

            backup_folder = self._resources.get(settings.backup_folder_id)
            if (
                backup_folder is None
                or backup_folder.trashed
                or backup_folder.parent_id != settings.folder_id
                or backup_folder.owner != settings.folder_owner
            ):
                raise ResourceIntegrityError.backup_folder_invalid()

            backup_res = DriveResource(
                resource_id=self._next_id("backup-file"),
                name=filename,
                kind=DriveResourceKind.BACKUP_FILE,
                owner=owner,
                parent_id=backup_folder.resource_id,
            )
            self._resources[backup_res.resource_id] = backup_res
            self._backup_contents[backup_res.resource_id] = content
            return backup_res

    def trash_backup_copy(self, file_id: str, *, confirmed: bool) -> DriveResource:
        with self._lock:
            self._require_available()
            if not confirmed:
                raise DestructiveConfirmationRequiredError.backup_trash()
            self.verify_resource_guards()
            state = self._require_state()
            settings = state.settings

            target = self._resources.get(file_id)
            if target is None:
                raise ResourceIntegrityError.backup_not_found(file_id)
            if (
                target.kind != DriveResourceKind.BACKUP_FILE
                or target.parent_id != settings.backup_folder_id
                or target.owner != settings.folder_owner
            ):
                raise ResourceIntegrityError.outside_backup_folder()

            trashed_res = replace(target, trashed=True)
            self._resources[file_id] = trashed_res
            return trashed_res

    def flush_delayed_csv_write(self) -> CsvSyncState | None:
        with self._lock:
            self._require_available()
            if self._pending_delayed_csv is None:
                return None

            delayed_text, delayed_revision = self._pending_delayed_csv
            self._pending_delayed_csv = None
            self.verify_resource_guards()
            state = self._require_state()
            csv_res = self._resources.get(state.settings.csv_file_id)
            if csv_res is None or csv_res.trashed:
                self._update_settings(
                    replace(state.settings, csv_sync_state=CsvSyncState.MISSING)
                )
                raise CsvWriteError.missing()

            self._csv_contents[csv_res.resource_id] = delayed_text
            expected_csv = _serialize_queue(state)
            is_stale = delayed_revision < state.revision or compute_csv_sha256(
                delayed_text
            ) != compute_csv_sha256(expected_csv)
            if is_stale:
                self._update_settings(
                    replace(state.settings, csv_sync_state=CsvSyncState.STALE)
                )
                return CsvSyncState.STALE

            self._update_settings(
                replace(
                    state.settings,
                    csv_sync_state=CsvSyncState.SYNCED,
                    last_synced_queue_hash=compute_csv_sha256(delayed_text),
                )
            )
            return CsvSyncState.SYNCED

    @staticmethod
    def export_sheet_rows(state: WorkspaceState) -> dict[str, list[dict[str, str]]]:
        return build_sheet_rows(state)
