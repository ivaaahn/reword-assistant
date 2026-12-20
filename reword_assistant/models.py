from dataclasses import KW_ONLY, dataclass
from enum import StrEnum, auto
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import date, datetime


class Priority(StrEnum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class CefrLevel(StrEnum):
    A1 = "A1"
    A2 = "A2"
    B1 = "B1"
    B2 = "B2"
    C1 = "C1"
    C2 = "C2"


class PartOfSpeech(StrEnum):
    VERB = auto()
    NOUN = auto()
    PHRASAL_VERB = auto()
    EXPRESSION = auto()
    GRAMMAR = auto()
    ADJECTIVE = auto()
    ADVERB = auto()


class CardQueueState(StrEnum):
    QUEUED = auto()
    IMPORTED = auto()
    REMOVED = auto()


class ExportItemStatus(StrEnum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    SKIPPED = "skipped"
    SUPERSEDED_TO_REVIEW = "superseded_to_review"
    RECONCILED_BY_SNAPSHOT = "reconciled_by_snapshot"


class Severity(StrEnum):
    CRITICAL = auto()
    HIGH = auto()
    MEDIUM = auto()
    LOW = auto()


class Confidence(StrEnum):
    HIGH = auto()
    MEDIUM = auto()
    LOW = auto()


class ReviewDecisionStatus(StrEnum):
    OPEN = auto()
    APPROVED = auto()
    REJECTED = auto()
    APPLIED = auto()


class HistoryAction(StrEnum):
    SETUP = auto()
    ADD = auto()
    REPEAT_REQUEST = auto()
    EDIT = auto()
    REMOVE = auto()
    EXPORT = auto()
    EMERGENCY_EXPORT = auto()
    CONFIRM_IMPORT = auto()
    RECONCILE = auto()
    UNDO = auto()
    IGNORE = auto()
    REVIEW_DECISION = auto()
    SNAPSHOT_IMPORT = auto()
    SNAPSHOT_ROTATE = auto()
    SPEECH_OBSERVATION = auto()


class SourceKind(StrEnum):
    DIALOGUE = auto()
    LIST = auto()
    MESSAGE = auto()
    ARTICLE = auto()
    SUBTITLES = auto()
    PDF = auto()
    SCREENSHOT = auto()
    PHOTO = auto()


class BatchOutcomeKind(StrEnum):
    ADDED = auto()
    ALREADY_EXISTS = auto()
    NEEDS_CLARIFICATION = auto()
    NEEDS_P4_CONFIRMATION = auto()
    FAILED = auto()


class MatchDisposition(StrEnum):
    NONE = auto()
    EXACT_UNIT = auto()
    BUILT_IN_RECOMMEND_STUDY = auto()
    BUILT_IN_UNSUITABLE = auto()
    STUDIED_OK = auto()
    STUDIED_NEEDS_REVIEW = auto()
    POLYSEMOUS_PARTIAL = auto()
    AMBIGUOUS = auto()


class CsvSyncState(StrEnum):
    SYNCED = auto()
    STALE = auto()
    MISSING = auto()
    UNVERIFIED = auto()


class DriveResourceKind(StrEnum):
    FOLDER = auto()
    SPREADSHEET = auto()
    CSV_FILE = auto()
    BACKUP_FILE = auto()


@dataclass(frozen=True, slots=True)
class CardPayload:
    """Seven CSV fields in exact ReWord import order."""

    study_form: str
    ipa: str
    translation_ru: str
    example1_en: str
    example1_ru: str
    example2_en: str
    example2_ru: str

    def to_row(self) -> tuple[str, str, str, str, str, str, str]:
        return (
            self.study_form,
            self.ipa,
            self.translation_ru,
            self.example1_en,
            self.example1_ru,
            self.example2_en,
            self.example2_ru,
        )


@dataclass(frozen=True, slots=True)
class CardLinguistics:
    priority: Priority
    cefr: CefrLevel
    part_of_speech: PartOfSpeech
    sense_key: str
    sense_gloss: str
    frequency_note: str = ""
    explanation: str = ""
    grammar_rule: str = ""
    synonyms: tuple[str, ...] = ()
    antonyms: tuple[str, ...] = ()
    common_mistakes: tuple[str, ...] = ()
    british_variant: str | None = None


@dataclass(frozen=True, slots=True)
class EncounterContext:
    topic: str
    phrase: str
    chat_id: str = ""


@dataclass(frozen=True, slots=True)
class CardMetadata:
    linguistics: CardLinguistics
    context: EncounterContext | None = None
    alternative_examples: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class CardVersion:
    version_id: str
    version_number: int
    payload: CardPayload
    metadata: CardMetadata
    created_at: datetime
    operation_id: str


@dataclass(frozen=True, slots=True)
class QueueCard:
    card_id: str
    unit_key: str
    state: CardQueueState
    current_version: CardVersion
    versions: tuple[CardVersion, ...]
    request_count: int
    created_at: datetime
    updated_at: datetime
    extra_contexts: tuple[EncounterContext, ...] = ()


@dataclass(frozen=True, slots=True)
class ExportItem:
    card_id: str
    version_id: str
    version_number: int
    study_form: str
    translation_ru: str
    payload: CardPayload


@dataclass(frozen=True, slots=True)
class ExportRecord:
    export_id: str
    created_at: datetime
    items: tuple[ExportItem, ...]
    confirmed_version_ids: frozenset[str]
    csv_sha256: str
    _: KW_ONLY
    is_emergency: bool = False
    item_statuses: tuple[tuple[str, ExportItemStatus], ...] = ()

    def status_for_version(self, version_id: str) -> ExportItemStatus:
        for vid, status in self.item_statuses:
            if vid == version_id:
                return status
        if version_id in self.confirmed_version_ids:
            return ExportItemStatus.CONFIRMED
        return ExportItemStatus.PENDING


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    operation_id: str
    action: HistoryAction
    timestamp: datetime
    chat_id: str
    summary: str
    card_id: str | None = None
    version_id: str | None = None
    previous_version_id: str | None = None
    previous_state: CardQueueState | None = None


@dataclass(frozen=True, slots=True)
class ReWordCard:
    reword_id: str
    payload: CardPayload
    categories: frozenset[str]
    _: KW_ONLY
    is_custom: bool
    is_gpt: bool
    has_history: bool
    event_count: int = 0
    last_event_at: datetime | None = None
    raw_flags: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class StudyEvent:
    event_id: str
    reword_id: str
    occurred_at: datetime
    raw_outcome: str = ""


@dataclass(frozen=True, slots=True)
class DailyGoalRecord:
    goal_date: date
    target_count: int


@dataclass(frozen=True, slots=True)
class SnapshotRecord:
    snapshot_id: str
    file_id: str
    filename: str
    captured_at: datetime | None
    sha256: str
    cards: tuple[ReWordCard, ...]
    events: tuple[StudyEvent, ...]
    daily_goals: tuple[DailyGoalRecord, ...]
    _: KW_ONLY
    chronology_known: bool
    verified_flag_semantics: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ReviewFinding:
    finding_id: str
    card_ref: str
    card_version_ref: str
    field_name: str
    original_text: str
    suggested_text: str
    reason: str
    severity: Severity
    confidence: Confidence
    study_priority: Priority
    category: str
    decision: ReviewDecisionStatus
    manual_edit_text: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class SpeechObservation:
    observation_id: str
    topic: str
    difficulty_summary: str
    user_pattern: str
    natural_us_variant: str
    recorded_at: datetime
    source_chat_id: str


@dataclass(frozen=True, slots=True)
class IgnoredSense:
    unit_key: str
    expression: str
    sense_key: str
    reason: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class WorkspaceSettings:
    folder_id: str
    folder_owner: str
    database_id: str
    csv_file_id: str
    csv_link: str
    backup_folder_id: str
    archive_folder_id: str
    active_snapshot_id: str | None = None
    csv_sync_state: CsvSyncState = CsvSyncState.SYNCED
    last_synced_queue_hash: str = ""
    stale_snapshot_reminded_for: str | None = None
    schema_version: str = "1.0.0"
