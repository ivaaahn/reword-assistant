import hashlib
import operator
import sqlite3
from contextlib import closing
from dataclasses import KW_ONLY, dataclass, replace
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Self
from urllib.parse import quote, unquote

from reword_assistant.csv_codec import PAYLOAD_FIELD_NAMES
from reword_assistant.models import (
    CardPayload,
    CardQueueState,
    Confidence,
    DailyGoalRecord,
    QueueCard,
    ReviewDecisionStatus,
    ReviewFinding,
    ReWordCard,
    Severity,
    SnapshotRecord,
    StudyEvent,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from reword_assistant.models import ExportRecord

TARGET_VERIFIED_BACKUPS = 3
STALE_SNAPSHOT_DAYS = 30

_HASH_CHUNK_SIZE = 65536
_TBL_METADATA = "metadata"
_TBL_CARDS = "cards"
_TBL_CATEGORIES = "categories"
_TBL_CARD_CATEGORIES = "card_categories"
_TBL_STUDY_EVENTS = "study_events"
_TBL_DAILY_GOALS = "daily_goals"
_TBL_SQLITE_MASTER = "sqlite_master"

_REQUIRED_TABLES: frozenset[str] = frozenset({
    _TBL_METADATA,
    _TBL_CARDS,
    _TBL_CATEGORIES,
    _TBL_CARD_CATEGORIES,
    _TBL_STUDY_EVENTS,
    _TBL_DAILY_GOALS,
})
_VALID_CHRONOLOGY_CHOICES: frozenset[str] = frozenset({"use_new", "keep_current"})
_PAIR_LEN = 2
_CARD_COL_COUNT = 14
_EVENT_COL_COUNT = 4
_GOAL_COL_COUNT = 2


class SnapshotError(ValueError):
    """Base error for ReWord SQLite snapshot loading and processing."""

    @classmethod
    def missing_file(cls, db_path: Path) -> Self:
        return cls(f"Snapshot file does not exist: {db_path}")

    @classmethod
    def invalid_chronology_choice(cls, choice: str) -> Self:
        msg = (
            f"Invalid chronology_choice {choice!r}; "
            "expected 'use_new' or 'keep_current'"
        )
        return cls(msg)


class CorruptedSnapshotError(SnapshotError):
    """Raised when a SQLite snapshot fails integrity, schema, or decoding checks."""

    @classmethod
    def from_sqlite_error(cls, exc: sqlite3.Error) -> Self:
        return cls(f"SQLite snapshot error: {exc}")

    @classmethod
    def integrity_failed(cls, detail: str) -> Self:
        return cls(f"SQLite PRAGMA integrity_check failed: {detail}")

    @classmethod
    def missing_tables(cls, missing: set[str]) -> Self:
        names = ", ".join(sorted(missing))
        return cls(f"Snapshot is missing required tables: {names}")

    @classmethod
    def invalid_column(cls, column_name: str) -> Self:
        return cls(f"Unexpected value type in snapshot column {column_name!r}")

    @classmethod
    def invalid_row_shape(cls, table_name: str, expected: int, actual: int) -> Self:
        return cls(
            f"Table {table_name!r} returned {actual} columns; expected {expected}"
        )

    @classmethod
    def invalid_timestamp(cls, field_name: str, raw_value: str) -> Self:
        return cls(f"Invalid ISO timestamp in {field_name!r}: {raw_value!r}")

    @classmethod
    def invalid_date(cls, raw_value: str) -> Self:
        return cls(f"Invalid ISO date in daily_goals.goal_date: {raw_value!r}")

    @classmethod
    def invalid_raw_flags(cls, raw_flags_text: str) -> Self:
        return cls(f"Malformed raw_flags_text: {raw_flags_text!r}")

    @classmethod
    def hash_changed(cls) -> Self:
        return cls("Snapshot file SHA-256 changed during read-only inspection")


@dataclass(frozen=True, slots=True)
class CardFieldEdit:
    """Field-level content differences for a single ReWord card."""

    reword_id: str
    study_form: str
    changed_fields: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True, slots=True)
class CategoryChange:
    """Category membership changes for a single ReWord card."""

    reword_id: str
    study_form: str
    added_categories: frozenset[str]
    removed_categories: frozenset[str]


@dataclass(frozen=True, slots=True)
class ProgressChange:
    """Study-event count and timestamp changes for a single ReWord card."""

    reword_id: str
    study_form: str
    old_event_count: int
    new_event_count: int
    old_last_event_at: datetime | None
    new_last_event_at: datetime | None


@dataclass(frozen=True, slots=True)
class SnapshotDiff:
    """Structured diff between two snapshots."""

    added: tuple[ReWordCard, ...]
    removed: tuple[ReWordCard, ...]
    field_edits: tuple[CardFieldEdit, ...]
    category_changes: tuple[CategoryChange, ...]
    progress_changes: tuple[ProgressChange, ...]
    _: KW_ONLY
    is_initial_baseline: bool


@dataclass(frozen=True, slots=True)
class RotationProposal:
    """Proposal to move the oldest verified backup to Trash."""

    candidate_to_trash: SnapshotRecord
    kept_backups: tuple[SnapshotRecord, ...]
    message: str


@dataclass(frozen=True, slots=True)
class SnapshotIngestResult:
    """Outcome of validating and indexing a candidate snapshot."""

    accepted: bool
    needs_chronology_choice: bool
    reason: str
    active_snapshot: SnapshotRecord | None
    diff: SnapshotDiff | None
    rotation_proposal: RotationProposal | None


@dataclass(frozen=True, slots=True)
class ReconcileConflict:
    """Content discrepancy preventing automatic closure of a queued card."""

    card_id: str
    study_form: str
    queued_version_id: str
    reword_id: str
    differences: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReconcileResult:
    """Outcome of reconciling queued cards against a verified snapshot."""

    matched_card_ids: tuple[str, ...]
    old_version_matched_routed_to_review: tuple[tuple[str, str], ...]
    conflicts: tuple[ReconcileConflict, ...]
    remaining_card_ids: tuple[str, ...]
    updated_cards: tuple[QueueCard, ...]
    new_review_findings: tuple[ReviewFinding, ...]


class _TypedCursor(sqlite3.Cursor):
    """SQLite cursor returning object-typed row tuples without exposing Any."""

    def fetch_rows(self) -> list[tuple[object, ...]]:
        rows: list[tuple[object, ...]] = list(self)
        return rows


@dataclass(frozen=True, slots=True)
class _RawSnapshotContents:
    metadata: dict[str, str]
    cards: tuple[ReWordCard, ...]
    events: tuple[StudyEvent, ...]
    daily_goals: tuple[DailyGoalRecord, ...]


def _query_rows(conn: sqlite3.Connection, sql: str) -> list[tuple[object, ...]]:
    cursor = conn.cursor(_TypedCursor)
    cursor.execute(sql)
    return cursor.fetch_rows()


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _parse_iso_utc(raw: str, *, field_name: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise CorruptedSnapshotError.invalid_timestamp(field_name, raw) from exc
    return _to_utc(parsed)


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _encode_raw_flags(flags: tuple[tuple[str, str], ...]) -> str:
    if not flags:
        return ""
    return "|".join(
        f"{quote(key, safe='')}={quote(val, safe='')}" for key, val in flags
    )


def _decode_raw_flags(raw_flags_text: str) -> tuple[tuple[str, str], ...]:
    if not raw_flags_text:
        return ()
    pairs: list[tuple[str, str]] = []
    for part in raw_flags_text.split("|"):
        key_enc, sep, val_enc = part.partition("=")
        if not sep:
            raise CorruptedSnapshotError.invalid_raw_flags(raw_flags_text)
        pairs.append((unquote(key_enc), unquote(val_enc)))
    return tuple(pairs)


def _as_str(value: object, column_name: str) -> str:
    if not isinstance(value, str):
        raise CorruptedSnapshotError.invalid_column(column_name)
    return value


def _as_optional_str(value: object, column_name: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise CorruptedSnapshotError.invalid_column(column_name)
    return value


def _as_int(value: object, column_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CorruptedSnapshotError.invalid_column(column_name)
    return value


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute(
        "CREATE TABLE cards ("
        "reword_id TEXT PRIMARY KEY, "
        "study_form TEXT NOT NULL, "
        "ipa TEXT NOT NULL, "
        "translation_ru TEXT NOT NULL, "
        "example1_en TEXT NOT NULL, "
        "example1_ru TEXT NOT NULL, "
        "example2_en TEXT NOT NULL, "
        "example2_ru TEXT NOT NULL, "
        "is_custom INTEGER NOT NULL, "
        "is_gpt INTEGER NOT NULL, "
        "has_history INTEGER NOT NULL, "
        "event_count INTEGER NOT NULL, "
        "last_event_at TEXT, "
        "raw_flags_text TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE categories ("
        "category_id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "name TEXT UNIQUE NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE card_categories ("
        "reword_id TEXT NOT NULL, "
        "category_id INTEGER NOT NULL, "
        "PRIMARY KEY (reword_id, category_id))"
    )
    conn.execute(
        "CREATE TABLE study_events ("
        "event_id TEXT PRIMARY KEY, "
        "reword_id TEXT NOT NULL, "
        "occurred_at TEXT NOT NULL, "
        "raw_outcome TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE daily_goals ("
        "goal_date TEXT PRIMARY KEY, "
        "target_count INTEGER NOT NULL)"
    )


def create_synthetic_reword_sqlite(  # ruff: ignore[too-many-parameters]
    db_path: Path,
    *,
    cards: Sequence[ReWordCard],
    events: Sequence[StudyEvent] = (),
    daily_goals: Sequence[DailyGoalRecord] = (),
    backup_created_at: datetime | None = None,
    verified_flag_semantics: frozenset[str] = frozenset(),
) -> Path:
    """Create a synthetic ReWord-like SQLite snapshot database for testing.

    Returns:
        Path to the created SQLite database file.

    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        _create_schema(conn)
        if backup_created_at is not None:
            conn.execute(
                "INSERT INTO metadata (key, value) VALUES (?, ?)",
                ("backup_created_at", _to_utc(backup_created_at).isoformat()),
            )
        if verified_flag_semantics:
            conn.execute(
                "INSERT INTO metadata (key, value) VALUES (?, ?)",
                ("verified_flag_semantics", ",".join(sorted(verified_flag_semantics))),
            )

        category_names = sorted({cat for card in cards for cat in card.categories})
        category_ids: dict[str, int] = {}
        for idx, name in enumerate(category_names, start=1):
            conn.execute(
                "INSERT INTO categories (category_id, name) VALUES (?, ?)", (idx, name)
            )
            category_ids[name] = idx

        for card in cards:
            last_ev = (
                _to_utc(card.last_event_at).isoformat()
                if card.last_event_at is not None
                else None
            )
            conn.execute(
                "INSERT INTO cards ("
                "reword_id, study_form, ipa, translation_ru, "
                "example1_en, example1_ru, example2_en, example2_ru, "
                "is_custom, is_gpt, has_history, event_count, last_event_at, "
                "raw_flags_text"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    card.reword_id,
                    card.payload.study_form,
                    card.payload.ipa,
                    card.payload.translation_ru,
                    card.payload.example1_en,
                    card.payload.example1_ru,
                    card.payload.example2_en,
                    card.payload.example2_ru,
                    int(card.is_custom),
                    int(card.is_gpt),
                    int(card.has_history),
                    card.event_count,
                    last_ev,
                    _encode_raw_flags(card.raw_flags),
                ),
            )
            for cat in sorted(card.categories):
                conn.execute(
                    "INSERT INTO card_categories (reword_id, category_id) "
                    "VALUES (?, ?)",
                    (card.reword_id, category_ids[cat]),
                )

        for event in events:
            conn.execute(
                "INSERT INTO study_events "
                "(event_id, reword_id, occurred_at, raw_outcome) "
                "VALUES (?, ?, ?, ?)",
                (
                    event.event_id,
                    event.reword_id,
                    _to_utc(event.occurred_at).isoformat(),
                    event.raw_outcome,
                ),
            )

        for goal in daily_goals:
            conn.execute(
                "INSERT INTO daily_goals (goal_date, target_count) VALUES (?, ?)",
                (goal.goal_date.isoformat(), goal.target_count),
            )

        conn.commit()
    finally:
        conn.close()

    return db_path


def _verify_integrity_and_tables(conn: sqlite3.Connection) -> None:
    integrity_rows = _query_rows(conn, "PRAGMA integrity_check")
    if (
        len(integrity_rows) != 1
        or len(integrity_rows[0]) != 1
        or not isinstance(integrity_rows[0][0], str)
        or integrity_rows[0][0].lower() != "ok"
    ):
        detail = ", ".join(str(row) for row in integrity_rows)
        raise CorruptedSnapshotError.integrity_failed(detail)

    table_rows = _query_rows(
        conn, "SELECT name FROM sqlite_master WHERE type = 'table'"
    )
    existing_tables: set[str] = set()
    col_name = "sqlite_master.name"
    for row in table_rows:
        if len(row) != 1:
            raise CorruptedSnapshotError.invalid_row_shape(
                _TBL_SQLITE_MASTER, 1, len(row)
            )
        existing_tables.add(_as_str(row[0], col_name))

    missing = set(_REQUIRED_TABLES) - existing_tables
    if missing:
        raise CorruptedSnapshotError.missing_tables(missing)


def _read_metadata(conn: sqlite3.Connection) -> dict[str, str]:
    rows = _query_rows(conn, "SELECT key, value FROM metadata")
    metadata: dict[str, str] = {}
    key_col = "metadata.key"
    val_col = "metadata.value"
    for row in rows:
        if len(row) != _PAIR_LEN:
            raise CorruptedSnapshotError.invalid_row_shape(
                _TBL_METADATA, _PAIR_LEN, len(row)
            )
        key = _as_str(row[0], key_col)
        val = _as_str(row[1], val_col)
        metadata[key] = val
    return metadata


def _read_card_categories(conn: sqlite3.Connection) -> dict[str, set[str]]:
    rows = _query_rows(
        conn,
        "SELECT cc.reword_id, c.name "
        "FROM card_categories AS cc "
        "JOIN categories AS c ON c.category_id = cc.category_id "
        "ORDER BY cc.reword_id, c.name",
    )
    by_card: dict[str, set[str]] = {}
    id_col = "card_categories.reword_id"
    name_col = "categories.name"
    for row in rows:
        if len(row) != _PAIR_LEN:
            raise CorruptedSnapshotError.invalid_row_shape(
                _TBL_CARD_CATEGORIES, _PAIR_LEN, len(row)
            )
        reword_id = _as_str(row[0], id_col)
        cat_name = _as_str(row[1], name_col)
        by_card.setdefault(reword_id, set()).add(cat_name)
    return by_card


def _read_cards(
    conn: sqlite3.Connection, categories_by_card: dict[str, set[str]]
) -> tuple[ReWordCard, ...]:
    rows = _query_rows(
        conn,
        "SELECT reword_id, study_form, ipa, translation_ru, "
        "example1_en, example1_ru, example2_en, example2_ru, "
        "is_custom, is_gpt, has_history, event_count, last_event_at, "
        "raw_flags_text "
        "FROM cards ORDER BY reword_id",
    )
    cards: list[ReWordCard] = []
    last_event_field = "cards.last_event_at"
    for row in rows:
        if len(row) != _CARD_COL_COUNT:
            raise CorruptedSnapshotError.invalid_row_shape(
                _TBL_CARDS, _CARD_COL_COUNT, len(row)
            )
        reword_id = _as_str(row[0], "cards.reword_id")
        payload = CardPayload(
            study_form=_as_str(row[1], "cards.study_form"),
            ipa=_as_str(row[2], "cards.ipa"),
            translation_ru=_as_str(row[3], "cards.translation_ru"),
            example1_en=_as_str(row[4], "cards.example1_en"),
            example1_ru=_as_str(row[5], "cards.example1_ru"),
            example2_en=_as_str(row[6], "cards.example2_en"),
            example2_ru=_as_str(row[7], "cards.example2_ru"),
        )
        last_event_raw = _as_optional_str(row[12], last_event_field)
        last_event_at = (
            _parse_iso_utc(last_event_raw, field_name=last_event_field)
            if last_event_raw is not None and last_event_raw.strip()
            else None
        )
        cards.append(
            ReWordCard(
                reword_id=reword_id,
                payload=payload,
                categories=frozenset(categories_by_card.get(reword_id, ())),
                is_custom=bool(_as_int(row[8], "cards.is_custom")),
                is_gpt=bool(_as_int(row[9], "cards.is_gpt")),
                has_history=bool(_as_int(row[10], "cards.has_history")),
                event_count=_as_int(row[11], "cards.event_count"),
                last_event_at=last_event_at,
                raw_flags=_decode_raw_flags(_as_str(row[13], "cards.raw_flags_text")),
            )
        )
    return tuple(cards)


def _read_study_events(conn: sqlite3.Connection) -> tuple[StudyEvent, ...]:
    rows = _query_rows(
        conn,
        "SELECT event_id, reword_id, occurred_at, raw_outcome "
        "FROM study_events ORDER BY occurred_at, event_id",
    )
    events: list[StudyEvent] = []
    occurred_col = "study_events.occurred_at"
    for row in rows:
        if len(row) != _EVENT_COL_COUNT:
            raise CorruptedSnapshotError.invalid_row_shape(
                _TBL_STUDY_EVENTS, _EVENT_COL_COUNT, len(row)
            )
        events.append(
            StudyEvent(
                event_id=_as_str(row[0], "study_events.event_id"),
                reword_id=_as_str(row[1], "study_events.reword_id"),
                occurred_at=_parse_iso_utc(
                    _as_str(row[2], occurred_col), field_name=occurred_col
                ),
                raw_outcome=_as_str(row[3], "study_events.raw_outcome"),
            )
        )
    return tuple(events)


def _read_daily_goals(conn: sqlite3.Connection) -> tuple[DailyGoalRecord, ...]:
    rows = _query_rows(
        conn, "SELECT goal_date, target_count FROM daily_goals ORDER BY goal_date"
    )
    goals: list[DailyGoalRecord] = []
    for row in rows:
        if len(row) != _GOAL_COL_COUNT:
            raise CorruptedSnapshotError.invalid_row_shape(
                _TBL_DAILY_GOALS, _GOAL_COL_COUNT, len(row)
            )
        goal_date_raw = _as_str(row[0], "daily_goals.goal_date")
        try:
            goal_date = date.fromisoformat(goal_date_raw)
        except ValueError as exc:
            raise CorruptedSnapshotError.invalid_date(goal_date_raw) from exc
        target_count = _as_int(row[1], "daily_goals.target_count")
        goals.append(DailyGoalRecord(goal_date=goal_date, target_count=target_count))
    return tuple(goals)


def _read_snapshot_contents(conn: sqlite3.Connection) -> _RawSnapshotContents:
    _verify_integrity_and_tables(conn)
    metadata = _read_metadata(conn)
    categories_by_card = _read_card_categories(conn)
    cards = _read_cards(conn, categories_by_card)
    events = _read_study_events(conn)
    daily_goals = _read_daily_goals(conn)
    return _RawSnapshotContents(
        metadata=metadata, cards=cards, events=events, daily_goals=daily_goals
    )


def load_sqlite_snapshot(
    db_path: Path,
    *,
    snapshot_id: str,
    file_id: str,
    expected_captured_at: datetime | None = None,
) -> SnapshotRecord:
    """Load a SQLite snapshot in strict read-only mode without modifying the file.

    Returns:
        Verified SnapshotRecord populated from the SQLite database.

    Raises:
        SnapshotError: If the snapshot file does not exist.
        CorruptedSnapshotError: If SQLite integrity, schema, data, or hash check fails.

    """
    if not db_path.is_file():
        msg = f"Snapshot file does not exist: {db_path}"
        raise SnapshotError(msg)

    sha256_before = _compute_file_sha256(db_path)
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            contents = _read_snapshot_contents(conn)
    except sqlite3.Error as exc:
        msg = f"SQLite snapshot error: {exc}"
        raise CorruptedSnapshotError(msg) from exc

    sha256_after = _compute_file_sha256(db_path)
    if sha256_after != sha256_before:
        msg = "Snapshot file SHA-256 changed during read-only inspection"
        raise CorruptedSnapshotError(msg)

    backup_created_raw = contents.metadata.get("backup_created_at", "").strip()
    if backup_created_raw:
        captured_at: datetime | None = _parse_iso_utc(
            backup_created_raw, field_name="metadata.backup_created_at"
        )
        chronology_known = True
    elif expected_captured_at is not None:
        captured_at = _to_utc(expected_captured_at)
        chronology_known = True
    else:
        captured_at = None
        chronology_known = False

    flags_raw = contents.metadata.get("verified_flag_semantics", "")
    verified_flag_semantics = frozenset(
        item.strip() for item in flags_raw.split(",") if item.strip()
    )

    return SnapshotRecord(
        snapshot_id=snapshot_id,
        file_id=file_id,
        filename=db_path.name,
        captured_at=captured_at,
        sha256=sha256_before,
        cards=contents.cards,
        events=contents.events,
        daily_goals=contents.daily_goals,
        chronology_known=chronology_known,
        verified_flag_semantics=verified_flag_semantics,
    )


def _diff_card_fields(
    prev: ReWordCard, curr: ReWordCard
) -> tuple[tuple[str, str, str], ...]:
    changes: list[tuple[str, str, str]] = []
    for field_name, old_val, new_val in zip(
        PAYLOAD_FIELD_NAMES, prev.payload.to_row(), curr.payload.to_row(), strict=True
    ):
        if old_val != new_val:
            changes.append((field_name, old_val, new_val))
    return tuple(changes)


def compare_snapshots(
    previous: SnapshotRecord | None, current: SnapshotRecord
) -> SnapshotDiff:
    """Compare two snapshots across additions, removals, edits, categories, progress.

    Returns:
        SnapshotDiff detailing changes from previous to current.

    """
    curr_by_id = {card.reword_id: card for card in current.cards}
    if previous is None:
        return SnapshotDiff(
            added=tuple(curr_by_id.values()),
            removed=(),
            field_edits=(),
            category_changes=(),
            progress_changes=(),
            is_initial_baseline=True,
        )

    prev_by_id = {card.reword_id: card for card in previous.cards}
    added = tuple(
        card for reword_id, card in curr_by_id.items() if reword_id not in prev_by_id
    )
    removed = tuple(
        card for reword_id, card in prev_by_id.items() if reword_id not in curr_by_id
    )

    field_edits: list[CardFieldEdit] = []
    category_changes: list[CategoryChange] = []
    progress_changes: list[ProgressChange] = []

    for reword_id, curr_card in curr_by_id.items():
        prev_card = prev_by_id.get(reword_id)
        if prev_card is None:
            continue

        changed = _diff_card_fields(prev_card, curr_card)
        if changed:
            field_edits.append(
                CardFieldEdit(
                    reword_id=reword_id,
                    study_form=curr_card.payload.study_form,
                    changed_fields=changed,
                )
            )

        added_cats = curr_card.categories - prev_card.categories
        removed_cats = prev_card.categories - curr_card.categories
        if added_cats or removed_cats:
            category_changes.append(
                CategoryChange(
                    reword_id=reword_id,
                    study_form=curr_card.payload.study_form,
                    added_categories=added_cats,
                    removed_categories=removed_cats,
                )
            )

        if (
            prev_card.event_count != curr_card.event_count
            or prev_card.last_event_at != curr_card.last_event_at
        ):
            progress_changes.append(
                ProgressChange(
                    reword_id=reword_id,
                    study_form=curr_card.payload.study_form,
                    old_event_count=prev_card.event_count,
                    new_event_count=curr_card.event_count,
                    old_last_event_at=prev_card.last_event_at,
                    new_last_event_at=curr_card.last_event_at,
                )
            )

    return SnapshotDiff(
        added=added,
        removed=removed,
        field_edits=tuple(field_edits),
        category_changes=tuple(category_changes),
        progress_changes=tuple(progress_changes),
        is_initial_baseline=False,
    )


def _deduplicate_backups(
    stored_backups: Sequence[SnapshotRecord], new_snapshot: SnapshotRecord
) -> tuple[SnapshotRecord, ...]:
    deduped: list[SnapshotRecord] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for backup in (*stored_backups, new_snapshot):
        if backup.snapshot_id in seen_ids or backup.sha256 in seen_hashes:
            continue
        seen_ids.add(backup.snapshot_id)
        seen_hashes.add(backup.sha256)
        deduped.append(backup)
    return tuple(deduped)


def _propose_rotation(
    stored_backups: Sequence[SnapshotRecord], new_snapshot: SnapshotRecord
) -> RotationProposal | None:
    all_backups = _deduplicate_backups(stored_backups, new_snapshot)
    if len(all_backups) <= TARGET_VERIFIED_BACKUPS:
        return None

    timestamps: list[tuple[datetime, str, SnapshotRecord]] = []
    for backup in all_backups:
        if not backup.chronology_known or backup.captured_at is None:
            return None
        timestamps.append((_to_utc(backup.captured_at), backup.snapshot_id, backup))

    timestamps.sort(key=operator.itemgetter(0, 1), reverse=True)
    ordered = tuple(entry[2] for entry in timestamps)
    kept = ordered[:TARGET_VERIFIED_BACKUPS]
    oldest = ordered[-1]
    message = (
        f"Move oldest verified backup '{oldest.filename}' "
        f"(snapshot_id={oldest.snapshot_id}) to Trash; "
        f"keeping {TARGET_VERIFIED_BACKUPS} newest backups."
    )
    return RotationProposal(
        candidate_to_trash=oldest, kept_backups=kept, message=message
    )


def ingest_snapshot(
    new_snapshot: SnapshotRecord,
    *,
    current_active: SnapshotRecord | None,
    stored_backups: Sequence[SnapshotRecord],
    chronology_choice: str | None = None,
) -> SnapshotIngestResult:
    """Validate snapshot chronology against active index, diff, and propose rotation.

    Returns:
        SnapshotIngestResult with acceptance, diff, and optional rotation proposal.

    Raises:
        SnapshotError: If chronology_choice is not a supported option.

    """
    if (
        chronology_choice is not None
        and chronology_choice not in _VALID_CHRONOLOGY_CHOICES
    ):
        msg = (
            f"Invalid chronology_choice {chronology_choice!r}; "
            "expected 'use_new' or 'keep_current'"
        )
        raise SnapshotError(msg)

    if current_active is not None:
        if new_snapshot.sha256 == current_active.sha256:
            return SnapshotIngestResult(
                accepted=True,
                needs_chronology_choice=False,
                reason="Snapshot matches current active snapshot.",
                active_snapshot=current_active,
                diff=compare_snapshots(current_active, current_active),
                rotation_proposal=None,
            )

        if (
            not new_snapshot.chronology_known
            or not current_active.chronology_known
            or new_snapshot.captured_at is None
            or current_active.captured_at is None
        ):
            if chronology_choice == "keep_current":
                return SnapshotIngestResult(
                    accepted=False,
                    needs_chronology_choice=False,
                    reason="Kept current active snapshot per user choice.",
                    active_snapshot=current_active,
                    diff=None,
                    rotation_proposal=None,
                )
            if chronology_choice != "use_new":
                return SnapshotIngestResult(
                    accepted=False,
                    needs_chronology_choice=True,
                    reason=(
                        "Snapshot chronology is unclear; confirm whether to use "
                        "the new snapshot or keep the current one."
                    ),
                    active_snapshot=current_active,
                    diff=None,
                    rotation_proposal=None,
                )
        elif _to_utc(new_snapshot.captured_at) < _to_utc(current_active.captured_at):
            return SnapshotIngestResult(
                accepted=False,
                needs_chronology_choice=False,
                reason="Rejected older snapshot; active snapshot is more recent.",
                active_snapshot=current_active,
                diff=None,
                rotation_proposal=None,
            )

    diff = compare_snapshots(current_active, new_snapshot)
    rotation_proposal = _propose_rotation(stored_backups, new_snapshot)
    return SnapshotIngestResult(
        accepted=True,
        needs_chronology_choice=False,
        reason="Snapshot accepted and indexed.",
        active_snapshot=new_snapshot,
        diff=diff,
        rotation_proposal=rotation_proposal,
    )


def apply_rotation_decision(
    stored_backups: Sequence[SnapshotRecord],
    proposal: RotationProposal,
    *,
    confirmed: bool,
) -> tuple[tuple[SnapshotRecord, ...], SnapshotRecord | None]:
    """Apply explicit user confirmation to a backup rotation proposal.

    Returns:
        Tuple of (remaining_backups, candidate_moved_to_trash_or_none).

    """
    if not confirmed:
        return tuple(stored_backups), None

    remaining = tuple(
        backup
        for backup in stored_backups
        if backup.snapshot_id != proposal.candidate_to_trash.snapshot_id
    )
    return remaining, proposal.candidate_to_trash


def check_snapshot_staleness(
    active_snapshot: SnapshotRecord | None,
    *,
    now: datetime,
    already_reminded_for: str | None,
) -> tuple[bool, int | None]:
    """Check snapshot age and emit a one-time refresh reminder after 30 days.

    Returns:
        Tuple of (should_remind, age_in_days_or_none).

    """
    if active_snapshot is None or active_snapshot.captured_at is None:
        return False, None

    age_days = max(0, (_to_utc(now) - _to_utc(active_snapshot.captured_at)).days)
    should_remind = (
        age_days >= STALE_SNAPSHOT_DAYS
        and already_reminded_for != active_snapshot.snapshot_id
    )
    return should_remind, age_days


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _translation_tokens(text: str) -> frozenset[str]:
    return frozenset(
        _normalize_text(token)
        for part in text.split(";")
        for token in part.split(",")
        if _normalize_text(token)
    )


def _translations_compatible(left: str, right: str) -> bool:
    if _normalize_text(left) == _normalize_text(right):
        return True
    left_tokens = _translation_tokens(left)
    right_tokens = _translation_tokens(right)
    return bool(left_tokens) and left_tokens == right_tokens


def _payloads_equal(left: CardPayload, right: CardPayload) -> bool:
    return all(
        _normalize_text(a) == _normalize_text(b)
        for a, b in zip(left.to_row(), right.to_row(), strict=True)
    )


def _payload_differences(left: CardPayload, right: CardPayload) -> tuple[str, ...]:
    diffs: list[str] = []
    for field_name, left_val, right_val in zip(
        PAYLOAD_FIELD_NAMES, left.to_row(), right.to_row(), strict=True
    ):
        if _normalize_text(left_val) != _normalize_text(right_val):
            diffs.append(field_name)
    return tuple(diffs)


def _build_exported_versions_map(
    queue_cards: Sequence[QueueCard], exports: Sequence[ExportRecord]
) -> dict[str, tuple[tuple[str, CardPayload], ...]]:
    exported_ids_by_card: dict[str, set[str]] = {}
    exported_payloads: dict[tuple[str, str], CardPayload] = {}
    for export in exports:
        for item in export.items:
            exported_ids_by_card.setdefault(item.card_id, set()).add(item.version_id)
            exported_payloads[item.card_id, item.version_id] = item.payload

    result: dict[str, tuple[tuple[str, CardPayload], ...]] = {}
    for card in queue_cards:
        exported_ids = exported_ids_by_card.get(card.card_id, set())
        seen: set[str] = set()
        earlier: list[tuple[str, CardPayload]] = []
        for version in reversed(card.versions):
            if (
                version.version_id != card.current_version.version_id
                and version.version_id in exported_ids
                and version.version_id not in seen
            ):
                seen.add(version.version_id)
                earlier.append((version.version_id, version.payload))
        for version_id in sorted(exported_ids):
            if version_id != card.current_version.version_id and version_id not in seen:
                seen.add(version_id)
                earlier.append((
                    version_id,
                    exported_payloads[card.card_id, version_id],
                ))
        result[card.card_id] = tuple(earlier)
    return result


def _find_old_version_match(
    earlier_versions: Sequence[tuple[str, CardPayload]],
    candidates: Sequence[ReWordCard],
    current_payload: CardPayload,
    *,
    exact_only: bool,
) -> tuple[str, CardPayload, ReWordCard] | None:
    for version_id, old_payload in earlier_versions:
        for snap_card in candidates:
            if exact_only:
                if _payloads_equal(
                    old_payload, snap_card.payload
                ) and not _payloads_equal(current_payload, snap_card.payload):
                    return version_id, old_payload, snap_card
            elif _translations_compatible(
                snap_card.payload.translation_ru, old_payload.translation_ru
            ):
                return version_id, old_payload, snap_card
    return None


def _build_review_findings_for_old_version(
    card: QueueCard,
    old_payload: CardPayload,
    old_version_id: str,
    snap_card: ReWordCard,
    *,
    now: datetime,
) -> tuple[ReviewFinding, ...]:
    category = (
        "GPT" if snap_card.is_gpt else next(iter(sorted(snap_card.categories)), "GPT")
    )
    findings: list[ReviewFinding] = []
    for field_name, old_val, new_val in zip(
        PAYLOAD_FIELD_NAMES,
        old_payload.to_row(),
        card.current_version.payload.to_row(),
        strict=True,
    ):
        if old_val == new_val:
            continue
        findings.append(
            ReviewFinding(
                finding_id=(
                    f"reconcile-{card.card_id}-"
                    f"{card.current_version.version_id}-{field_name}"
                ),
                card_ref=snap_card.reword_id,
                card_version_ref=card.current_version.version_id,
                field_name=field_name,
                original_text=old_val,
                suggested_text=new_val,
                reason=(
                    f"Imported exported version {old_version_id} matches snapshot; "
                    f"newer queued edit {card.current_version.version_id} "
                    "routed to review."
                ),
                severity=Severity.MEDIUM,
                confidence=Confidence.HIGH,
                study_priority=card.current_version.metadata.linguistics.priority,
                category=category,
                decision=ReviewDecisionStatus.OPEN,
                manual_edit_text=new_val,
                created_at=now,
            )
        )
    return tuple(findings)


def _reconcile_single_queued_card(
    card: QueueCard,
    candidates: Sequence[ReWordCard],
    earlier_exported: Sequence[tuple[str, CardPayload]],
    *,
    now: datetime,
) -> tuple[
    QueueCard,
    str | None,
    tuple[str, str] | None,
    tuple[ReconcileConflict, ...],
    tuple[ReviewFinding, ...],
]:
    if not candidates:
        return card, None, None, (), ()

    current_payload = card.current_version.payload
    exact_old = _find_old_version_match(
        earlier_exported, candidates, current_payload, exact_only=True
    )
    if exact_old is not None:
        old_vid, old_payload, snap_card = exact_old
        findings = _build_review_findings_for_old_version(
            card, old_payload, old_vid, snap_card, now=now
        )
        updated = replace(card, state=CardQueueState.IMPORTED, updated_at=now)
        return updated, None, (card.card_id, old_vid), (), findings

    current_matches = [
        sc
        for sc in candidates
        if _translations_compatible(
            sc.payload.translation_ru, current_payload.translation_ru
        )
    ]
    if current_matches:
        updated = replace(card, state=CardQueueState.IMPORTED, updated_at=now)
        return updated, card.card_id, None, (), ()

    compat_old = _find_old_version_match(
        earlier_exported, candidates, current_payload, exact_only=False
    )
    if compat_old is not None:
        old_vid, old_payload, snap_card = compat_old
        findings = _build_review_findings_for_old_version(
            card, old_payload, old_vid, snap_card, now=now
        )
        updated = replace(card, state=CardQueueState.IMPORTED, updated_at=now)
        return updated, None, (card.card_id, old_vid), (), findings

    conflicts = tuple(
        ReconcileConflict(
            card_id=card.card_id,
            study_form=current_payload.study_form,
            queued_version_id=card.current_version.version_id,
            reword_id=snap_card.reword_id,
            differences=_payload_differences(current_payload, snap_card.payload),
        )
        for snap_card in candidates
    )
    return card, None, None, conflicts, ()


def _index_snapshot_by_form(snapshot: SnapshotRecord) -> dict[str, list[ReWordCard]]:
    by_form: dict[str, list[ReWordCard]] = {}
    for snap_card in snapshot.cards:
        norm_form = _normalize_text(snap_card.payload.study_form)
        by_form.setdefault(norm_form, []).append(snap_card)
    return by_form


def reconcile_queue_with_snapshot(
    queue_cards: Sequence[QueueCard],
    exports: Sequence[ExportRecord],
    snapshot: SnapshotRecord,
    *,
    now: datetime,
) -> ReconcileResult:
    """Reconcile queued cards with a verified snapshot without closing distinct senses.

    Returns:
        ReconcileResult containing matched, routed, conflicted, and remaining cards.

    """
    utc_now = _to_utc(now)
    snapshot_by_form = _index_snapshot_by_form(snapshot)
    exported_versions = _build_exported_versions_map(queue_cards, exports)

    matched_card_ids: list[str] = []
    routed_old_versions: list[tuple[str, str]] = []
    conflicts: list[ReconcileConflict] = []
    remaining_card_ids: list[str] = []
    updated_cards: list[QueueCard] = []
    new_review_findings: list[ReviewFinding] = []

    for card in queue_cards:
        if card.state is not CardQueueState.QUEUED:
            updated_cards.append(card)
            continue

        norm_form = _normalize_text(card.current_version.payload.study_form)
        updated, matched_id, routed, card_conflicts, findings = (
            _reconcile_single_queued_card(
                card,
                snapshot_by_form.get(norm_form, ()),
                exported_versions.get(card.card_id, ()),
                now=utc_now,
            )
        )
        updated_cards.append(updated)
        if matched_id is not None:
            matched_card_ids.append(matched_id)
        if routed is not None:
            routed_old_versions.append(routed)
        conflicts.extend(card_conflicts)
        new_review_findings.extend(findings)
        if updated.state is CardQueueState.QUEUED:
            remaining_card_ids.append(card.card_id)

    return ReconcileResult(
        matched_card_ids=tuple(matched_card_ids),
        old_version_matched_routed_to_review=tuple(routed_old_versions),
        conflicts=tuple(conflicts),
        remaining_card_ids=tuple(remaining_card_ids),
        updated_cards=tuple(updated_cards),
        new_review_findings=tuple(new_review_findings),
    )
