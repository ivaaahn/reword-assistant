import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from reword_assistant.csv_codec import parse_cards, serialize_cards
from reword_assistant.json_codec import expect_array, expect_object, parse_json
from reword_assistant.models import (
    CardLinguistics,
    CardMetadata,
    CardPayload,
    CardQueueState,
    CardVersion,
    CefrLevel,
    Confidence,
    CsvSyncState,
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
)
from reword_assistant.storage import (
    AmbiguousWorkspaceError,
    CsvWriteError,
    DatabaseRecoveryRequiredError,
    DestructiveConfirmationRequiredError,
    DriveBackend,
    DriveFaultConfig,
    DriveResource,
    DriveUnavailableError,
    InMemoryDriveBackend,
    LostWriteResponseError,
    OptimisticLockError,
    ResourceIntegrityError,
    WorkspaceState,
    build_sheet_rows,
)

_NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
_OWNER = "user@example.com"
_EXPECTED_VERSIONS = 2
_EXPECTED_CARDS = 2
_AGED_SNAPSHOT_DAYS = 35
_EXPECTED_REVIEW_ROWS = 2
_SCHEMA_PATH = (
    Path(__file__).resolve().parent.parent / "plugin" / "schema" / "sheets_schema.json"
)


def _make_payload(study_form: str, translation_ru: str) -> CardPayload:
    return CardPayload(
        study_form=study_form,
        ipa="[\u02c8s\u026an\u03b8\u026at\u026ak]",
        translation_ru=translation_ru,
        example1_en=f"We use {study_form} in practice.",
        example1_ru="Мы применяем это на практике.",
        example2_en=f"Remember {study_form} for tomorrow's meeting.",
        example2_ru="Запомни это выражение к завтрашней встрече.",
    )


def _make_card(
    card_id: str,
    study_form: str,
    translation_ru: str,
    *,
    operation_id: str = "op-1",
    queue_state: CardQueueState = CardQueueState.QUEUED,
) -> QueueCard:
    payload = _make_payload(study_form, translation_ru)
    linguistics = CardLinguistics(
        priority=Priority.P1,
        cefr=CefrLevel.B1,
        part_of_speech=PartOfSpeech.PHRASAL_VERB,
        sense_key="default",
        sense_gloss=translation_ru,
        synonyms=("synthetic alt",),
    )
    metadata = CardMetadata(
        linguistics=linguistics,
        context=EncounterContext(
            topic="sync meeting", phrase="Let's go over this item.", chat_id="chat-1"
        ),
        alternative_examples=(("Alt example.", "Альтернативный пример."),),
    )
    version = CardVersion(
        version_id=f"{card_id}-v1",
        version_number=1,
        payload=payload,
        metadata=metadata,
        created_at=_NOW,
        operation_id=operation_id,
    )
    return QueueCard(
        card_id=card_id,
        unit_key=f"{study_form}|phrasal_verb|default",
        state=queue_state,
        current_version=version,
        versions=(version,),
        request_count=1,
        created_at=_NOW,
        updated_at=_NOW,
    )


def test_in_memory_backend_implements_protocol() -> None:
    backend: DriveBackend = InMemoryDriveBackend()
    assert isinstance(backend.faults, DriveFaultConfig)


def test_setup_creates_isolated_workspace_resources_once() -> None:
    backend = InMemoryDriveBackend()
    result = backend.setup_workspace(owner=_OWNER, now=_NOW)

    assert set(result.created_resources) == {
        "ReWord",
        "backup",
        "archive",
        "ReWord Database",
        "ReWord.csv",
    }
    assert result.existing_resources == ()
    assert result.csv_verified is True
    assert result.needs_snapshot_prompt is True
    assert result.settings.folder_owner == _OWNER
    assert backend.get_verified_csv_link() == result.settings.csv_link
    assert not backend.read_csv()


def test_setup_reuses_partial_resources_and_creates_only_missing() -> None:
    folder = DriveResource(
        resource_id="folder-pre",
        name="ReWord",
        kind=DriveResourceKind.FOLDER,
        owner=_OWNER,
        parent_id=None,
    )
    backup = DriveResource(
        resource_id="backup-pre",
        name="backup",
        kind=DriveResourceKind.FOLDER,
        owner=_OWNER,
        parent_id="folder-pre",
    )
    backend = InMemoryDriveBackend(initial_resources=(folder, backup))

    result = backend.setup_workspace(owner=_OWNER, now=_NOW)

    assert result.settings.folder_id == "folder-pre"
    assert result.settings.backup_folder_id == "backup-pre"
    assert set(result.existing_resources) == {"ReWord", "backup"}
    assert set(result.created_resources) == {"archive", "ReWord Database", "ReWord.csv"}


def test_t01_repeat_setup_preserves_queue_versions_history_decisions_and_link() -> None:
    backend = InMemoryDriveBackend()
    first = backend.setup_workspace(owner=_OWNER, now=_NOW)

    card = _make_card("card-1", "to follow up on", "продолжить, вернуться к вопросу")
    v2 = CardVersion(
        version_id="card-1-v2",
        version_number=2,
        payload=_make_payload("to follow up on", "уточнить детали позже"),
        metadata=card.current_version.metadata,
        created_at=_NOW + timedelta(minutes=5),
        operation_id="op-2",
    )
    updated_card = replace(
        card,
        current_version=v2,
        versions=(card.current_version, v2),
        updated_at=_NOW + timedelta(minutes=5),
    )

    state = backend.load_state()
    populated = replace(
        state,
        cards=(updated_card,),
        history=(
            HistoryEntry(
                operation_id="op-1",
                action=HistoryAction.ADD,
                timestamp=_NOW,
                chat_id="chat-1",
                summary="Added to follow up on",
                card_id="card-1",
                version_id="card-1-v1",
            ),
        ),
        review_findings=(
            ReviewFinding(
                finding_id="rf-1",
                card_ref="rw-1",
                card_version_ref="v1",
                field_name="translation_ru",
                original_text="старый перевод",
                suggested_text="точный перевод",
                reason="Неточный смысл",
                severity=Severity.MEDIUM,
                confidence=Confidence.HIGH,
                study_priority=Priority.P2,
                category="GPT",
                decision=ReviewDecisionStatus.APPROVED,
                manual_edit_text="точный перевод",
                created_at=_NOW,
            ),
        ),
        ignored=(
            IgnoredSense(
                unit_key="gaudy|adjective|showy",
                expression="gaudy",
                sense_key="showy",
                reason="User declined P4",
                created_at=_NOW,
            ),
        ),
    )
    committed = backend.commit_state(populated)
    link_before = backend.rebuild_csv()

    second = backend.setup_workspace(owner=_OWNER, now=_NOW + timedelta(hours=1))
    third = backend.setup_workspace(owner=_OWNER, now=_NOW + timedelta(hours=2))

    for repeat in (second, third):
        assert repeat.created_resources == ()
        assert set(repeat.existing_resources) == {
            "ReWord",
            "backup",
            "archive",
            "ReWord Database",
            "ReWord.csv",
        }
        assert repeat.settings.folder_id == first.settings.folder_id
        assert repeat.settings.database_id == first.settings.database_id
        assert repeat.settings.csv_file_id == first.settings.csv_file_id
        assert repeat.settings.csv_link == link_before
        assert repeat.csv_verified is True

    reloaded = backend.load_state()
    assert reloaded.revision == committed.revision
    assert reloaded.cards == (updated_card,)
    assert len(reloaded.cards[0].versions) == _EXPECTED_VERSIONS
    assert reloaded.history == populated.history
    assert reloaded.review_findings == populated.review_findings
    assert reloaded.ignored == populated.ignored
    assert parse_cards(backend.read_csv()) == (v2.payload,)


def test_setup_ambiguous_folders_raises_without_writing_and_preferred_resolves() -> (
    None
):
    backend = InMemoryDriveBackend()
    folder_a = backend.add_ambiguous_folder(owner=_OWNER)
    folder_b = backend.add_ambiguous_folder(owner=_OWNER)
    resources_before = backend.list_resources()

    with pytest.raises(AmbiguousWorkspaceError):
        backend.setup_workspace(owner=_OWNER, now=_NOW)

    assert backend.list_resources() == resources_before
    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.load_state()

    resolved = backend.setup_workspace(
        owner=_OWNER, now=_NOW, preferred_folder_id=folder_b.resource_id
    )
    assert resolved.settings.folder_id == folder_b.resource_id
    assert resolved.settings.folder_id != folder_a.resource_id


def test_t18_rename_inside_workspace_allowed_by_id() -> None:
    backend = InMemoryDriveBackend()
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)
    card = _make_card("c-1", "to double-check", "перепроверить")
    backend.commit_state(replace(backend.load_state(), cards=(card,)))
    backend.rebuild_csv()

    backend.rename_resource(setup.settings.database_id, "Renamed Database")
    backend.rename_resource(setup.settings.csv_file_id, "Renamed.csv")

    backend.verify_resource_guards()
    reloaded = backend.load_state()
    assert reloaded.cards == (card,)
    assert backend.get_verified_csv_link() == setup.settings.csv_link
    assert parse_cards(backend.read_csv()) == (card.current_version.payload,)


def test_t18_id_swap_blocks_reads_and_writes() -> None:
    backend = InMemoryDriveBackend()
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)
    card = _make_card("c-1", "to push back", "перенести встречу")
    state = backend.commit_state(replace(backend.load_state(), cards=(card,)))

    backend.swap_resource_with_new_id(setup.settings.database_id)
    with pytest.raises(ResourceIntegrityError):
        backend.verify_resource_guards()
    with pytest.raises(ResourceIntegrityError):
        backend.commit_state(state)
    assert backend.get_verified_csv_link() is None

    backend2 = InMemoryDriveBackend()
    setup2 = backend2.setup_workspace(owner=_OWNER, now=_NOW)
    backend2.swap_resource_with_new_id(setup2.settings.csv_file_id)
    with pytest.raises(ResourceIntegrityError):
        backend2.verify_resource_guards()
    with pytest.raises(ResourceIntegrityError):
        backend2.write_csv("", queue_revision=0)


def test_t18_owner_change_and_outside_move_block_writes() -> None:
    backend = InMemoryDriveBackend()
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)
    state = backend.load_state()

    backend.change_resource_owner(setup.settings.csv_file_id, "stranger@example.com")
    with pytest.raises(ResourceIntegrityError):
        backend.verify_resource_guards()
    with pytest.raises(ResourceIntegrityError):
        backend.commit_state(state)

    backend2 = InMemoryDriveBackend()
    setup2 = backend2.setup_workspace(owner=_OWNER, now=_NOW)
    backend2.move_resource_outside_workspace(setup2.settings.database_id)
    with pytest.raises(ResourceIntegrityError):
        backend2.verify_resource_guards()
    with pytest.raises(ResourceIntegrityError):
        backend2.load_state()


def test_t18_deleted_csv_marks_missing_and_restore_requires_confirmation() -> None:
    backend = InMemoryDriveBackend()
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)
    card = _make_card("c-1", "to wrap up", "подвести итог")
    backend.commit_state(replace(backend.load_state(), cards=(card,)))
    old_link = backend.rebuild_csv()

    backend.delete_resource(setup.settings.csv_file_id)

    with pytest.raises(CsvWriteError):
        backend.read_csv()
    with pytest.raises(CsvWriteError):
        backend.rebuild_csv()
    assert backend.get_verified_csv_link() is None

    status = backend.get_status(now=_NOW)
    assert status.db_available is True
    assert status.csv_sync_state == CsvSyncState.MISSING
    assert status.csv_link is None
    assert status.warnings

    with pytest.raises(DestructiveConfirmationRequiredError):
        backend.restore_deleted_csv(confirmed=False)

    new_link, link_changed = backend.restore_deleted_csv(confirmed=True)
    assert link_changed is True
    assert new_link != old_link
    assert backend.get_verified_csv_link() == new_link
    assert parse_cards(backend.read_csv()) == (card.current_version.payload,)


def test_t18_corrupted_or_deleted_database_never_recreates_empty_and_restores() -> None:
    backend = InMemoryDriveBackend()
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)
    card1 = _make_card("c-1", "to touch base", "связаться коротко")
    card2 = _make_card("c-2", "to iron out", "урегулировать", operation_id="op-2")
    backend.commit_state(replace(backend.load_state(), cards=(card1,)))
    backend.commit_state(replace(backend.load_state(), cards=(card1, card2)))

    backend.corrupt_database()
    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.load_state()
    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.setup_workspace(owner=_OWNER, now=_NOW)

    status = backend.get_status(now=_NOW)
    assert status.db_available is False
    assert status.csv_link is None
    assert status.warnings

    versions = backend.list_database_versions()
    assert len(versions) >= _EXPECTED_VERSIONS

    with pytest.raises(DestructiveConfirmationRequiredError):
        backend.restore_database_from_version(confirmed=False)

    restored = backend.restore_database_from_version(confirmed=True)
    assert restored.cards == (card1, card2)
    assert backend.load_state().cards == (card1, card2)

    backend.delete_resource(setup.settings.database_id)
    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.load_state()
    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.setup_workspace(owner=_OWNER, now=_NOW)

    recovered = backend.restore_database_from_version(-1, confirmed=True)
    assert recovered.cards == (card1, card2)


def test_lost_write_response_commits_state_and_allows_history_check() -> None:
    backend = InMemoryDriveBackend()
    backend.setup_workspace(owner=_OWNER, now=_NOW)
    card = _make_card("c-1", "to figure out", "разобраться", operation_id="op-lost-1")
    entry = HistoryEntry(
        operation_id="op-lost-1",
        action=HistoryAction.ADD,
        timestamp=_NOW,
        chat_id="chat-iphone",
        summary="Added to figure out",
        card_id="c-1",
        version_id="c-1-v1",
    )
    next_state = replace(backend.load_state(), cards=(card,), history=(entry,))

    backend.faults.fail_after_state_commit = True
    with pytest.raises(LostWriteResponseError):
        backend.commit_state(next_state)

    reloaded = backend.load_state()
    assert reloaded.revision == 1
    assert reloaded.cards == (card,)
    assert [h.operation_id for h in reloaded.history] == ["op-lost-1"]


def test_t16_csv_write_failure_preserves_queue_marks_stale_and_rebuilds() -> None:
    backend = InMemoryDriveBackend()
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)
    card = _make_card("c-1", "to narrow down", "сузить выбор")
    backend.commit_state(replace(backend.load_state(), cards=(card,)))

    backend.faults.fail_csv_write = True
    with pytest.raises(CsvWriteError):
        backend.rebuild_csv()

    state = backend.load_state()
    assert state.cards == (card,)
    assert state.settings.csv_sync_state == CsvSyncState.STALE
    assert backend.get_verified_csv_link() is None
    assert backend.get_status(now=_NOW).csv_sync_state == CsvSyncState.STALE

    backend.faults.fail_csv_write = False
    link = backend.rebuild_csv()
    assert link == setup.settings.csv_link
    assert backend.get_verified_csv_link() == link
    assert backend.load_state().settings.csv_sync_state == CsvSyncState.SYNCED
    assert parse_cards(backend.read_csv()) == (card.current_version.payload,)


def test_t16_delayed_stale_csv_write_detected_after_newer_commit_and_rebuilt() -> None:
    backend = InMemoryDriveBackend()
    backend.setup_workspace(owner=_OWNER, now=_NOW)

    card1 = _make_card("c-1", "to catch up", "наверстать", operation_id="op-1")
    rev1 = backend.commit_state(replace(backend.load_state(), cards=(card1,)))
    csv1 = serialize_cards([card1.current_version.payload])

    backend.faults.delay_next_csv_write = True
    with pytest.raises(CsvWriteError):
        backend.write_csv(csv1, queue_revision=rev1.revision)

    assert backend.load_state().settings.csv_sync_state == CsvSyncState.UNVERIFIED
    assert backend.get_verified_csv_link() is None

    card2 = _make_card("c-2", "to sort out", "уладить", operation_id="op-2")
    backend.commit_state(replace(backend.load_state(), cards=(card1, card2)))
    link = backend.rebuild_csv()
    assert len(parse_cards(backend.read_csv())) == _EXPECTED_CARDS

    flushed_state = backend.flush_delayed_csv_write()
    assert flushed_state == CsvSyncState.STALE
    assert parse_cards(backend.read_csv()) == (card1.current_version.payload,)
    assert backend.load_state().settings.csv_sync_state == CsvSyncState.STALE
    assert backend.get_verified_csv_link() is None
    assert backend.get_status(now=_NOW).csv_sync_state == CsvSyncState.STALE

    rebuilt_link = backend.rebuild_csv()
    assert rebuilt_link == link
    assert backend.get_verified_csv_link() == link
    assert parse_cards(backend.read_csv()) == (
        card1.current_version.payload,
        card2.current_version.payload,
    )


def test_t17_drive_unavailable_blocks_operations_and_status_gracefully_reports() -> (
    None
):
    backend = InMemoryDriveBackend()
    backend.setup_workspace(owner=_OWNER, now=_NOW)
    state = backend.load_state()

    backend.faults.drive_unavailable = True
    with pytest.raises(DriveUnavailableError):
        backend.setup_workspace(owner=_OWNER, now=_NOW)
    with pytest.raises(DriveUnavailableError):
        backend.load_state()
    with pytest.raises(DriveUnavailableError):
        backend.commit_state(state)
    with pytest.raises(DriveUnavailableError):
        backend.write_csv("", queue_revision=0)
    with pytest.raises(DriveUnavailableError):
        backend.save_backup_copy("snap.sqlite", b"data", owner=_OWNER)

    assert backend.get_verified_csv_link() is None
    status = backend.get_status(now=_NOW)
    assert status.db_available is False
    assert status.csv_link is None
    assert status.warnings


def test_backup_save_and_trash_requires_confirmation_and_workspace_scope() -> None:
    backend = InMemoryDriveBackend()
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    backup = backend.save_backup_copy("reword-backup-1.sqlite", b"sqlite", owner=_OWNER)
    assert backup.parent_id == setup.settings.backup_folder_id
    assert backup.trashed is False

    with pytest.raises(DestructiveConfirmationRequiredError):
        backend.trash_backup_copy(backup.resource_id, confirmed=False)
    res_after_refusal = backend.get_resource(backup.resource_id)
    assert res_after_refusal is not None
    assert res_after_refusal.trashed is False

    trashed = backend.trash_backup_copy(backup.resource_id, confirmed=True)
    assert trashed.trashed is True

    with pytest.raises(ResourceIntegrityError):
        backend.trash_backup_copy(setup.settings.csv_file_id, confirmed=True)


def test_status_reports_snapshot_missing_and_age_warnings() -> None:
    backend = InMemoryDriveBackend()
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    initial_status = backend.get_status(now=_NOW)
    assert initial_status.snapshot_missing is True
    assert initial_status.snapshot_age_days is None
    assert initial_status.warnings

    snap = SnapshotRecord(
        snapshot_id="snap-1",
        file_id="backup-1",
        filename="backup.sqlite",
        captured_at=_NOW - timedelta(days=35),
        sha256="abc123",
        cards=(),
        events=(),
        daily_goals=(),
        chronology_known=True,
    )
    updated_settings = replace(setup.settings, active_snapshot_id="snap-1")
    backend.commit_state(
        replace(backend.load_state(), settings=updated_settings, snapshots=(snap,))
    )

    aged_status = backend.get_status(now=_NOW)
    assert aged_status.snapshot_missing is False
    assert aged_status.active_snapshot_id == "snap-1"
    assert aged_status.snapshot_age_days == _AGED_SNAPSHOT_DAYS
    assert aged_status.warnings


def _load_schema_columns() -> dict[str, list[str]]:
    raw_schema = expect_object(
        parse_json(_SCHEMA_PATH.read_text(encoding="utf-8")), context="schema"
    )
    raw_sheets = expect_array(raw_schema["sheets"], context="sheets")
    expected_columns_by_sheet: dict[str, list[str]] = {}
    for sheet_def in raw_sheets:
        sheet_obj = expect_object(sheet_def, context="sheet")
        name = sheet_obj["name"]
        cols = expect_array(sheet_obj["columns"], context="columns")
        assert isinstance(name, str)
        expected_columns_by_sheet[name] = [
            str(expect_object(col, context="column")["name"]) for col in cols
        ]
    return expected_columns_by_sheet


def test_export_sheet_rows_outputs_all_seven_stringified_sheets() -> None:
    backend = InMemoryDriveBackend()
    backend.setup_workspace(owner=_OWNER, now=_NOW)

    card = _make_card("c-1", "to run into", "случайно встретить")
    reword_card = ReWordCard(
        reword_id="rw-10",
        payload=_make_payload("to look up", "искать в словаре"),
        categories=frozenset({"GPT", "Work"}),
        is_custom=True,
        is_gpt=True,
        has_history=True,
        event_count=3,
        last_event_at=_NOW,
    )
    export = ExportRecord(
        export_id="exp-1",
        created_at=_NOW,
        items=(
            ExportItem(
                card_id="c-1",
                version_id="c-1-v1",
                version_number=1,
                study_form=card.current_version.payload.study_form,
                translation_ru=card.current_version.payload.translation_ru,
                payload=card.current_version.payload,
            ),
        ),
        confirmed_version_ids=frozenset(),
        csv_sha256="deadbeef",
    )
    history = HistoryEntry(
        operation_id="op-1",
        action=HistoryAction.ADD,
        timestamp=_NOW,
        chat_id="chat-1",
        summary="Added to run into",
        card_id="c-1",
        version_id="c-1-v1",
    )
    finding = ReviewFinding(
        finding_id="rf-1",
        card_ref="rw-10",
        card_version_ref="v1",
        field_name="example1_en",
        original_text="Old example.",
        suggested_text="Natural example.",
        reason="Unnatural phrasing",
        severity=Severity.HIGH,
        confidence=Confidence.HIGH,
        study_priority=Priority.P2,
        category="GPT",
        decision=ReviewDecisionStatus.OPEN,
        manual_edit_text="",
        created_at=_NOW,
    )
    observation = SpeechObservation(
        observation_id="obs-1",
        topic="status call",
        difficulty_summary="Confused tense in conditional",
        user_pattern="If I would know",
        natural_us_variant="If I knew",
        recorded_at=_NOW,
        source_chat_id="chat-1",
    )
    ignored = IgnoredSense(
        unit_key="gaudy|adjective|showy",
        expression="gaudy",
        sense_key="showy",
        reason="Low practical priority",
        created_at=_NOW,
    )
    state = WorkspaceState(
        settings=backend.load_state().settings,
        cards=(card,),
        vocabulary=(reword_card,),
        exports=(export,),
        history=(history,),
        review_findings=(finding,),
        speech_observations=(observation,),
        ignored=(ignored,),
        snapshots=(),
        revision=1,
    )

    sheets = backend.export_sheet_rows(state)

    expected_columns_by_sheet = _load_schema_columns()
    assert set(sheets) == set(expected_columns_by_sheet)
    for sheet_name, rows in sheets.items():
        assert rows, f"Sheet {sheet_name} should not be empty"
        expected_cols = expected_columns_by_sheet[sheet_name]
        for row in rows:
            assert list(row.keys()) == expected_cols
            for key, value in row.items():
                assert isinstance(key, str)
                assert isinstance(value, str)

    assert len(sheets["Exports"]) == 1
    assert sheets["Exports"][0]["export_item_id"] == "exp-1:c-1-v1"
    assert sheets["Exports"][0]["export_seq"] == "1"
    assert sheets["Exports"][0]["card_revision"] == "1"
    assert sheets["Exports"][0]["confirmation_status"] == "pending"

    assert len(sheets["Review"]) == _EXPECTED_REVIEW_ROWS
    assert {row["entry_kind"] for row in sheets["Review"]} == {
        "card_issue",
        "active_speech_observation",
    }

    settings_map = {
        row["setting_key"]: row["setting_value"] for row in sheets["Settings"]
    }
    expected_settings_keys = {
        "workspace_folder_id",
        "spreadsheet_id",
        "csv_file_id",
        "csv_permanent_url",
        "backup_folder_id",
        "archive_folder_id",
        "owner_account",
        "last_snapshot_id",
        "csv_sync_state",
        "csv_hash",
        "snapshot_30d_reminded_for",
        "schema_version",
    }
    assert expected_settings_keys.issubset(set(settings_map))
    assert all(row["updated_at"] for row in sheets["Settings"])


def test_f9_parallel_threads_optimistic_lock_prevents_silent_data_loss() -> None:
    backend = InMemoryDriveBackend()
    backend.setup_workspace(owner=_OWNER, now=_NOW)

    card_a = _make_card("c-a", "to follow up", "доуточнить", operation_id="op-a")
    card_b = _make_card("c-b", "to wrap up", "завершить", operation_id="op-b")
    barrier = threading.Barrier(2)

    def _wait_hook(_state: WorkspaceState) -> None:
        barrier.wait(timeout=5.0)

    backend.set_before_commit_hook(_wait_hook)

    winners: list[tuple[str, WorkspaceState]] = []
    losers: list[tuple[str, OptimisticLockError]] = []
    outcomes_lock = threading.Lock()

    def worker(name: str, card: QueueCard) -> None:
        loaded = backend.load_state()
        assert loaded.revision == 0
        try:
            committed = backend.commit_state(
                replace(loaded, cards=(*loaded.cards, card))
            )
        except OptimisticLockError as exc:
            with outcomes_lock:
                losers.append((name, exc))
        else:
            with outcomes_lock:
                winners.append((name, committed))

    threads = [
        threading.Thread(target=worker, args=("t1", card_a)),
        threading.Thread(target=worker, args=("t2", card_b)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)
    backend.set_before_commit_hook(None)

    assert len(winners) == 1
    assert len(losers) == 1
    assert winners[0][1].revision == 1
    assert losers[0][1].expected_revision == 0
    assert losers[0][1].actual_revision == 1

    winning_card = card_a if winners[0][0] == "t1" else card_b
    losing_card = card_b if winners[0][0] == "t1" else card_a
    persisted = backend.load_state()
    assert persisted.cards == (winning_card,)

    retried = backend.commit_state(
        replace(persisted, cards=(*persisted.cards, losing_card))
    )
    assert retried.revision == _EXPECTED_VERSIONS
    assert retried.cards == (winning_card, losing_card)


def test_f9_explicit_expected_revision_mismatch_raises() -> None:
    backend = InMemoryDriveBackend()
    backend.setup_workspace(owner=_OWNER, now=_NOW)
    card = _make_card("c-1", "to follow up", "доуточнить")
    committed = backend.commit_state(replace(backend.load_state(), cards=(card,)))

    with pytest.raises(OptimisticLockError) as exc_info:
        backend.commit_state(committed, expected_revision=0)
    assert exc_info.value.expected_revision == 0
    assert exc_info.value.actual_revision == 1
    assert backend.load_state().revision == 1


def test_f11_export_history_uses_explicit_status_without_inventing_snapshot() -> None:
    backend = InMemoryDriveBackend()
    backend.setup_workspace(owner=_OWNER, now=_NOW)

    card = _make_card(
        "c-1", "to follow up on", "уточнить", queue_state=CardQueueState.IMPORTED
    )
    v2_payload = _make_payload("to follow up on", "уточнить статус")
    export = ExportRecord(
        export_id="exp-1",
        created_at=_NOW,
        items=(
            ExportItem(
                card_id="c-1",
                version_id="c-1-v1",
                version_number=1,
                study_form="to follow up on",
                translation_ru="уточнить",
                payload=card.current_version.payload,
            ),
            ExportItem(
                card_id="c-1",
                version_id="c-1-v2",
                version_number=2,
                study_form="to follow up on",
                translation_ru="уточнить статус",
                payload=v2_payload,
            ),
        ),
        confirmed_version_ids=frozenset({"c-1-v1"}),
        csv_sha256="deadbeef",
        item_statuses=(
            ("c-1-v1", ExportItemStatus.CONFIRMED),
            ("c-1-v2", ExportItemStatus.SUPERSEDED_TO_REVIEW),
        ),
    )
    state = WorkspaceState(
        settings=backend.load_state().settings,
        cards=(card,),
        exports=(export,),
        snapshots=(),
        revision=1,
    )

    export_rows = build_sheet_rows(state)["Exports"]
    statuses_by_item = {
        row["export_item_id"]: row["confirmation_status"] for row in export_rows
    }
    assert statuses_by_item == {
        "exp-1:c-1-v1": "confirmed",
        "exp-1:c-1-v2": "superseded_to_review",
    }
    assert "reconciled_by_snapshot" not in statuses_by_item.values()


def test_f12_cards_sheet_never_leaks_chat_id_from_contexts() -> None:
    backend = InMemoryDriveBackend()
    backend.setup_workspace(owner=_OWNER, now=_NOW)

    base_card = _make_card("c-1", "to wrap up", "подвести итог")
    v1 = base_card.current_version
    v1_ctx = replace(
        v1.metadata,
        context=EncounterContext(
            topic="planning", phrase="Let's wrap up.", chat_id="secret-chat-primary"
        ),
    )
    card = replace(
        base_card,
        current_version=replace(v1, metadata=v1_ctx),
        versions=(replace(v1, metadata=v1_ctx),),
        extra_contexts=(
            EncounterContext(
                topic="release sync",
                phrase="Let's wrap up the call.",
                chat_id="secret-chat-extra-42",
            ),
        ),
    )
    state = WorkspaceState(
        settings=backend.load_state().settings, cards=(card,), revision=1
    )

    cards_rows = build_sheet_rows(state)["Cards"]
    assert len(cards_rows) == 1
    row = cards_rows[0]
    for value in row.values():
        assert "chat_id" not in value
        assert "secret-chat-primary" not in value
        assert "secret-chat-extra-42" not in value

    alt_items = expect_array(
        parse_json(row["alt_examples_json"]), context="alt_examples_json"
    )
    assert alt_items == [
        ["Alt example.", "Альтернативный пример."],
        {"topic": "release sync", "phrase": "Let's wrap up the call."},
    ]
    notes_meta = expect_object(
        parse_json(row["notes_meta_json"]), context="notes_meta_json"
    )
    assert notes_meta["extra_contexts"] == [
        {"topic": "release sync", "phrase": "Let's wrap up the call."}
    ]


def test_in_memory_pending_disambiguation_round_trip() -> None:
    backend = InMemoryDriveBackend()
    assert backend.load_pending_disambiguation() == ()

    backend.save_pending_disambiguation(("exp-1", "exp-2"))
    assert backend.load_pending_disambiguation() == ("exp-1", "exp-2")

    backend.save_pending_disambiguation(())
    assert backend.load_pending_disambiguation() == ()


def test_in_memory_pending_disambiguation_isolated_by_chat_scope_and_guarded() -> None:
    backend = InMemoryDriveBackend()
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    backend.save_pending_disambiguation(("exp-a1", "exp-a2"), chat_scope="scope-a")
    backend.save_pending_disambiguation(("exp-b1",), chat_scope="scope-b")

    assert backend.load_pending_disambiguation(chat_scope="scope-a") == (
        "exp-a1",
        "exp-a2",
    )
    assert backend.load_pending_disambiguation(chat_scope="scope-b") == ("exp-b1",)
    assert backend.load_pending_disambiguation(chat_scope="scope-c") == ()

    backend.save_pending_disambiguation((), chat_scope="scope-a")
    assert backend.load_pending_disambiguation(chat_scope="scope-a") == ()
    assert backend.load_pending_disambiguation(chat_scope="scope-b") == ("exp-b1",)

    backend.move_resource_outside_workspace(setup.settings.database_id)
    with pytest.raises(ResourceIntegrityError):
        backend.save_pending_disambiguation(("exp-b2",), chat_scope="scope-b")
    with pytest.raises(ResourceIntegrityError):
        backend.load_pending_disambiguation(chat_scope="scope-b")
