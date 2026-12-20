import hashlib
import sqlite3
import stat
from contextlib import closing
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from reword_assistant.models import (
    CardLinguistics,
    CardMetadata,
    CardPayload,
    CardQueueState,
    CardVersion,
    CefrLevel,
    DailyGoalRecord,
    EncounterContext,
    ExportItem,
    ExportRecord,
    PartOfSpeech,
    Priority,
    QueueCard,
    ReviewDecisionStatus,
    ReWordCard,
    SnapshotRecord,
    StudyEvent,
)
from reword_assistant.snapshots import (
    STALE_SNAPSHOT_DAYS,
    TARGET_VERIFIED_BACKUPS,
    CardFieldEdit,
    CategoryChange,
    CorruptedSnapshotError,
    ProgressChange,
    ReconcileConflict,
    RotationProposal,
    SnapshotDiff,
    SnapshotError,
    apply_rotation_decision,
    check_snapshot_staleness,
    compare_snapshots,
    create_synthetic_reword_sqlite,
    ingest_snapshot,
    load_sqlite_snapshot,
    reconcile_queue_with_snapshot,
)

if TYPE_CHECKING:
    from pathlib import Path

_EXPECTED_BACKUP_TARGET = 3
_EXPECTED_STALE_DAYS = 30
_T0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
_T1 = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)
_T2 = datetime(2026, 12, 10, 10, 0, tzinfo=UTC)


def _payload(
    study_form: str = "to figure out",
    *,
    translation_ru: str = "разобраться, понять",
    example2_en: str = "It took me a while to figure out the new schedule.",
    example2_ru: str = "Мне понадобилось время, чтобы разобраться в новом расписании.",
) -> CardPayload:
    return CardPayload(
        study_form=study_form,
        ipa="[tu \u02c8f\u026a\u0261j\u0259r a\u028at]",
        translation_ru=translation_ru,
        example1_en="Let's figure this out together.",
        example1_ru="Давай разберёмся \u0441 этим вместе.",
        example2_en=example2_en,
        example2_ru=example2_ru,
    )


def _reword_card(
    reword_id: str,
    payload: CardPayload,
    *,
    categories: frozenset[str] = frozenset({"GPT"}),
    is_gpt: bool = True,
) -> ReWordCard:
    return ReWordCard(
        reword_id=reword_id,
        payload=payload,
        categories=categories,
        is_custom=is_gpt,
        is_gpt=is_gpt,
        has_history=False,
        event_count=0,
        last_event_at=None,
        raw_flags=(),
    )


def _metadata() -> CardMetadata:
    return CardMetadata(
        linguistics=CardLinguistics(
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
            sense_key="understand",
            sense_gloss="to solve or understand",
        ),
        context=EncounterContext(topic="Planning", phrase="Let's figure it out"),
    )


def _queue_card(
    card_id: str,
    versions: tuple[CardVersion, ...],
    *,
    state: CardQueueState = CardQueueState.QUEUED,
    now: datetime,
) -> QueueCard:
    return QueueCard(
        card_id=card_id,
        unit_key=f"unit:{card_id}",
        state=state,
        current_version=versions[-1],
        versions=versions,
        request_count=1,
        created_at=now,
        updated_at=now,
    )


def _snapshot(
    snapshot_id: str,
    *,
    captured_at: datetime | None,
    sha256: str,
    cards: tuple[ReWordCard, ...] = (),
    filename: str = "backup.db",
) -> SnapshotRecord:
    return SnapshotRecord(
        snapshot_id=snapshot_id,
        file_id=f"file-{snapshot_id}",
        filename=filename,
        captured_at=captured_at,
        sha256=sha256,
        cards=cards,
        events=(),
        daily_goals=(),
        chronology_known=captured_at is not None,
    )


def test_t19_load_sqlite_read_only_preserves_bytes_and_multi_categories(
    tmp_path: Path,
) -> None:
    captured_at = datetime(2026, 12, 10, 9, 30, tzinfo=UTC)
    card = replace(
        _reword_card(
            "rw-1", _payload(), categories=frozenset({"GPT", "Travel", "Work"})
        ),
        has_history=True,
        event_count=3,
        last_event_at=datetime(2026, 12, 9, 18, 0, tzinfo=UTC),
        raw_flags=(("stage", "2"), ("note", "a=b|c")),
    )
    events = (
        StudyEvent(
            event_id="ev-1",
            reword_id="rw-1",
            occurred_at=datetime(2026, 12, 9, 18, 0, tzinfo=UTC),
            raw_outcome="remembered",
        ),
    )
    goals = (DailyGoalRecord(goal_date=date(2026, 12, 9), target_count=15),)

    db_path = tmp_path / "reword_backup_01.sqlite"
    create_synthetic_reword_sqlite(
        db_path,
        cards=(card,),
        events=events,
        daily_goals=goals,
        backup_created_at=captured_at,
        verified_flag_semantics=frozenset({"stage"}),
    )

    raw_before = db_path.read_bytes()
    sha_before = hashlib.sha256(raw_before).hexdigest()
    db_path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    try:
        loaded = load_sqlite_snapshot(db_path, snapshot_id="snap-1", file_id="drv-1")
    finally:
        db_path.chmod(stat.S_IRUSR | stat.S_IWUSR)

    raw_after = db_path.read_bytes()
    assert raw_after == raw_before
    assert loaded.sha256 == sha_before
    assert loaded.captured_at == captured_at
    assert loaded.chronology_known is True
    assert loaded.verified_flag_semantics == frozenset({"stage"})
    assert len(loaded.cards) == 1
    assert loaded.cards[0] == card
    assert loaded.events == events
    assert loaded.daily_goals == goals


def test_t19_corrupted_and_missing_sqlite_rejected(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.sqlite"
    with pytest.raises(SnapshotError):
        load_sqlite_snapshot(missing, snapshot_id="s-missing", file_id="f-missing")

    garbage = tmp_path / "garbage.sqlite"
    garbage.write_bytes(b"not a sqlite database at all")
    with pytest.raises(CorruptedSnapshotError):
        load_sqlite_snapshot(garbage, snapshot_id="s-garbage", file_id="f-garbage")

    empty = tmp_path / "empty.sqlite"
    empty.write_bytes(b"")
    with pytest.raises(CorruptedSnapshotError):
        load_sqlite_snapshot(empty, snapshot_id="s-empty", file_id="f-empty")

    missing_table = tmp_path / "missing_table.sqlite"
    with closing(sqlite3.connect(missing_table)) as conn:
        conn.execute(
            "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        conn.commit()
    with pytest.raises(CorruptedSnapshotError):
        load_sqlite_snapshot(missing_table, snapshot_id="s-tbl", file_id="f-tbl")

    bad_ts = tmp_path / "bad_ts.sqlite"
    create_synthetic_reword_sqlite(bad_ts, cards=())
    with closing(sqlite3.connect(bad_ts)) as conn:
        conn.execute(
            "INSERT INTO metadata (key, value) VALUES (?, ?)",
            ("backup_created_at", "not-a-timestamp"),
        )
        conn.commit()
    with pytest.raises(CorruptedSnapshotError):
        load_sqlite_snapshot(bad_ts, snapshot_id="s-ts", file_id="f-ts")

    corrupt_btree = tmp_path / "corrupt_btree.sqlite"
    create_synthetic_reword_sqlite(
        corrupt_btree, cards=(_reword_card("rw-1", _payload()),), backup_created_at=_T0
    )
    raw = bytearray(corrupt_btree.read_bytes())
    raw[100:200] = b"\xff" * 100
    corrupt_btree.write_bytes(bytes(raw))
    with pytest.raises(CorruptedSnapshotError):
        load_sqlite_snapshot(
            corrupt_btree, snapshot_id="s-corrupt", file_id="f-corrupt"
        )


def test_t19_chronology_never_inferred_from_events_or_daily_goals(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "no_timestamp.sqlite"
    event_time = datetime(2026, 12, 15, 20, 0, tzinfo=UTC)
    card = replace(
        _reword_card("rw-1", _payload()),
        has_history=True,
        event_count=1,
        last_event_at=event_time,
    )
    create_synthetic_reword_sqlite(
        db_path,
        cards=(card,),
        events=(StudyEvent(event_id="ev-1", reword_id="rw-1", occurred_at=event_time),),
        daily_goals=(DailyGoalRecord(goal_date=date(2026, 12, 16), target_count=10),),
        backup_created_at=None,
    )

    loaded = load_sqlite_snapshot(db_path, snapshot_id="snap-unknown", file_id="f-1")
    assert loaded.captured_at is None
    assert loaded.chronology_known is False

    expected = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)
    loaded_with_expected = load_sqlite_snapshot(
        db_path,
        snapshot_id="snap-expected",
        file_id="f-1",
        expected_captured_at=expected,
    )
    assert loaded_with_expected.captured_at == expected
    assert loaded_with_expected.chronology_known is True


def test_t19_compare_snapshots_separates_changes_without_double_counting() -> None:
    t1 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 10, 10, 0, tzinfo=UTC)
    card_keep = replace(
        _reword_card(
            "rw-1",
            _payload("to follow up on", translation_ru="уточнить"),
            categories=frozenset({"GPT", "Work", "Calls"}),
        ),
        has_history=True,
        event_count=2,
        last_event_at=t1,
    )
    card_remove = _reword_card(
        "rw-2",
        _payload("to wrap up", translation_ru="подвести итог"),
        categories=frozenset({"GPT"}),
    )
    snap1 = _snapshot("s1", captured_at=t1, sha256="h1", cards=(card_keep, card_remove))

    baseline = compare_snapshots(None, snap1)
    assert baseline == SnapshotDiff(
        added=(card_keep, card_remove),
        removed=(),
        field_edits=(),
        category_changes=(),
        progress_changes=(),
        is_initial_baseline=True,
    )

    card_keep_v2 = replace(
        card_keep,
        payload=replace(card_keep.payload, translation_ru="вернуться к вопросу"),
        categories=frozenset({"GPT", "Calls", "Urgent"}),
        event_count=5,
        last_event_at=t2,
    )
    card_add = _reword_card(
        "rw-3",
        _payload("to push back", translation_ru="перенести"),
        categories=frozenset({"GPT", "Meetings", "Work"}),
    )
    snap2 = _snapshot("s2", captured_at=t2, sha256="h2", cards=(card_keep_v2, card_add))

    diff = compare_snapshots(snap1, snap2)
    assert diff.is_initial_baseline is False
    assert diff.added == (card_add,)
    assert diff.removed == (card_remove,)
    assert diff.field_edits == (
        CardFieldEdit(
            reword_id="rw-1",
            study_form="to follow up on",
            changed_fields=(("translation_ru", "уточнить", "вернуться к вопросу"),),
        ),
    )
    assert diff.category_changes == (
        CategoryChange(
            reword_id="rw-1",
            study_form="to follow up on",
            added_categories=frozenset({"Urgent"}),
            removed_categories=frozenset({"Work"}),
        ),
    )
    assert diff.progress_changes == (
        ProgressChange(
            reword_id="rw-1",
            study_form="to follow up on",
            old_event_count=2,
            new_event_count=5,
            old_last_event_at=t1,
            new_last_event_at=t2,
        ),
    )

    identical = compare_snapshots(snap2, snap2)
    assert identical == SnapshotDiff(
        added=(),
        removed=(),
        field_edits=(),
        category_changes=(),
        progress_changes=(),
        is_initial_baseline=False,
    )


def test_t19_ingest_rejects_older_and_asks_on_unclear_chronology() -> None:
    t_old = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    t_new = datetime(2026, 12, 10, 10, 0, tzinfo=UTC)
    card = _reword_card("rw-1", _payload())

    active = _snapshot("s-new", captured_at=t_new, sha256="sha-new", cards=(card,))
    older = _snapshot("s-old", captured_at=t_old, sha256="sha-old", cards=())

    same_result = ingest_snapshot(
        replace(active, snapshot_id="s-dup"),
        current_active=active,
        stored_backups=(active,),
    )
    assert same_result.accepted is True
    assert same_result.needs_chronology_choice is False
    assert same_result.rotation_proposal is None
    assert same_result.diff is not None
    assert same_result.diff.added == ()

    older_result = ingest_snapshot(
        older, current_active=active, stored_backups=(active,)
    )
    assert older_result.accepted is False
    assert older_result.needs_chronology_choice is False
    assert older_result.active_snapshot == active
    assert older_result.rotation_proposal is None

    unclear = replace(
        _snapshot("s-unclear", captured_at=None, sha256="sha-unclear", cards=(card,)),
        events=(
            StudyEvent(
                event_id="ev-1",
                reword_id="rw-1",
                occurred_at=datetime(2026, 12, 20, 12, 0, tzinfo=UTC),
            ),
        ),
        daily_goals=(DailyGoalRecord(goal_date=date(2026, 12, 20), target_count=10),),
    )
    ask = ingest_snapshot(unclear, current_active=active, stored_backups=(active,))
    assert ask.accepted is False
    assert ask.needs_chronology_choice is True
    assert ask.active_snapshot == active
    assert ask.rotation_proposal is None

    keep = ingest_snapshot(
        unclear,
        current_active=active,
        stored_backups=(active,),
        chronology_choice="keep_current",
    )
    assert keep.accepted is False
    assert keep.needs_chronology_choice is False
    assert keep.active_snapshot == active

    use_new = ingest_snapshot(
        unclear,
        current_active=active,
        stored_backups=(active,),
        chronology_choice="use_new",
    )
    assert use_new.accepted is True
    assert use_new.needs_chronology_choice is False
    assert use_new.active_snapshot == unclear
    assert use_new.rotation_proposal is None

    with pytest.raises(SnapshotError):
        ingest_snapshot(
            unclear,
            current_active=active,
            stored_backups=(active,),
            chronology_choice="invalid_option",
        )


def test_t20_rotation_on_fourth_backup_and_confirmation_flow() -> None:
    assert TARGET_VERIFIED_BACKUPS == _EXPECTED_BACKUP_TARGET
    base = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    s1 = _snapshot("s1", filename="bak-1.db", captured_at=base, sha256="h1")
    s2 = _snapshot(
        "s2", filename="bak-2.db", captured_at=base + timedelta(days=5), sha256="h2"
    )
    s3 = _snapshot(
        "s3", filename="bak-3.db", captured_at=base + timedelta(days=10), sha256="h3"
    )
    s4 = _snapshot(
        "s4", filename="bak-4.db", captured_at=base + timedelta(days=15), sha256="h4"
    )

    res3 = ingest_snapshot(s3, current_active=s2, stored_backups=(s1, s2))
    assert res3.accepted is True
    assert res3.rotation_proposal is None

    res4 = ingest_snapshot(s4, current_active=s3, stored_backups=(s1, s2, s3))
    assert res4.accepted is True
    proposal = res4.rotation_proposal
    assert isinstance(proposal, RotationProposal)
    assert proposal.candidate_to_trash == s1
    assert proposal.kept_backups == (s4, s3, s2)
    assert "bak-1.db" in proposal.message
    assert "s1" in proposal.message

    all_four = (s1, s2, s3, s4)
    kept_after_refusal, trashed_refusal = apply_rotation_decision(
        all_four, proposal, confirmed=False
    )
    assert kept_after_refusal == all_four
    assert trashed_refusal is None

    kept_after_confirm, trashed_confirm = apply_rotation_decision(
        all_four, proposal, confirmed=True
    )
    assert trashed_confirm == s1
    assert kept_after_confirm == (s2, s3, s4)

    s_unknown = _snapshot("s-unk", filename="unk.db", captured_at=None, sha256="hu")
    res_unclear = ingest_snapshot(
        s4, current_active=s3, stored_backups=(s_unknown, s2, s3)
    )
    assert res_unclear.accepted is True
    assert res_unclear.rotation_proposal is None


def test_t23_staleness_reminder_fires_once_after_30_days() -> None:
    assert STALE_SNAPSHOT_DAYS == _EXPECTED_STALE_DAYS
    captured = datetime(2026, 11, 1, 10, 0, tzinfo=UTC)
    active = _snapshot("snap-30", captured_at=captured, sha256="h30")

    assert check_snapshot_staleness(
        None, now=captured + timedelta(days=40), already_reminded_for=None
    ) == (False, None)

    assert check_snapshot_staleness(
        active, now=captured + timedelta(days=29), already_reminded_for=None
    ) == (False, 29)

    assert check_snapshot_staleness(
        active, now=captured + timedelta(days=30), already_reminded_for=None
    ) == (True, 30)

    assert check_snapshot_staleness(
        active, now=captured + timedelta(days=45), already_reminded_for="snap-30"
    ) == (False, 45)

    newer_stale = _snapshot(
        "snap-31", captured_at=captured + timedelta(days=1), sha256="h31"
    )
    assert check_snapshot_staleness(
        newer_stale, now=captured + timedelta(days=45), already_reminded_for="snap-30"
    ) == (True, 44)


def _build_issue15_fixture() -> tuple[
    tuple[QueueCard, ...], tuple[ExportRecord, ...], SnapshotRecord, str, str
]:
    meta = _metadata()
    p1 = _payload("to follow up on", translation_ru="вернуться к вопросу")
    p2_old = _payload(
        "to walk someone through something", translation_ru="пошагово объяснить кому-то"
    )
    p2_new = _payload(
        "to walk someone through something",
        translation_ru="провести по шагам, детально объяснить",
    )
    p3 = replace(_payload("fair", translation_ru="справедливый"), ipa="[f\u025br]")
    p4 = _payload("to push back", translation_ru="перенести")
    p5 = _payload("already done", translation_ru="уже готово")

    queue = (
        _queue_card("c1", (CardVersion("v1", 1, p1, meta, _T0, "op-1"),), now=_T0),
        _queue_card(
            "c2",
            (
                CardVersion("v2-old", 1, p2_old, meta, _T0, "op-2"),
                CardVersion("v2-new", 2, p2_new, meta, _T1, "op-2b"),
            ),
            now=_T1,
        ),
        _queue_card("c3", (CardVersion("v3", 1, p3, meta, _T0, "op-3"),), now=_T0),
        _queue_card("c4", (CardVersion("v4", 1, p4, meta, _T0, "op-4"),), now=_T0),
        _queue_card(
            "c5",
            (CardVersion("v5", 1, p5, meta, _T0, "op-5"),),
            state=CardQueueState.IMPORTED,
            now=_T0,
        ),
    )
    export = ExportRecord(
        export_id="exp-1",
        created_at=_T0,
        items=(
            ExportItem("c1", "v1", 1, p1.study_form, p1.translation_ru, p1),
            ExportItem(
                "c2", "v2-old", 1, p2_old.study_form, p2_old.translation_ru, p2_old
            ),
            ExportItem("c3", "v3", 1, p3.study_form, p3.translation_ru, p3),
            ExportItem("c4", "v4", 1, p4.study_form, p4.translation_ru, p4),
        ),
        confirmed_version_ids=frozenset(),
        csv_sha256="csv-sha",
    )
    snapshot = _snapshot(
        "snap-fresh",
        captured_at=_T2,
        sha256="snap-sha",
        cards=(
            _reword_card("rw-1", replace(p1, study_form="  To Follow Up On ")),
            _reword_card("rw-2", p2_old),
            _reword_card(
                "rw-fair-light",
                replace(_payload("fair", translation_ru="светлый"), ipa="[f\u025br]"),
                categories=frozenset({"BuiltIn"}),
                is_gpt=False,
            ),
        ),
    )
    return queue, (export,), snapshot, p2_old.translation_ru, p2_new.translation_ru


def test_issue15_reconcile_partial_import_senses_old_versions_and_idempotency() -> None:
    queue, exports, snapshot, old_tr, new_tr = _build_issue15_fixture()

    result = reconcile_queue_with_snapshot(queue, exports, snapshot, now=_T2)
    assert result.matched_card_ids == ("c1",)
    assert result.old_version_matched_routed_to_review == (("c2", "v2-old"),)
    assert result.remaining_card_ids == ("c3", "c4")
    assert result.conflicts == (
        ReconcileConflict(
            card_id="c3",
            study_form="fair",
            queued_version_id="v3",
            reword_id="rw-fair-light",
            differences=("translation_ru",),
        ),
    )

    by_id = {card.card_id: card for card in result.updated_cards}
    assert by_id["c1"].state is CardQueueState.IMPORTED
    assert by_id["c2"].state is CardQueueState.IMPORTED
    assert by_id["c3"].state is CardQueueState.QUEUED
    assert by_id["c4"].state is CardQueueState.QUEUED
    assert by_id["c5"].state is CardQueueState.IMPORTED

    assert len(result.new_review_findings) == 1
    finding = result.new_review_findings[0]
    assert finding.card_ref == "rw-2"
    assert finding.field_name == "translation_ru"
    assert finding.original_text == old_tr
    assert finding.suggested_text == new_tr
    assert finding.manual_edit_text == new_tr
    assert finding.decision is ReviewDecisionStatus.OPEN

    rerun = reconcile_queue_with_snapshot(
        result.updated_cards, exports, snapshot, now=_T2
    )
    assert rerun.matched_card_ids == ()
    assert rerun.old_version_matched_routed_to_review == ()
    assert rerun.new_review_findings == ()
    assert rerun.remaining_card_ids == ("c3", "c4")
    assert rerun.updated_cards == result.updated_cards


def test_issue15_reconcile_polysemous_match_and_example_edit_routing() -> None:
    meta = _metadata()
    p_fair = replace(_payload("fair", translation_ru="справедливый"), ipa="[f\u025br]")
    c_fair = _queue_card(
        "c-fair", (CardVersion("vf1", 1, p_fair, meta, _T0, "op-f"),), now=_T0
    )

    p_dc_old = _payload(
        "to double-check",
        translation_ru="перепроверить, ещё раз убедиться",
        example2_en="Could you double-check our pickup time?",
        example2_ru="Можете ещё раз уточнить, во сколько нас заберут?",
    )
    p_dc_new = replace(
        p_dc_old,
        example2_en="Can you double-check the flight number?",
        example2_ru="Можешь перепроверить номер рейса?",
    )
    v_dc_old = CardVersion("vdc-1", 1, p_dc_old, meta, _T0, "op-d1")
    v_dc_new = CardVersion("vdc-2", 2, p_dc_new, meta, _T1, "op-d2")
    c_dc = _queue_card("c-dc", (v_dc_old, v_dc_new), now=_T1)

    export = ExportRecord(
        export_id="exp-dc",
        created_at=_T0,
        items=(
            ExportItem(
                "c-dc",
                "vdc-1",
                1,
                p_dc_old.study_form,
                p_dc_old.translation_ru,
                p_dc_old,
            ),
        ),
        confirmed_version_ids=frozenset(),
        csv_sha256="sha-dc",
    )
    snapshot = _snapshot(
        "snap-poly",
        captured_at=_T2,
        sha256="sha-poly",
        cards=(
            _reword_card(
                "rw-light",
                replace(_payload("fair", translation_ru="светлый"), ipa="[f\u025br]"),
                categories=frozenset({"BuiltIn"}),
                is_gpt=False,
            ),
            _reword_card("rw-just", p_fair),
            _reword_card("rw-dc", p_dc_old),
        ),
    )

    result = reconcile_queue_with_snapshot((c_fair, c_dc), (export,), snapshot, now=_T2)
    assert result.matched_card_ids == ("c-fair",)
    assert result.old_version_matched_routed_to_review == (("c-dc", "vdc-1"),)
    assert result.remaining_card_ids == ()
    assert result.conflicts == ()
    assert {f.field_name for f in result.new_review_findings} == {
        "example2_en",
        "example2_ru",
    }


def test_issue15_removed_card_untouched_and_translation_diff_conflicts() -> None:
    meta = _metadata()
    p_syn = _payload("to sort out", translation_ru="понять, разобраться")
    c_syn = _queue_card(
        "c-syn", (CardVersion("vs1", 1, p_syn, meta, _T0, "op-s"),), now=_T0
    )
    c_rem = _queue_card(
        "c-rem",
        (CardVersion("vr1", 1, _payload("removed"), meta, _T0, "op-r"),),
        state=CardQueueState.REMOVED,
        now=_T0,
    )
    snapshot = _snapshot(
        "snap-syn",
        captured_at=_T2,
        sha256="sha-syn",
        cards=(
            _reword_card(
                "rw-syn", _payload("to sort out", translation_ru="разобраться; понять")
            ),
            _reword_card("rw-rem", _payload("removed")),
        ),
    )

    result = reconcile_queue_with_snapshot((c_syn, c_rem), (), snapshot, now=_T2)
    assert result.matched_card_ids == ()
    assert result.remaining_card_ids == ("c-syn",)
    assert result.conflicts == (
        ReconcileConflict(
            card_id="c-syn",
            study_form="to sort out",
            queued_version_id="vs1",
            reword_id="rw-syn",
            differences=("translation_ru",),
        ),
    )
    by_id = {c.card_id: c for c in result.updated_cards}
    assert by_id["c-syn"].state is CardQueueState.QUEUED
    assert by_id["c-rem"].state is CardQueueState.REMOVED


def test_f10_reconcile_surfaces_ipa_and_example_differences_as_conflict() -> None:
    meta = _metadata()
    queued_payload = _payload("to follow up on", translation_ru="вернуться к вопросу")
    queued_card = _queue_card(
        "c-f10",
        (CardVersion("v-f10", 1, queued_payload, meta, _T0, "op-f10"),),
        now=_T0,
    )
    snap_payload = replace(
        queued_payload,
        ipa="[t\u0259 \u02c8f\u0251lo\u028a \u028cp \u0251n]",
        example1_en="Please follow up on this tomorrow.",
    )
    snapshot = _snapshot(
        "snap-f10",
        captured_at=_T2,
        sha256="sha-f10",
        cards=(_reword_card("rw-f10", snap_payload),),
    )

    result = reconcile_queue_with_snapshot((queued_card,), (), snapshot, now=_T2)
    assert result.matched_card_ids == ()
    assert result.old_version_matched_routed_to_review == ()
    assert result.remaining_card_ids == ("c-f10",)
    assert len(result.conflicts) == 1
    assert result.conflicts[0] == ReconcileConflict(
        card_id="c-f10",
        study_form="to follow up on",
        queued_version_id="v-f10",
        reword_id="rw-f10",
        differences=("ipa", "example1_en"),
    )
    assert "ipa" in result.conflicts[0].differences
    assert "example1_en" in result.conflicts[0].differences
    assert result.updated_cards[0].state is CardQueueState.QUEUED


def test_p1_5_same_filename_and_id_deduplicate_by_sha256_only() -> None:
    day1 = _snapshot(
        "backup", filename="backup.sqlite", captured_at=_T0, sha256="sha-day1"
    )
    day2 = _snapshot(
        "backup", filename="backup.sqlite", captured_at=_T1, sha256="sha-day2"
    )
    day3 = _snapshot(
        "backup", filename="backup.sqlite", captured_at=_T2, sha256="sha-day3"
    )
    day4 = _snapshot(
        "backup",
        filename="backup.sqlite",
        captured_at=_T2 + timedelta(days=2),
        sha256="sha-day4",
    )

    rejected = ingest_snapshot(day2, current_active=day3, stored_backups=(day1, day3))
    assert rejected.accepted is False
    assert rejected.needs_chronology_choice is False
    assert rejected.active_snapshot == day3

    accepted4 = ingest_snapshot(
        day4, current_active=day3, stored_backups=(day1, day2, day3)
    )
    assert accepted4.accepted is True
    assert accepted4.rotation_proposal is not None
    assert accepted4.rotation_proposal.candidate_to_trash == day1
    assert accepted4.rotation_proposal.kept_backups == (day4, day3, day2)

    kept, trashed = apply_rotation_decision(
        (day1, day2, day3, day4), accepted4.rotation_proposal, confirmed=True
    )
    assert trashed == day1
    assert kept == (day2, day3, day4)
