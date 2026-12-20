import hashlib
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from reword_assistant import (
    CSV_FIELD_COUNT,
    BatchOutcomeKind,
    CardLinguistics,
    CardMetadata,
    CardPayload,
    CardQueueState,
    CardVersion,
    CefrLevel,
    Confidence,
    CsvFormatError,
    CsvSyncState,
    DailyGoalRecord,
    DriveResourceKind,
    EncounterContext,
    ExportItem,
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
    ReWordCard,
    Severity,
    SnapshotRecord,
    SourceKind,
    SpeechObservation,
    StudyEvent,
    WorkspaceSettings,
    compute_csv_sha256,
    parse_cards,
    serialize_cards,
    validate_card_payload,
)

FIXTURES = Path(__file__).with_name("fixtures")

_BASE_CARD = CardPayload(
    study_form="to figure out",
    ipa="[tu \u02c8f\u026a\u0261j\u0259r a\u028at]",
    translation_ru="разобраться, понять",
    example1_en="Let's figure this out together.",
    example1_ru="Давай разберёмся \u0441 этим вместе.",
    example2_en="It took me a while to figure out the new schedule.",
    example2_ru="Мне понадобилось время, чтобы разобраться в новом расписании.",
)


def _read_fixture(filename: str) -> str:
    return (FIXTURES / filename).read_text(encoding="utf-8")


def test_empty_queue_round_trip_and_hash() -> None:
    assert not serialize_cards(())
    assert not parse_cards("")
    assert not parse_cards("   \n\t\r\n")
    assert compute_csv_sha256("") == hashlib.sha256(b"").hexdigest()
    pilot_text = _read_fixture("ReWord-Pilot.csv")
    assert (
        compute_csv_sha256(pilot_text)
        == hashlib.sha256(pilot_text.encode("utf-8")).hexdigest()
    )


def test_serialize_format_no_header_semicolon_quote_all() -> None:
    card = _BASE_CARD
    assert len(card.to_row()) == CSV_FIELD_COUNT
    csv_text = serialize_cards([card])
    expected = (
        '"to figure out";'
        '"[tu \u02c8f\u026a\u0261j\u0259r a\u028at]";'
        '"разобраться, понять";'
        '"Let\'s figure this out together.";'
        '"Давай разберёмся \u0441 этим вместе.";'
        '"It took me a while to figure out the new schedule.";'
        '"Мне понадобилось время, чтобы разобраться в новом расписании."\n'
    )
    assert csv_text == expected
    assert parse_cards(csv_text, strict_quoting=True) == (card,)


def test_t09_special_characters_round_trip() -> None:
    card = replace(
        _BASE_CARD,
        study_form='to keep it "quiet"; mostly',
        ipa="[tu kip \u026at \u02c8kwa\u026a\u0259t]",
        translation_ru="держать «тихо»; не афишировать",
        example1_en='I\'ll say "quiet"; nobody needs to know yet.',
        example1_ru="Я скажу «тише»; пока никому не нужно знать.",
        example2_en='She whispered, "Stay quiet; the call has started."',
        example2_ru="Она прошептала: «Сиди тихо; созвон уже начался».",
    )
    csv_text = serialize_cards((card,))
    assert '""quiet""' in csv_text
    parsed = parse_cards(csv_text, strict_quoting=True)
    assert parsed == (card,)
    assert len(parsed[0].to_row()) == CSV_FIELD_COUNT


@pytest.mark.parametrize(
    ("filename", "expected_count"),
    [("ReWord-Pilot.csv", 3), ("ReWord-Merge-Test.csv", 4)],
)
def test_fixture_files_round_trip_byte_identical(
    filename: str, expected_count: int
) -> None:
    raw_text = _read_fixture(filename)
    cards = parse_cards(raw_text, strict_quoting=True)
    assert len(cards) == expected_count
    serialized = serialize_cards(cards)
    assert serialized == raw_text
    assert compute_csv_sha256(serialized) == compute_csv_sha256(raw_text)


def test_rejects_wrong_column_count() -> None:
    too_few = '"a";"[a]";"\u0431";"c";"\u0433";"d"\n'
    too_many = '"a";"[a]";"\u0431";"c";"\u0433";"d";"\u0435";"extra"\n'
    blank_middle = (
        serialize_cards([_BASE_CARD])
        + "\n"
        + serialize_cards([replace(_BASE_CARD, study_form="to check in")])
    )
    for bad_csv in (too_few, too_many, blank_middle):
        with pytest.raises(CsvFormatError) as captured:
            parse_cards(bad_csv)
        assert captured.value.row_index is not None


@pytest.mark.parametrize(
    "field_name",
    [
        "study_form",
        "ipa",
        "translation_ru",
        "example1_en",
        "example1_ru",
        "example2_en",
        "example2_ru",
    ],
)
def test_rejects_empty_fields(field_name: str) -> None:
    bad_payload = replace(_BASE_CARD, **{field_name: "   "})
    assert validate_card_payload(bad_payload)
    with pytest.raises(CsvFormatError) as captured:
        serialize_cards([bad_payload])
    assert captured.value.row_index == 1


def test_rejects_newlines_inside_fields() -> None:
    bad_payload = replace(_BASE_CARD, example1_en="First line\nSecond line")
    errors = validate_card_payload(bad_payload)
    assert errors
    with pytest.raises(CsvFormatError):
        serialize_cards([bad_payload])


@pytest.mark.parametrize(
    "bad_ipa",
    [
        "f\u0251lo\u028a",
        "[f\u0251lo\u028a",
        "f\u0251lo\u028a]",
        "[]",
        "[   ]",
        "[a\u026a w\u026a\u0283 a\u026a k\u028ad (Past Simple)]",
        "[\u0261o\u028a Present Simple]",
        "[w\u025bnt Past Participle]",
    ],
)
def test_rejects_invalid_ipa_and_tense_labels(bad_ipa: str) -> None:
    bad_payload = replace(_BASE_CARD, ipa=bad_ipa)
    assert validate_card_payload(bad_payload)
    with pytest.raises(CsvFormatError):
        serialize_cards([bad_payload])


@pytest.mark.parametrize(
    ("study_form", "bad_ipa"),
    [
        ("to follow up on", "[to follow up on]"),
        ("to follow up on", "[TO FOLLOW UP ON]"),
        ("color", "[color]"),
    ],
)
def test_rejects_orthography_as_ipa(study_form: str, bad_ipa: str) -> None:
    bad_payload = replace(_BASE_CARD, study_form=study_form, ipa=bad_ipa)
    errors = validate_card_payload(bad_payload)
    assert errors
    with pytest.raises(CsvFormatError):
        serialize_cards([bad_payload])


@pytest.mark.parametrize(
    ("study_form", "valid_ipa"),
    [("test", "[t\u025bst]"), ("big", "[b\u026a\u0261]"), ("fair", "[f\u025br]")],
)
def test_allows_genuine_short_phonetic_ipa(study_form: str, valid_ipa: str) -> None:
    payload = replace(_BASE_CARD, study_form=study_form, ipa=valid_ipa)
    assert not validate_card_payload(payload)


@pytest.mark.parametrize(
    "bad_translation",
    [
        "значение «to follow up on»",
        'значение "test phrase"',
        "TODO",
        "todo",
        "TBD",
        "...",
        "???",
        "-",
    ],
)
def test_rejects_placeholder_translations(bad_translation: str) -> None:
    bad_payload = replace(_BASE_CARD, translation_ru=bad_translation)
    errors = validate_card_payload(bad_payload)
    assert errors
    with pytest.raises(CsvFormatError):
        serialize_cards([bad_payload])


def test_rejects_malformed_csv_and_unquoted_when_strict() -> None:
    unclosed_quote = '"a";"[a]";"\u0431";"c";"\u0433";"d";"e\n'
    with pytest.raises(CsvFormatError):
        parse_cards(unclosed_quote)

    unquoted = (
        "to go;[\u0261o\u028a];идти;Let us go.;Пошли.;I have to go.;Мне пора идти.\n"
    )
    cards = parse_cards(unquoted)
    assert len(cards) == 1
    with pytest.raises(CsvFormatError):
        parse_cards(unquoted, strict_quoting=True)


def _assert_frozen_setattr(target: object, field: str, value: object) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(target, field, value)


def test_queue_and_export_models_are_frozen() -> None:
    now = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    card = _BASE_CARD
    _assert_frozen_setattr(card, "study_form", "mutated")

    linguistics = CardLinguistics(
        priority=Priority.P1,
        cefr=CefrLevel.B1,
        part_of_speech=PartOfSpeech.PHRASAL_VERB,
        sense_key="understand",
        sense_gloss="to understand or solve something",
    )
    metadata = CardMetadata(
        linguistics=linguistics,
        context=EncounterContext(topic="Planning call", phrase="Let's figure this out"),
    )
    version = CardVersion(
        version_id="ver-1",
        version_number=1,
        payload=card,
        metadata=metadata,
        created_at=now,
        operation_id="op-1",
    )
    queued = QueueCard(
        card_id="card-1",
        unit_key="phrasal_verb:figure_out:understand",
        state=CardQueueState.QUEUED,
        current_version=version,
        versions=(version,),
        request_count=1,
        created_at=now,
        updated_at=now,
    )
    export = ExportRecord(
        export_id="exp-1",
        created_at=now,
        items=(
            ExportItem(
                card_id=queued.card_id,
                version_id=version.version_id,
                version_number=version.version_number,
                study_form=card.study_form,
                translation_ru=card.translation_ru,
                payload=card,
            ),
        ),
        confirmed_version_ids=frozenset(),
        csv_sha256=compute_csv_sha256(serialize_cards([card])),
        is_emergency=True,
    )
    history = HistoryEntry(
        operation_id="op-1",
        action=HistoryAction.ADD,
        timestamp=now,
        chat_id="chat-1",
        summary="Added card",
        card_id=queued.card_id,
        version_id=version.version_id,
    )
    assert Priority.P1.value == "P1"
    assert HistoryAction.CONFIRM_IMPORT.value == "confirm_import"
    assert SourceKind.DIALOGUE.value == "dialogue"
    assert BatchOutcomeKind.ADDED.value == "added"
    assert MatchDisposition.EXACT_UNIT.value == "exact_unit"
    assert DriveResourceKind.CSV_FILE.value == "csv_file"
    assert export.is_emergency is True
    assert history.action is HistoryAction.ADD


def test_snapshot_review_and_settings_models() -> None:
    now = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    card = _BASE_CARD
    reword_card = ReWordCard(
        reword_id="rw-1",
        payload=card,
        categories=frozenset({"GPT"}),
        is_custom=True,
        is_gpt=True,
        has_history=False,
    )
    _assert_frozen_setattr(reword_card, "is_gpt", value=False)
    snapshot = SnapshotRecord(
        snapshot_id="snap-1",
        file_id="file-1",
        filename="backup.db",
        captured_at=now,
        sha256="abc",
        cards=(reword_card,),
        events=(StudyEvent(event_id="ev-1", reword_id="rw-1", occurred_at=now),),
        daily_goals=(DailyGoalRecord(goal_date=date(2026, 12, 20), target_count=10),),
        chronology_known=True,
    )
    finding = ReviewFinding(
        finding_id="find-1",
        card_ref="rw-1",
        card_version_ref="1",
        field_name="example1_en",
        original_text=card.example1_en,
        suggested_text="Let's figure it out today.",
        reason="More natural phrasing",
        severity=Severity.LOW,
        confidence=Confidence.HIGH,
        study_priority=Priority.P1,
        category="GPT",
        decision=ReviewDecisionStatus.OPEN,
        manual_edit_text="",
        created_at=now,
    )
    observation = SpeechObservation(
        observation_id="obs-1",
        topic="Calls",
        difficulty_summary="Dropped preposition",
        user_pattern="figure it",
        natural_us_variant="figure it out",
        recorded_at=now,
        source_chat_id="chat-1",
    )
    ignored = IgnoredSense(
        unit_key="verb:gaudy:flashy",
        expression="gaudy",
        sense_key="flashy",
        reason="Low utility",
        created_at=now,
    )
    settings = WorkspaceSettings(
        folder_id="fld",
        folder_owner="user",
        database_id="db",
        csv_file_id="csv",
        csv_link="https://example.invalid/csv",
        backup_folder_id="bak",
        archive_folder_id="arc",
    )

    assert snapshot.chronology_known is True
    assert finding.decision is ReviewDecisionStatus.OPEN
    assert observation.topic == "Calls"
    assert ignored.sense_key == "flashy"
    assert settings.csv_sync_state is CsvSyncState.SYNCED
