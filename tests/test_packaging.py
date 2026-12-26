import hashlib
import json
import shutil
import zipfile
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import reword_assistant.packaging as packaging_module
from reword_assistant.csv_codec import CSV_FIELD_COUNT, parse_cards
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
    EncounterContext,
    ExportItem,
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
from reword_assistant.packaging import (
    FIXED_ZIP_TIMESTAMP,
    OPTIONAL_DOC_ENTRIES,
    REQUIRED_PACKAGE_ENTRIES,
    PackageValidationError,
    build_plugin_zip,
    main,
    verify_package_zip,
)
from reword_assistant.storage import InMemoryDriveBackend
from reword_assistant.upgrade_check import (
    UpgradeCheckResult,
    verify_upgrade_preserves_workspace,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OWNER = "learner@example.com"
_NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
_UPGRADE_TIME = _NOW + timedelta(days=2)
_POSIX_FILE_MODE_ATTR = 0o644 << 16
_UNIX_CREATE_SYSTEM = 3


def _copy_minimal_repo(dest: Path) -> None:
    for rel_path in REQUIRED_PACKAGE_ENTRIES:
        target = dest / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_REPO_ROOT / rel_path, target)


def _rewrite_zip_with_edits(
    source_zip: Path,
    dest_zip: Path,
    *,
    drop: frozenset[str] = frozenset(),
    replace_entries: dict[str, bytes] | None = None,
    add_entries: dict[str, bytes] | None = None,
) -> Path:
    replacements = replace_entries or {}
    additions = add_entries or {}
    with zipfile.ZipFile(source_zip, "r") as src, zipfile.ZipFile(dest_zip, "w") as dst:
        for info in src.infolist():
            if info.filename in drop:
                continue
            data = replacements.get(info.filename, src.read(info.filename))
            dst.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
        for name, data in additions.items():
            extra_info = zipfile.ZipInfo(filename=name, date_time=FIXED_ZIP_TIMESTAMP)
            extra_info.compress_type = zipfile.ZIP_DEFLATED
            extra_info.external_attr = _POSIX_FILE_MODE_ATTR
            extra_info.create_system = _UNIX_CREATE_SYSTEM
            dst.writestr(extra_info, data)
    return dest_zip


def _make_payload(study_form: str, translation_ru: str) -> CardPayload:
    return CardPayload(
        study_form=study_form,
        ipa="[\u02c8s\u026an\u03b8\u026at\u026ak]",
        translation_ru=translation_ru,
        example1_en=f"We tried {study_form} during the rehearsal.",
        example1_ru="Мы попробовали это на репетиции.",
        example2_en=f"Keep {study_form} in mind for tomorrow.",
        example2_ru="Держи это в уме на завтра.",
    )


def _build_seeded_cards() -> tuple[QueueCard, QueueCard]:
    linguistics = CardLinguistics(
        priority=Priority.P1,
        cefr=CefrLevel.B1,
        part_of_speech=PartOfSpeech.PHRASAL_VERB,
        sense_key="check_status",
        sense_gloss="уточнить продвижение дела",
        synonyms=("to check in on",),
    )
    meta_v1 = CardMetadata(
        linguistics=linguistics,
        context=EncounterContext(
            topic="project sync",
            phrase="Let's follow up on the timeline tomorrow.",
            chat_id="chat-1",
        ),
    )
    v1 = CardVersion(
        version_id="card-1-v1",
        version_number=1,
        payload=_make_payload("to follow up on", "вернуться к вопросу"),
        metadata=meta_v1,
        created_at=_NOW,
        operation_id="op-add-1",
    )
    v2 = CardVersion(
        version_id="card-1-v2",
        version_number=2,
        payload=_make_payload(
            "to follow up on", "вернуться к вопросу, уточнить статус"
        ),
        metadata=CardMetadata(
            linguistics=linguistics,
            context=meta_v1.context,
            alternative_examples=(
                ("Can you follow up on that note?", "Можешь уточнить по этой заметке?"),
            ),
        ),
        created_at=_NOW + timedelta(minutes=10),
        operation_id="op-edit-1",
    )
    queued_card = QueueCard(
        card_id="card-1",
        unit_key="to follow up on|phrasal_verb|check_status",
        state=CardQueueState.QUEUED,
        current_version=v2,
        versions=(v1, v2),
        request_count=2,
        created_at=_NOW,
        updated_at=_NOW + timedelta(minutes=10),
        extra_contexts=(
            EncounterContext(
                topic="daily standup",
                phrase="I will follow up on the delivery.",
                chat_id="chat-2",
            ),
        ),
    )
    imported_v1 = CardVersion(
        version_id="card-2-v1",
        version_number=1,
        payload=_make_payload("to wrap up", "подвести итог, завершить"),
        metadata=CardMetadata(
            linguistics=CardLinguistics(
                priority=Priority.P2,
                cefr=CefrLevel.B1,
                part_of_speech=PartOfSpeech.PHRASAL_VERB,
                sense_key="finish_meeting",
                sense_gloss="завершить встречу",
            )
        ),
        created_at=_NOW - timedelta(days=1),
        operation_id="op-add-2",
    )
    imported_card = QueueCard(
        card_id="card-2",
        unit_key="to wrap up|phrasal_verb|finish_meeting",
        state=CardQueueState.IMPORTED,
        current_version=imported_v1,
        versions=(imported_v1,),
        request_count=1,
        created_at=_NOW - timedelta(days=1),
        updated_at=_NOW,
    )
    return queued_card, imported_card


def _build_seeded_history() -> tuple[HistoryEntry, ...]:
    return (
        HistoryEntry(
            operation_id="op-setup",
            action=HistoryAction.SETUP,
            timestamp=_NOW - timedelta(days=1),
            chat_id="chat-1",
            summary="Initialized workspace",
        ),
        HistoryEntry(
            operation_id="op-add-1",
            action=HistoryAction.ADD,
            timestamp=_NOW,
            chat_id="chat-1",
            summary="Added to follow up on",
            card_id="card-1",
            version_id="card-1-v1",
        ),
        HistoryEntry(
            operation_id="op-edit-1",
            action=HistoryAction.EDIT,
            timestamp=_NOW + timedelta(minutes=10),
            chat_id="chat-2",
            summary="Updated translation for to follow up on",
            card_id="card-1",
            version_id="card-1-v2",
            previous_version_id="card-1-v1",
            previous_state=CardQueueState.QUEUED,
        ),
        HistoryEntry(
            operation_id="op-confirm-2",
            action=HistoryAction.CONFIRM_IMPORT,
            timestamp=_NOW,
            chat_id="chat-1",
            summary="Confirmed import of exp-1",
            card_id="card-2",
            version_id="card-2-v1",
        ),
    )


def _build_seeded_findings() -> tuple[ReviewFinding, ...]:
    return (
        ReviewFinding(
            finding_id="rev-approved",
            card_ref="rw-100",
            card_version_ref="1",
            field_name="example2_en",
            original_text="Let's wrap up.",
            suggested_text="Let's wrap up the call before noon.",
            reason="More specific everyday work context.",
            severity=Severity.MEDIUM,
            confidence=Confidence.HIGH,
            study_priority=Priority.P2,
            category="Work",
            decision=ReviewDecisionStatus.APPROVED,
            manual_edit_text="Let's wrap up the call before noon.",
            created_at=_NOW,
        ),
        ReviewFinding(
            finding_id="rev-rejected",
            card_ref="rw-100",
            card_version_ref="1",
            field_name="translation_ru",
            original_text="подвести итог, завершить",
            suggested_text="закончить",
            reason="Optional shortening.",
            severity=Severity.LOW,
            confidence=Confidence.LOW,
            study_priority=Priority.P2,
            category="Work",
            decision=ReviewDecisionStatus.REJECTED,
            manual_edit_text="",
            created_at=_NOW,
        ),
    )


def _seed_rich_workspace(backend: InMemoryDriveBackend) -> None:
    backend.setup_workspace(owner=_OWNER, now=_NOW)
    state = backend.load_state()
    queued_card, imported_card = _build_seeded_cards()
    imported_payload = imported_card.current_version.payload
    vocab_card = ReWordCard(
        reword_id="rw-100",
        payload=imported_payload,
        categories=frozenset({"GPT", "Work"}),
        is_custom=True,
        is_gpt=True,
        has_history=True,
        event_count=4,
        last_event_at=_NOW,
    )
    snapshot = SnapshotRecord(
        snapshot_id="snap-1",
        file_id="backup-file-1",
        filename="reword-backup-2026-12-20.sqlite",
        captured_at=_NOW,
        sha256="a" * 64,
        cards=(vocab_card,),
        events=(),
        daily_goals=(),
        chronology_known=True,
    )
    export_record = ExportRecord(
        export_id="exp-1",
        created_at=_NOW - timedelta(hours=2),
        items=(
            ExportItem(
                card_id="card-2",
                version_id="card-2-v1",
                version_number=1,
                study_form=imported_payload.study_form,
                translation_ru=imported_payload.translation_ru,
                payload=imported_payload,
            ),
        ),
        confirmed_version_ids=frozenset({"card-2-v1"}),
        csv_sha256="b" * 64,
    )
    speech_obs = (
        SpeechObservation(
            observation_id="obs-1",
            topic="status update",
            difficulty_summary="Used literal translation instead of phrasal verb",
            user_pattern="I will return to this question tomorrow.",
            natural_us_variant="I'll follow up on this tomorrow.",
            recorded_at=_NOW,
            source_chat_id="chat-1",
        ),
    )
    ignored = (
        IgnoredSense(
            unit_key="fair|adjective|light_color",
            expression="fair",
            sense_key="light_color",
            reason="User already knows this sense well.",
            created_at=_NOW,
        ),
    )

    rich_state = replace(
        state,
        settings=replace(state.settings, active_snapshot_id="snap-1"),
        cards=(queued_card, imported_card),
        vocabulary=(vocab_card,),
        exports=(export_record,),
        history=_build_seeded_history(),
        review_findings=_build_seeded_findings(),
        speech_observations=speech_obs,
        ignored=ignored,
        snapshots=(snapshot,),
    )
    backend.commit_state(rich_state)
    backend.rebuild_csv()


def test_build_plugin_zip_is_reproducible_and_whitelisted(tmp_path: Path) -> None:
    zip_a = tmp_path / "dist" / "reword-a.zip"
    zip_b = tmp_path / "other" / "reword-b.zip"

    report_a = build_plugin_zip(_REPO_ROOT, zip_a)
    report_b = build_plugin_zip(_REPO_ROOT, zip_b)

    assert zip_a.is_file()
    assert zip_b.is_file()
    assert report_a.sha256 == report_b.sha256
    assert report_a.sha256 == hashlib.sha256(zip_a.read_bytes()).hexdigest()
    assert zip_a.read_bytes() == zip_b.read_bytes()
    assert report_a.entries == report_b.entries
    assert report_a.verification.valid is True
    assert not report_a.verification.errors

    expected_optional = tuple(
        entry for entry in OPTIONAL_DOC_ENTRIES if (_REPO_ROOT / entry).is_file()
    )
    expected_entries = tuple(sorted((*REQUIRED_PACKAGE_ENTRIES, *expected_optional)))
    assert report_a.entries == expected_entries

    with zipfile.ZipFile(zip_a, "r") as zf:
        assert tuple(zf.namelist()) == expected_entries
        for info in zf.infolist():
            assert info.date_time == FIXED_ZIP_TIMESTAMP
            assert info.compress_type == zipfile.ZIP_DEFLATED
            assert info.external_attr == _POSIX_FILE_MODE_ATTR
            assert info.create_system == _UNIX_CREATE_SYSTEM


def test_build_plugin_zip_fails_when_required_entry_missing(tmp_path: Path) -> None:
    fake_repo = tmp_path / "repo"
    _copy_minimal_repo(fake_repo)
    (fake_repo / "plugin/instructions.md").unlink()
    out_zip = tmp_path / "out.zip"

    with pytest.raises(PackageValidationError) as exc_info:
        build_plugin_zip(fake_repo, out_zip)

    assert any("plugin/instructions.md" in err for err in exc_info.value.errors)
    assert not out_zip.exists()


def test_build_plugin_zip_unlinks_output_when_verification_fails(
    tmp_path: Path,
) -> None:
    fake_repo = tmp_path / "repo"
    _copy_minimal_repo(fake_repo)
    instructions = fake_repo / "plugin/instructions.md"
    instructions.write_text(
        instructions.read_text(encoding="utf-8") + "\nToken: sk-live-secret123456\n",
        encoding="utf-8",
    )
    out_zip = tmp_path / "tampered-build.zip"

    with pytest.raises(PackageValidationError) as exc_info:
        build_plugin_zip(fake_repo, out_zip)

    assert exc_info.value.errors
    assert not out_zip.exists()


def test_verify_package_zip_accepts_built_package(tmp_path: Path) -> None:
    out_zip = tmp_path / "reword-assistant.zip"
    report = build_plugin_zip(_REPO_ROOT, out_zip)

    verification = verify_package_zip(out_zip)

    assert verification == report.verification
    assert verification.valid is True
    assert not verification.errors
    assert verification.sha256 == report.sha256


@pytest.mark.parametrize(
    ("entry_name", "entry_bytes", "expected_fragment"),
    [
        ("backup/reword.sqlite", b"SQLite format 3\x00", "sqlite"),
        ("reword.db", b"SQLite format 3\x00", ".db"),
        (".env", b"API_KEY=demo", ".env"),
        (".scratch/notes.md", b"# scratch notes", ".scratch"),
        ("credentials_oauth.json", b'{"installed":{}}', "credentials"),
        ("client_secret_drive.json", b'{"web":{}}', "client_secret"),
        ("token_user.json", b'{"access_token":"x"}', "token"),
        ("docs/leaked-secret.md", b"Use sk-live-9876543210abcdef for auth.", "secret"),
        ("docs/leaked-google-key.md", b"key=AIzaSySyntheticLeak123456", "secret"),
        ("docs/leaked-aws.md", b"aws=AKIAIOSFODNN7EXAMPLE", "secret"),
        ("docs/leaked-ghp.md", b"ghp_1234567890abcdef1234", "secret"),
        ("docs/leaked-pem.md", b"-----BEGIN PRIVATE KEY-----\nMIIBVQ==", "secret"),
        ("docs/leaked-bearer.md", b"Authorization: Bearer abcdef1234567890", "secret"),
        (
            "docs/local-mac-path.md",
            b"Located at /Users/alex/Documents/ReWord/backup.sqlite",
            "local path",
        ),
        (
            "docs/local-win-path.md",
            rb"Located at C:\Users\alex\Documents\ReWord",
            "local path",
        ),
        (
            "docs/personal-email.md",
            b"Contact private.person@corp-internal.io for details.",
            "email",
        ),
    ],
)
def test_verify_package_zip_rejects_forbidden_entries_and_leaks(
    tmp_path: Path, entry_name: str, entry_bytes: bytes, expected_fragment: str
) -> None:
    clean_zip = tmp_path / "clean.zip"
    build_plugin_zip(_REPO_ROOT, clean_zip)
    tampered_zip = _rewrite_zip_with_edits(
        clean_zip, tmp_path / "tampered.zip", add_entries={entry_name: entry_bytes}
    )

    verification = verify_package_zip(tampered_zip)

    assert verification.valid is False
    assert any(expected_fragment in err.lower() for err in verification.errors)


def test_verify_package_zip_allows_synthetic_example_emails(tmp_path: Path) -> None:
    clean_zip = tmp_path / "clean.zip"
    build_plugin_zip(_REPO_ROOT, clean_zip)
    zip_with_example_email = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "example-email.zip",
        add_entries={
            "docs/synthetic-note.md": (
                b"Synthetic owner: learner@example.com or peer@example.org\n"
            )
        },
    )

    verification = verify_package_zip(zip_with_example_email)

    assert verification.valid is True
    assert not verification.errors


def test_verify_package_zip_rejects_missing_manifest_bad_schema_and_bad_csv(
    tmp_path: Path,
) -> None:
    clean_zip = tmp_path / "clean.zip"
    build_plugin_zip(_REPO_ROOT, clean_zip)

    no_manifest = _rewrite_zip_with_edits(
        clean_zip, tmp_path / "no-manifest.zip", drop=frozenset({"plugin/plugin.json"})
    )
    res_no_manifest = verify_package_zip(no_manifest)
    assert res_no_manifest.valid is False
    assert any("plugin/plugin.json" in err for err in res_no_manifest.errors)

    bad_manifest = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "bad-manifest.zip",
        replace_entries={
            "plugin/plugin.json": b'{"name": "wrong-plugin", "version": "1.0.0"}'
        },
    )
    res_bad_manifest = verify_package_zip(bad_manifest)
    assert res_bad_manifest.valid is False
    assert any("plugin.json" in err for err in res_bad_manifest.errors)

    bad_schema = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "bad-schema.zip",
        replace_entries={
            "plugin/schema/sheets_schema.json": (
                b'{"sheets": [{"name": "Cards"}, {"name": "Settings"}]}'
            )
        },
    )
    res_bad_schema = verify_package_zip(bad_schema)
    assert res_bad_schema.valid is False
    assert any("sheets_schema.json" in err for err in res_bad_schema.errors)

    bad_csv = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "bad-csv.zip",
        replace_entries={
            "plugin/examples/synthetic-pilot.csv": (
                b"to follow up on;[ipa];only_three_cols\n"
            )
        },
    )
    res_bad_csv = verify_package_zip(bad_csv)
    assert res_bad_csv.valid is False
    assert any("synthetic-pilot.csv" in err for err in res_bad_csv.errors)


def test_t25_upgrade_preserves_workspace_and_second_chat_view() -> None:
    backend = InMemoryDriveBackend()
    _seed_rich_workspace(backend)
    pre_state = backend.load_state()
    pre_csv_link = pre_state.settings.csv_link

    result = verify_upgrade_preserves_workspace(
        backend, new_schema_version="1.1.0", owner=_OWNER, now=_UPGRADE_TIME
    )

    assert result.ok is True
    assert result.preserved_ids is True
    assert result.preserved_csv_link is True
    assert result.preserved_queue is True
    assert result.preserved_revisions is True
    assert result.preserved_history is True
    assert result.preserved_review_decisions is True
    assert result.preserved_ignored is True
    assert result.duplicate_entries_found is False
    assert result.csv_matches_queue is True

    second_chat_state = backend.load_state()
    assert second_chat_state.settings.schema_version == "1.1.0"
    assert second_chat_state.settings.csv_link == pre_csv_link
    assert backend.get_verified_csv_link() == pre_csv_link
    assert len(second_chat_state.cards) == len(pre_state.cards)
    assert second_chat_state.cards[0].versions == pre_state.cards[0].versions
    assert second_chat_state.review_findings == pre_state.review_findings
    assert second_chat_state.ignored == pre_state.ignored
    assert second_chat_state.history == pre_state.history

    parsed_csv = parse_cards(backend.read_csv(), strict_quoting=True)
    assert parsed_csv == (pre_state.cards[0].current_version.payload,)


def test_t25_upgrade_detects_broken_csv_link_preservation() -> None:
    backend = InMemoryDriveBackend()
    _seed_rich_workspace(backend)
    pre_state = backend.load_state()
    backend.delete_resource(pre_state.settings.csv_file_id, permanent=True)

    result = verify_upgrade_preserves_workspace(
        backend, new_schema_version="1.1.0", owner=_OWNER, now=_UPGRADE_TIME
    )

    assert result.ok is False
    assert result.preserved_ids is False
    assert result.preserved_csv_link is False
    assert result.preserved_queue is True
    assert result.csv_matches_queue is True


def test_cli_build_and_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_zip = tmp_path / "cli-build.zip"

    build_code = main([
        "build",
        "--repo-root",
        str(_REPO_ROOT),
        "--output",
        str(out_zip),
    ])
    assert build_code == 0
    assert out_zip.is_file()
    build_out = capsys.readouterr().out
    assert str(out_zip) in build_out

    verify_code = main(["verify", str(out_zip)])
    assert verify_code == 0
    verify_out = capsys.readouterr().out
    assert "valid" in verify_out.lower()

    missing_code = main(["verify", str(tmp_path / "missing.zip")])
    assert missing_code == 1
    assert capsys.readouterr().err

    empty_repo = tmp_path / "empty-repo"
    empty_repo.mkdir()
    fail_code = main([
        "build",
        "--repo-root",
        str(empty_repo),
        "--output",
        str(tmp_path / "fail.zip"),
    ])
    assert fail_code == 1
    assert capsys.readouterr().err


def test_json_codec_parses_rfc8259_values_and_helpers() -> None:
    expected_count = 42
    expected_neg = -3
    expected_ratio = 150.0
    raw = (
        '{"name": "reword\\n\\t\\"\\\\\\/", "count": 42, "neg": -3, '
        '"ratio": 1.5e2, "ok": true, "bad": false, "extra": null, '
        '"emoji": "\\uD83D\\uDE00", "items": [1, "two", {"nested": true}]}'
    )
    root = expect_object(parse_json(raw), context="root")
    assert expect_str(root["name"]) == 'reword\n\t"\\/'
    assert expect_int(root["count"]) == expected_count
    assert expect_int(root["neg"]) == expected_neg
    assert root["ratio"] == pytest.approx(expected_ratio)
    assert root["ok"] is True
    assert root["bad"] is False
    assert root["extra"] is None
    assert expect_str(root["emoji"]) == "\U0001f600"

    items = expect_array(root["items"], context="items")
    assert expect_int(items[0]) == 1
    assert expect_str(items[1]) == "two"
    nested = expect_object(items[2])
    assert nested["nested"] is True
    assert parse_json("{}") == {}
    assert parse_json("[]") == []


@pytest.mark.parametrize(
    "bad_json",
    [
        "",
        "   ",
        "{",
        "[",
        '{"a": 1} trailing',
        '{"a": 01}',
        '{"a": tru}',
        '{"a": "unterminated}',
        '{"a": "bad\\xescape"}',
        '{"a": "ctrl\nchar"}',
        '{"a": "\\u12"}',
        '{"a": "\\u12ZZ"}',
        '{"a": "\\uD83D"}',
        '{"a": "\\uD83D\\u0041"}',
        "[1, 2",
        "[1 2]",
        "{1: 2}",
        '{"a" 1}',
        '{"a": 1; "b": 2}',
        "undefined",
    ],
)
def test_json_codec_rejects_malformed_json(bad_json: str) -> None:
    with pytest.raises(JsonSyntaxError):
        parse_json(bad_json)


def test_json_codec_expect_helpers_reject_wrong_types() -> None:
    with pytest.raises(JsonSyntaxError, match="payload must be a JSON object"):
        expect_object([1, 2], context="payload")
    with pytest.raises(JsonSyntaxError, match="items must be a JSON array"):
        expect_array({"k": "v"}, context="items")
    with pytest.raises(JsonSyntaxError, match="title must be a JSON string"):
        expect_str(123, context="title")
    with pytest.raises(JsonSyntaxError, match="count must be a JSON integer"):
        expect_int("42", context="count")
    bool_val = parse_json("true")
    with pytest.raises(JsonSyntaxError, match="flag must be a JSON integer"):
        expect_int(bool_val, context="flag")


def test_packaging_upgrade_check_and_json_codec_separation() -> None:
    assert UpgradeCheckResult.__module__ == "reword_assistant.upgrade_check"
    assert (
        verify_upgrade_preserves_workspace.__module__
        == "reword_assistant.upgrade_check"
    )
    assert packaging_module.UpgradeCheckResult is UpgradeCheckResult
    assert packaging_module.verify_upgrade_preserves_workspace is (
        verify_upgrade_preserves_workspace
    )
    assert not hasattr(packaging_module, "_JsonParser")
    assert not hasattr(packaging_module, "_parse_json")


@pytest.mark.parametrize(
    ("skill_text", "expected_fragment"),
    [
        (
            (
                "---\n"
                "name: reword-assistant\n"
                "description: ReWord. Ветки: настройка\n"
                "---\n\n"
                "# ReWord Assistant\n"
            ),
            "unquoted ': '",
        ),
        (
            (
                "---\n"
                "name: reword-assistant\n"
                "description: ReWord trailing:\n"
                "---\n\n"
                "# Body\n"
            ),
            "trailing ':'",
        ),
        ("# Missing frontmatter\n\nBody text.\n", "line 1"),
        (
            '---\nname: reword-assistant\ndescription: "Valid"\n\n# Body\n',
            "unclosed yaml frontmatter",
        ),
        ("---\n---\n\n# Body\n", "must not be empty"),
        (
            '---\n\tname: reword-assistant\ndescription: "Valid"\n---\n\n# Body\n',
            "tab indentation",
        ),
        (
            "---\nname: reword-assistant\njust plain text\n---\n\n# Body\n",
            "missing ':'",
        ),
        (
            (
                "---\n"
                "name: reword-assistant\n"
                'description: "Unclosed double quote\n'
                "---\n\n"
                "# Body\n"
            ),
            "unclosed quoted",
        ),
        (
            (
                "---\n"
                "name: reword-assistant\n"
                "description: 'Unclosed single quote\n"
                "---\n\n"
                "# Body\n"
            ),
            "unclosed quoted",
        ),
        (
            (
                "---\n"
                "name: reword-assistant\n"
                "name: reword-assistant\n"
                'description: "Valid"\n'
                "---\n\n"
                "# Body\n"
            ),
            "duplicate",
        ),
        ('---\nname: other-skill\ndescription: "Valid"\n---\n\n# Body\n', "'name'"),
        ('---\ndescription: "Valid without name"\n---\n\n# Body\n', "'name'"),
        (
            '---\nname: reword-assistant\ndescription: "   "\n---\n\n# Body\n',
            "'description'",
        ),
        ('---\nname: reword-assistant\ndescription: "Valid"\n---\n   \n', "body"),
        (
            (
                "---\n"
                "name: reword-assistant\n"
                "description: ReWord # inline comment\n"
                "---\n\n"
                "# Body\n"
            ),
            "inline comment",
        ),
        (
            "---\nname: reword-assistant\ndescription: [unclosed flow\n---\n\n# Body\n",
            "flow indicator",
        ),
        (
            "---\nname: reword-assistant\ndescription: {unclosed: map\n---\n\n# Body\n",
            "flow indicator",
        ),
    ],
)
def test_verify_package_zip_rejects_invalid_skill_markdown(
    tmp_path: Path, skill_text: str, expected_fragment: str
) -> None:
    clean_zip = tmp_path / "clean.zip"
    build_plugin_zip(_REPO_ROOT, clean_zip)
    tampered_zip = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "bad-skill.zip",
        replace_entries={
            "skills/reword-assistant/SKILL.md": skill_text.encode("utf-8")
        },
    )

    verification = verify_package_zip(tampered_zip)

    assert verification.valid is False
    assert any(expected_fragment in err.lower() for err in verification.errors)


@pytest.mark.parametrize(
    "skill_text",
    [
        (
            "---\n"
            "name: reword-assistant\n"
            'description: "ReWord — test: double-quoted with \\"escapes\\"\\nok"\n'
            "---\n\n"
            "# ReWord Assistant\n\n"
            "See [`plugin.json`](../../plugin/plugin.json) and "
            "[site](https://example.com) and [section](#top).\n"
        ),
        (
            "---\n"
            "name: reword-assistant\n"
            "description: 'It''s single-quoted: valid YAML'\n"
            "...\n\n"
            "# ReWord Assistant\n"
        ),
        (
            "---\n"
            "name: reword-assistant\n"
            "description: |\n"
            "  Line one: valid in block scalar\n"
            "  Line two: also valid\n"
            "---\n\n"
            "# ReWord Assistant\n"
        ),
        (
            "---\n"
            "name: reword-assistant\n"
            "description: >-\n"
            "  Folded scalar: valid\n"
            "  second line\n"
            "---\n\n"
            "# ReWord Assistant\n"
        ),
    ],
)
def test_verify_package_zip_accepts_valid_yaml_frontmatter_variants(
    tmp_path: Path, skill_text: str
) -> None:
    clean_zip = tmp_path / "clean.zip"
    build_plugin_zip(_REPO_ROOT, clean_zip)
    valid_zip = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "valid-skill.zip",
        replace_entries={
            "skills/reword-assistant/SKILL.md": skill_text.encode("utf-8")
        },
    )

    verification = verify_package_zip(valid_zip)

    assert verification.valid is True
    assert not verification.errors


@pytest.mark.parametrize(
    ("target_entry", "broken_link", "expected_fragment"),
    [
        (
            "skills/reword-assistant/SKILL.md",
            "[missing](../../does-not-exist.md#anchor)",
            "broken markdown link",
        ),
        (
            "plugin/instructions.md",
            "[missing](../docs/nonexistent.md)",
            "broken markdown link",
        ),
        (
            "plugin/instructions.md",
            "[escape](../../outside-root.md)",
            "escapes archive root",
        ),
    ],
)
def test_verify_package_zip_rejects_broken_markdown_links(
    tmp_path: Path, target_entry: str, broken_link: str, expected_fragment: str
) -> None:
    clean_zip = tmp_path / "clean.zip"
    build_plugin_zip(_REPO_ROOT, clean_zip)
    with zipfile.ZipFile(clean_zip, "r") as src:
        original = src.read(target_entry).decode("utf-8")
    tampered_zip = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "broken-link.zip",
        replace_entries={target_entry: f"{original}\nSee {broken_link}.\n".encode()},
    )

    verification = verify_package_zip(tampered_zip)

    assert verification.valid is False
    assert any(expected_fragment in err.lower() for err in verification.errors)


def test_verify_package_zip_rejects_missing_file_referenced_in_manifest(
    tmp_path: Path,
) -> None:
    clean_zip = tmp_path / "clean.zip"
    build_plugin_zip(_REPO_ROOT, clean_zip)
    with zipfile.ZipFile(clean_zip, "r") as src:
        manifest = expect_object(
            parse_json(src.read("plugin/plugin.json").decode("utf-8"))
        )
    files_obj = expect_object(manifest["files"])
    files_obj["extra_doc"] = "missing-doc.md"
    tampered_zip = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "missing-manifest-file.zip",
        replace_entries={
            "plugin/plugin.json": json.dumps(manifest, ensure_ascii=False).encode(
                "utf-8"
            )
        },
    )

    verification = verify_package_zip(tampered_zip)

    assert verification.valid is False
    assert any("plugin/missing-doc.md" in err for err in verification.errors)


def test_verify_package_zip_rejects_invalid_sheets_schema_contract_and_columns(
    tmp_path: Path,
) -> None:
    clean_zip = tmp_path / "clean.zip"
    build_plugin_zip(_REPO_ROOT, clean_zip)
    with zipfile.ZipFile(clean_zip, "r") as src:
        raw_schema = src.read("plugin/schema/sheets_schema.json").decode("utf-8")

    bad_count_schema = expect_object(parse_json(raw_schema))
    csv_contract = expect_object(bad_count_schema["csv_contract"])
    csv_contract["fields_count"] = 6
    bad_count_zip = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "bad-fields-count.zip",
        replace_entries={
            "plugin/schema/sheets_schema.json": json.dumps(
                bad_count_schema, ensure_ascii=False
            ).encode("utf-8")
        },
    )
    res_bad_count = verify_package_zip(bad_count_zip)
    assert res_bad_count.valid is False
    assert any("fields_count" in err for err in res_bad_count.errors)

    empty_columns_schema = expect_object(parse_json(raw_schema))
    sheets_list = expect_array(empty_columns_schema["sheets"])
    first_sheet = expect_object(sheets_list[0])
    first_sheet["columns"] = []
    first_sheet["primary_key"] = ""
    empty_columns_zip = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "empty-columns.zip",
        replace_entries={
            "plugin/schema/sheets_schema.json": json.dumps(
                empty_columns_schema, ensure_ascii=False
            ).encode("utf-8")
        },
    )
    res_empty_columns = verify_package_zip(empty_columns_zip)
    assert res_empty_columns.valid is False
    assert any("columns" in err for err in res_empty_columns.errors)
    assert any("primary_key" in err for err in res_empty_columns.errors)


def test_real_repo_root_build_and_verify_passes_all_content_checks(
    tmp_path: Path,
) -> None:
    dist_zip = tmp_path / "reword-assistant-real.zip"
    report = build_plugin_zip(_REPO_ROOT, dist_zip)

    assert report.verification.valid is True
    assert not report.verification.errors
    assert ".codex-plugin/plugin.json" in report.entries
    assert "skills/reword-assistant/SKILL.md" in report.entries
    assert "plugin/instructions.md" in report.entries


def test_plugin_routes_study_goals_without_changing_import_format(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "reword-assistant.zip"
    build_plugin_zip(_REPO_ROOT, bundle)
    with zipfile.ZipFile(bundle) as archive:

        def read_text(name: str) -> str:
            return archive.read(name).decode("utf-8")

        codex = expect_object(parse_json(read_text(".codex-plugin/plugin.json")))
        plugin = expect_object(parse_json(read_text("plugin/plugin.json")))
        schema = expect_object(
            parse_json(read_text("plugin/schema/sheets_schema.json"))
        )
        assert codex["version"] == plugin["version"]
        assert plugin["schema_version"] == schema["schema_version"]
        assert plugin["study_goals"] == {"active": "GPT", "passive": "Свои слова"}
        assert expect_object(schema["csv_contract"])["fields_count"] == CSV_FIELD_COUNT

        for entry in ("skills/reword-assistant/SKILL.md", "plugin/instructions.md"):
            instructions = read_text(entry)
            assert "study_goal" in instructions
            assert "notes_meta_json" in instructions
            for goal, category in expect_object(plugin["study_goals"]).items():
                assert f"`{goal}`" in instructions
                assert expect_str(category) in instructions
        exports = read_text("plugin/instructions.md")
        assert "ReWord-GPT-" in exports
        assert "ReWord-Own-" in exports
        assert "export_id" in exports
        assert "card_revision" in exports


def test_verify_package_zip_validates_codex_plugin_manifest(tmp_path: Path) -> None:
    clean_zip = tmp_path / "clean.zip"
    build_plugin_zip(_REPO_ROOT, clean_zip)

    missing_zip = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "missing-codex-manifest.zip",
        drop=frozenset({".codex-plugin/plugin.json"}),
    )
    res_missing = verify_package_zip(missing_zip)
    assert res_missing.valid is False
    assert any(".codex-plugin/plugin.json" in err for err in res_missing.errors)

    bad_manifest_payload: dict[str, object] = {
        "name": "reword-assistant",
        "version": "1.0.0",
        "description": "Valid description",
        "skills": "skills/",
        "interface": {"displayName": "ReWord Assistant", "shortDescription": "A" * 31},
    }
    bad_manifest = json.dumps(bad_manifest_payload).encode("utf-8")
    bad_zip = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "bad-codex-manifest.zip",
        replace_entries={".codex-plugin/plugin.json": bad_manifest},
    )
    res_bad = verify_package_zip(bad_zip)
    assert res_bad.valid is False
    assert any("'skills'" in err for err in res_bad.errors)
    assert any("shortDescription" in err for err in res_bad.errors)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("author", None),
        ("author", "developer"),
        ("author.name", None),
        ("author.name", " \t"),
        ("author.name", 42),
        ("author.name", "A" * 121),
        ("interface.developerName", None),
        ("interface.developerName", ""),
        ("interface.developerName", " \t\n"),
        ("interface.developerName", 42),
        ("interface.longDescription", None),
        ("interface.capabilities", None),
        ("interface.capabilities", [42]),
        ("interface.logo", None),
        ("interface.logo", "./assets/missing.svg"),
        ("interface.composerIcon", None),
        ("interface.composerIcon", "./README.md"),
    ],
)
def test_verify_package_zip_requires_codex_metadata(
    tmp_path: Path, field: str, value: JsonValue
) -> None:
    clean_zip = tmp_path / "clean.zip"
    build_plugin_zip(_REPO_ROOT, clean_zip)
    entry = ".codex-plugin/plugin.json"
    with zipfile.ZipFile(clean_zip) as archive:
        manifest = expect_object(parse_json(archive.read(entry).decode("utf-8")))
    parent, _, key = field.rpartition(".")
    target = expect_object(manifest[parent]) if parent else manifest
    if value is None:
        target.pop(key, None)
    else:
        target[key] = value
    bad_zip = _rewrite_zip_with_edits(
        clean_zip,
        tmp_path / "bad-metadata.zip",
        replace_entries={entry: json.dumps(manifest, ensure_ascii=False).encode()},
    )

    verification = verify_package_zip(bad_zip)

    assert not verification.valid
    assert any(field in err for err in verification.errors)
