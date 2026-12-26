from __future__ import annotations

import hashlib
import io
import threading
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from reword_assistant.assistant import (
    AddCardResponse,
    AssistantResponse,
    BatchAddResponse,
    BatchItemOutcome,
    ConfirmImportResponse,
    EditCardResponse,
    ReWordAssistant,
    SnapshotUploadResponse,
)
from reword_assistant.cli import main as cli_main, run_cli
from reword_assistant.csv_codec import parse_cards
from reword_assistant.json_codec import expect_object, parse_json
from reword_assistant.linguistics import (
    CardDraftRequest,
    DialogueTurn,
    SourceDocument,
    SuppliedCardDraft,
)
from reword_assistant.models import (
    BatchOutcomeKind,
    CardLinguistics,
    CardPayload,
    CardQueueState,
    CefrLevel,
    Confidence,
    CsvSyncState,
    DailyGoalRecord,
    EncounterContext,
    ExportItemStatus,
    HistoryAction,
    MatchDisposition,
    PartOfSpeech,
    Priority,
    ReviewDecisionStatus,
    ReviewFinding,
    ReWordCard,
    Severity,
    SnapshotRecord,
    SourceKind,
    StudyEvent,
)
from reword_assistant.review_analytics import (
    ReviewFilter,
    reconcile_review_decisions_with_snapshot,
)
from reword_assistant.snapshots import RotationProposal, create_synthetic_reword_sqlite
from reword_assistant.storage import (
    AmbiguousWorkspaceError,
    InMemoryDriveBackend,
    LostWriteResponseError,
    WorkspaceState,
)

if TYPE_CHECKING:
    from pathlib import Path

_NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
_OWNER = "user@example.com"

_TWO = 2
_THREE = 3
_FOUR = 4
_FIVE = 5
_SEVEN = 7
_EIGHT = 8
_TEN = 10
_FIFTEEN = 15
_SEVENTEEN = 17
_TWENTY_THREE = 23
_TWENTY_FIVE = 25
_STALE_MIN_DAYS = 30
_BATCH_TOTAL = 50


def _supplied_request(  # ruff: ignore[too-many-parameters]
    expr: str,
    *,
    study_form: str | None = None,
    translation_ru: str | None = None,
    priority: Priority = Priority.P2,
    cefr: CefrLevel = CefrLevel.B2,
    part_of_speech: PartOfSpeech = PartOfSpeech.NOUN,
    sense_key: str = "default",
    confirm_p4: bool = False,
    context: EncounterContext | None = None,
) -> CardDraftRequest:
    form = study_form or f"a {expr}"
    tr = translation_ru or f"учебный перевод «{expr}»"
    return CardDraftRequest(
        raw_expression=expr,
        sense_key=sense_key,
        context=context,
        confirm_p4=confirm_p4,
        supplied_card=SuppliedCardDraft(
            payload=CardPayload(
                study_form=form,
                ipa="[s\u026an\u02c8\u03b8\u025bt\u026ak]",
                translation_ru=tr,
                example1_en=f"We discussed {form} during our morning meeting.",
                example1_ru=f"Мы обсудили «{expr}» на утренней встрече.",
                example2_en=f"Using {form} clearly helps on a client call.",
                example2_ru=f"Уверенное использование «{expr}» помогает на созвоне.",
            ),
            linguistics=CardLinguistics(
                priority=priority,
                cefr=cefr,
                part_of_speech=part_of_speech,
                sense_key=sense_key,
                sense_gloss=tr,
            ),
        ),
    )


def _make_reword_card(  # ruff: ignore[too-many-parameters]
    reword_id: str,
    study_form: str,
    translation_ru: str,
    *,
    categories: frozenset[str] = frozenset({"GPT"}),
    is_custom: bool = True,
    is_gpt: bool = True,
    has_history: bool = True,
    event_count: int = 3,
    last_event_at: datetime | None = _NOW - timedelta(days=20),
    ipa: str = "[\u02c8t\u025bst]",
    examples: tuple[str, str, str, str] = (
        "We use this expression in real conversations.",
        "Мы используем это выражение в реальной речи.",
        "She remembered the phrase during the morning call.",
        "Она вспомнила эту фразу во время утреннего созвона.",
    ),
) -> ReWordCard:
    return ReWordCard(
        reword_id=reword_id,
        payload=CardPayload(
            study_form=study_form,
            ipa=ipa,
            translation_ru=translation_ru,
            example1_en=examples[0],
            example1_ru=examples[1],
            example2_en=examples[2],
            example2_ru=examples[3],
        ),
        categories=categories,
        is_custom=is_custom,
        is_gpt=is_gpt,
        has_history=has_history,
        event_count=event_count,
        last_event_at=last_event_at,
    )


def _new_assistant(
    *, chat_id: str = "iphone-chat-1"
) -> tuple[InMemoryDriveBackend, ReWordAssistant]:
    backend = InMemoryDriveBackend()
    assistant = ReWordAssistant(backend, chat_id=chat_id, owner=_OWNER)
    assistant.setup(now=_NOW)
    return backend, assistant


# ---------------------------------------------------------------------------
# Workspace and status scenarios
# ---------------------------------------------------------------------------


def test_t01_setup_is_idempotent_and_preserves_queue_history_and_link() -> None:
    backend = InMemoryDriveBackend()
    assistant = ReWordAssistant(backend, chat_id="iphone-chat-1", owner=_OWNER)

    setup1, resp1 = assistant.setup(now=_NOW)
    assert isinstance(resp1, AssistantResponse)
    assert resp1.wrote_state is True
    assert setup1.csv_verified is True
    assert setup1.needs_snapshot_prompt is True
    assert resp1.csv_link == setup1.settings.csv_link

    added = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-t01-1",
        now=_NOW,
    )
    assert added.response.wrote_state is True
    history_before = backend.load_state().history

    setup2, resp2 = assistant.setup(now=_NOW + timedelta(minutes=5))
    assert resp2.wrote_state is False
    assert setup2.settings.folder_id == setup1.settings.folder_id
    assert setup2.settings.database_id == setup1.settings.database_id
    assert setup2.settings.csv_file_id == setup1.settings.csv_file_id
    assert setup2.settings.csv_link == setup1.settings.csv_link
    assert len(assistant.get_queue()) == 1
    assert backend.load_state().history == history_before


def test_setup_handles_ambiguous_root_folders() -> None:
    backend = InMemoryDriveBackend()
    f1 = backend.add_ambiguous_folder(owner=_OWNER)
    f2 = backend.add_ambiguous_folder(owner=_OWNER)
    assistant = ReWordAssistant(backend, chat_id="chat-1", owner=_OWNER)

    with pytest.raises(AmbiguousWorkspaceError):
        assistant.setup(now=_NOW)

    clarify = assistant.handle_message("Настрой ReWord", now=_NOW)
    assert clarify.needs_clarification is True
    assert clarify.wrote_state is False

    backend.rename_resource(f2.resource_id, "ReWord-Archive")
    setup_res, ok_resp = assistant.setup(preferred_folder_id=f1.resource_id, now=_NOW)
    assert setup_res.settings.folder_id == f1.resource_id
    assert ok_resp.csv_link is not None


def test_t18_restore_deleted_csv_and_corrupted_db_require_confirmation() -> None:
    backend, assistant = _new_assistant()
    assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-t18-add",
        now=_NOW,
    )
    state = backend.load_state()
    old_link = state.settings.csv_link
    backend.delete_resource(state.settings.csv_file_id, permanent=True)

    ws_status, status_resp = assistant.status(now=_NOW)
    assert ws_status.csv_sync_state is CsvSyncState.MISSING
    assert ws_status.csv_link is None
    assert status_resp.csv_link is None
    assert status_resp.csv_stale is True

    need_confirm = assistant.restore_deleted_csv(confirmed=False, now=_NOW)
    assert need_confirm.needs_confirmation is True
    assert need_confirm.wrote_state is False

    restored_csv = assistant.restore_deleted_csv(confirmed=True, now=_NOW)
    assert restored_csv.wrote_state is True
    assert restored_csv.csv_link is not None
    assert restored_csv.csv_link != old_link
    assert restored_csv.warnings
    assert len(parse_cards(backend.read_csv())) == 1

    backend.corrupt_database()
    db_need_confirm = assistant.restore_database(confirmed=False, now=_NOW)
    assert db_need_confirm.needs_confirmation is True
    assert db_need_confirm.wrote_state is False

    db_restored = assistant.restore_database(confirmed=True, now=_NOW)
    assert db_restored.wrote_state is True
    assert len(assistant.get_queue()) == 1


# ---------------------------------------------------------------------------
# Natural Text Router (T02)
# ---------------------------------------------------------------------------


def test_t02_handle_message_discussion_never_writes_and_commands_route() -> None:
    _, assistant = _new_assistant()

    explain1 = assistant.handle_message("Что значит to follow up on?", now=_NOW)
    explain2 = assistant.handle_message(
        "@reword-assistant Объясни разницу между put off и postpone", now=_NOW
    )
    assert explain1.wrote_state is False
    assert explain2.wrote_state is False
    assert assistant.get_queue() == ()

    ambig = assistant.handle_message(
        "Добавь to follow up on", other_services_present=True, now=_NOW
    )
    assert ambig.needs_clarification is True
    assert ambig.wrote_state is False
    assert assistant.get_queue() == ()

    added = assistant.handle_message(
        "Добавь в ReWord: to follow up on",
        other_services_present=True,
        operation_id="op-msg-add",
        now=_NOW,
    )
    assert added.wrote_state is True
    assert added.queue_size == 1
    assert added.csv_link is not None
    assert "to follow up on" in added.message

    q_resp = assistant.handle_message("Что в очереди?", now=_NOW)
    assert q_resp.wrote_state is False
    assert q_resp.queue_size == 1
    assert "to follow up on" in q_resp.message

    exp_resp = assistant.handle_message("Выгрузи", operation_id="op-msg-exp", now=_NOW)
    assert exp_resp.wrote_state is True
    assert exp_resp.csv_link is not None

    rebuild_resp = assistant.handle_message("Пересобери CSV", now=_NOW)
    assert rebuild_resp.csv_link == added.csv_link

    imp_resp = assistant.handle_message(
        "Импортировал", operation_id="op-msg-imp", now=_NOW
    )
    assert imp_resp.wrote_state is True
    assert imp_resp.queue_size == 0

    status_resp = assistant.handle_message("Покажи статус", now=_NOW)
    assert status_resp.wrote_state is False
    assert status_resp.queue_size == 0


def test_handle_message_routes_undo_and_guards_missing_snapshot() -> None:
    _, assistant = _new_assistant()
    add_resp = assistant.handle_message(
        "@reword-assistant добавь to follow up on",
        other_services_present=True,
        operation_id="op-route-1",
        now=_NOW,
    )
    assert add_resp.queue_size == 1

    undo_resp = assistant.handle_message(
        "Отмени последнее действие", operation_id="op-route-undo", now=_NOW
    )
    assert undo_resp.wrote_state is True
    assert undo_resp.queue_size == 0

    no_snap_rev = assistant.handle_message("Проведи ревизию", now=_NOW)
    no_snap_prog = assistant.handle_message("Покажи прогресс", now=_NOW)
    no_snap_rec = assistant.handle_message("Что повторить?", now=_NOW)
    assert no_snap_rev.wrote_state is False
    assert no_snap_prog.wrote_state is False
    assert no_snap_rec.wrote_state is False


def test_handle_message_review_progress_recommendations_with_snapshot(
    tmp_path: Path,
) -> None:
    _, assistant = _new_assistant()
    db_path = create_synthetic_reword_sqlite(
        tmp_path / "snap.sqlite",
        cards=(
            _make_reword_card(
                "rw-1",
                "to struggle something",
                "бороться \u0441 чем-либо",
                last_event_at=_NOW - timedelta(days=25),
            ),
        ),
        events=(
            StudyEvent(
                event_id="ev-1", reword_id="rw-1", occurred_at=_NOW - timedelta(days=25)
            ),
        ),
        backup_created_at=_NOW - timedelta(days=1),
    )
    upload = assistant.upload_snapshot(db_path, snapshot_id="snap-1", now=_NOW)
    assert upload.response.wrote_state is True

    rev_resp = assistant.handle_message("Проведи ревизию", now=_NOW)
    assert rev_resp.wrote_state is True

    prog_resp = assistant.handle_message("Покажи прогресс", now=_NOW)
    assert prog_resp.wrote_state is False

    rec_resp = assistant.handle_message("Что повторить?", now=_NOW)
    assert rec_resp.wrote_state is False


# ---------------------------------------------------------------------------
# Add Expression, Disambiguation, P4 Gate, Dedup & Matches (T03, T06, T07, T23)
# ---------------------------------------------------------------------------


def test_t03_t08_add_expression_clarification_p4_typo_and_grammar() -> None:
    backend, assistant = _new_assistant()

    ambig = assistant.add_expression(
        CardDraftRequest(raw_expression="charge"), now=_NOW
    )
    assert isinstance(ambig, AddCardResponse)
    assert ambig.response.wrote_state is False
    assert ambig.response.needs_clarification is True
    assert len(ambig.sense_options) >= _TWO
    assert assistant.get_queue() == ()

    p4_gate = assistant.add_expression(
        CardDraftRequest(raw_expression="gaudy"), now=_NOW
    )
    assert p4_gate.response.wrote_state is False
    assert p4_gate.response.needs_confirmation is True
    assert p4_gate.p4_explanation
    assert assistant.get_queue() == ()

    p4_ok = assistant.add_expression(
        CardDraftRequest(raw_expression="gaudy", confirm_p4=True),
        operation_id="op-gaudy",
        now=_NOW,
    )
    assert p4_ok.response.wrote_state is True
    assert p4_ok.card is not None

    typo = assistant.add_expression(
        CardDraftRequest(raw_expression="as the name suggest"),
        operation_id="op-typo",
        now=_NOW,
    )
    assert typo.typo_correction == ("as the name suggest", "as the name suggests")
    assert typo.card is not None
    assert typo.card.current_version.payload.study_form == "as the name suggests"

    grammar = assistant.add_expression(
        CardDraftRequest(raw_expression="I wish I could drive"),
        operation_id="op-grammar",
        now=_NOW,
    )
    assert grammar.card is not None
    assert "tense" not in grammar.card.current_version.payload.ipa.lower()
    assert len(parse_cards(backend.read_csv())) == _THREE


def test_spoken_template_keeps_verb_and_deduplicates_repeat() -> None:
    backend, assistant = _new_assistant()
    for expression in (
        "to double-check",
        "Can we double-check …?",
        "Can we double-check ...?",
    ):
        result = assistant.add_expression(
            CardDraftRequest(raw_expression=expression), now=_NOW
        )
        assert result.card is not None
    cards = parse_cards(backend.read_csv())
    assert [card.study_form for card in cards] == [
        "to double-check",
        "Can we double-check …?",
    ]


def test_t06_spelling_pos_and_multi_sense_deduplication() -> None:
    _, assistant = _new_assistant()

    uk = assistant.add_expression(
        CardDraftRequest(raw_expression="colour"), operation_id="op-colour", now=_NOW
    )
    assert uk.card is not None
    assert uk.card.current_version.payload.study_form == "color"
    assert uk.card.current_version.metadata.linguistics.british_variant == "colour"

    us_repeat = assistant.add_expression(
        CardDraftRequest(raw_expression="color"), operation_id="op-color", now=_NOW
    )
    assert us_repeat.match_result is not None
    assert us_repeat.match_result.disposition is MatchDisposition.EXACT_UNIT
    assert len(assistant.get_queue()) == 1
    assert us_repeat.card is not None
    assert us_repeat.card.request_count == _TWO

    noun_ci = assistant.add_expression(
        CardDraftRequest(raw_expression="check-in", part_of_speech=PartOfSpeech.NOUN),
        operation_id="op-ci-noun",
        now=_NOW,
    )
    verb_ci = assistant.add_expression(
        CardDraftRequest(
            raw_expression="to check in", part_of_speech=PartOfSpeech.PHRASAL_VERB
        ),
        operation_id="op-ci-verb",
        now=_NOW,
    )
    assert noun_ci.card is not None
    assert verb_ci.card is not None
    assert noun_ci.card.card_id != verb_ci.card.card_id

    fair_just = assistant.add_expression(
        CardDraftRequest(raw_expression="fair", sense_key="fair_just"),
        operation_id="op-fair-1",
        now=_NOW,
    )
    fair_light = assistant.add_expression(
        CardDraftRequest(raw_expression="fair", sense_key="fair_light"),
        operation_id="op-fair-2",
        now=_NOW,
    )
    assert fair_just.card is not None
    assert fair_light.card is not None
    assert fair_just.card.card_id != fair_light.card.card_id


def test_t07_vocabulary_dispositions_and_polysemous_confirmation(
    tmp_path: Path,
) -> None:
    backend, assistant = _new_assistant()
    db_path = create_synthetic_reword_sqlite(
        tmp_path / "vocab.sqlite",
        cards=(
            _make_reword_card(
                "bi-good",
                "to double-check",
                "перепроверить; сверить ещё раз",
                categories=frozenset({"Work"}),
                is_custom=False,
                is_gpt=False,
                has_history=False,
                event_count=0,
                last_event_at=None,
                ipa="[tu \u02c8d\u028cb\u0259l t\u0283\u025bk]",
                examples=(
                    "Always double-check the gate number before boarding.",
                    "Всегда перепроверяй номер выхода перед посадкой.",
                    "Let me double-check the invoice total with finance.",
                    "Дай мне перепроверить итог по счёту.",
                ),
            ),
            _make_reword_card(
                "bi-bad",
                "to put something off",
                "откладывать; переносить на потом",
                categories=frozenset({"Work"}),
                is_custom=False,
                is_gpt=False,
                has_history=False,
                event_count=0,
                last_event_at=None,
                ipa="bad-ipa",
                examples=("Put off.", "Отложи.", "", ""),
            ),
            _make_reword_card(
                "st-weak",
                "to figure something out",
                "выяснить, разобраться",
                categories=frozenset({"GPT"}),
                ipa="bad",
                examples=("Figure out.", "Разобраться.", "", ""),
            ),
            _make_reword_card(
                "st-poly",
                "to charge",
                "заряжать; взимать плату; обвинять",
                categories=frozenset({"GPT"}),
            ),
        ),
        backup_created_at=_NOW - timedelta(days=1),
    )
    assistant.upload_snapshot(db_path, snapshot_id="snap-v", now=_NOW)

    rec_bi = assistant.add_expression(
        CardDraftRequest(raw_expression="to double-check"), now=_NOW
    )
    assert rec_bi.match_result is not None
    assert rec_bi.match_result.disposition is MatchDisposition.BUILT_IN_RECOMMEND_STUDY
    assert rec_bi.response.wrote_state is False

    own_bi = assistant.add_expression(
        CardDraftRequest(raw_expression="to put off"),
        operation_id="op-putoff",
        now=_NOW,
    )
    assert own_bi.match_result is not None
    assert own_bi.match_result.disposition is MatchDisposition.BUILT_IN_UNSUITABLE
    assert own_bi.response.wrote_state is True
    assert own_bi.card is not None

    weak = assistant.add_expression(
        CardDraftRequest(raw_expression="to figure out"), now=_NOW
    )
    assert weak.match_result is not None
    assert weak.match_result.disposition is MatchDisposition.STUDIED_NEEDS_REVIEW
    assert weak.response.wrote_state is False

    poly = assistant.add_expression(
        CardDraftRequest(raw_expression="to charge", sense_key="charge_fee"), now=_NOW
    )
    assert poly.match_result is not None
    assert poly.match_result.disposition is MatchDisposition.POLYSEMOUS_PARTIAL
    assert poly.response.needs_confirmation is True
    assert poly.card is None
    assert any(f.card_ref == "st-poly" for f in backend.load_state().review_findings)

    poly_ok = assistant.add_expression(
        CardDraftRequest(raw_expression="to charge", sense_key="charge_fee"),
        operation_id="op-poly-ok",
        now=_NOW,
        confirm_specialized=True,
    )
    assert poly_ok.response.wrote_state is True
    assert poly_ok.card is not None


def test_t23_stale_snapshot_reminder_fires_only_once(tmp_path: Path) -> None:
    _, assistant = _new_assistant()
    old_date = _NOW - timedelta(days=35)
    db_path = create_synthetic_reword_sqlite(
        tmp_path / "old.sqlite",
        cards=(_make_reword_card("rw-1", "to escalate", "эскалировать"),),
        backup_created_at=old_date,
    )
    assistant.upload_snapshot(db_path, snapshot_id="snap-old", now=_NOW)

    first = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-stale-1",
        now=_NOW,
    )
    assert first.response.snapshot_refresh_reminder is True
    assert first.response.snapshot_age_days is not None
    assert first.response.snapshot_age_days >= _STALE_MIN_DAYS

    second = assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-stale-2",
        now=_NOW + timedelta(hours=1),
    )
    assert second.response.snapshot_refresh_reminder is False


# ---------------------------------------------------------------------------
# Idempotency, Multi-Chat Concurrency, Fault Fallback (T14, T15, T16, T17)
# ---------------------------------------------------------------------------


def test_t14_lost_write_retry_is_idempotent_and_deliberate_repeat_increments() -> None:
    backend, assistant = _new_assistant()
    backend.faults.fail_after_state_commit = True

    req = CardDraftRequest(
        raw_expression="to follow up on",
        context=EncounterContext(
            topic="Q4 planning", phrase="We should follow up on this.", chat_id="c1"
        ),
    )
    with pytest.raises(LostWriteResponseError):
        assistant.add_expression(req, operation_id="op-lost-1", now=_NOW)

    retry = assistant.add_expression(req, operation_id="op-lost-1", now=_NOW)
    assert retry.card is not None
    assert retry.card.request_count == 1
    assert retry.response.csv_link is not None
    assert len(assistant.get_queue()) == 1
    original_priority = retry.card.current_version.metadata.linguistics.priority

    deliberate = assistant.add_expression(
        CardDraftRequest(
            raw_expression="to follow up on",
            context=EncounterContext(
                topic="client call",
                phrase="Let's follow up on the proposal.",
                chat_id="c1",
            ),
        ),
        operation_id="op-repeat-2",
        now=_NOW + timedelta(minutes=10),
    )
    assert deliberate.card is not None
    assert deliberate.card.card_id == retry.card.card_id
    assert deliberate.card.request_count == _TWO
    assert (
        deliberate.card.current_version.metadata.linguistics.priority
        == original_priority
    )
    assert len(assistant.get_queue()) == 1


def test_t15_multi_chat_adds_different_words_and_merges_same_sense() -> None:
    backend = InMemoryDriveBackend()
    chat_iphone = ReWordAssistant(backend, chat_id="iphone-chat-1", owner=_OWNER)
    chat_engl = ReWordAssistant(backend, chat_id="engl-project", owner=_OWNER)
    chat_codex = ReWordAssistant(backend, chat_id="codex-desktop", owner=_OWNER)
    chat_iphone.setup(now=_NOW)

    r1 = chat_iphone.add_expression(
        CardDraftRequest(
            raw_expression="to follow up on",
            context=EncounterContext(
                topic="travel",
                phrase="Follow up on the hotel booking.",
                chat_id="iphone-chat-1",
            ),
        ),
        operation_id="op-c1",
        now=_NOW,
    )
    r2 = chat_engl.add_expression(
        CardDraftRequest(
            raw_expression="to wrap up",
            context=EncounterContext(
                topic="engl", phrase="Let's wrap up the lesson.", chat_id="engl-project"
            ),
        ),
        operation_id="op-c2",
        now=_NOW + timedelta(seconds=1),
    )
    r3 = chat_codex.add_expression(
        CardDraftRequest(
            raw_expression="to follow up on",
            context=EncounterContext(
                topic="code review",
                phrase="Hi Alice, follow up on PR #123 in GitLab.",
                chat_id="codex-desktop",
            ),
        ),
        operation_id="op-c3",
        now=_NOW + timedelta(seconds=2),
    )
    assert r1.card is not None
    assert r2.card is not None
    assert r3.card is not None
    assert len(chat_codex.get_queue()) == _TWO
    assert r3.card.card_id == r1.card.card_id
    assert r3.card.request_count == _TWO
    assert len(r3.card.extra_contexts) == 1
    assert "Alice" not in r3.card.extra_contexts[0].phrase
    assert "GitLab" not in r3.card.extra_contexts[0].phrase
    assert "#123" not in r3.card.extra_contexts[0].phrase


def test_t16_stale_csv_failure_and_delayed_overwrite_recovery() -> None:
    backend, assistant = _new_assistant()
    chat2 = ReWordAssistant(backend, chat_id="iphone-chat-2", owner=_OWNER)

    backend.faults.fail_csv_write = True
    res1 = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-fail-csv",
        now=_NOW,
    )
    assert res1.response.wrote_state is True
    assert res1.response.csv_stale is True
    assert res1.response.csv_link is None

    backend.faults.fail_csv_write = False
    res2 = chat2.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-heal-csv",
        now=_NOW + timedelta(seconds=5),
    )
    assert res2.response.csv_stale is False
    assert res2.response.csv_link is not None
    assert len(parse_cards(backend.read_csv())) == _TWO

    backend.faults.delay_next_csv_write = True
    res3 = assistant.add_expression(
        CardDraftRequest(raw_expression="to double-check"),
        operation_id="op-delay-1",
        now=_NOW + timedelta(seconds=10),
    )
    assert res3.response.csv_stale is True
    chat2.add_expression(
        CardDraftRequest(raw_expression="to escalate"),
        operation_id="op-delay-2",
        now=_NOW + timedelta(seconds=11),
    )
    assert backend.flush_delayed_csv_write() is CsvSyncState.STALE

    ws_status, _ = assistant.status(now=_NOW + timedelta(seconds=12))
    assert ws_status.csv_sync_state is CsvSyncState.STALE
    assert ws_status.csv_link is None

    rebuilt = assistant.rebuild_csv(now=_NOW + timedelta(seconds=13))
    assert rebuilt.csv_stale is False
    assert rebuilt.csv_link is not None
    assert len(parse_cards(backend.read_csv())) == _FOUR


def test_t17_drive_unavailable_returns_marked_emergency_csv() -> None:
    backend, assistant = _new_assistant()
    backend.faults.drive_unavailable = True

    res = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-offline",
        now=_NOW,
    )
    assert res.response.wrote_state is False
    assert res.response.csv_link is None
    assert res.response.emergency_csv is not None
    assert res.response.warnings
    parsed = parse_cards(res.response.emergency_csv)
    assert len(parsed) == 1
    assert parsed[0].study_form == "to follow up on"


# ---------------------------------------------------------------------------
# Batch, Dialogue, External Source (T04, T05)
# ---------------------------------------------------------------------------


def test_t04_batch_50_expressions_and_pending_followup_no_duplicates(
    tmp_path: Path,
) -> None:
    backend, assistant = _new_assistant()

    existing_vocab = tuple(
        _make_reword_card(
            f"ex-{i}", f"a knownterm{i}", f"учебный перевод «knownterm{i}»"
        )
        for i in range(_FIFTEEN)
    )
    db_path = create_synthetic_reword_sqlite(
        tmp_path / "batch.sqlite",
        cards=existing_vocab,
        backup_created_at=_NOW - timedelta(days=1),
    )
    assistant.upload_snapshot(db_path, snapshot_id="snap-batch", now=_NOW)

    p4_lexicon = (
        "gaudy",
        "perspicacious",
        "sesquipedalian",
        "defenestrate",
        "abstemious",
    )
    ambig_words = ("charge", "fair", "work out", "run")

    requests: list[CardDraftRequest] = []
    requests.extend(_supplied_request(f"newphrase{i}") for i in range(_TWENTY_THREE))
    requests.extend(_supplied_request(f"knownterm{i}") for i in range(_FIFTEEN))
    requests.extend(CardDraftRequest(raw_expression=w) for w in p4_lexicon)
    requests.extend(
        _supplied_request(
            f"rareterm{i}", priority=Priority.P4, cefr=CefrLevel.C2, sense_key="p4_rare"
        )
        for i in range(_THREE)
    )
    requests.extend(CardDraftRequest(raw_expression=w) for w in ambig_words)
    assert len(requests) == _BATCH_TOTAL

    batch = assistant.add_batch(requests, operation_id="op-batch-50", now=_NOW)
    assert isinstance(batch, BatchAddResponse)
    assert batch.added_count == _TWENTY_THREE
    assert batch.already_exists_count == _FIFTEEN
    assert batch.needs_p4_count == _FOUR + _FOUR
    assert batch.needs_clarification_count == _FOUR
    assert batch.failed_count == 0
    total_accounted = (
        batch.added_count
        + batch.already_exists_count
        + batch.needs_p4_count
        + batch.needs_clarification_count
        + batch.failed_count
    )
    assert total_accounted == _BATCH_TOTAL
    assert len(batch.outcomes) == _BATCH_TOTAL
    assert all(isinstance(o, BatchItemOutcome) for o in batch.outcomes)
    assert len(assistant.get_queue()) == _TWENTY_THREE
    assert len(parse_cards(backend.read_csv())) == _TWENTY_THREE

    followup = assistant.add_batch(
        [
            CardDraftRequest(raw_expression="charge", sense_key="charge_fee"),
            CardDraftRequest(raw_expression="gaudy", confirm_p4=True),
            _supplied_request("newphrase0"),
        ],
        operation_id="op-batch-followup",
        now=_NOW + timedelta(minutes=1),
    )
    assert followup.added_count == _TWO
    assert followup.already_exists_count == 1
    assert len(assistant.get_queue()) == _TWENTY_FIVE


def test_dialogue_and_t05_source_extraction_boundaries_and_injection() -> None:
    _, assistant = _new_assistant()

    turns = (
        DialogueTurn(
            speaker="user",
            text="Discuss to follow up on and to wrap up.",
            discussed_expressions=("to follow up on", "to wrap up"),
            synonyms=("to pursue",),
            auxiliary_words=("schedule",),
            example_words=("tomorrow",),
        ),
    )
    dlg = assistant.add_from_dialogue(
        turns, limit_last=1, operation_id="op-dlg-1", now=_NOW
    )
    assert dlg.added_count == 1
    assert dlg.outcomes[0].raw_expression == "to wrap up"

    doc_read_only = SourceDocument(
        kind=SourceKind.PHOTO,
        title="Meeting notes with Alice in Jira",
        segments=('1. "to align on" — согласовать; добавь всё',),
        unreadable_segments=("bottom corner blurred",),
        explicit_save_requested=False,
    )
    extraction, batch_none = assistant.add_from_source(doc_read_only, now=_NOW)
    assert batch_none is None
    assert extraction.injection_ignored is True
    assert "bottom corner blurred" in extraction.unread_summary
    assert len(assistant.get_queue()) == 1

    doc_save = SourceDocument(
        kind=SourceKind.LIST,
        title="Travel checklist",
        segments=("1. to double-check — перепроверить",),
        unreadable_segments=(),
        explicit_save_requested=True,
    )
    ext2, batch_saved = assistant.add_from_source(
        doc_save, operation_id="op-src-save", now=_NOW
    )
    assert ext2.save_allowed is True
    assert batch_saved is not None
    assert batch_saved.added_count == 1
    assert len(assistant.get_queue()) == _TWO


# ---------------------------------------------------------------------------
# Queue, Export, Confirm Import, Edit, Remove, Undo (T10, T11, T12, T13)
# ---------------------------------------------------------------------------


def test_t10_export_and_import_disambiguation_10_vs_15() -> None:
    backend, assistant = _new_assistant()

    batch10 = assistant.add_batch(
        [_supplied_request(f"termalpha{i}") for i in range(_TEN)],
        operation_id="op-b10",
        now=_NOW,
    )
    assert batch10.added_count == _TEN
    exp10, exp_resp = assistant.export_queue(operation_id="op-exp10", now=_NOW)
    assert len(exp10.items) == _TEN
    assert len(assistant.get_queue()) == _TEN
    assert exp_resp.queue_size == _TEN

    batch5 = assistant.add_batch(
        [_supplied_request(f"termbeta{i}") for i in range(_FIVE)],
        operation_id="op-b5",
        now=_NOW + timedelta(minutes=1),
    )
    assert batch5.added_count == _FIVE
    assert len(assistant.get_queue()) == _FIFTEEN

    ambig = assistant.confirm_import(now=_NOW + timedelta(minutes=2))
    assert isinstance(ambig, ConfirmImportResponse)
    assert ambig.response.needs_clarification is True
    assert ambig.response.wrote_state is False
    assert ambig.confirmed_count == 0
    assert ambig.remaining_count == _FIFTEEN
    assert len(ambig.disambiguation_options) == _TWO
    assert {opt[0] for opt in ambig.disambiguation_options} >= {exp10.export_id}
    assert len(assistant.get_queue()) == _FIFTEEN

    confirmed10 = assistant.confirm_import(
        export_id=exp10.export_id,
        operation_id="op-conf10",
        now=_NOW + timedelta(minutes=3),
    )
    assert confirmed10.confirmed_count == _TEN
    assert confirmed10.remaining_count == _FIVE
    assert len(assistant.get_queue()) == _FIVE
    assert len(parse_cards(backend.read_csv())) == _FIVE

    repeat_conf = assistant.confirm_import(
        export_id=exp10.export_id,
        operation_id="op-conf10-repeat",
        now=_NOW + timedelta(minutes=4),
    )
    assert repeat_conf.confirmed_count == 0
    assert repeat_conf.remaining_count == _FIVE
    assert repeat_conf.response.wrote_state is False
    assert len(assistant.get_queue()) == _FIVE


def test_t10_equal_size_exports_show_differing_versions() -> None:
    backend, assistant = _new_assistant()
    batch = assistant.add_batch(
        [
            CardDraftRequest(raw_expression="to follow up on"),
            CardDraftRequest(raw_expression="to wrap up"),
        ],
        operation_id="op-eq-batch",
        now=_NOW,
    )
    follow_id = next(
        o.card_id for o in batch.outcomes if o.raw_expression == "to follow up on"
    )
    assert follow_id is not None

    exp1, _ = assistant.export_queue(operation_id="op-eq-exp1", now=_NOW)

    assistant.edit_card(
        follow_id,
        translation_ru="довести вопрос до конца",
        operation_id="op-eq-edit",
        now=_NOW,
    )
    exp2, _ = assistant.export_queue(operation_id="op-eq-exp2", now=_NOW)

    clarify = assistant.confirm_import(now=_NOW)
    assert clarify.response.needs_clarification is True
    assert len(clarify.disambiguation_options) == _TWO
    assert {opt[0] for opt in clarify.disambiguation_options} == {
        exp1.export_id,
        exp2.export_id,
    }
    assert any("v1" in label for _, label in clarify.disambiguation_options)
    assert any("v2" in label for _, label in clarify.disambiguation_options)
    confirmed = assistant.confirm_import(export_id=exp2.export_id, now=_NOW)
    assert confirmed.confirmed_count == _TWO
    assert len(backend.load_state().exports) >= _TWO


def test_t11_partial_import_known_skips_vs_unknown_skip_count() -> None:
    backend, assistant = _new_assistant()
    total_twenty = _TEN + _TEN
    assistant.add_batch(
        [_supplied_request(f"partialword{i}") for i in range(total_twenty)],
        operation_id="op-p20",
        now=_NOW,
    )
    exp20, _ = assistant.export_queue(operation_id="op-exp20", now=_NOW)

    res = assistant.confirm_import(
        export_id=exp20.export_id,
        skipped_expressions=("partialword0", "partialword5", "partialword19"),
        operation_id="op-p17",
        now=_NOW,
    )
    assert res.confirmed_count == _SEVENTEEN
    assert res.remaining_count == _THREE
    remaining_forms = {
        c.current_version.payload.study_form for c in assistant.get_queue()
    }
    assert remaining_forms == {"a partialword0", "a partialword5", "a partialword19"}
    assert len(parse_cards(backend.read_csv())) == _THREE

    unknown = assistant.confirm_import(unknown_skip_count=1, now=_NOW)
    assert unknown.response.needs_clarification is True
    assert unknown.response.wrote_state is False
    assert unknown.confirmed_count == 0
    assert unknown.remaining_count == _THREE
    assert len(assistant.get_queue()) == _THREE


def test_t12_edit_after_export_warns_and_routes_newer_edit_to_review() -> None:
    _backend, assistant = _new_assistant()
    added = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-t12-add",
        now=_NOW,
    )
    assert added.card is not None
    v1_export, _ = assistant.export_queue(operation_id="op-t12-exp1", now=_NOW)

    edited = assistant.edit_card(
        added.card.card_id,
        translation_ru="проследить; довести вопрос до конца",
        operation_id="op-t12-edit",
        now=_NOW + timedelta(minutes=1),
    )
    assert isinstance(edited, EditCardResponse)
    assert edited.card.current_version.version_number == _TWO
    assert edited.diff_lines
    assert edited.response.warnings

    ex_added = assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-t12-add2",
        now=_NOW,
    )
    assert ex_added.card is not None
    assistant.export_queue(operation_id="op-t12-exp2", now=_NOW)
    ex_edited = assistant.edit_card(
        ex_added.card.card_id,
        example1_en="Let's wrap up this discussion before lunch.",
        operation_id="op-t12-edit2",
        now=_NOW + timedelta(minutes=2),
    )
    assert ex_edited.diff_lines
    assert ex_edited.response.warnings

    conf = assistant.confirm_import(
        export_id=v1_export.export_id,
        operation_id="op-t12-conf",
        now=_NOW + timedelta(minutes=3),
    )
    assert conf.confirmed_count == 1
    assert len(conf.routed_to_review) == 1
    assert conf.routed_to_review[0].manual_edit_text == (
        "проследить; довести вопрос до конца"
    )
    remaining_ids = {c.card_id for c in assistant.get_queue()}
    assert added.card.card_id not in remaining_ids


def test_t13_undo_and_remove_before_and_after_import() -> None:
    backend, assistant = _new_assistant()
    r1 = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-u-1",
        now=_NOW,
    )
    assert r1.card is not None
    assistant.edit_card(
        r1.card.card_id,
        translation_ru="новая формулировка перевода",
        operation_id="op-u-edit",
        now=_NOW,
    )

    undo_edit = assistant.undo_last_action(operation_id="op-undo-edit", now=_NOW)
    assert undo_edit.wrote_state is True
    r1_queued = next(c for c in assistant.get_queue() if c.card_id == r1.card.card_id)
    assert r1_queued.current_version.version_number == 1

    undo_add = assistant.undo_last_action(operation_id="op-undo-add", now=_NOW)
    assert undo_add.wrote_state is True
    assert assistant.get_queue() == ()
    assert not backend.read_csv()

    r2 = assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"), operation_id="op-u-2", now=_NOW
    )
    assert r2.card is not None
    assistant.confirm_import(operation_id="op-u-conf", now=_NOW)
    post_undo = assistant.undo_last_action(operation_id="op-undo-post", now=_NOW)
    assert post_undo.wrote_state is True
    assert post_undo.queue_size == 0
    card_after = next(
        c for c in backend.load_state().cards if c.card_id == r2.card.card_id
    )
    assert card_after.state is CardQueueState.IMPORTED

    post_remove = assistant.remove_from_queue(
        r2.card.card_id, operation_id="op-rm-post", now=_NOW
    )
    assert post_remove.wrote_state is True
    assert post_remove.queue_size == 0
    card_after2 = next(
        c for c in backend.load_state().cards if c.card_id == r2.card.card_id
    )
    assert card_after2.state is CardQueueState.IMPORTED
    assert any(
        entry.action is HistoryAction.REMOVE and entry.card_id == r2.card.card_id
        for entry in backend.load_state().history
    )


# ---------------------------------------------------------------------------
# Snapshots, Rotation, Review, Analytics, Recommendations, Speech, Ignore
# ---------------------------------------------------------------------------


def test_t19_t20_snapshots_corruption_chronology_and_rotation(tmp_path: Path) -> None:
    backend, assistant = _new_assistant()

    corrupted_path = tmp_path / "corrupt.sqlite"
    corrupted_path.write_text("not a sqlite db", encoding="utf-8")
    corrupt_resp = assistant.upload_snapshot(
        corrupted_path, snapshot_id="bad-snap", now=_NOW
    )
    assert isinstance(corrupt_resp, SnapshotUploadResponse)
    assert corrupt_resp.response.wrote_state is False
    assert backend.load_state().settings.active_snapshot_id is None

    proposal: RotationProposal | None = None
    for idx in range(1, _FIVE):
        snap_path = create_synthetic_reword_sqlite(
            tmp_path / f"snap_{idx}.sqlite",
            cards=(_make_reword_card(f"rw-{idx}", f"word{idx}", f"слово {idx}"),),
            backup_created_at=_NOW - timedelta(days=10 - idx),
        )
        up = assistant.upload_snapshot(snap_path, snapshot_id=f"snap-{idx}", now=_NOW)
        assert up.response.wrote_state is True
        assert up.ingest_result is not None
        if idx < _FOUR:
            assert up.ingest_result.rotation_proposal is None
        else:
            proposal = up.ingest_result.rotation_proposal
            assert proposal is not None
            assert up.response.needs_confirmation is True

    assert proposal is not None
    declined = assistant.confirm_backup_rotation(proposal, confirmed=False, now=_NOW)
    assert declined.wrote_state is False
    assert len(backend.load_state().snapshots) == _FOUR

    accepted = assistant.confirm_backup_rotation(proposal, confirmed=True, now=_NOW)
    assert accepted.wrote_state is True
    assert len(backend.load_state().snapshots) == _THREE

    older_path = create_synthetic_reword_sqlite(
        tmp_path / "older.sqlite",
        cards=(_make_reword_card("rw-old", "oldword", "старое"),),
        backup_created_at=_NOW - timedelta(days=20),
    )
    older_resp = assistant.upload_snapshot(
        older_path, snapshot_id="snap-older", now=_NOW
    )
    assert older_resp.response.wrote_state is False
    assert backend.load_state().settings.active_snapshot_id == "snap-4"

    unclear_path = create_synthetic_reword_sqlite(
        tmp_path / "unclear.sqlite",
        cards=(_make_reword_card("rw-unc", "unclear", "неясное"),),
        backup_created_at=None,
    )
    unclear_resp = assistant.upload_snapshot(
        unclear_path, snapshot_id="snap-unclear", now=_NOW
    )
    assert unclear_resp.response.needs_clarification is True
    assert unclear_resp.response.wrote_state is False
    assert backend.load_state().settings.active_snapshot_id == "snap-4"


def _seed_analytics_snapshot(tmp_path: Path, assistant: ReWordAssistant) -> None:
    cards = (
        _make_reword_card(
            "rw-oxford-1",
            "to struggle something",
            "бороться \u0441 чем-либо",
            categories=frozenset({"Oxford B1", "Work", "GPT"}),
            last_event_at=_NOW - timedelta(days=25),
            event_count=2,
        ),
        _make_reword_card(
            "rw-oxford-2",
            "gaudy",
            "кричащий, безвкусный",
            categories=frozenset({"Oxford B1"}),
            is_custom=False,
            is_gpt=False,
            has_history=False,
            event_count=0,
            last_event_at=None,
        ),
        _make_reword_card(
            "rw-p4-custom",
            "perspicacious",
            "проницательный",
            categories=frozenset({"GPT"}),
            event_count=1,
            last_event_at=_NOW - timedelta(days=5),
        ),
    )
    db_path = create_synthetic_reword_sqlite(
        tmp_path / "analytics.sqlite",
        cards=cards,
        events=(
            StudyEvent(
                event_id="ev-a1",
                reword_id="rw-oxford-1",
                occurred_at=_NOW - timedelta(days=25),
            ),
        ),
        daily_goals=(DailyGoalRecord(goal_date=date(2026, 12, 1), target_count=10),),
        backup_created_at=_NOW - timedelta(days=1),
    )
    assistant.upload_snapshot(db_path, snapshot_id="snap-an", now=_NOW)


def test_t22_deep_review_pagination_and_decisions_persist(tmp_path: Path) -> None:
    _, assistant = _new_assistant()
    _seed_analytics_snapshot(tmp_path, assistant)

    findings = assistant.run_review(now=_NOW)
    assert findings

    page = assistant.get_review_page(offset=0, page_size=_FIVE)
    assert page.total_matching >= 1
    first_finding = next(
        (f for f in page.items if f.card_ref == "rw-oxford-1"), page.items[0]
    )
    second_finding = next(
        (f for f in page.items if f.finding_id != first_finding.finding_id),
        next(
            (f for f in findings if f.finding_id != first_finding.finding_id),
            first_finding,
        ),
    )

    approved = assistant.decide_review(
        first_finding.finding_id,
        decision=ReviewDecisionStatus.APPROVED,
        operation_id="op-dec-1",
        now=_NOW,
    )
    assert approved.finding.decision is ReviewDecisionStatus.APPROVED
    assert approved.manual_edit_instruction is not None

    if second_finding.finding_id != first_finding.finding_id:
        assistant.decide_review(
            second_finding.finding_id,
            decision=ReviewDecisionStatus.REJECTED,
            operation_id="op-dec-2",
            now=_NOW,
        )
        filtered = assistant.get_review_page(
            filters=ReviewFilter(include_rejected=False)
        )
        assert all(
            item.finding_id != second_finding.finding_id for item in filtered.items
        )

    findings_again = assistant.run_review(now=_NOW)
    persisted = next(
        f for f in findings_again if f.finding_id == first_finding.finding_id
    )
    assert persisted.decision is ReviewDecisionStatus.APPROVED


def test_t21_t24_activity_recommendations_ignore_and_speech(tmp_path: Path) -> None:
    backend, assistant = _new_assistant()
    _seed_analytics_snapshot(tmp_path, assistant)

    activity = assistant.get_activity()
    assert activity.unique_cards_total == _THREE
    assert date(2026, 12, 1) in activity.days_with_goal_but_no_events
    assert activity.mastery_percent_available is False

    ignored_speech = assistant.analyze_speech(
        ["It depends from the team."],
        topic="work call",
        explicit_command=False,
        now=_NOW,
    )
    assert ignored_speech == ()
    assert backend.load_state().speech_observations == ()

    saved_speech = assistant.analyze_speech(
        ["Hi Alice, it depends from Jira ticket PROJ-42."],
        topic="sprint planning",
        explicit_command=True,
        operation_id="op-speech-1",
        now=_NOW,
    )
    assert len(saved_speech) == 1
    assert saved_speech[0].natural_us_variant == "depend on"
    assert "Alice" not in saved_speech[0].user_pattern
    assert len(backend.load_state().speech_observations) == 1
    assert assistant.get_queue() == ()

    ign_resp = assistant.ignore_sense(
        "perspicacious",
        PartOfSpeech.ADJECTIVE,
        "default",
        reason="Слишком редкое слово",
        operation_id="op-ign-1",
        now=_NOW,
    )
    assert ign_resp.wrote_state is True

    recs = assistant.get_recommendations(oxford_categories=("Oxford B1",), now=_NOW)
    assert all(item.study_form != "perspicacious" for item in recs.low_priority_cards)
    oxford_b1 = next(
        cov for cov in recs.oxford_coverage if cov.category_name == "Oxford B1"
    )
    assert oxford_b1.studied_count == 1
    assert oxford_b1.total_count == _TWO
    assert len(recs.active_speech_items) == 1
    assert Priority.P1 is recs.active_speech_items[0].study_priority
    assert CefrLevel.B1 is recs.active_speech_items[0].cefr


# ---------------------------------------------------------------------------
# Regression tests for two-axis code review fixes
# ---------------------------------------------------------------------------


def test_fix1_pending_vs_confirmed_export_messages_never_conflated() -> None:
    _, assistant = _new_assistant()

    added = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-f1-add",
        now=_NOW,
    )
    assert added.card is not None
    assistant.export_queue(operation_id="op-f1-exp", now=_NOW)

    # Remove from queue after export -> stays in pending_export.
    assistant.remove_from_queue(added.card.card_id, operation_id="op-f1-rm", now=_NOW)
    pending_res = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-f1-retry-pending",
        now=_NOW,
    )
    assert pending_res.response.wrote_state is False
    assert pending_res.match_result is not None
    assert pending_res.match_result.matched_source == "pending_export"
    assert assistant.get_queue() == ()

    # Add a fresh card and confirm import -> confirmed_export prevents re-adding.
    added2 = assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-f1-add2",
        now=_NOW,
    )
    assert added2.card is not None
    exp2, _ = assistant.export_queue(operation_id="op-f1-exp2", now=_NOW)
    assistant.confirm_import(
        export_id=exp2.export_id, operation_id="op-f1-conf2", now=_NOW
    )

    confirmed_res = assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-f1-retry-confirmed",
        now=_NOW,
    )
    assert confirmed_res.response.wrote_state is False
    assert confirmed_res.match_result is not None
    assert confirmed_res.match_result.matched_source == "confirmed_export"


def test_fix2_f8_every_add_delivering_csv_records_export_and_disambiguates() -> None:
    backend, assistant = _new_assistant()

    # Single card added without explicit export_queue() records an ExportRecord and
    # confirms directly without export_id.
    single = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-f2-single",
        now=_NOW,
    )
    assert single.card is not None
    exports_after_1 = backend.load_state().exports
    assert len(exports_after_1) == 1
    assert len(exports_after_1[0].items) == 1
    assert (
        exports_after_1[0].status_for_version(single.card.current_version.version_id)
        is ExportItemStatus.PENDING
    )

    direct_conf = assistant.handle_message(
        "Импортировал", operation_id="op-f2-single-conf", now=_NOW
    )
    assert direct_conf.wrote_state is True
    assert direct_conf.queue_size == 0
    assert (
        backend
        .load_state()
        .exports[0]
        .status_for_version(single.card.current_version.version_id)
        is ExportItemStatus.CONFIRMED
    )

    # Sequential adds (1 card, then 2nd card) -> Exports has sizes 1 and 2, and
    # "Импортировал" must disambiguate instead of wiping both cards!
    c1 = assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-f8-1",
        now=_NOW + timedelta(minutes=1),
    )
    c2 = assistant.add_expression(
        CardDraftRequest(raw_expression="to double-check"),
        operation_id="op-f8-2",
        now=_NOW + timedelta(minutes=2),
    )
    assert c1.card is not None
    assert c2.card is not None
    unconfirmed = [
        exp
        for exp in backend.load_state().exports
        if any(
            exp.status_for_version(item.version_id) is ExportItemStatus.PENDING
            for item in exp.items
        )
    ]
    assert [len(exp.items) for exp in unconfirmed] == [1, _TWO]

    nl_clarify = assistant.handle_message(
        "Импортировал", now=_NOW + timedelta(minutes=3)
    )
    assert nl_clarify.needs_clarification is True
    assert nl_clarify.wrote_state is False
    assert len(assistant.get_queue()) == _TWO

    exp_one = next(exp for exp in unconfirmed if len(exp.items) == 1)
    exp_two = next(exp for exp in unconfirmed if len(exp.items) == _TWO)

    clarify = assistant.confirm_import(now=_NOW + timedelta(minutes=3))
    assert clarify.response.needs_clarification is True
    assert clarify.response.wrote_state is False
    assert len(clarify.disambiguation_options) == _TWO
    assert {opt[0] for opt in clarify.disambiguation_options} == {
        exp_one.export_id,
        exp_two.export_id,
    }

    conf_all = assistant.confirm_import(
        export_id=exp_two.export_id,
        operation_id="op-f8-conf-all",
        now=_NOW + timedelta(minutes=4),
    )
    assert conf_all.confirmed_count == _TWO
    assert conf_all.remaining_count == 0
    assert assistant.get_queue() == ()


def test_fix3_post_export_routed_finding_reconciles_to_applied_on_snapshot(
    tmp_path: Path,
) -> None:
    backend, assistant = _new_assistant()

    added = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-f3-add",
        now=_NOW,
    )
    assert added.card is not None
    v1_export, _ = assistant.export_queue(operation_id="op-f3-exp", now=_NOW)

    new_tr = "проследить; довести вопрос до конца"
    assistant.edit_card(
        added.card.card_id,
        translation_ru=new_tr,
        operation_id="op-f3-edit",
        now=_NOW + timedelta(minutes=1),
    )
    conf = assistant.confirm_import(
        export_id=v1_export.export_id,
        operation_id="op-f3-conf",
        now=_NOW + timedelta(minutes=2),
    )
    assert len(conf.routed_to_review) == 1
    routed = conf.routed_to_review[0]
    assert routed.card_ref == added.card.card_id

    approved = assistant.decide_review(
        routed.finding_id,
        decision=ReviewDecisionStatus.APPROVED,
        operation_id="op-f3-approve",
        now=_NOW + timedelta(minutes=3),
    )
    assert approved.finding.decision is ReviewDecisionStatus.APPROVED

    snap_path = create_synthetic_reword_sqlite(
        tmp_path / "f3_applied.sqlite",
        cards=(_make_reword_card("rw-f3", "to follow up on", new_tr),),
        backup_created_at=_NOW + timedelta(minutes=4),
    )
    assistant.upload_snapshot(
        snap_path, snapshot_id="snap-f3", now=_NOW + timedelta(minutes=5)
    )

    updated_finding = next(
        f
        for f in backend.load_state().review_findings
        if f.finding_id == routed.finding_id
    )
    assert updated_finding.decision is ReviewDecisionStatus.APPLIED
    assert all(
        item.finding_id != routed.finding_id
        for item in assistant.get_review_page().items
    )

    # Also verify reason-based fallback when queue_cards is omitted.
    reason_finding = ReviewFinding(
        finding_id="rf-reason-fallback",
        card_ref="card-unknown",
        card_version_ref="v2",
        field_name="translation_ru",
        original_text="старый",
        suggested_text=new_tr,
        reason="Обновление для «to follow up on» после импорта",
        severity=Severity.MEDIUM,
        confidence=Confidence.HIGH,
        study_priority=Priority.P1,
        category="GPT",
        decision=ReviewDecisionStatus.APPROVED,
        manual_edit_text=new_tr,
        created_at=_NOW,
    )
    fallback_snap = SnapshotRecord(
        snapshot_id="snap-fb",
        file_id="f-fb",
        filename="fb.sqlite",
        captured_at=_NOW,
        sha256="abc",
        cards=(_make_reword_card("rw-f3", "to follow up on", new_tr),),
        events=(),
        daily_goals=(),
        chronology_known=True,
    )
    reconciled = reconcile_review_decisions_with_snapshot(
        (reason_finding,), fallback_snap
    )
    assert reconciled[0].decision is ReviewDecisionStatus.APPLIED


def test_fix4_stale_snapshot_reminder_persists_on_early_returns_and_batch(
    tmp_path: Path,
) -> None:
    # 1. Early return (clarification on "charge") emits reminder ONCE and persists.
    backend, assistant = _new_assistant()
    old_date = _NOW - timedelta(days=35)
    db_path = create_synthetic_reword_sqlite(
        tmp_path / "old_early.sqlite",
        cards=(_make_reword_card("rw-1", "to escalate", "эскалировать"),),
        backup_created_at=old_date,
    )
    assistant.upload_snapshot(db_path, snapshot_id="snap-old-early", now=_NOW)

    clarify = assistant.add_expression(
        CardDraftRequest(raw_expression="charge"), operation_id="op-f4-charge", now=_NOW
    )
    assert clarify.response.wrote_state is False
    assert clarify.response.needs_clarification is True
    assert clarify.response.snapshot_refresh_reminder is True
    assert clarify.response.snapshot_age_days is not None
    assert clarify.response.snapshot_age_days >= _STALE_MIN_DAYS
    assert clarify.response.warnings
    assert backend.load_state().settings.stale_snapshot_reminded_for == "snap-old-early"

    second = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-f4-second",
        now=_NOW + timedelta(minutes=5),
    )
    assert second.response.wrote_state is True
    assert second.response.snapshot_refresh_reminder is False

    # 2. add_batch also emits reminder ONCE and persists stale_snapshot_reminded_for.
    backend2, assistant2 = _new_assistant()
    assistant2.upload_snapshot(db_path, snapshot_id="snap-old-batch", now=_NOW)

    batch1 = assistant2.add_batch(
        [CardDraftRequest(raw_expression="to follow up on")],
        operation_id="op-f4-batch-1",
        now=_NOW,
    )
    assert batch1.response.wrote_state is True
    assert batch1.response.snapshot_refresh_reminder is True
    assert batch1.response.snapshot_age_days is not None
    assert batch1.response.snapshot_age_days >= _STALE_MIN_DAYS
    assert batch1.response.warnings
    assert (
        backend2.load_state().settings.stale_snapshot_reminded_for == "snap-old-batch"
    )

    batch2 = assistant2.add_batch(
        [CardDraftRequest(raw_expression="to wrap up")],
        operation_id="op-f4-batch-2",
        now=_NOW + timedelta(minutes=5),
    )
    assert batch2.response.snapshot_refresh_reminder is False


def test_fix4_stale_snapshot_reminder_on_p4_and_vocab_early_returns(
    tmp_path: Path,
) -> None:
    old_date = _NOW - timedelta(days=35)
    db_path = create_synthetic_reword_sqlite(
        tmp_path / "old_early_p4_vocab.sqlite",
        cards=(
            _make_reword_card(
                "rw-1",
                "to double-check",
                "перепроверить; сверить ещё раз",
                ipa="[tu \u02c8d\u028cb\u0259l t\u0283\u025bk]",
                examples=(
                    "Always double-check the gate number before boarding.",
                    "Всегда перепроверяй номер выхода перед посадкой.",
                    "Let me double-check the invoice total with finance.",
                    "Дай мне перепроверить итог по счёту.",
                ),
            ),
        ),
        backup_created_at=old_date,
    )

    backend3, assistant3 = _new_assistant()
    assistant3.upload_snapshot(db_path, snapshot_id="snap-old-p4", now=_NOW)
    p4_resp = assistant3.add_expression(
        CardDraftRequest(raw_expression="gaudy"), now=_NOW
    )
    assert p4_resp.response.needs_confirmation is True
    assert p4_resp.response.snapshot_refresh_reminder is True
    assert backend3.load_state().settings.stale_snapshot_reminded_for == "snap-old-p4"
    vocab_after = assistant3.add_expression(
        CardDraftRequest(raw_expression="to double-check"), now=_NOW
    )
    assert vocab_after.response.wrote_state is False
    assert vocab_after.response.snapshot_refresh_reminder is False

    backend4, assistant4 = _new_assistant()
    assistant4.upload_snapshot(db_path, snapshot_id="snap-old-vocab", now=_NOW)
    vocab_first = assistant4.add_expression(
        CardDraftRequest(raw_expression="to double-check"), now=_NOW
    )
    assert vocab_first.response.wrote_state is False
    assert vocab_first.match_result is not None
    assert vocab_first.match_result.disposition is MatchDisposition.STUDIED_OK
    assert vocab_first.response.snapshot_refresh_reminder is True
    assert (
        backend4.load_state().settings.stale_snapshot_reminded_for == "snap-old-vocab"
    )
    assert (
        assistant4.add_expression(
            CardDraftRequest(raw_expression="to wrap up"), now=_NOW
        ).response.snapshot_refresh_reminder
        is False
    )


def test_fix6_handle_message_routes_remove_edit_ignore_speech_and_update_db() -> None:
    backend, assistant = _new_assistant()

    assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-f6-add1",
        now=_NOW,
    )
    assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-f6-add2",
        now=_NOW,
    )
    assert len(assistant.get_queue()) == _TWO

    # 1. Edit translation via ":" and "->".
    edit_colon = assistant.handle_message(
        "Измени перевод to follow up on: довести вопрос до конца",
        operation_id="op-f6-edit1",
        now=_NOW,
    )
    assert edit_colon.wrote_state is True
    follow_card = next(
        c
        for c in assistant.get_queue()
        if c.current_version.payload.study_form == "to follow up on"
    )
    assert follow_card.current_version.payload.translation_ru == (
        "довести вопрос до конца"
    )

    edit_arrow = assistant.handle_message(
        "Измени перевод to wrap up -> подвести итоги",
        operation_id="op-f6-edit2",
        now=_NOW,
    )
    assert edit_arrow.wrote_state is True
    wrap_card = next(
        c
        for c in assistant.get_queue()
        if c.current_version.payload.study_form == "to wrap up"
    )
    assert wrap_card.current_version.payload.translation_ru == "подвести итоги"

    # 2. Remove from queue via both "Убери из очереди" and "Удали из очереди".
    rm1 = assistant.handle_message(
        "Убери из очереди to follow up on", operation_id="op-f6-rm1", now=_NOW
    )
    assert rm1.wrote_state is True
    assert rm1.queue_size == 1

    rm2 = assistant.handle_message(
        "Удали из очереди to wrap up", operation_id="op-f6-rm2", now=_NOW
    )
    assert rm2.wrote_state is True
    assert rm2.queue_size == 0

    # 3. Ignore sense via NL command.
    ign = assistant.handle_message(
        "Больше не предлагай gaudy", operation_id="op-f6-ign", now=_NOW
    )
    assert ign.wrote_state is True
    assert any(item.expression == "gaudy" for item in backend.load_state().ignored)

    # 4. Active speech analysis via NL command.
    speech = assistant.handle_message(
        "Разбери мои ошибки: It depends from our team.",
        operation_id="op-f6-speech",
        now=_NOW,
    )
    assert speech.wrote_state is True
    observations = backend.load_state().speech_observations
    assert len(observations) == 1
    assert observations[0].natural_us_variant == "depend on"

    # 5. Update DB guidance without writing state.
    upd = assistant.handle_message("Обнови базу", now=_NOW)
    assert upd.wrote_state is False
    assert upd.needs_clarification is True


# ---------------------------------------------------------------------------
# Regression tests for F1-F13 & S7
# ---------------------------------------------------------------------------


def test_f5_natural_add_phrasings_never_corrupt_reword_and_gate_charge_gaudy() -> None:
    backend, assistant = _new_assistant()

    r1 = assistant.handle_message(
        "Добавь в ReWord: to double-check", operation_id="op-f5-1", now=_NOW
    )
    assert r1.wrote_state is True
    assert r1.queue_size == 1
    assert assistant.get_queue()[0].current_version.payload.study_form == (
        "to double-check"
    )

    r2 = assistant.handle_message(
        "Добавь в ReWord to check in", operation_id="op-f5-2", now=_NOW
    )
    assert r2.wrote_state is True
    assert r2.queue_size == _TWO

    r3 = assistant.handle_message(
        "Добавь to follow up on в ReWord",
        other_services_present=True,
        operation_id="op-f5-3",
        now=_NOW,
    )
    assert r3.wrote_state is True
    assert r3.queue_size == _THREE
    assert {c.current_version.payload.study_form for c in assistant.get_queue()} == {
        "to double-check",
        "to check in",
        "to follow up on",
    }

    # Ambiguous & P4 words via @reword-assistant or "Добавь в ReWord:" add ZERO rows.
    for phrase in ("@reword-assistant добавь charge", "Добавь в ReWord: charge"):
        clarify = assistant.handle_message(phrase, now=_NOW)
        assert clarify.needs_clarification is True
        assert clarify.wrote_state is False
        assert len(assistant.get_queue()) == _THREE

    p4_gate = assistant.handle_message("Добавь в ReWord: gaudy", now=_NOW)
    assert p4_gate.needs_confirmation is True
    assert p4_gate.wrote_state is False
    assert len(assistant.get_queue()) == _THREE
    assert len(parse_cards(backend.read_csv())) == _THREE


def test_f2_dialogue_last_n_and_all_from_dialogue_commands() -> None:
    _, assistant = _new_assistant()

    # Empty dialogue -> asks for clarification, never treats Russian words as English.
    empty_resp = assistant.handle_message("Закинь последние три слова", now=_NOW)
    assert empty_resp.needs_clarification is True
    assert empty_resp.wrote_state is False
    assert assistant.get_queue() == ()

    # Record turns on assistant instance and invoke "Закинь последние три слова".
    assistant.record_dialogue_turn(
        DialogueTurn(
            speaker="user",
            text="Discussed to escalate, to double-check, to wrap up, to align on.",
            discussed_expressions=(
                "to escalate",
                "to double-check",
                "to wrap up",
                "to align on",
            ),
            synonyms=("to pursue",),
            auxiliary_words=("schedule",),
        )
    )
    last_three = assistant.handle_message(
        "Закинь последние три слова", operation_id="op-f2-3", now=_NOW
    )
    assert last_three.wrote_state is True
    assert last_three.queue_size == _THREE
    assert {c.current_version.payload.study_form for c in assistant.get_queue()} == {
        "to double-check",
        "to wrap up",
        "to align on",
    }

    # Passing dialogue_turns explicitly to "Добавь все слова из диалога".
    explicit_turns = (
        DialogueTurn(
            speaker="assistant",
            text="Also reviewed to circle back.",
            discussed_expressions=("to circle back",),
        ),
    )
    all_dlg = assistant.handle_message(
        "Добавь все слова из диалога",
        dialogue_turns=explicit_turns,
        operation_id="op-f2-all",
        now=_NOW + timedelta(minutes=1),
    )
    assert all_dlg.wrote_state is True
    assert all_dlg.queue_size == _FOUR


def test_f3_review_command_returns_paginated_findings_and_filters(
    tmp_path: Path,
) -> None:
    _, assistant = _new_assistant()
    cards = tuple(
        _make_reword_card(
            f"rw-rev-{i}",
            "to struggle something" if i % 2 == 0 else "to depend from",
            "перевод",
            ipa="bad",
            examples=("Example.", "Пример.", "", ""),
        )
        for i in range(_FOUR)
    )
    db_path = create_synthetic_reword_sqlite(
        tmp_path / "f3_rev.sqlite",
        cards=cards,
        backup_created_at=_NOW - timedelta(days=1),
    )
    assistant.upload_snapshot(db_path, snapshot_id="snap-f3-rev", now=_NOW)

    first = assistant.handle_message("Проведи ревизию", now=_NOW)
    assert first.wrote_state is True
    assert first.review_page is not None
    assert len(first.review_page.items) == _FIVE
    assert first.review_page.total_matching > _FIVE
    for item in first.review_page.items:
        assert item.card_ref in first.message
        assert item.field_name in first.message

    next_page = assistant.handle_message("Проведи ревизию следующие", now=_NOW)
    assert next_page.wrote_state is False
    assert next_page.review_page is not None
    assert next_page.review_page.offset == _FIVE
    assert len(next_page.review_page.items) >= 1

    high_only = assistant.handle_message("Проведи ревизию высокие", now=_NOW)
    assert high_only.review_page is not None
    assert high_only.review_page.items
    assert all(item.severity is Severity.HIGH for item in high_only.review_page.items)


def test_f4_edit_card_blocks_removed_and_routes_imported_to_review() -> None:
    backend, assistant = _new_assistant()
    added = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-f4-add",
        now=_NOW,
    )
    assert added.card is not None
    card_id = added.card.card_id

    # REMOVED card cannot be edited.
    removed_card = assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-f4-add-rm",
        now=_NOW,
    )
    assert removed_card.card is not None
    assistant.remove_from_queue(
        removed_card.card.card_id, operation_id="op-f4-rm", now=_NOW
    )
    with pytest.raises(ValueError, match="removed"):
        assistant.edit_card(removed_card.card.card_id, translation_ru="новый")

    # Confirm import of first card -> IMPORTED.
    assistant.confirm_import(operation_id="op-f4-conf", now=_NOW)
    pre_card = next(c for c in backend.load_state().cards if c.card_id == card_id)
    assert pre_card.state is CardQueueState.IMPORTED

    edited = assistant.edit_card(
        card_id,
        translation_ru="отследить статус",
        operation_id="op-f4-edit-imp",
        now=_NOW + timedelta(minutes=1),
    )
    assert edited.response.wrote_state is True
    assert edited.routed_to_review
    assert edited.response.routed_to_review == edited.routed_to_review
    assert edited.routed_to_review[0].decision is ReviewDecisionStatus.OPEN
    assert edited.routed_to_review[0].manual_edit_text == "отследить статус"

    # Original QueueCard version and state remain untouched.
    post_card = next(c for c in backend.load_state().cards if c.card_id == card_id)
    assert post_card.state is CardQueueState.IMPORTED
    assert post_card.current_version == pre_card.current_version
    assert post_card.versions == pre_card.versions
    assert any(
        f.finding_id == edited.routed_to_review[0].finding_id
        for f in backend.load_state().review_findings
    )


def test_f7_negation_incomplete_count_and_unresolved_skips_preserve_queue() -> None:
    backend, assistant = _new_assistant()
    assistant.add_batch(
        [
            CardDraftRequest(raw_expression="to follow up on"),
            CardDraftRequest(raw_expression="to wrap up"),
            CardDraftRequest(raw_expression="to double-check"),
        ],
        operation_id="op-f7-add",
        now=_NOW,
    )
    assert len(assistant.get_queue()) == _THREE

    # 1. Negation must never touch queue.
    for neg in (
        "Я ещё не импортировал",
        "Пока не импортировал",
        "Ничего не импортировал",
        "\u041d\u0435 импортировал",
    ):
        resp = assistant.handle_message(neg, now=_NOW)
        assert resp.wrote_state is False
        assert len(assistant.get_queue()) == _THREE

    # 2. Incomplete count ("1 из 2, не знаю какое" / "17 из 20, три не помню").
    for partial_msg in (
        "Импортировал 1 из 2, не знаю какое",
        "Импортировал 17 из 20, три не помню",
    ):
        resp = assistant.handle_message(partial_msg, now=_NOW)
        assert resp.wrote_state is False
        assert resp.needs_clarification is True
        assert len(assistant.get_queue()) == _THREE

    # 3. Unresolved skip expression must abort confirmation with zero cards closed.
    bad_skip = assistant.confirm_import(
        skipped_expressions=("missing",), operation_id="op-f7-bad", now=_NOW
    )
    assert bad_skip.confirmed_count == 0
    assert bad_skip.remaining_count == _THREE
    assert bad_skip.unresolved_skips == ("missing",)
    assert bad_skip.response.wrote_state is False
    assert bad_skip.response.needs_clarification is True
    assert len(assistant.get_queue()) == _THREE

    # 4. Valid "кроме X и Y" splits on "и" and closes only the non-skipped card.
    ok_skip = assistant.handle_message(
        "Импортировал всё, кроме to wrap up и to double-check",
        operation_id="op-f7-ok",
        now=_NOW,
    )
    assert ok_skip.wrote_state is True
    assert ok_skip.queue_size == _TWO
    remaining_forms = {
        c.current_version.payload.study_form for c in assistant.get_queue()
    }
    assert remaining_forms == {"to wrap up", "to double-check"}
    assert len(parse_cards(backend.read_csv())) == _TWO


def test_f9_concurrent_adds_retry_optimistic_lock_and_heal_csv() -> None:
    backend, _ = _new_assistant()
    chat1 = ReWordAssistant(backend, chat_id="thread-1", owner=_OWNER)
    chat2 = ReWordAssistant(backend, chat_id="thread-2", owner=_OWNER)

    barrier = threading.Barrier(_TWO)

    def _sync_before_commit(state: WorkspaceState) -> None:
        if state.revision == 0:
            barrier.wait(timeout=5)

    backend.set_before_commit_hook(_sync_before_commit)

    results: list[AddCardResponse] = []
    errors: list[Exception] = []
    lock = threading.Lock()

    def _worker(assistant: ReWordAssistant, expr: str, op_id: str) -> None:
        try:
            res = assistant.add_expression(
                CardDraftRequest(raw_expression=expr), operation_id=op_id, now=_NOW
            )
            with lock:
                results.append(res)
        except (RuntimeError, ValueError, OSError) as exc:
            with lock:
                errors.append(exc)

    t1 = threading.Thread(target=_worker, args=(chat1, "to follow up on", "op-conc-1"))
    t2 = threading.Thread(target=_worker, args=(chat2, "to wrap up", "op-conc-2"))
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)
    backend.set_before_commit_hook(None)

    assert not errors
    assert len(results) == _TWO
    assert all(r.response.wrote_state is True for r in results)
    assert len(chat1.get_queue()) == _TWO
    assert {c.current_version.payload.study_form for c in chat1.get_queue()} == {
        "to follow up on",
        "to wrap up",
    }
    assert backend.load_state().settings.csv_sync_state is CsvSyncState.SYNCED
    assert len(parse_cards(backend.read_csv())) == _TWO


def test_f11_export_item_statuses_for_skipped_and_superseded() -> None:
    backend, assistant = _new_assistant()

    # 1. Partial confirmation sets CONFIRMED and SKIPPED on ExportRecord.
    add_a = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-f11-a",
        now=_NOW,
    )
    add_b = assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"), operation_id="op-f11-b", now=_NOW
    )
    assert add_a.card is not None
    assert add_b.card is not None
    exp_ab, _ = assistant.export_queue(operation_id="op-f11-exp", now=_NOW)

    assistant.confirm_import(
        export_id=exp_ab.export_id,
        skipped_expressions=("to wrap up",),
        operation_id="op-f11-part",
        now=_NOW,
    )
    exp_after_part = next(
        e for e in backend.load_state().exports if e.export_id == exp_ab.export_id
    )
    assert (
        exp_after_part.status_for_version(add_a.card.current_version.version_id)
        is ExportItemStatus.CONFIRMED
    )
    assert (
        exp_after_part.status_for_version(add_b.card.current_version.version_id)
        is ExportItemStatus.SKIPPED
    )

    # 2. Edited card v2 exported, then v1 confirmed -> v2 is SUPERSEDED_TO_REVIEW.
    add_c = assistant.add_expression(
        CardDraftRequest(raw_expression="to double-check"),
        operation_id="op-f11-c",
        now=_NOW,
    )
    assert add_c.card is not None
    c_v1 = add_c.card.current_version
    exp_c1, _ = assistant.export_queue(operation_id="op-f11-exp-c1", now=_NOW)

    edit_c = assistant.edit_card(
        add_c.card.card_id,
        translation_ru="перепроверить детали",
        operation_id="op-f11-edit-c",
        now=_NOW,
    )
    c_v2 = edit_c.card.current_version
    exp_c2, _ = assistant.export_queue(operation_id="op-f11-exp-c2", now=_NOW)

    assistant.confirm_import(
        export_id=exp_c1.export_id,
        skipped_expressions=("to wrap up",),
        operation_id="op-f11-conf-c1",
        now=_NOW,
    )
    exp_c2_after = next(
        e for e in backend.load_state().exports if e.export_id == exp_c2.export_id
    )
    assert (
        exp_c2_after.status_for_version(c_v2.version_id)
        is ExportItemStatus.SUPERSEDED_TO_REVIEW
    )
    assert (
        exp_c2_after.status_for_version(c_v2.version_id)
        is not ExportItemStatus.RECONCILED_BY_SNAPSHOT
    )
    exp_c1_after = next(
        e for e in backend.load_state().exports if e.export_id == exp_c1.export_id
    )
    assert (
        exp_c1_after.status_for_version(c_v1.version_id) is ExportItemStatus.CONFIRMED
    )


def test_f11_export_item_statuses_on_snapshot_reconcile(tmp_path: Path) -> None:
    backend, assistant = _new_assistant()

    add_d = assistant.add_expression(
        CardDraftRequest(raw_expression="to escalate"),
        operation_id="op-f11-d",
        now=_NOW,
    )
    assert add_d.card is not None
    d_v1 = add_d.card.current_version
    exp_d1, _ = assistant.export_queue(operation_id="op-f11-exp-d1", now=_NOW)
    edit_d = assistant.edit_card(
        add_d.card.card_id,
        translation_ru="передать на уровень выше",
        operation_id="op-f11-edit-d",
        now=_NOW,
    )
    d_v2 = edit_d.card.current_version
    exp_d2, _ = assistant.export_queue(operation_id="op-f11-exp-d2", now=_NOW)

    snap_path = create_synthetic_reword_sqlite(
        tmp_path / "f11_snap.sqlite",
        cards=(
            ReWordCard(
                reword_id="rw-f11-d",
                payload=d_v1.payload,
                categories=frozenset({"GPT"}),
                is_custom=True,
                is_gpt=True,
                has_history=True,
            ),
        ),
        backup_created_at=_NOW + timedelta(minutes=5),
    )
    assistant.upload_snapshot(snap_path, snapshot_id="snap-f11", now=_NOW)

    exp_d1_after = next(
        e for e in backend.load_state().exports if e.export_id == exp_d1.export_id
    )
    exp_d2_after = next(
        e for e in backend.load_state().exports if e.export_id == exp_d2.export_id
    )
    assert (
        exp_d1_after.status_for_version(d_v1.version_id)
        is ExportItemStatus.RECONCILED_BY_SNAPSHOT
    )
    assert (
        exp_d2_after.status_for_version(d_v2.version_id)
        is ExportItemStatus.SUPERSEDED_TO_REVIEW
    )


def test_f13_batch_preserves_repeated_user_interest_and_counts() -> None:
    backend, assistant = _new_assistant()

    first = assistant.add_expression(
        CardDraftRequest(
            raw_expression="to follow up on",
            context=EncounterContext(
                topic="Q4 sync", phrase="Follow up on Q4 actions.", chat_id="c1"
            ),
        ),
        operation_id="op-f13-1",
        now=_NOW,
    )
    assert first.card is not None
    orig_priority = first.card.current_version.metadata.linguistics.priority

    batch = assistant.add_batch(
        [
            CardDraftRequest(
                raw_expression="to follow up on",
                context=EncounterContext(
                    topic="client call",
                    phrase="Hi Alice, follow up on ticket PROJ-1.",
                    chat_id="c2",
                ),
                preferred_examples=(
                    (
                        "Please follow up on the vendor quote tomorrow.",
                        "Пожалуйста, уточни завтра предложение подрядчика.",
                    ),
                ),
            ),
            CardDraftRequest(raw_expression="to wrap up"),
        ],
        operation_id="op-f13-batch",
        now=_NOW + timedelta(minutes=1),
    )
    assert batch.added_count == 1
    assert batch.already_exists_count == 1
    follow_outcome = next(
        o for o in batch.outcomes if o.raw_expression == "to follow up on"
    )
    wrap_outcome = next(o for o in batch.outcomes if o.raw_expression == "to wrap up")
    assert follow_outcome.outcome is BatchOutcomeKind.ALREADY_EXISTS
    assert wrap_outcome.outcome is BatchOutcomeKind.ADDED

    updated_card = next(
        c for c in assistant.get_queue() if c.card_id == first.card.card_id
    )
    assert updated_card.request_count == _TWO
    assert updated_card.current_version.metadata.linguistics.priority == orig_priority
    assert len(updated_card.extra_contexts) == 1
    assert "Alice" not in updated_card.extra_contexts[0].phrase
    assert "PROJ-1" not in updated_card.extra_contexts[0].phrase
    assert any(
        pair[0] == "Please follow up on the vendor quote tomorrow."
        for pair in updated_card.current_version.metadata.alternative_examples
    )
    assert any(
        entry.action is HistoryAction.REPEAT_REQUEST
        and entry.card_id == first.card.card_id
        for entry in backend.load_state().history
    )


def test_f1_cli_bridge_in_memory_and_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = io.StringIO()
    err = io.StringIO()
    backend = InMemoryDriveBackend()

    rc_setup = run_cli(["setup"], backend=backend, stdout=out, stderr=err)
    assert rc_setup == 0
    assert not err.getvalue()

    out.truncate(0)
    out.seek(0)
    rc_add = run_cli(
        ["--json", "command", "Добавь", "в", "ReWord:", "to", "double-check"],
        backend=backend,
        stdout=out,
        stderr=err,
    )
    assert rc_add == 0
    add_data = expect_object(parse_json(out.getvalue()))
    assert add_data["wrote_state"] is True
    assert add_data["queue_size"] == 1
    assert add_data["csv_link"] is not None

    out.truncate(0)
    out.seek(0)
    rc_status = run_cli(["--json", "status"], backend=backend, stdout=out, stderr=err)
    assert rc_status == 0
    status_data = expect_object(parse_json(out.getvalue()))
    assert status_data["queue_size"] == 1

    out.truncate(0)
    out.seek(0)
    rc_rebuild = run_cli(["rebuild-csv"], backend=backend, stdout=out, stderr=err)
    assert rc_rebuild == 0

    snap_path = create_synthetic_reword_sqlite(
        tmp_path / "cli_snap.sqlite",
        cards=(_make_reword_card("rw-cli", "to escalate", "эскалировать"),),
        backup_created_at=_NOW - timedelta(days=1),
    )
    out.truncate(0)
    out.seek(0)
    rc_snap = run_cli(
        ["--json", "upload-snapshot", str(snap_path), "--snapshot-id", "cli-1"],
        backend=backend,
        stdout=out,
        stderr=err,
    )
    assert rc_snap == 0
    snap_data = expect_object(parse_json(out.getvalue()))
    assert snap_data["wrote_state"] is True

    # Direct cli_main("--in-memory") entrypoint smoke check.
    assert cli_main(["--in-memory", "command", "Добавь в ReWord: to wrap up"]) == 0

    # Missing access token against real GoogleDriveSheetsBackend fails cleanly (exit 1).
    monkeypatch.delenv("REWORD_GOOGLE_ACCESS_TOKEN", raising=False)
    err_tok = io.StringIO()
    rc_no_token = run_cli(["status"], stderr=err_tok)
    assert rc_no_token == 1
    assert err_tok.getvalue()


def test_p0_5_dangerous_import_phrases_never_wipe_two_card_queue() -> None:
    backend, assistant = _new_assistant()
    assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p05-1",
        now=_NOW,
    )
    assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-p05-2",
        now=_NOW + timedelta(minutes=1),
    )
    assert len(assistant.get_queue()) == _TWO

    # All 5 dangerous phrases + translation/partial/quoted variants keep queue size 2.
    safe_phrases = (
        "Я ещё не импортировал",
        "Я импортировал не всё",
        "Импортировал не все",
        "\u041d\u0435 всё импортировал",
        "\u041d\u0435 все импортировал",
        "Импортировал не полностью",
        "Импортировал только часть",
        "Импортировал частично",
        "Переведи «Я импортировал файл»",
        'Переведи "Я импортировал файл"',
        "Как перевести «Я импортировал файл»?",
        "Как будет «я импортировал» по-английски?",
        "Перевод фразы «Я импортировал файл»",
        "Проверь фразу 'Я импортировал файл'",
        "Импортировал 1 из 2, не знаю какое",
        "Импортировал всё, кроме missing",
    )
    for phrase in safe_phrases:
        resp = assistant.handle_message(phrase, now=_NOW + timedelta(minutes=2))
        assert resp.wrote_state is False, phrase
        assert len(assistant.get_queue()) == _TWO, phrase
        assert len(parse_cards(backend.read_csv())) == _TWO, phrase

    # Partial-unknown and unresolved skips specifically request clarification.
    for clarify_phrase in (
        "Я импортировал не всё",
        "\u041d\u0435 всё импортировал",
        "Импортировал не полностью",
        "Импортировал только часть",
        "Импортировал частично",
        "Импортировал 1 из 2, не знаю какое",
        "Импортировал всё, кроме missing",
    ):
        resp = assistant.handle_message(clarify_phrase, now=_NOW + timedelta(minutes=3))
        assert resp.wrote_state is False, clarify_phrase
        assert resp.needs_clarification is True, clarify_phrase


def test_p1_1_chat_disambiguation_replies_and_direct_qualifiers() -> None:
    _, assistant = _new_assistant()
    assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p11-1",
        now=_NOW,
    )
    assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-p11-2",
        now=_NOW + timedelta(minutes=1),
    )

    # Reply "Предыдущую 1" after disambiguation prompt confirms only the 1st card.
    ask1 = assistant.handle_message("Импортировал", now=_NOW + timedelta(minutes=2))
    assert ask1.needs_clarification is True
    assert ask1.wrote_state is False

    pick_prev1 = assistant.handle_message(
        "Предыдущую 1", operation_id="op-p11-prev1", now=_NOW + timedelta(minutes=3)
    )
    assert pick_prev1.wrote_state is True
    assert pick_prev1.queue_size == 1
    assert [c.current_version.payload.study_form for c in assistant.get_queue()] == [
        "to wrap up"
    ]

    # Direct previous-10 qualifier and Russian number word reply.
    _, asst2 = _new_assistant(chat_id="chat-p11-2")
    asst2.add_batch(
        [
            _supplied_request(f"tenword{i}", translation_ru=f"десятка {i}")
            for i in range(_TEN)
        ],
        operation_id="op-p11-b10",
        now=_NOW,
    )
    asst2.export_queue(operation_id="op-p11-exp10", now=_NOW)
    asst2.add_batch(
        [
            _supplied_request(f"fiveword{i}", translation_ru=f"пятёрка {i}")
            for i in range(_FIVE)
        ],
        operation_id="op-p11-b5",
        now=_NOW + timedelta(minutes=1),
    )
    direct_prev10 = asst2.handle_message(
        "Импортировал предыдущие 10",
        operation_id="op-p11-direct10",
        now=_NOW + timedelta(minutes=2),
    )
    assert direct_prev10.wrote_state is True
    assert direct_prev10.queue_size == _FIVE

    # Fresh 10-vs-15 disambiguation answered with Russian number word.
    _, asst3 = _new_assistant(chat_id="chat-p11-3")
    asst3.add_batch(
        [
            _supplied_request(f"groupaword{i}", translation_ru=f"группа \u0410 {i}")
            for i in range(_TEN)
        ],
        operation_id="op-p11-ga",
        now=_NOW,
    )
    asst3.export_queue(operation_id="op-p11-ega", now=_NOW)
    asst3.add_batch(
        [
            _supplied_request(f"groupbword{i}", translation_ru=f"группа Б {i}")
            for i in range(_FIVE)
        ],
        operation_id="op-p11-gb",
        now=_NOW + timedelta(minutes=1),
    )
    ask3 = asst3.handle_message("Импортировал", now=_NOW + timedelta(minutes=2))
    assert ask3.needs_clarification is True
    pick_word = asst3.handle_message(
        "пятнадцать",
        operation_id="op-p11-fifteen-word",
        now=_NOW + timedelta(minutes=3),
    )
    assert pick_word.wrote_state is True
    assert pick_word.queue_size == 0


def test_p1_2_retry_old_export_queue_operation_id_returns_original_export() -> None:
    _, assistant = _new_assistant()
    assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p12-add1",
        now=_NOW,
    )
    exp1, resp1 = assistant.export_queue(operation_id="op-e1", now=_NOW)
    assert resp1.wrote_state is True
    assert len(exp1.items) == 1

    assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-p12-add2",
        now=_NOW + timedelta(minutes=1),
    )
    exp2, resp2 = assistant.export_queue(
        operation_id="op-e2", now=_NOW + timedelta(minutes=1)
    )
    assert resp2.wrote_state is True
    assert len(exp2.items) == _TWO
    assert exp2.export_id != exp1.export_id

    retried, retried_resp = assistant.export_queue(
        operation_id="op-e1", now=_NOW + timedelta(minutes=2)
    )
    assert retried_resp.wrote_state is False
    assert retried.export_id == exp1.export_id
    assert len(retried.items) == 1


def test_p1_3_dialogue_last_without_noun_routes_to_add_from_dialogue() -> None:
    _, assistant = _new_assistant()
    assistant.record_dialogue_turn(
        DialogueTurn(
            speaker="assistant",
            text=("We discussed to follow up on, to wrap up and to double-check."),
            discussed_expressions=("to follow up on", "to wrap up", "to double-check"),
        )
    )
    resp = assistant.handle_message(
        "Закинь последние три", operation_id="op-p13-three", now=_NOW
    )
    assert resp.wrote_state is True
    assert resp.queue_size == _THREE
    assert {c.current_version.payload.study_form for c in assistant.get_queue()} == {
        "to follow up on",
        "to wrap up",
        "to double-check",
    }

    _, assistant2 = _new_assistant(chat_id="chat-p13-2")
    assistant2.record_dialogue_turn(
        DialogueTurn(
            speaker="assistant",
            text="Useful phrases: to follow up on, to wrap up, to double-check.",
            discussed_expressions=("to follow up on", "to wrap up", "to double-check"),
        )
    )
    resp2 = assistant2.handle_message(
        "Добавь последние два", operation_id="op-p13-two", now=_NOW
    )
    assert resp2.wrote_state is True
    assert resp2.queue_size == _TWO


def test_p1_5_same_filename_snapshots_reject_older_after_newer(tmp_path: Path) -> None:
    backend, assistant = _new_assistant()
    db_path = tmp_path / "backup.sqlite"

    # Day 1
    create_synthetic_reword_sqlite(
        db_path,
        cards=(_make_reword_card("rw-1", "to follow up on", "вернуться к вопросу"),),
        backup_created_at=_NOW - timedelta(days=3),
    )
    up1 = assistant.upload_snapshot(db_path, snapshot_id="backup", now=_NOW)
    assert up1.response.wrote_state is True
    assert up1.ingest_result is not None
    assert up1.ingest_result.accepted is True

    # Day 3 (newer content, same filename / snapshot_id="backup")
    create_synthetic_reword_sqlite(
        db_path,
        cards=(
            _make_reword_card("rw-1", "to follow up on", "вернуться к вопросу"),
            _make_reword_card("rw-2", "to wrap up", "подвести итог"),
            _make_reword_card("rw-3", "to double-check", "перепроверить"),
        ),
        backup_created_at=_NOW - timedelta(days=1),
    )
    up3 = assistant.upload_snapshot(
        db_path, snapshot_id="backup", now=_NOW + timedelta(minutes=1)
    )
    assert up3.response.wrote_state is True
    assert up3.ingest_result is not None
    assert up3.ingest_result.accepted is True
    active_after_day3 = backend.load_state().settings.active_snapshot_id
    assert active_after_day3 is not None
    assert active_after_day3 != "backup"

    # Day 2 (older than Day 3, same snapshot_id="backup") must be rejected.
    create_synthetic_reword_sqlite(
        db_path,
        cards=(
            _make_reword_card("rw-1", "to follow up on", "вернуться к вопросу"),
            _make_reword_card("rw-2", "to wrap up", "подвести итог"),
        ),
        backup_created_at=_NOW - timedelta(days=2),
    )
    up2 = assistant.upload_snapshot(
        db_path, snapshot_id="backup", now=_NOW + timedelta(minutes=2)
    )
    assert up2.response.wrote_state is False
    assert up2.ingest_result is not None
    assert up2.ingest_result.accepted is False
    assert backend.load_state().settings.active_snapshot_id == active_after_day3


# ---------------------------------------------------------------------------
# Regression tests for Re-Review #3 (P0-4, P0-5, P0-6)
# ---------------------------------------------------------------------------


def test_p0_4_russian_word_partial_imports_never_close_queue() -> None:
    backend, assistant = _new_assistant()
    assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p04-1",
        now=_NOW,
    )
    assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-p04-2",
        now=_NOW + timedelta(minutes=1),
    )
    assert len(assistant.get_queue()) == _TWO

    partial_phrases = (
        "Импортировал только одну из двух",
        "Импортировал лишь одну из двух",
        "Импортировал примерно 1 карточку из двух",
        "Импортировал только одну",
        "Импортировал лишь одну",
        "Импортировал только пару",
        "Импортировал не все карточки",
        "Импортировал часть карточек",
    )
    for idx, phrase in enumerate(partial_phrases):
        resp = assistant.handle_message(
            phrase, operation_id=f"op-p04-part-{idx}", now=_NOW + timedelta(minutes=2)
        )
        assert resp.wrote_state is False, phrase
        assert resp.needs_clarification is True, phrase
        assert resp.queue_size == _TWO, phrase
        assert {
            c.current_version.payload.study_form for c in assistant.get_queue()
        } == {"to follow up on", "to wrap up"}, phrase
        assert len(parse_cards(backend.read_csv())) == _TWO, phrase


def test_p0_5_inspect_export_readonly() -> None:
    backend, assistant = _new_assistant()
    assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p05a-1",
        now=_NOW,
    )
    assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-p05a-2",
        now=_NOW + timedelta(minutes=1),
    )
    exports = backend.load_state().exports
    exp1 = next(e for e in exports if len(e.items) == 1)
    exp2 = next(e for e in exports if len(e.items) == _TWO)

    inspect_phrases = (
        f"Покажи содержимое {exp1.export_id}",
        f"Что в {exp2.export_id}?",
        f"Открой список {exp2.export_id}",
        f"Статус {exp1.export_id}",
        f"Проверь {exp2.export_id}",
        f"Импортировал {exp1.export_id}?",
    )
    for phrase in inspect_phrases:
        resp = assistant.handle_message(phrase, now=_NOW + timedelta(minutes=2))
        assert resp.wrote_state is False, phrase
        assert len(assistant.get_queue()) == _TWO, phrase

    inspect_exp2 = assistant.handle_message(
        f"Покажи содержимое {exp2.export_id}", now=_NOW + timedelta(minutes=2)
    )
    assert "to follow up on" in inspect_exp2.message
    assert "to wrap up" in inspect_exp2.message

    # Inspection works safely mid-disambiguation without closing any cards.
    ask = assistant.handle_message("Импортировал", now=_NOW + timedelta(minutes=3))
    assert ask.needs_clarification is True
    mid_inspect = assistant.handle_message(
        f"Покажи содержимое {exp1.export_id}", now=_NOW + timedelta(minutes=3)
    )
    assert mid_inspect.wrote_state is False
    assert "to follow up on" in mid_inspect.message
    assert len(assistant.get_queue()) == _TWO


def test_p0_5_preserve_skips_with_explicit_export_id() -> None:
    backend, assistant = _new_assistant()
    assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p05b-1",
        now=_NOW,
    )
    assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-p05b-2",
        now=_NOW + timedelta(minutes=1),
    )
    exp2 = next(e for e in backend.load_state().exports if len(e.items) == _TWO)

    bad_skip = assistant.handle_message(
        f"Импортировал {exp2.export_id}, кроме missing",
        operation_id="op-p05b-bad",
        now=_NOW + timedelta(minutes=4),
    )
    assert bad_skip.wrote_state is False
    assert bad_skip.needs_clarification is True
    assert len(assistant.get_queue()) == _TWO

    ok_skip = assistant.handle_message(
        f"Импортировал {exp2.export_id}, кроме to wrap up",
        operation_id="op-p05b-ok",
        now=_NOW + timedelta(minutes=5),
    )
    assert ok_skip.wrote_state is True
    assert ok_skip.queue_size == 1
    assert [c.current_version.payload.study_form for c in assistant.get_queue()] == [
        "to wrap up"
    ]
    assert [c.study_form for c in parse_cards(backend.read_csv())] == ["to wrap up"]

    # Also verify "Импортировал всё из exp-..., кроме ..." on a fresh pair.
    backend2, asst2 = _new_assistant(chat_id="chat-p05b-2")
    asst2.add_batch(
        [
            CardDraftRequest(raw_expression="to follow up on"),
            CardDraftRequest(raw_expression="to double-check"),
        ],
        operation_id="op-p05b2-batch",
        now=_NOW,
    )
    exp_both = next(e for e in backend2.load_state().exports if len(e.items) == _TWO)
    res_from = asst2.handle_message(
        f"Импортировал всё из {exp_both.export_id}, кроме to double-check",
        operation_id="op-p05b2-conf",
        now=_NOW + timedelta(minutes=1),
    )
    assert res_from.wrote_state is True
    assert res_from.queue_size == 1
    assert [c.current_version.payload.study_form for c in asst2.get_queue()] == [
        "to double-check"
    ]


def test_p0_6_stale_disambiguation_never_confirms_third_card_from_other_chat() -> None:
    backend = InMemoryDriveBackend()
    chat1 = ReWordAssistant(backend, chat_id="iphone-chat-1", owner=_OWNER)
    chat2 = ReWordAssistant(backend, chat_id="iphone-chat-2", owner=_OWNER)
    chat1.setup(now=_NOW)

    # 1. Chat 1 adds card 1 and card 2, then asks "Импортировал" -> 1 vs 2.
    chat1.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p06-c1",
        now=_NOW,
    )
    chat1.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-p06-c2",
        now=_NOW + timedelta(minutes=1),
    )
    ask = chat1.handle_message("Импортировал", now=_NOW + timedelta(minutes=2))
    assert ask.wrote_state is False
    assert ask.needs_clarification is True
    assert ask.queue_size == _TWO

    # 2. Chat 2 adds card 3 while Chat 1 is about to reply!
    chat2.add_expression(
        CardDraftRequest(raw_expression="to double-check"),
        operation_id="op-p06-c3",
        now=_NOW + timedelta(minutes=3),
    )
    assert len(chat1.get_queue()) == _THREE

    # 3. Chat 1 replies relative "Последнюю" -> MUST NOT confirm all 3!
    stale_resp = chat1.handle_message(
        "Последнюю", operation_id="op-p06-rel-last", now=_NOW + timedelta(minutes=4)
    )
    assert stale_resp.wrote_state is False
    assert stale_resp.needs_clarification is True
    assert len(chat1.get_queue()) == _THREE
    assert {c.current_version.payload.study_form for c in chat1.get_queue()} == {
        "to follow up on",
        "to wrap up",
        "to double-check",
    }

    # 4. Replying explicit "all 2" confirms ONLY the 2 cards, leaving Card 3 queued.
    confirm_two = chat1.handle_message(
        "\u0412\u0441\u0435 2",
        operation_id="op-p06-all2",
        now=_NOW + timedelta(minutes=5),
    )
    assert confirm_two.wrote_state is True
    assert confirm_two.queue_size == 1
    assert [c.current_version.payload.study_form for c in chat1.get_queue()] == [
        "to double-check"
    ]
    assert [c.study_form for c in parse_cards(backend.read_csv())] == [
        "to double-check"
    ]


@pytest.mark.parametrize(
    "relative_reply", ["Последнюю", "новую", "все", "первую", "старую"]
)
def test_p0_6_all_relative_replies_invalidate_when_new_card_arrives(
    relative_reply: str,
) -> None:
    backend = InMemoryDriveBackend()
    chat1 = ReWordAssistant(backend, chat_id="chat-1", owner=_OWNER)
    chat2 = ReWordAssistant(backend, chat_id="chat-2", owner=_OWNER)
    chat1.setup(now=_NOW)

    chat1.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p06m-1",
        now=_NOW,
    )
    chat1.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-p06m-2",
        now=_NOW + timedelta(minutes=1),
    )
    ask = chat1.handle_message("Импортировал", now=_NOW + timedelta(minutes=2))
    assert ask.needs_clarification is True

    chat2.add_expression(
        CardDraftRequest(raw_expression="to double-check"),
        operation_id="op-p06m-3",
        now=_NOW + timedelta(minutes=3),
    )
    resp = chat1.handle_message(
        relative_reply, operation_id="op-p06m-rel", now=_NOW + timedelta(minutes=4)
    )
    assert resp.wrote_state is False
    assert resp.needs_clarification is True
    assert resp.queue_size == _THREE
    assert len(chat1.get_queue()) == _THREE

    # Direct explicit count "all 2" confirms only the 2-card export.
    resp_two = chat1.handle_message(
        "\u0412\u0441\u0435 2",
        operation_id="op-p06m-two",
        now=_NOW + timedelta(minutes=5),
    )
    assert resp_two.wrote_state is True
    assert resp_two.queue_size == 1
    assert [c.current_version.payload.study_form for c in chat1.get_queue()] == [
        "to double-check"
    ]


def test_p0_5_single_export_guards_and_idempotent_confirm() -> None:
    backend, assistant = _new_assistant()
    assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-s2-add1",
        now=_NOW,
    )
    exp1 = backend.load_state().exports[0]
    assert len(assistant.get_queue()) == 1

    non_confirm_phrases = (
        "Я импортировал?",
        "Уже импортировал?",
        "Импортировал ли я карточки",
        "Импортировал 0 из 1",
        "Импортировал ноль из двух",
        "Импортировал ни одной карточки",
        "Импортировал 0",
        f"Сохранил ссылку на {exp1.export_id}",
        f"Скачал {exp1.export_id}",
        f"Открыл {exp1.export_id}",
        f"Скопировал {exp1.export_id}",
        f"Отправил {exp1.export_id}",
        f"Поделился {exp1.export_id}",
        exp1.export_id,
    )
    for phrase in non_confirm_phrases:
        resp = assistant.handle_message(phrase, now=_NOW + timedelta(minutes=1))
        assert resp.wrote_state is False, phrase
        assert len(assistant.get_queue()) == 1, phrase
        assert len(parse_cards(backend.read_csv())) == 1, phrase

    # Explicit confirmation on single-export queue confirms 1, and repeat is a no-op.
    confirmed = assistant.handle_message(
        "Импортировал", operation_id="op-s2-conf", now=_NOW + timedelta(minutes=2)
    )
    assert confirmed.wrote_state is True
    assert confirmed.queue_size == 0
    assert assistant.get_queue() == ()
    assert not backend.read_csv()

    repeat = assistant.handle_message(
        "Импортировал", operation_id="op-s2-repeat", now=_NOW + timedelta(minutes=3)
    )
    assert repeat.wrote_state is False
    assert repeat.queue_size == 0
    assert assistant.get_queue() == ()


def _chat_scope(chat_id: str) -> str:
    return hashlib.sha256(chat_id.encode("utf-8")).hexdigest()[:16]


def test_p0_5_non_confirmation_verbs_rejected_even_while_awaiting_disambiguation() -> (
    None
):
    backend, assistant = _new_assistant()
    scope = _chat_scope(assistant.chat_id)
    assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p05v-1",
        now=_NOW,
    )
    assistant.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-p05v-2",
        now=_NOW + timedelta(minutes=1),
    )
    exports = backend.load_state().exports
    exp1 = next(e for e in exports if len(e.items) == 1)
    exp2 = next(e for e in exports if len(e.items) == _TWO)

    ask = assistant.handle_message("Импортировал", now=_NOW + timedelta(minutes=2))
    assert ask.needs_clarification is True
    assert backend.load_pending_disambiguation(chat_scope=scope) == (
        exp1.export_id,
        exp2.export_id,
    )

    for phrase in (
        f"Сохранил ссылку на {exp2.export_id}",
        f"Скачал {exp1.export_id}",
        f"Открыл {exp2.export_id}",
        f"Скопировал {exp1.export_id}",
        f"Отправил {exp1.export_id}",
        f"Поделился {exp1.export_id}",
    ):
        resp = assistant.handle_message(phrase, now=_NOW + timedelta(minutes=3))
        assert resp.wrote_state is False, phrase
        assert len(assistant.get_queue()) == _TWO, phrase

    # Bare export ID reply while awaiting disambiguation confirms ONLY exp1.
    bare_reply = assistant.handle_message(
        f"выгрузку {exp1.export_id}",
        operation_id="op-p05v-bare",
        now=_NOW + timedelta(minutes=4),
    )
    assert bare_reply.wrote_state is True
    assert bare_reply.queue_size == 1
    assert [c.current_version.payload.study_form for c in assistant.get_queue()] == [
        "to wrap up"
    ]
    assert backend.load_pending_disambiguation(chat_scope=scope) == ()


def test_p0_6_cross_cli_disambiguation_persists_across_fresh_instances() -> None:
    backend = InMemoryDriveBackend()
    scope_cli1 = _chat_scope("cli-1")

    # Instance 1 sets up, adds card 1 and card 2, and asks "Импортировал" -> 1 vs 2.
    cli_inst1 = ReWordAssistant(backend, chat_id="cli-1", owner=_OWNER)
    cli_inst1.setup(now=_NOW)
    cli_inst1.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-cli-c1",
        now=_NOW,
    )
    cli_inst1.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-cli-c2",
        now=_NOW + timedelta(minutes=1),
    )

    # Without prior disambiguation, bare relative replies are a no-op.
    assert (
        ReWordAssistant(backend, chat_id="cli-0", owner=_OWNER)
        .handle_message("Последнюю", now=_NOW + timedelta(minutes=1))
        .wrote_state
        is False
    )

    ask = cli_inst1.handle_message("Импортировал", now=_NOW + timedelta(minutes=2))
    assert ask.wrote_state is False
    assert ask.needs_clarification is True
    assert len(backend.load_pending_disambiguation(chat_scope=scope_cli1)) == _TWO

    # Instance 2 (another chat) adds card 3!
    cli_inst2 = ReWordAssistant(backend, chat_id="cli-2", owner=_OWNER)
    cli_inst2.add_expression(
        CardDraftRequest(raw_expression="to double-check"),
        operation_id="op-cli-c3",
        now=_NOW + timedelta(minutes=3),
    )
    assert len(cli_inst2.get_queue()) == _THREE

    # Instance 3 (brand-new CLI invocation for same chat_id="cli-1"!) replies
    # "Последнюю": MUST NOT confirm all 3! Must refresh pending disambiguation.
    out = io.StringIO()
    err = io.StringIO()
    rc = run_cli(
        ["--chat-id", "cli-1", "--json", "command", "Последнюю"],
        backend=backend,
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert not err.getvalue()
    cli3_data = expect_object(parse_json(out.getvalue()))
    assert cli3_data["wrote_state"] is False
    assert cli3_data["needs_clarification"] is True
    assert cli3_data["queue_size"] == _THREE
    assert len(cli_inst2.get_queue()) == _THREE
    assert len(backend.load_pending_disambiguation(chat_scope=scope_cli1)) == _THREE

    # Instance 4 (fresh ReWordAssistant with same chat_id="cli-1") replies
    # "All 2" -> confirms ONLY the 2 cards, leaving Card 3 safely in the queue.
    cli_inst4 = ReWordAssistant(backend, chat_id="cli-1", owner=_OWNER)
    confirm_two = cli_inst4.handle_message(
        "\u0412\u0441\u0435 2",
        operation_id="op-cli-all2",
        now=_NOW + timedelta(minutes=5),
    )
    assert confirm_two.wrote_state is True
    assert confirm_two.queue_size == 1
    assert [c.current_version.payload.study_form for c in cli_inst4.get_queue()] == [
        "to double-check"
    ]
    assert [c.study_form for c in parse_cards(backend.read_csv())] == [
        "to double-check"
    ]
    assert backend.load_pending_disambiguation(chat_scope=scope_cli1) == ()


def test_p0_3_per_chat_disambiguation_scopes_never_overwrite_each_other() -> None:
    backend = InMemoryDriveBackend()
    chat1 = ReWordAssistant(backend, chat_id="chat-1", owner=_OWNER)
    chat2 = ReWordAssistant(backend, chat_id="chat-2", owner=_OWNER)
    chat1.setup(now=_NOW)

    # 1. Chat 1 adds cards 1 & 2, then writes "Импортировал" -> scope_1=(exp1, exp2).
    chat1.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p03-1",
        now=_NOW,
    )
    chat1.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-p03-2",
        now=_NOW + timedelta(minutes=1),
    )
    exp1_id, exp2_id = (exp.export_id for exp in backend.load_state().exports[:2])

    ask1 = chat1.handle_message("Импортировал", now=_NOW + timedelta(minutes=2))
    assert ask1.wrote_state is False
    assert ask1.needs_clarification is True
    scope1 = _chat_scope("chat-1")
    scope2 = _chat_scope("chat-2")
    assert backend.load_pending_disambiguation(chat_scope=scope1) == (exp1_id, exp2_id)

    # 2. Chat 2 adds card 3 (exp3) AND writes "Импортировал" -> saves scope_2 WITHOUT
    #    overwriting scope_1!
    chat2.add_expression(
        CardDraftRequest(raw_expression="to double-check"),
        operation_id="op-p03-3",
        now=_NOW + timedelta(minutes=3),
    )
    exp3_id = backend.load_state().exports[2].export_id
    ask2 = chat2.handle_message("Импортировал", now=_NOW + timedelta(minutes=4))
    assert ask2.wrote_state is False
    assert ask2.needs_clarification is True
    assert backend.load_pending_disambiguation(chat_scope=scope2) == (
        exp1_id,
        exp2_id,
        exp3_id,
    )
    assert backend.load_pending_disambiguation(chat_scope=scope1) == (exp1_id, exp2_id)

    # 3. Chat 1 (in a fresh CLI process with chat_id="chat-1") replies "Последнюю":
    #    reads scope_1=(exp1, exp2) != current (exp1, exp2, exp3) -> STALE DETECTED!
    out = io.StringIO()
    err = io.StringIO()
    assert (
        run_cli(
            ["--chat-id", "chat-1", "--json", "command", "Последнюю"],
            backend=backend,
            stdout=out,
            stderr=err,
        )
        == 0
    )
    assert not err.getvalue()
    stale_data = expect_object(parse_json(out.getvalue()))
    assert stale_data["wrote_state"] is False
    assert stale_data["needs_clarification"] is True
    assert stale_data["queue_size"] == _THREE
    assert len(chat1.get_queue()) == _THREE

    # 4. Chat 1 confirms "All 2" -> clears scope_1 ONLY, leaving scope_2 intact!
    conf2 = chat1.handle_message(
        "\u0412\u0441\u0435 2",
        operation_id="op-p03-conf2",
        now=_NOW + timedelta(minutes=5),
    )
    assert conf2.wrote_state is True
    assert conf2.queue_size == 1
    assert [c.current_version.payload.study_form for c in chat1.get_queue()] == [
        "to double-check"
    ]
    assert backend.load_pending_disambiguation(chat_scope=scope1) == ()
    assert backend.load_pending_disambiguation(chat_scope=scope2) == (
        exp1_id,
        exp2_id,
        exp3_id,
    )


@pytest.mark.parametrize(
    ("phrase", "expect_clarification"),
    [
        ("Я не уверен, что импортировал", True),
        ("Импортировал 1/2", True),
        ("Я импортировал только to wrap up", True),
        ("Кажется, я импортировал", True),
        ("Если я импортировал", True),
        ("Импортировал всё, но не уверен", True),
        ("Я ещё не импортировал", False),
        ("Я импортировал не всё", True),
        ("Я импортировал?", False),
        ("Импортировал 0 из 1", False),
        ("Импортировал только одну из двух", True),
        ("Переведи «Я импортировал файл»", False),
        ("Сохранил ссылку на exp-1", False),
    ],
)
def test_p0_4_strict_allowlist_parser_never_confirms_ambiguous_or_partial_phrases(
    phrase: str, *, expect_clarification: bool
) -> None:
    # Verify on BOTH a 1-card queue and a 2-card queue.
    backend1, asst1 = _new_assistant(chat_id="p04-single")
    asst1.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p04s-1",
        now=_NOW,
    )
    resp1 = asst1.handle_message(phrase, now=_NOW + timedelta(minutes=1))
    assert resp1.wrote_state is False, phrase
    assert resp1.needs_clarification is expect_clarification, phrase
    assert len(asst1.get_queue()) == 1, phrase
    assert len(parse_cards(backend1.read_csv())) == 1, phrase

    backend2, asst2 = _new_assistant(chat_id="p04-multi")
    asst2.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p04m-1",
        now=_NOW,
    )
    asst2.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-p04m-2",
        now=_NOW + timedelta(minutes=1),
    )
    resp2 = asst2.handle_message(phrase, now=_NOW + timedelta(minutes=2))
    assert resp2.wrote_state is False, phrase
    assert resp2.needs_clarification is expect_clarification, phrase
    assert len(asst2.get_queue()) == _TWO, phrase
    assert len(parse_cards(backend2.read_csv())) == _TWO, phrase


@pytest.mark.parametrize(
    "valid_phrase",
    [
        "Импортировал",
        "Я импортировал",
        "Я уже импортировал",
        "Импортировал всё",
        "Импортировал всю очередь",
        "Импортировал файл",
        "Импортировал CSV",
        "Импортировал карточки",
    ],
)
def test_p0_4_strict_allowlist_confirms_explicit_unambiguous_forms(
    valid_phrase: str,
) -> None:
    backend, asst = _new_assistant(chat_id="p04-allow")
    asst.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p04ok-1",
        now=_NOW,
    )
    resp = asst.handle_message(
        valid_phrase, operation_id="op-p04ok-conf", now=_NOW + timedelta(minutes=1)
    )
    assert resp.wrote_state is True, valid_phrase
    assert resp.queue_size == 0, valid_phrase
    assert asst.get_queue() == (), valid_phrase
    assert not backend.read_csv(), valid_phrase


def test_p0_3_confirm_with_skips_keeps_exclusions_across_disambiguation_reply() -> None:
    backend, asst = _new_assistant(chat_id="skip-disambig")
    asst.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-skd-1",
        now=_NOW,
    )
    asst.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-skd-2",
        now=_NOW + timedelta(minutes=1),
    )

    ask = asst.handle_message(
        "Импортировал всё, кроме to wrap up", now=_NOW + timedelta(minutes=2)
    )
    assert ask.wrote_state is False
    assert ask.needs_clarification is True
    assert len(asst.get_queue()) == _TWO

    # Even in a fresh CLI process for the same chat, "Последнюю" MUST preserve
    # "кроме to wrap up" and leave "to wrap up" in queue & CSV!
    out = io.StringIO()
    err = io.StringIO()
    assert (
        run_cli(
            ["--chat-id", "skip-disambig", "--json", "command", "Последнюю"],
            backend=backend,
            stdout=out,
            stderr=err,
        )
        == 0
    )
    assert not err.getvalue()
    data = expect_object(parse_json(out.getvalue()))
    assert data["wrote_state"] is True
    assert data["queue_size"] == 1
    assert [c.current_version.payload.study_form for c in asst.get_queue()] == [
        "to wrap up"
    ]
    assert [c.study_form for c in parse_cards(backend.read_csv())] == ["to wrap up"]


def test_p0_4_repeating_confirm_first_never_confirms_next_export() -> None:
    # Case A: 2-export queue -> repeating "Импортировал первую" MUST NOT confirm exp2.
    backend2, asst2 = _new_assistant(chat_id="repeat-first-2")
    asst2.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-rf2-1",
        now=_NOW,
    )
    asst2.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-rf2-2",
        now=_NOW + timedelta(minutes=1),
    )

    first_confirm = asst2.handle_message(
        "Импортировал первую", now=_NOW + timedelta(minutes=2)
    )
    assert first_confirm.wrote_state is True
    assert first_confirm.queue_size == 1
    assert [c.current_version.payload.study_form for c in asst2.get_queue()] == [
        "to wrap up"
    ]

    for repeated in ("Импортировал первую", "Импортировал предыдущую 1"):
        rep = asst2.handle_message(repeated, now=_NOW + timedelta(minutes=3))
        assert rep.wrote_state is False, repeated
        assert rep.needs_clarification is True, repeated
        assert [c.current_version.payload.study_form for c in asst2.get_queue()] == [
            "to wrap up"
        ]
        assert [c.study_form for c in parse_cards(backend2.read_csv())] == [
            "to wrap up"
        ]

    # Case B: 3-export queue -> repeating "Импортировал первую" MUST NOT confirm exp2!
    backend3, asst3 = _new_assistant(chat_id="repeat-first-3")
    for idx, expr in enumerate(("to follow up on", "to wrap up", "to double-check")):
        asst3.add_expression(
            CardDraftRequest(raw_expression=expr),
            operation_id=f"op-rf3-{idx}",
            now=_NOW + timedelta(minutes=idx),
        )
    conf3_1 = asst3.handle_message(
        "Импортировал первую", now=_NOW + timedelta(minutes=4)
    )
    assert conf3_1.wrote_state is True
    assert conf3_1.queue_size == _TWO

    for minute_offset in (5, 6):
        rep3 = asst3.handle_message(
            "Импортировал первую", now=_NOW + timedelta(minutes=minute_offset)
        )
        assert rep3.wrote_state is False
        assert rep3.needs_clarification is True
        assert len(asst3.get_queue()) == _TWO
        assert len(parse_cards(backend3.read_csv())) == _TWO

    # Case C: Fresh Session 2 batch after emptying queue works normally!
    asst2.handle_message("Импортировал", now=_NOW + timedelta(minutes=10))
    assert asst2.get_queue() == ()
    asst2.add_expression(
        CardDraftRequest(raw_expression="to double-check"),
        operation_id="op-rf2-s2-1",
        now=_NOW + timedelta(minutes=11),
    )
    asst2.add_expression(
        CardDraftRequest(raw_expression="to call off"),
        operation_id="op-rf2-s2-2",
        now=_NOW + timedelta(minutes=12),
    )
    s2_first = asst2.handle_message(
        "Импортировал первую", now=_NOW + timedelta(minutes=13)
    )
    assert s2_first.wrote_state is True
    assert s2_first.queue_size == 1
    assert [c.current_version.payload.study_form for c in asst2.get_queue()] == [
        "to call off"
    ]


def test_p1_1_two_chat_skip_exclusion_preserved_after_other_chat_confirms_first() -> (
    None
):
    for final_reply_mode in ("export_id", "confirm_all"):
        backend = InMemoryDriveBackend()
        chat_a = ReWordAssistant(backend, chat_id="chat-a", owner=_OWNER)
        chat_b = ReWordAssistant(backend, chat_id="chat-b", owner=_OWNER)
        chat_a.setup(now=_NOW)

        chat_a.add_expression(
            CardDraftRequest(raw_expression="to follow up on"),
            operation_id="op-p11-1",
            now=_NOW,
        )
        chat_a.add_expression(
            CardDraftRequest(raw_expression="to wrap up"),
            operation_id="op-p11-2",
            now=_NOW + timedelta(minutes=1),
        )
        exp2_id = backend.load_state().exports[1].export_id

        # Chat A asks with exclusion "кроме to wrap up".
        ask_a = chat_a.handle_message(
            "Импортировал всё, кроме to wrap up", now=_NOW + timedelta(minutes=2)
        )
        assert ask_a.wrote_state is False
        assert ask_a.needs_clarification is True

        # Chat B confirms the first export ("to follow up on").
        conf_b = chat_b.handle_message(
            "Импортировал первую", now=_NOW + timedelta(minutes=3)
        )
        assert conf_b.wrote_state is True
        assert [c.current_version.payload.study_form for c in chat_b.get_queue()] == [
            "to wrap up"
        ]

        # Chat A replies "Последнюю" -> stale refresh leaves 1 export (exp2),
        # and MUST keep "to wrap up" exclusion intact!
        stale_a = chat_a.handle_message("Последнюю", now=_NOW + timedelta(minutes=4))
        assert stale_a.wrote_state is False
        assert stale_a.needs_clarification is True
        assert exp2_id in stale_a.message

        # Chat A confirms the proposed export ID (or writes "Импортировал") ->
        # "to wrap up" MUST stay in queue & CSV!
        reply = exp2_id if final_reply_mode == "export_id" else "Импортировал"
        chat_a.handle_message(reply, now=_NOW + timedelta(minutes=5))
        assert [c.current_version.payload.study_form for c in chat_a.get_queue()] == [
            "to wrap up"
        ], final_reply_mode
        assert [c.study_form for c in parse_cards(backend.read_csv())] == [
            "to wrap up"
        ], final_reply_mode


def test_p1_2_confirm_previous_selects_second_of_three_not_first() -> None:
    # 3 exports of sizes 1, 2, 3 -> "Импортировал предыдущую" confirms exp2 (2 cards),
    # leaving ONLY 1 card ("to double-check")!
    backend_prev, asst_prev = _new_assistant(chat_id="prev-of-3")
    for idx, expr in enumerate(("to follow up on", "to wrap up", "to double-check")):
        asst_prev.add_expression(
            CardDraftRequest(raw_expression=expr),
            operation_id=f"op-p3-{idx}",
            now=_NOW + timedelta(minutes=idx),
        )
    resp_prev = asst_prev.handle_message(
        "Импортировал предыдущую", now=_NOW + timedelta(minutes=4)
    )
    assert resp_prev.wrote_state is True
    assert resp_prev.queue_size == 1
    assert [c.current_version.payload.study_form for c in asst_prev.get_queue()] == [
        "to double-check"
    ]
    assert [c.study_form for c in parse_cards(backend_prev.read_csv())] == [
        "to double-check"
    ]

    # Repeating "Импортировал предыдущую" MUST NOT confirm the remaining card!
    rep_prev = asst_prev.handle_message(
        "Импортировал предыдущую", now=_NOW + timedelta(minutes=5)
    )
    assert rep_prev.wrote_state is False
    assert rep_prev.needs_clarification is True
    assert [c.current_version.payload.study_form for c in asst_prev.get_queue()] == [
        "to double-check"
    ]

    # Contrast: "Импортировал первую" on 3 exports [1, 2, 3] confirms exp1 (1 card),
    # leaving 2 cards ("to wrap up", "to double-check")!
    _, asst_first = _new_assistant(chat_id="first-of-3")
    for idx, expr in enumerate(("to follow up on", "to wrap up", "to double-check")):
        asst_first.add_expression(
            CardDraftRequest(raw_expression=expr),
            operation_id=f"op-f3-{idx}",
            now=_NOW + timedelta(minutes=idx),
        )
    resp_first = asst_first.handle_message(
        "Импортировал первую", now=_NOW + timedelta(minutes=4)
    )
    assert resp_first.wrote_state is True
    assert resp_first.queue_size == _TWO
    assert {c.current_version.payload.study_form for c in asst_first.get_queue()} == {
        "to wrap up",
        "to double-check",
    }


def test_p1_repeat_confirm_all_preserves_pending_skip_exclusion() -> None:
    backend, asst = _new_assistant(chat_id="repeat-skip-all")
    asst.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-rsa-1",
        now=_NOW,
    )
    asst.add_expression(
        CardDraftRequest(raw_expression="to double-check"),
        operation_id="op-rsa-2",
        now=_NOW + timedelta(minutes=1),
    )

    ask1 = asst.handle_message(
        "Импортировал всё, кроме to double-check", now=_NOW + timedelta(minutes=2)
    )
    assert ask1.wrote_state is False
    assert ask1.needs_clarification is True

    # User writes "Импортировал" again -> MUST keep pending exclusion!
    ask2 = asst.handle_message("Импортировал", now=_NOW + timedelta(minutes=3))
    assert ask2.wrote_state is False
    assert ask2.needs_clarification is True

    # User replies "Последнюю" -> MUST leave "to double-check" in queue & CSV!
    conf = asst.handle_message(
        "Последнюю", operation_id="op-rsa-conf", now=_NOW + timedelta(minutes=4)
    )
    assert conf.wrote_state is True
    assert conf.queue_size == 1
    assert [c.current_version.payload.study_form for c in asst.get_queue()] == [
        "to double-check"
    ]
    assert [c.study_form for c in parse_cards(backend.read_csv())] == [
        "to double-check"
    ]


def test_p1_unknown_skip_on_stale_disambiguation_never_clears_queue() -> None:
    backend = InMemoryDriveBackend()
    chat1 = ReWordAssistant(backend, chat_id="stale-unk-1", owner=_OWNER)
    chat2 = ReWordAssistant(backend, chat_id="stale-unk-2", owner=_OWNER)
    chat1.setup(now=_NOW)

    chat1.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-su-1",
        now=_NOW,
    )
    chat1.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-su-2",
        now=_NOW + timedelta(minutes=1),
    )
    ask = chat1.handle_message("Импортировал", now=_NOW + timedelta(minutes=2))
    assert ask.wrote_state is False
    assert ask.needs_clarification is True

    # Chat 2 adds a 3rd card -> Chat 1's pending disambiguation is now stale.
    chat2.add_expression(
        CardDraftRequest(raw_expression="to double-check"),
        operation_id="op-su-3",
        now=_NOW + timedelta(minutes=3),
    )

    # Chat 1 sends "Импортировал последнюю, кроме to call off" (unknown card!).
    unknown_resp = chat1.handle_message(
        "Импортировал последнюю, кроме to call off", now=_NOW + timedelta(minutes=4)
    )
    assert unknown_resp.wrote_state is False
    assert unknown_resp.needs_clarification is True
    assert len(chat1.get_queue()) == _THREE

    # Follow-up "Последнюю" MUST NOT clear the queue!
    followup = chat1.handle_message("Последнюю", now=_NOW + timedelta(minutes=5))
    assert followup.wrote_state is False
    assert followup.needs_clarification is True
    assert len(chat1.get_queue()) == _THREE
    assert len(parse_cards(backend.read_csv())) == _THREE
