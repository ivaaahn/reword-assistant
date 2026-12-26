from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest

from reword_assistant.linguistics import sanitize_encounter_context
from reword_assistant.models import (
    CardPayload,
    Confidence,
    DailyGoalRecord,
    IgnoredSense,
    Priority,
    ReviewDecisionStatus,
    ReviewFinding,
    ReWordCard,
    Severity,
    SnapshotRecord,
    SpeechObservation,
    StudyEvent,
)
from reword_assistant.review_analytics import (
    DEFAULT_REVIEW_PAGE_SIZE,
    MAX_REVIEW_PAGE_SIZE,
    MIN_REVIEW_PAGE_SIZE,
    WORK_CALL_CORE_VOCABULARY,
    ReviewFilter,
    analyze_active_speech,
    build_recommendations,
    compute_activity_report,
    compute_card_version_ref,
    compute_oxford_coverage,
    decide_review_finding,
    paginate_review_findings,
    reconcile_review_decisions_with_snapshot,
    run_deep_review,
    select_review_scope,
)
from reword_assistant.text_matching import (
    deduplicate_reword_cards,
    ru_stem,
    ru_tokens,
    tokens_match,
)

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
_EXPECTED_VERSION_HEX_LEN = 16
_HEX_BASE = 16
_EXPECTED_PAGE_SIZE = 5
_EXPECTED_TOTAL_MATCHING = 10
_EXPECTED_TOTAL_WITH_REJECTED = 11
_EXPECTED_TOTAL_EVENTS = 2
_MIN_UNVERIFIED_LIMITATIONS = 3
_EXPECTED_OXFORD_TOTAL = 2
_MIN_WORK_CALL_VOCAB = 5

_BASE_PAYLOAD = CardPayload(
    study_form="to double-check",
    ipa="[tu \u02c8d\u028cb\u0259l t\u0283\u025bk]",
    translation_ru="перепроверить, ещё раз проверить",
    example1_en="Let me double-check the address.",
    example1_ru="Дай мне ещё раз проверить адрес.",
    example2_en="Always double-check the schedule before the team call.",
    example2_ru="Всегда перепроверяй расписание перед созвоном команды.",
)


def _make_card(  # ruff: ignore[too-many-parameters]
    reword_id: str,
    payload: CardPayload = _BASE_PAYLOAD,
    *,
    categories: frozenset[str] = frozenset({"GPT"}),
    scope_flags: tuple[bool, bool, bool] = (False, True, True),
    activity: tuple[int, datetime | None] = (2, None),
    raw_flags: tuple[tuple[str, str], ...] = (),
) -> ReWordCard:
    is_custom, is_gpt, has_history = scope_flags
    event_count, last_event_at = activity
    return ReWordCard(
        reword_id=reword_id,
        payload=payload,
        categories=categories,
        is_custom=is_custom,
        is_gpt=is_gpt,
        has_history=has_history,
        event_count=event_count,
        last_event_at=last_event_at,
        raw_flags=raw_flags,
    )


def _make_snapshot(
    cards: tuple[ReWordCard, ...],
    *,
    snapshot_id: str = "snap-1",
    events: tuple[StudyEvent, ...] = (),
    daily_goals: tuple[DailyGoalRecord, ...] = (),
    verified_flag_semantics: frozenset[str] = frozenset(),
) -> SnapshotRecord:
    return SnapshotRecord(
        snapshot_id=snapshot_id,
        file_id=f"file-{snapshot_id}",
        filename=f"{snapshot_id}.sqlite",
        captured_at=NOW,
        sha256="a" * 64,
        cards=cards,
        events=events,
        daily_goals=daily_goals,
        chronology_known=True,
        verified_flag_semantics=verified_flag_semantics,
    )


# ---------------------------------------------------------------------------
# Issue 16 — Deep Review
# ---------------------------------------------------------------------------


def test_compute_card_version_ref_deterministic_and_sensitive_to_every_field() -> None:
    base = _make_card("c-1")
    ref1 = compute_card_version_ref(base)
    ref2 = compute_card_version_ref(_make_card("c-1"))
    assert ref1 == ref2
    assert len(ref1) == _EXPECTED_VERSION_HEX_LEN
    assert int(ref1, _HEX_BASE) >= 0

    variants = (
        replace(_BASE_PAYLOAD, study_form="to double-check something"),
        replace(_BASE_PAYLOAD, ipa="[tu \u02c8d\u028cb\u0259l t\u0283ek]"),
        replace(_BASE_PAYLOAD, translation_ru="перепроверить"),
        replace(_BASE_PAYLOAD, example1_en="Let me double-check this address."),
        replace(_BASE_PAYLOAD, example1_ru="Дай мне перепроверить этот адрес."),
        replace(
            _BASE_PAYLOAD, example2_en="Please double-check the report before noon."
        ),
        replace(_BASE_PAYLOAD, example2_ru="Пожалуйста, перепроверь отчёт до полудня."),
    )
    for variant in variants:
        assert compute_card_version_ref(_make_card("c-1", variant)) != ref1


def test_select_review_scope_deduplicates_and_excludes_unstudied_builtin() -> None:
    multi_cat_card = _make_card(
        "c-multi",
        categories=frozenset({"Свои слова", "GPT", "Oxford B1"}),
        scope_flags=(True, True, True),
    )
    custom_only = _make_card(
        "c-custom",
        categories=frozenset({"Свои слова"}),
        scope_flags=(True, False, False),
    )
    gpt_only = _make_card(
        "c-gpt", categories=frozenset({"GPT"}), scope_flags=(False, True, False)
    )
    history_only = _make_card(
        "c-hist", categories=frozenset({"Oxford B1"}), scope_flags=(False, False, True)
    )
    builtin_unstudied = _make_card(
        "c-builtin",
        replace(_BASE_PAYLOAD, study_form="perspicacious", ipa=""),
        categories=frozenset({"Oxford C1"}),
        scope_flags=(False, False, False),
        activity=(0, None),
    )
    snapshot = _make_snapshot((
        multi_cat_card,
        multi_cat_card,
        custom_only,
        gpt_only,
        history_only,
        builtin_unstudied,
    ))

    scope = select_review_scope(snapshot)
    assert [card.reword_id for card in scope] == [
        "c-multi",
        "c-custom",
        "c-gpt",
        "c-hist",
    ]
    assert run_deep_review(_make_snapshot((builtin_unstudied,)), now=NOW) == ()


def _build_critical_and_high_cards() -> tuple[ReWordCard, ...]:
    return (
        _make_card("c-clean"),
        _make_card(
            "c-tense",
            CardPayload(
                study_form="It takes me\u2026",
                ipa="[\u026at te\u026aks mi]",
                translation_ru="\u0423 меня это заняло\u2026",
                example1_en="It takes me ten minutes to walk here.",
                example1_ru="Дорога сюда занимает \u0443 меня десять минут.",
                example2_en="It takes me an hour to prepare the weekly report.",
                example2_ru=(
                    "\u0423 меня уходит час на подготовку еженедельного отчёта."
                ),
            ),
        ),
        _make_card(
            "c-ipa-brackets",
            CardPayload(
                study_form="to clarify",
                ipa="tu \u02c8kl\u00e6r\u0259fa\u026a",
                translation_ru="прояснить",
                example1_en="Let me clarify that point.",
                example1_ru="Позволь мне прояснить этот момент.",
                example2_en="We need to clarify the requirements before Friday.",
                example2_ru="Нам нужно прояснить требования до пятницы.",
            ),
        ),
        _make_card(
            "c-ipa-tense",
            CardPayload(
                study_form="I wish I could\u2026",
                ipa="[a\u026a w\u026a\u0283 a\u026a k\u028ad] Past Simple",
                translation_ru="Жаль, что \u044f не могу\u2026",
                example1_en="I wish I could speak more fluently.",
                example1_ru="Жаль, что \u044f не говорю свободнее.",
                example2_en="I wish I could join the early call tomorrow.",
                example2_ru="Жаль, что \u044f не смогу прийти на ранний созвон.",
            ),
        ),
        _make_card(
            "c-typo",
            CardPayload(
                study_form="as the name suggest",
                ipa="[\u00e6z \u00f0\u0259 ne\u026am s\u0259\u02c8d\u0292\u025bst]",
                translation_ru="как следует из названия",
                example1_en="As the name suggests, this tool is simple.",
                example1_ru="Как следует из названия, этот инструмент прост.",
                example2_en="As the name suggests, the backup runs automatically.",
                example2_ru="Как следует из названия, бэкап создаётся сам.",
            ),
        ),
        _make_card(
            "c-gov",
            CardPayload(
                study_form="to struggle something",
                ipa=(
                    "[tu \u02c8str\u028c\u0261\u0259l \u02c8s\u028cm\u03b8\u026a\u014b]"
                ),
                translation_ru="испытывать трудности \u0441 чем-то",
                example1_en="Many learners struggle with fast speech.",
                example1_ru="Многим трудно понимать быструю речь.",
                example2_en="I still struggle with phrasal verbs during calls.",
                example2_ru="Мне сложно даются фразовые глаголы на созвонах.",
            ),
        ),
        _make_card(
            "c-missing",
            CardPayload(
                study_form="to align on",
                ipa="",
                translation_ru="согласовать",
                example1_en="",
                example1_ru="",
                example2_en="Let's align on the release timeline tomorrow.",
                example2_ru="Давайте согласуем сроки релиза завтра.",
            ),
        ),
        _make_card(
            "c-mixed",
            CardPayload(
                study_form="to work out",
                ipa="[tu w\u025crk a\u028at]",
                translation_ru="тренироваться; разобраться; сложиться",
                example1_en="I work out three times a week.",
                example1_ru="Я тренируюсь три раза в неделю.",
                example2_en="Let's work out the details during the morning call.",
                example2_ru="Давай разберёмся \u0441 деталями на созвоне.",
            ),
        ),
        _make_card(
            "c-weak-ex",
            CardPayload(
                study_form="to escalate",
                ipa="[tu \u02c8\u025bsk\u0259le\u026at]",
                translation_ru="эскалировать, передать выше",
                example1_en="Too short",
                example1_ru="Коротко.",
                example2_en="The weather looks sunny outside today.",
                example2_ru="Сегодня на улице солнечно.",
            ),
        ),
        _make_card(
            "c-dup-1",
            CardPayload(
                study_form="color",
                ipa="[\u02c8k\u028cl\u0259r]",
                translation_ru="цвет, оттенок",
                example1_en="What color do you prefer?",
                example1_ru="Какой цвет ты предпочитаешь?",
                example2_en="The neutral color makes the screen easier to read.",
                example2_ru="Нейтральный цвет облегчает чтение \u0441 экрана.",
            ),
            activity=(5, None),
        ),
        _make_card(
            "c-dup-2",
            CardPayload(
                study_form="colour",
                ipa="[\u02c8k\u028cl\u0259r]",
                translation_ru="цвет",
                example1_en="Pick a bright colour for the chart.",
                example1_ru="Выбери яркий цвет для графика.",
                example2_en="The new colour scheme looks clean on mobile.",
                example2_ru="Новая цветовая схема аккуратно выглядит.",
            ),
            activity=(1, None),
        ),
    )


def _build_medium_and_low_cards() -> tuple[ReWordCard, ...]:
    return (
        _make_card(
            "c-archaic",
            CardPayload(
                study_form="forsooth",
                ipa="[f\u0254r\u02c8su\u03b8]",
                translation_ru="воистину, право же",
                example1_en="Forsooth, that was a strange reply.",
                example1_ru="Воистину, это был странный ответ.",
                example2_en="Forsooth, nobody talks like that in a modern office.",
                example2_ru="Право же, в современном офисе так не говорят.",
            ),
        ),
        _make_card(
            "c-p4",
            CardPayload(
                study_form="gaudy",
                ipa="[\u02c8\u0261\u0254di]",
                translation_ru="безвкусно яркий, кричащий",
                example1_en="The neon sign looked a bit gaudy.",
                example1_ru="Неоновая вывеска выглядела немного безвкусно.",
                example2_en="They replaced the gaudy lobby decor before the event.",
                example2_ru="Перед встречей в лобби заменили кричащий декор.",
            ),
        ),
        _make_card(
            "c-excess",
            CardPayload(
                study_form="to postpone",
                ipa="[tu po\u028ast\u02c8po\u028an]",
                translation_ru="отложить, перенести, отсрочить, придержать",
                example1_en="We had to postpone the meeting.",
                example1_ru="Нам пришлось перенести встречу.",
                example2_en="Let's postpone the trip until the weather improves.",
                example2_ru="Давай отложим поездку, пока погода не улучшится.",
            ),
        ),
        _make_card(
            "c-short-ex2",
            CardPayload(
                study_form="a drawback",
                ipa="[\u0259 \u02c8dr\u0254\u02ccb\u00e6k]",
                translation_ru="недостаток, минус",
                example1_en="The only drawback is the price.",
                example1_ru="Единственный недостаток \u2014 цена.",
                example2_en="That drawback matters here.",
                example2_ru="Этот недостаток здесь важен.",
            ),
        ),
    )


def test_run_deep_review_detects_all_four_severities() -> None:
    snapshot = _make_snapshot(
        _build_critical_and_high_cards() + _build_medium_and_low_cards()
    )
    findings = run_deep_review(snapshot, now=NOW)
    assert all(isinstance(f, ReviewFinding) for f in findings)
    assert all(f.card_ref != "c-clean" for f in findings)

    by_card: dict[str, list[ReviewFinding]] = {}
    for finding in findings:
        by_card.setdefault(finding.card_ref, []).append(finding)

    assert any(
        f.severity is Severity.CRITICAL
        and f.field_name == "translation_ru"
        and "уходит" in f.suggested_text.lower()
        for f in by_card["c-tense"]
    )
    assert any(
        f.severity is Severity.CRITICAL and f.field_name == "ipa"
        for f in by_card["c-ipa-brackets"]
    )
    assert any(
        f.severity is Severity.CRITICAL
        and f.field_name == "ipa"
        and "past simple" not in f.suggested_text.lower()
        for f in by_card["c-ipa-tense"]
    )
    assert any(
        f.severity is Severity.CRITICAL
        and f.field_name == "study_form"
        and f.suggested_text == "as the name suggests"
        for f in by_card["c-typo"]
    )
    assert any(
        f.severity is Severity.CRITICAL
        and f.field_name == "study_form"
        and f.suggested_text == "to struggle with something"
        for f in by_card["c-gov"]
    )
    assert any(
        f.severity is Severity.HIGH and f.field_name == "ipa"
        for f in by_card["c-missing"]
    )
    assert any(
        f.severity is Severity.HIGH and f.field_name == "example1_en"
        for f in by_card["c-missing"]
    )
    assert any(
        f.severity is Severity.HIGH and f.field_name == "translation_ru"
        for f in by_card["c-mixed"]
    )
    assert any(
        f.severity is Severity.HIGH and f.field_name == "example1_en"
        for f in by_card["c-weak-ex"]
    )
    assert any(
        f.severity is Severity.HIGH and f.field_name == "example2_en"
        for f in by_card["c-weak-ex"]
    )
    assert any(
        f.severity is Severity.HIGH and f.category == "duplicate"
        for f in by_card["c-dup-2"]
    )
    assert any(
        f.severity is Severity.MEDIUM and f.study_priority is Priority.P4
        for f in by_card["c-archaic"]
    )
    assert any(
        f.severity is Severity.MEDIUM and f.study_priority is Priority.P4
        for f in by_card["c-p4"]
    )
    assert any(
        f.severity is Severity.MEDIUM and f.field_name == "translation_ru"
        for f in by_card["c-excess"]
    )
    assert any(
        f.severity is Severity.LOW and f.field_name == "example2_en"
        for f in by_card["c-short-ex2"]
    )

    assert {f.severity for f in findings} == {
        Severity.CRITICAL,
        Severity.HIGH,
        Severity.MEDIUM,
        Severity.LOW,
    }


def test_run_deep_review_separates_severity_confidence_and_study_priority() -> None:
    p1_with_critical_error = _make_card(
        "c-p1-err",
        replace(
            _BASE_PAYLOAD,
            study_form="to struggle something",
            ipa="[tu \u02c8str\u028c\u0261\u0259l]",
            translation_ru="испытывать трудности",
        ),
    )
    p4_low_util = _make_card(
        "c-p4-ok",
        CardPayload(
            study_form="perspicacious",
            ipa="[\u02ccp\u025crsp\u0259\u02c8ke\u026a\u0283\u0259s]",
            translation_ru="проницательный",
            example1_en="She made a perspicacious remark.",
            example1_ru="Она сделала проницательное замечание.",
            example2_en="His perspicacious analysis spotted the hidden risk early.",
            example2_ru=(
                "\u0415\u0433\u043e проницательный анализ помог вовремя заметить риск."
            ),
        ),
    )
    findings = run_deep_review(
        _make_snapshot((p1_with_critical_error, p4_low_util)), now=NOW
    )

    p1_finding = next(f for f in findings if f.card_ref == "c-p1-err")
    p4_finding = next(f for f in findings if f.card_ref == "c-p4-ok")

    assert p1_finding.severity is Severity.CRITICAL
    assert p1_finding.confidence is Confidence.HIGH
    assert p1_finding.study_priority in {Priority.P1, Priority.P2}

    assert p4_finding.severity is Severity.MEDIUM
    assert p4_finding.study_priority is Priority.P4


def test_paginate_review_findings_paging_and_filters() -> None:
    assert DEFAULT_REVIEW_PAGE_SIZE == _EXPECTED_PAGE_SIZE
    assert MIN_REVIEW_PAGE_SIZE == _EXPECTED_PAGE_SIZE
    assert MAX_REVIEW_PAGE_SIZE == _EXPECTED_TOTAL_MATCHING

    high_cutoff = 6
    applied_idx = 10
    rejected_idx = 11
    findings = tuple(
        ReviewFinding(
            finding_id=f"f-{idx}",
            card_ref=f"c-{idx}",
            card_version_ref=f"v-{idx}",
            field_name="example1_en" if idx % 2 == 0 else "ipa",
            original_text="old",
            suggested_text="new",
            reason="reason",
            severity=Severity.HIGH if idx < high_cutoff else Severity.LOW,
            confidence=Confidence.HIGH,
            study_priority=Priority.P1 if idx % 3 == 0 else Priority.P3,
            category="weak_example" if idx % 2 == 0 else "missing_ipa",
            decision=(
                ReviewDecisionStatus.REJECTED
                if idx == rejected_idx
                else (
                    ReviewDecisionStatus.APPLIED
                    if idx == applied_idx
                    else ReviewDecisionStatus.OPEN
                )
            ),
            manual_edit_text="new",
            created_at=NOW,
        )
        for idx in range(12)
    )

    with pytest.raises(ValueError, match="page_size"):
        paginate_review_findings(findings, page_size=4)
    with pytest.raises(ValueError, match="page_size"):
        paginate_review_findings(findings, page_size=11)
    with pytest.raises(ValueError, match="offset"):
        paginate_review_findings(findings, offset=-1)

    page1 = paginate_review_findings(findings, offset=0, page_size=5)
    assert page1.total_matching == _EXPECTED_TOTAL_MATCHING
    assert len(page1.items) == _EXPECTED_PAGE_SIZE
    assert page1.remaining == _EXPECTED_PAGE_SIZE

    page2 = paginate_review_findings(findings, offset=5, page_size=5)
    assert page2.total_matching == _EXPECTED_TOTAL_MATCHING
    assert len(page2.items) == _EXPECTED_PAGE_SIZE
    assert page2.remaining == 0

    with_rejected = paginate_review_findings(
        findings, offset=0, page_size=10, filters=ReviewFilter(include_rejected=True)
    )
    assert with_rejected.total_matching == _EXPECTED_TOTAL_WITH_REJECTED
    assert with_rejected.remaining == 1

    filtered = paginate_review_findings(
        findings,
        filters=ReviewFilter(
            severity=Severity.HIGH,
            category="weak_example",
            study_priority=Priority.P1,
            field_name="example1_en",
        ),
    )
    assert [f.finding_id for f in filtered.items] == ["f-0"]
    assert filtered.total_matching == 1
    assert filtered.remaining == 0


# ---------------------------------------------------------------------------
# Issue 17 / T22 — Review Decisions
# ---------------------------------------------------------------------------


def test_approve_review_finding_returns_manual_instruction() -> None:
    card = _make_card(
        "c-gov", replace(_BASE_PAYLOAD, study_form="to struggle something")
    )
    findings = run_deep_review(_make_snapshot((card,)), now=NOW)
    target = next(f for f in findings if f.field_name == "study_form")

    result = decide_review_finding(
        findings, target.finding_id, decision=ReviewDecisionStatus.APPROVED
    )
    assert result.finding.decision is ReviewDecisionStatus.APPROVED
    assert result.applied_in_reword is False
    assert result.manual_edit_instruction is not None
    assert "c-gov" in result.manual_edit_instruction
    assert "study_form" in result.manual_edit_instruction
    assert target.manual_edit_text in result.manual_edit_instruction
    assert any(
        f.finding_id == target.finding_id
        and f.decision is ReviewDecisionStatus.APPROVED
        for f in result.updated_findings
    )


def test_reject_and_reset_review_finding_visibility() -> None:
    card = _make_card(
        "c-mixed",
        replace(
            _BASE_PAYLOAD,
            study_form="to work out",
            ipa="",
            translation_ru="тренироваться; разобраться; сложиться",
        ),
    )
    snapshot = _make_snapshot((card,))
    findings = run_deep_review(snapshot, now=NOW)
    ipa_finding = next(f for f in findings if f.field_name == "ipa")

    rejected = decide_review_finding(
        findings, ipa_finding.finding_id, decision=ReviewDecisionStatus.REJECTED
    )
    assert rejected.manual_edit_instruction is None
    assert rejected.applied_in_reword is False

    visible = paginate_review_findings(rejected.updated_findings)
    assert all(f.finding_id != ipa_finding.finding_id for f in visible.items)

    rerun = run_deep_review(
        snapshot, existing_findings=rejected.updated_findings, now=NOW
    )
    rerun_ipa = next(f for f in rerun if f.finding_id == ipa_finding.finding_id)
    assert rerun_ipa.decision is ReviewDecisionStatus.REJECTED
    assert all(
        f.finding_id != ipa_finding.finding_id
        for f in paginate_review_findings(rerun).items
    )

    reset = decide_review_finding(
        rerun, ipa_finding.finding_id, decision=ReviewDecisionStatus.OPEN
    )
    assert reset.finding.decision is ReviewDecisionStatus.OPEN
    assert any(
        f.finding_id == ipa_finding.finding_id
        for f in paginate_review_findings(reset.updated_findings).items
    )


def test_reconcile_review_decisions_with_snapshot_and_version_change() -> None:
    v1_card = _make_card(
        "c-edit",
        replace(
            _BASE_PAYLOAD,
            study_form="to struggle something",
            ipa="[tu \u02c8str\u028c\u0261\u0259l]",
            example2_en="Too short",
        ),
    )
    snap_v1 = _make_snapshot((v1_card,), snapshot_id="snap-v1")
    findings_v1 = run_deep_review(snap_v1, now=NOW)

    study_form_finding = next(f for f in findings_v1 if f.field_name == "study_form")
    ex2_finding = next(f for f in findings_v1 if f.field_name == "example2_en")

    step1 = decide_review_finding(
        findings_v1,
        study_form_finding.finding_id,
        decision=ReviewDecisionStatus.APPROVED,
    )
    step2 = decide_review_finding(
        step1.updated_findings,
        ex2_finding.finding_id,
        decision=ReviewDecisionStatus.REJECTED,
    )

    still_pending = reconcile_review_decisions_with_snapshot(
        step2.updated_findings, snap_v1
    )
    assert (
        next(
            f for f in still_pending if f.finding_id == study_form_finding.finding_id
        ).decision
        is ReviewDecisionStatus.APPROVED
    )

    v2_card = _make_card(
        "c-edit",
        replace(
            _BASE_PAYLOAD,
            study_form="to struggle with something",
            ipa="[tu \u02c8str\u028c\u0261\u0259l]",
            example2_en="Too short",
        ),
    )
    snap_v2 = _make_snapshot((v2_card,), snapshot_id="snap-v2")

    reconciled = reconcile_review_decisions_with_snapshot(
        step2.updated_findings, snap_v2
    )
    assert (
        next(
            f for f in reconciled if f.finding_id == study_form_finding.finding_id
        ).decision
        is ReviewDecisionStatus.APPLIED
    )
    assert (
        next(f for f in reconciled if f.finding_id == ex2_finding.finding_id).decision
        is ReviewDecisionStatus.REJECTED
    )

    rerun_v2 = run_deep_review(
        snap_v2, existing_findings=step2.updated_findings, now=NOW
    )
    assert (
        next(
            f for f in rerun_v2 if f.finding_id == study_form_finding.finding_id
        ).decision
        is ReviewDecisionStatus.APPLIED
    )
    assert (
        next(f for f in rerun_v2 if f.finding_id == ex2_finding.finding_id).decision
        is ReviewDecisionStatus.REJECTED
    )

    v3_card = _make_card(
        "c-edit",
        replace(
            _BASE_PAYLOAD,
            study_form="to struggle with something",
            ipa="[tu \u02c8str\u028c\u0261\u0259l]",
            example2_en="Bad",
        ),
    )
    snap_v3 = _make_snapshot((v3_card,), snapshot_id="snap-v3")
    rerun_v3 = run_deep_review(snap_v3, existing_findings=rerun_v2, now=NOW)
    assert (
        next(f for f in rerun_v3 if f.field_name == "example2_en").decision
        is ReviewDecisionStatus.OPEN
    )


# ---------------------------------------------------------------------------
# Issue 18 / T21 — Verified Activity Analytics
# ---------------------------------------------------------------------------


def test_compute_activity_report_deduplicates_and_handles_goal_gaps() -> None:
    multi_cat_card = _make_card(
        "c-1",
        categories=frozenset({"Oxford B1", "Work", "Travel"}),
        scope_flags=(True, True, True),
        activity=(2, datetime(2026, 12, 5, 10, 0, tzinfo=UTC)),
    )
    day1 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    day5 = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)
    events = (
        StudyEvent("e-1", "c-1", day1, "raw_1"),
        StudyEvent("e-2", "c-1", day5, "raw_2"),
    )
    goal_no_events = DailyGoalRecord(goal_date=date(2026, 12, 2), target_count=10)
    prev_snap = _make_snapshot(
        (multi_cat_card,), snapshot_id="snap-prev", events=(events[0],)
    )
    curr_snap = _make_snapshot(
        (multi_cat_card,),
        snapshot_id="snap-curr",
        events=events,
        daily_goals=(goal_no_events,),
    )

    report = compute_activity_report(curr_snap, previous_snapshot=prev_snap)

    assert report.unique_cards_total == 1
    assert report.scoped_cards_count == 1
    assert report.total_events == _EXPECTED_TOTAL_EVENTS
    assert report.active_days == (date(2026, 12, 1), date(2026, 12, 5))
    assert report.last_event_date == date(2026, 12, 5)
    assert dict(report.events_by_day) == {
        date(2026, 12, 1): 1,
        date(2026, 12, 2): 0,
        date(2026, 12, 5): 1,
    }
    assert report.days_with_goal_but_no_events == (date(2026, 12, 2),)
    assert date(2026, 12, 2) not in report.active_days
    assert any("2026-12-02" in period for period in report.missing_data_periods)
    assert report.delta_vs_previous is not None
    assert report.delta_vs_previous.is_initial_baseline is False


def test_compute_activity_report_gates_unverified_vs_verified_semantics() -> None:
    card = _make_card("c-1", raw_flags=(("stage", "4"), ("errors", "2")))
    unverified_snap = _make_snapshot((card,), verified_flag_semantics=frozenset())
    unverified = compute_activity_report(unverified_snap)

    assert unverified.error_ranking_available is False
    assert unverified.mastery_percent_available is False
    assert unverified.forecast_available is False
    assert len(unverified.limitations) >= _MIN_UNVERIFIED_LIMITATIONS
    joined = " ".join(unverified.limitations).lower()
    assert "рейтинг" in joined or "ошиб" in joined
    assert "процент" in joined or "освоения" in joined
    assert "прогноз" in joined or "забывания" in joined
    assert unverified.missing_data_periods

    verified_snap = _make_snapshot(
        (card,),
        verified_flag_semantics=frozenset({
            "error_outcome",
            "mastery_stage",
            "interval_forecast",
        }),
    )
    verified = compute_activity_report(verified_snap)
    assert verified.error_ranking_available is True
    assert verified.mastery_percent_available is True
    assert verified.forecast_available is True
    assert verified.limitations == ()


# ---------------------------------------------------------------------------
# Issue 19 — Recommendations & Oxford Coverage
# ---------------------------------------------------------------------------


def test_compute_oxford_coverage_deduplicates_and_has_cefr_disclaimer() -> None:
    c1 = _make_card(
        "ox-1",
        replace(_BASE_PAYLOAD, study_form="to follow up on"),
        categories=frozenset({"Oxford B1", "Work", "Travel"}),
        activity=(3, None),
    )
    c2 = _make_card(
        "ox-2",
        replace(_BASE_PAYLOAD, study_form="a drawback"),
        categories=frozenset({"Oxford B1", "Work"}),
        scope_flags=(False, False, False),
        activity=(0, None),
    )
    c3 = _make_card(
        "other-1",
        replace(_BASE_PAYLOAD, study_form="to run"),
        categories=frozenset({"Oxford A1"}),
        activity=(1, None),
    )
    snap = _make_snapshot((c1, c2, c3))

    cov = compute_oxford_coverage(snap, category_name="Oxford B1")
    assert cov.category_name == "Oxford B1"
    assert cov.studied_count == 1
    assert cov.total_count == _EXPECTED_OXFORD_TOTAL
    assert "не определяет" in cov.disclaimer.lower()
    assert "cefr" in cov.disclaimer.lower()


def test_spoken_template_already_studied_is_not_a_gap() -> None:
    question = _make_card(
        "question",
        replace(_BASE_PAYLOAD, study_form="Can we double-check ...?"),
        activity=(1, NOW),
    )
    report = build_recommendations(_make_snapshot((question,)), now=NOW)
    assert "Can we double-check …?" not in report.work_call_gaps
    assert "to double-check" in report.work_call_gaps


def test_build_recommendations_prioritizes_stale_and_computes_gaps() -> None:
    stale_p2 = _make_card(
        "c-p2",
        replace(_BASE_PAYLOAD, study_form="a drawback", translation_ru="недостаток"),
        activity=(2, NOW - timedelta(days=20)),
    )
    stale_p1 = _make_card(
        "c-p1",
        replace(
            _BASE_PAYLOAD,
            study_form="to double-check",
            translation_ru="перепроверить, ещё раз проверить",
        ),
        activity=(2, NOW - timedelta(days=15)),
    )
    recent_p1 = _make_card(
        "c-recent",
        replace(
            _BASE_PAYLOAD,
            study_form="to follow up on",
            translation_ru="вернуться к вопросу, проследить",
        ),
        activity=(2, NOW - timedelta(days=2)),
    )
    p4_card = _make_card(
        "c-p4",
        replace(_BASE_PAYLOAD, study_form="gaudy", translation_ru="безвкусно яркий"),
        activity=(2, NOW - timedelta(days=30)),
    )
    obs = SpeechObservation(
        observation_id="obs-1",
        topic="status meeting",
        difficulty_summary="Замена depend on на depend from",
        user_pattern="depend from",
        natural_us_variant="depend on",
        recorded_at=NOW,
        source_chat_id="chat-1",
    )
    snap = _make_snapshot((stale_p2, stale_p1, recent_p1, p4_card))

    report = build_recommendations(
        snap,
        speech_observations=(obs,),
        now=NOW,
        oxford_categories=("Oxford B1",),
        stale_days_threshold=14,
    )

    assert [item.item_id for item in report.due_for_review] == ["c-p1", "c-p2"]
    assert [item.item_id for item in report.low_priority_cards] == ["c-p4"]
    assert report.low_priority_cards[0].study_priority is Priority.P4
    assert report.work_call_gaps[0] == "Can we double-check …?"
    assert "to double-check" not in report.work_call_gaps
    assert "to follow up on" not in report.work_call_gaps
    assert "to align on" in report.work_call_gaps
    assert len(WORK_CALL_CORE_VOCABULARY) >= _MIN_WORK_CALL_VOCAB

    assert len(report.active_speech_items) == 1
    assert report.active_speech_items[0].source_label == "active_speech"
    assert report.active_speech_items[0].last_event_at is None
    assert len(report.oxford_coverage) == 1


def test_build_recommendations_ignored_sense_hides_only_selected_sense() -> None:
    fair_just = _make_card(
        "c-fair-just",
        replace(
            _BASE_PAYLOAD, study_form="fair", translation_ru="справедливый, честный"
        ),
        activity=(2, NOW - timedelta(days=25)),
    )
    fair_light = _make_card(
        "c-fair-light",
        replace(
            _BASE_PAYLOAD,
            study_form="fair",
            translation_ru="светлый (\u043e волосах, коже)",
        ),
        activity=(2, NOW - timedelta(days=25)),
    )
    ignored = (
        IgnoredSense(
            unit_key="adjective:fair:fair_light",
            expression="fair",
            sense_key="fair_light",
            reason="не нужно",
            created_at=NOW,
        ),
    )
    snap = _make_snapshot((fair_just, fair_light))
    report = build_recommendations(snap, ignored=ignored, now=NOW)

    ids = [item.item_id for item in report.due_for_review]
    assert "c-fair-just" in ids
    assert "c-fair-light" not in ids

    snap_without_light = _make_snapshot((fair_just,))
    _ = build_recommendations(snap_without_light, ignored=(), now=NOW)
    snap_returned = _make_snapshot((fair_just, fair_light))
    report_after = build_recommendations(snap_returned, ignored=(), now=NOW)
    assert {item.item_id for item in report_after.due_for_review} == {
        "c-fair-just",
        "c-fair-light",
    }


# ---------------------------------------------------------------------------
# Issue 20 / T24 — Active Speech Analysis
# ---------------------------------------------------------------------------


def test_analyze_active_speech_requires_explicit_command() -> None:
    utterances = (
        "I depend from your team on this task.",
        "Can you explain me how it works?",
    )
    assert (
        analyze_active_speech(
            utterances,
            topic="architecture sync",
            chat_id="chat-1",
            now=NOW,
            explicit_command=False,
        )
        == ()
    )


def test_analyze_active_speech_detects_patterns_and_sanitizes_pii_and_systems() -> None:
    utterances = (
        "Hi John, we depend from alex@example.com in Jira PROJ-123.",
        "Could @alice explain me the Confluence note for Prod-DB?",
        "Let's discuss about the Bitbucket rollout on Slack.",
        "I am agree with the plan, though we did a mistake yesterday.",
        (
            "I suggest to reschedule and I look forward to see "
            "a more better draft in the same time."
        ),
    )
    observations = analyze_active_speech(
        utterances,
        topic="Sync with Sarah Johnson in Jira PROJ-123",
        chat_id="chat-42",
        now=NOW,
        explicit_command=True,
    )

    variants = {obs.natural_us_variant.lower() for obs in observations}
    assert any("depend on" in v for v in variants)
    assert any("explain to me" in v for v in variants)
    assert any("discuss" in v for v in variants)
    assert any("i agree" in v for v in variants)
    assert any("made a mistake" in v for v in variants)
    assert any("suggest rescheduling" in v for v in variants)
    assert any("look forward to seeing" in v for v in variants)
    assert any("much better" in v for v in variants)
    assert any("at the same time" in v for v in variants)

    forbidden = (
        "john",
        "sarah",
        "johnson",
        "alex@example.com",
        "jira",
        "proj-123",
        "@alice",
        "confluence",
        "prod-db",
        "bitbucket",
        "slack",
    )
    for obs in observations:
        assert obs.source_chat_id == "chat-42"
        blob = (
            f"{obs.topic} {obs.difficulty_summary} "
            f"{obs.user_pattern} {obs.natural_us_variant}"
        ).lower()
        for secret in forbidden:
            assert secret not in blob


def test_active_speech_isolated_from_reword_journal() -> None:
    card = _make_card("c-1", activity=(1, NOW - timedelta(days=1)))
    event = StudyEvent("e-1", "c-1", NOW - timedelta(days=1))
    snap = _make_snapshot((card,), events=(event,))
    observations = analyze_active_speech(
        ("Let's discuss about the timeline.",),
        topic="planning call",
        chat_id="chat-9",
        now=NOW,
        explicit_command=True,
    )
    assert len(observations) == 1

    activity = compute_activity_report(snap)
    assert activity.total_events == 1
    assert activity.unique_cards_total == 1

    recs = build_recommendations(snap, speech_observations=observations, now=NOW)
    assert len(recs.active_speech_items) == 1
    assert recs.active_speech_items[0].source_label == "active_speech"
    assert recs.active_speech_items[0].last_event_at is None


def test_f12_active_speech_and_context_strip_standalone_names_and_chat_id() -> None:
    observations = analyze_active_speech(
        ("Alice will pick Bob up at seven and depend from timing.",),
        topic="Alice will pick Bob up at seven.",
        chat_id="secret-chat-id",
        now=NOW,
        explicit_command=True,
    )
    assert len(observations) == 1
    obs = observations[0]
    assert "Alice" not in obs.topic
    assert "Bob" not in obs.topic
    assert obs.natural_us_variant == "depend on"

    ctx = sanitize_encounter_context(
        topic="Sync with Bob",
        phrase="Alice will pick Bob up at seven.",
        chat_id="secret-chat-id",
    )
    assert "Alice" not in ctx.phrase
    assert "Bob" not in ctx.phrase
    assert "Bob" not in ctx.topic
    assert not ctx.chat_id


def test_s5_and_f6_shared_text_matching_and_placeholder_detection() -> None:
    assert tokens_match(ru_stem("отложить"), ru_stem("перенести"))
    assert "переп" in ru_tokens("перепроверить")

    c1 = _make_card("c-dup")
    c2 = _make_card("c-dup")
    assert len(deduplicate_reword_cards((c1, c2))) == 1

    placeholder_card = _make_card(
        "c-stub", replace(_BASE_PAYLOAD, translation_ru="значение «to double-check»")
    )
    findings = run_deep_review(_make_snapshot((placeholder_card,)), now=NOW)
    assert any(
        f.field_name == "translation_ru"
        and f.severity is Severity.CRITICAL
        and f.category == "translation_error"
        for f in findings
    )
