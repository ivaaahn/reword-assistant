from datetime import UTC, datetime

import pytest

from reword_assistant.csv_codec import validate_card_payload
from reword_assistant.linguistics import (
    IRREGULAR_VERB_FORMS,
    TYPO_CORRECTIONS,
    US_UK_SPELLING_MAP,
    CardDraftRequest,
    DialogueTurn,
    MatchResult,
    PreparationStatus,
    PreparedCardResult,
    SenseOption,
    SourceDocument,
    SourceExtractionResult,
    SuppliedCardDraft,
    canonicalize_unit_key,
    extract_from_dialogue,
    extract_from_source,
    find_matches,
    normalize_spelling_us,
    prepare_study_card,
    sanitize_context_text,
    sanitize_encounter_context,
)
from reword_assistant.models import (
    CardLinguistics,
    CardMetadata,
    CardPayload,
    CardQueueState,
    CardVersion,
    CefrLevel,
    EncounterContext,
    ExportItem,
    ExportRecord,
    IgnoredSense,
    MatchDisposition,
    PartOfSpeech,
    Priority,
    QueueCard,
    ReWordCard,
    SourceKind,
)

_NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
_MAX_CONTEXT_LEN = 140
_EXPECTED_DISTINCT_KEYS = 3
_MIN_SENSE_OPTIONS = 2


def _make_payload(
    study_form: str,
    *,
    ipa: str = "[t\u025bst]",
    translation_ru: str = "тест",
    example1_en: str = "This is a clear first example.",
    example1_ru: str = "Это понятный первый пример.",
) -> CardPayload:
    return CardPayload(
        study_form=study_form,
        ipa=ipa,
        translation_ru=translation_ru,
        example1_en=example1_en,
        example1_ru=example1_ru,
        example2_en="We practiced this phrase during the meeting.",
        example2_ru="Мы отрабатывали эту фразу на встрече.",
    )


def _make_queue_card(
    card_id: str,
    unit_key: str,
    payload: CardPayload,
    linguistics: CardLinguistics,
    *,
    state: CardQueueState = CardQueueState.QUEUED,
) -> QueueCard:
    meta = CardMetadata(linguistics=linguistics)
    version = CardVersion(
        version_id="v1",
        version_number=1,
        payload=payload,
        metadata=meta,
        created_at=_NOW,
        operation_id=f"op-{card_id}",
    )
    return QueueCard(
        card_id=card_id,
        unit_key=unit_key,
        state=state,
        current_version=version,
        versions=(version,),
        request_count=1,
        created_at=_NOW,
        updated_at=_NOW,
    )


# ---------------------------------------------------------------------------
# 1. Privacy Sanitizer (T05, T24)
# ---------------------------------------------------------------------------


def test_t24_sanitize_context_text_strips_pii_ids_and_systems() -> None:
    raw = (
        "Hi Alice Smith, from Bob Jones (@bob_j): please check ticket PROJ-1234 "
        "and #9876 in Jira, Confluence, Slack, Salesforce, SAP, Prod-DB, and "
        "InternalWiki. Email alice@example.com or call +1 (555) 234-5678. "
        "Link: https://internal.corp.local/auth?token=sk-1234567890abcdef "
        "UUID 123e4567-e89b-12d3-a456-426614174000."
    )
    cleaned = sanitize_context_text(raw)
    for forbidden in (
        "Alice",
        "Smith",
        "Bob",
        "Jones",
        "@bob_j",
        "PROJ-1234",
        "#9876",
        "Jira",
        "Confluence",
        "Slack",
        "Salesforce",
        "SAP",
        "Prod-DB",
        "InternalWiki",
        "alice@example.com",
        "555",
        "234-5678",
        "https://",
        "sk-1234567890abcdef",
        "123e4567-e89b-12d3-a456-426614174000",
    ):
        assert forbidden not in cleaned
    assert len(cleaned) <= _MAX_CONTEXT_LEN
    assert "check ticket" in cleaned.lower()


def test_sanitize_context_text_russian_markers_and_truncation() -> None:
    raw = (
        "Привет, Анна!\n"
        "Сообщение от Ивана Петрова: обсуждали задержку релиза на созвоне и решили "
        "перенести встречу, чтобы разобраться \u0441\u043e всеми "
        "техническими вопросами, "
        "подготовить план действий и проверить расписание команды перед запуском "
        "следующего этапа проекта."
    )
    cleaned = sanitize_context_text(raw)
    assert "Анна" not in cleaned
    assert "Ивана" not in cleaned
    assert "Петрова" not in cleaned
    assert "\n" not in cleaned
    assert len(cleaned) <= _MAX_CONTEXT_LEN


def test_sanitize_encounter_context_returns_clean_context() -> None:
    ctx = sanitize_encounter_context(
        topic="Jira PROJ-42 outage discussion",
        phrase="Hi Maria, from John: we had to put off the release in Slack",
        chat_id="chat-ios-1",
    )
    assert isinstance(ctx, EncounterContext)
    assert "Jira" not in ctx.topic
    assert "PROJ-42" not in ctx.topic
    assert "outage" in ctx.topic.lower()
    assert "Maria" not in ctx.phrase
    assert "John" not in ctx.phrase
    assert "Slack" not in ctx.phrase
    assert "put off" in ctx.phrase.lower()
    assert not ctx.chat_id


def test_f12_sanitize_context_strips_standalone_first_and_mid_sentence_names() -> None:
    raw = "Alice will pick Bob up at seven."
    cleaned = sanitize_context_text(raw)
    assert "Alice" not in cleaned
    assert "Bob" not in cleaned
    assert "pick" in cleaned.lower()

    possessive = "Alice's flight arrives with Harrison at Terminal 2 on Monday."
    cleaned_pos = sanitize_context_text(possessive)
    assert "Alice" not in cleaned_pos
    assert "Harrison" not in cleaned_pos
    assert "Terminal" in cleaned_pos
    assert "Monday" in cleaned_pos

    contractions = "I'll call on Friday about ReWord API and CSV."
    cleaned_ctrl = sanitize_context_text(contractions)
    assert "I'll" in cleaned_ctrl
    assert "Friday" in cleaned_ctrl
    assert "ReWord" in cleaned_ctrl
    assert "API" in cleaned_ctrl
    assert "CSV" in cleaned_ctrl


# ---------------------------------------------------------------------------
# 2. Canonical Unit Keys & Normalization (T06)
# ---------------------------------------------------------------------------


def test_spelling_irregular_and_typo_maps_cover_required_entries() -> None:
    expected_uk_us = {
        "colour": "color",
        "favour": "favor",
        "favourite": "favorite",
        "behaviour": "behavior",
        "organise": "organize",
        "analyse": "analyze",
        "centre": "center",
        "travelling": "traveling",
        "cancelled": "canceled",
        "defence": "defense",
        "programme": "program",
    }
    for uk, us in expected_uk_us.items():
        assert US_UK_SPELLING_MAP[uk] == us

    expected_irregulars = {
        "sought": "to seek",
        "bought": "to buy",
        "brought": "to bring",
        "caught": "to catch",
        "taught": "to teach",
        "thought": "to think",
        "chose": "to choose",
        "chosen": "to choose",
        "spoke": "to speak",
        "spoken": "to speak",
        "took": "to take",
        "taken": "to take",
        "wrote": "to write",
        "written": "to write",
    }
    for inflected, base in expected_irregulars.items():
        assert IRREGULAR_VERB_FORMS[inflected] == base

    for typo in (
        "as the name suggest",
        "loose track",
        "definitly",
        "recieve",
        "accomodate",
        "seperate",
        "occured",
    ):
        assert typo in TYPO_CORRECTIONS


def test_normalize_spelling_us() -> None:
    assert normalize_spelling_us("colour") == ("color", "colour")
    assert normalize_spelling_us("color") == ("color", None)
    assert normalize_spelling_us("to organise") == ("to organize", "to organise")
    assert normalize_spelling_us("travelling") == ("traveling", "travelling")


def test_t06_canonicalize_unit_key_rules() -> None:
    # US/UK merge
    assert canonicalize_unit_key(
        "color", PartOfSpeech.NOUN, "hue"
    ) == canonicalize_unit_key("colour", PartOfSpeech.NOUN, "hue")

    # Phrasal verb filler objects merge, synonyms stay separate
    put_off_short = canonicalize_unit_key(
        "put off", PartOfSpeech.PHRASAL_VERB, "postpone"
    )
    put_off_full = canonicalize_unit_key(
        "to put something off", PartOfSpeech.PHRASAL_VERB, "postpone"
    )
    postpone_key = canonicalize_unit_key("to postpone", PartOfSpeech.VERB, "postpone")
    assert put_off_short == put_off_full
    assert put_off_short != postpone_key

    pick_up_short = canonicalize_unit_key(
        "pick up", PartOfSpeech.PHRASAL_VERB, "collect_person"
    )
    pick_up_full = canonicalize_unit_key(
        "to pick someone up", PartOfSpeech.PHRASAL_VERB, "collect_person"
    )
    assert pick_up_short == pick_up_full

    # POS distinction: check-in (NOUN) != to check in (VERB)
    checkin_noun = canonicalize_unit_key("check-in", PartOfSpeech.NOUN, "hotel_arrival")
    checkin_verb = canonicalize_unit_key(
        "to check in", PartOfSpeech.VERB, "hotel_arrival"
    )
    assert checkin_noun != checkin_verb
    assert "check-in" in checkin_noun

    # Irregular verb maps to base unless dedicated form-practice sense key
    seek_key = canonicalize_unit_key("to seek", PartOfSpeech.VERB, "try_to_find")
    sought_key = canonicalize_unit_key("sought", PartOfSpeech.VERB, "try_to_find")
    sought_practice_key = canonicalize_unit_key(
        "sought", PartOfSpeech.VERB, "form_practice"
    )
    assert seek_key == sought_key
    assert sought_practice_key != seek_key

    # Fixed expressions remain independent
    take_key = canonicalize_unit_key("to take", PartOfSpeech.VERB, "take")
    take_account_key = canonicalize_unit_key(
        "take into account", PartOfSpeech.EXPRESSION, "consider"
    )
    take_time_key = canonicalize_unit_key(
        "take your time", PartOfSpeech.EXPRESSION, "no_rush"
    )
    assert len({take_key, take_account_key, take_time_key}) == _EXPECTED_DISTINCT_KEYS

    # Distinct senses remain separate
    fair_light = canonicalize_unit_key("fair", PartOfSpeech.ADJECTIVE, "fair_light")
    fair_just = canonicalize_unit_key("fair", PartOfSpeech.ADJECTIVE, "fair_just")
    assert fair_light != fair_just


# ---------------------------------------------------------------------------
# 3. Card Preparation (T03, T08, Issue 03)
# ---------------------------------------------------------------------------


def test_t03_ambiguous_expressions_need_clarification_before_p4() -> None:
    for expr in ("charge", "fair", "work out", "run", "settle", "pitch"):
        res = prepare_study_card(CardDraftRequest(raw_expression=expr))
        assert isinstance(res, PreparedCardResult)
        assert res.status == PreparationStatus.NEEDS_CLARIFICATION
        assert len(res.sense_options) >= _MIN_SENSE_OPTIONS
        assert all(isinstance(opt, SenseOption) for opt in res.sense_options)
        assert res.payload is None


def test_t03_context_disambiguates_polysemous_expression() -> None:
    res = prepare_study_card(
        CardDraftRequest(
            raw_expression="fair",
            context=EncounterContext(
                topic="Appearance", phrase="She has fair hair and blue eyes."
            ),
        )
    )
    assert res.status == PreparationStatus.READY
    assert res.payload is not None
    assert res.metadata is not None
    assert res.metadata.linguistics.sense_key == "fair_light"
    assert not validate_card_payload(res.payload)


def test_t03_p4_confirmation_gate_and_high_cefr_not_p4() -> None:
    for p4_word in (
        "gaudy",
        "perspicacious",
        "sesquipedalian",
        "defenestrate",
        "abstemious",
    ):
        pending = prepare_study_card(CardDraftRequest(raw_expression=p4_word))
        assert pending.status == PreparationStatus.NEEDS_P4_CONFIRMATION
        assert pending.p4_explanation
        assert pending.payload is None

        confirmed = prepare_study_card(
            CardDraftRequest(raw_expression=p4_word, confirm_p4=True)
        )
        assert confirmed.status == PreparationStatus.READY
        assert confirmed.payload is not None
        assert confirmed.metadata is not None
        assert confirmed.metadata.linguistics.priority == Priority.P4
        assert not validate_card_payload(confirmed.payload)

    # High CEFR (C1) practical words do NOT trigger P4
    for practical_c1 in ("mitigate", "subsequently"):
        res = prepare_study_card(CardDraftRequest(raw_expression=practical_c1))
        assert res.status == PreparationStatus.READY
        assert res.metadata is not None
        assert res.metadata.linguistics.cefr in {CefrLevel.C1, CefrLevel.C2}
        assert res.metadata.linguistics.priority != Priority.P4


def test_typo_correction_applied_and_reported() -> None:
    res = prepare_study_card(CardDraftRequest(raw_expression="as the name suggest"))
    assert res.status == PreparationStatus.READY
    assert res.typo_correction == ("as the name suggest", "as the name suggests")
    assert res.payload is not None
    assert res.payload.study_form == "as the name suggests"
    assert not validate_card_payload(res.payload)


def test_t08_study_forms_grammar_separable_phrasal_and_irregular() -> None:
    # Verb with governance
    struggle = prepare_study_card(CardDraftRequest(raw_expression="struggle with"))
    assert struggle.status == PreparationStatus.READY
    assert struggle.payload is not None
    assert struggle.payload.study_form == "to struggle with something"
    assert not validate_card_payload(struggle.payload)

    # Irregular verb: base form on front, inflected in example
    sought_base = prepare_study_card(CardDraftRequest(raw_expression="sought"))
    assert sought_base.status == PreparationStatus.READY
    assert sought_base.payload is not None
    assert sought_base.payload.study_form == "to seek"
    assert "sought" in sought_base.payload.example1_en.lower()
    assert not validate_card_payload(sought_base.payload)

    # Special form practice
    sought_form = prepare_study_card(
        CardDraftRequest(raw_expression="sought", special_form_practice=True)
    )
    assert sought_form.status == PreparationStatus.READY
    assert sought_form.payload is not None
    assert sought_form.payload.study_form == "sought"
    assert sought_form.unit_key != sought_base.unit_key

    # Countable vs uncountable nouns
    outage = prepare_study_card(CardDraftRequest(raw_expression="outage"))
    decision = prepare_study_card(CardDraftRequest(raw_expression="decision"))
    advice = prepare_study_card(CardDraftRequest(raw_expression="advice"))
    assert outage.payload is not None
    assert decision.payload is not None
    assert advice.payload is not None
    assert outage.payload.study_form == "an outage"
    assert decision.payload.study_form == "a decision"
    assert advice.payload.study_form == "advice"

    # Separable phrasal verb: pronoun placed naturally before "up"
    pick_up = prepare_study_card(CardDraftRequest(raw_expression="to pick someone up"))
    assert pick_up.status == PreparationStatus.READY
    assert pick_up.payload is not None
    assert pick_up.payload.study_form == "to pick someone up"
    assert "pick you up" in pick_up.payload.example1_en.lower()
    assert not validate_card_payload(pick_up.payload)

    # Fixed expression
    in_advance = prepare_study_card(CardDraftRequest(raw_expression="in advance"))
    assert in_advance.payload is not None
    assert in_advance.payload.study_form == "in advance"

    # Grammar template: spoken-only IPA, grammar rule in metadata
    wish = prepare_study_card(CardDraftRequest(raw_expression="I wish I could\u2026"))
    assert wish.status == PreparationStatus.READY
    assert wish.payload is not None
    assert wish.metadata is not None
    assert wish.payload.study_form == "I wish I could\u2026"
    assert wish.payload.ipa == "[a\u026a w\u026a\u0283 a\u026a k\u028ad]"
    assert wish.metadata.linguistics.grammar_rule
    assert not validate_card_payload(wish.payload)


@pytest.mark.parametrize(
    "opening",
    ["Can we double-check", "Do you mean", "Could you repeat", "What time should we"],
)
def test_spoken_questions_keep_two_natural_endings(opening: str) -> None:
    result = prepare_study_card(
        CardDraftRequest(raw_expression=f"{opening} ...?"),
        known_vocabulary=("deadline",),
    )
    assert result.status is PreparationStatus.READY
    assert result.metadata is not None
    assert result.metadata.linguistics.grammar_rule
    assert result.metadata.linguistics.priority is Priority.P1
    assert result.payload is not None
    card = result.payload
    assert card.study_form == f"{opening} …?"
    assert not validate_card_payload(card)
    assert card.example1_en != card.example2_en
    for example in (card.example1_en, card.example2_en):
        assert example.startswith(f"{opening} ")
        assert example.endswith("?")
        assert "deadline" not in example


def test_known_vocabulary_woven_into_example2_and_context_sanitized() -> None:
    res = prepare_study_card(
        CardDraftRequest(
            raw_expression="in advance",
            context=EncounterContext(
                topic="Jira PROJ-99",
                phrase="Hi Alice, please book the room in advance via Slack",
            ),
        ),
        known_vocabulary=("deadline",),
    )
    assert res.status == PreparationStatus.READY
    assert res.payload is not None
    assert res.metadata is not None
    assert "deadline" in res.payload.example2_en.lower()
    assert "дедлайн" in res.payload.example2_ru.lower()
    assert res.metadata.context is not None
    assert "Alice" not in res.metadata.context.phrase
    assert "Jira" not in res.metadata.context.topic
    assert "Slack" not in res.metadata.context.phrase
    assert not validate_card_payload(res.payload)


def test_uk_spelling_normalized_to_us_with_british_variant_saved() -> None:
    res = prepare_study_card(CardDraftRequest(raw_expression="colour"))
    assert res.status == PreparationStatus.READY
    assert res.payload is not None
    assert res.metadata is not None
    assert res.payload.study_form == "color"
    assert res.metadata.linguistics.british_variant == "colour"


def test_f6_to_follow_up_on_and_work_lexicon_produce_real_cards() -> None:
    follow_up = prepare_study_card(CardDraftRequest(raw_expression="to follow up on"))
    assert follow_up.status == PreparationStatus.READY
    assert follow_up.payload is not None
    assert follow_up.payload.study_form == "to follow up on"
    assert follow_up.payload.ipa == "[tu \u02c8f\u0251lo\u028a \u028cp \u0251n]"
    assert follow_up.payload.ipa != "[to follow up on]"
    assert "значение" not in follow_up.payload.translation_ru.lower()
    assert "We often use" not in follow_up.payload.example1_en
    assert not validate_card_payload(follow_up.payload)

    for expr in (
        "to walk someone through something",
        "to push back a meeting",
        "to wrap up",
        "to call off",
        "to align on",
        "to escalate",
        "to flag an issue",
        "to circle back",
        "to take",
    ):
        res = prepare_study_card(CardDraftRequest(raw_expression=expr))
        assert res.status == PreparationStatus.READY
        assert res.payload is not None
        assert not validate_card_payload(res.payload)

    for archaic in ("forsooth", "whence", "methinks"):
        pending = prepare_study_card(CardDraftRequest(raw_expression=archaic))
        assert pending.status == PreparationStatus.NEEDS_P4_CONFIRMATION
        confirmed = prepare_study_card(
            CardDraftRequest(raw_expression=archaic, confirm_p4=True)
        )
        assert confirmed.status == PreparationStatus.READY
        assert confirmed.payload is not None
        assert not validate_card_payload(confirmed.payload)


def test_f6_unknown_expression_without_supplied_card_fails_cleanly() -> None:
    res = prepare_study_card(
        CardDraftRequest(
            raw_expression="syntheticunknownterm", part_of_speech=PartOfSpeech.NOUN
        )
    )
    assert res.status == PreparationStatus.FAILED
    assert res.payload is None
    assert "Нет готового учебного материала" in res.error_reason
    assert "syntheticunknownterm" in res.error_reason


def test_f6_supplied_card_validates_normalizes_and_gates_p4() -> None:
    supplied_payload = CardPayload(
        study_form="colour scheme",
        ipa="[\u02c8k\u028cl\u0259r skim]",
        translation_ru="цветовая схема",
        example1_en="We picked a clean color scheme.",
        example1_ru="Мы выбрали чистую цветовую схему.",
        example2_en="The designer updated the layout for the app.",
        example2_ru="Дизайнер обновил макет для приложения.",
    )
    supplied_ling = CardLinguistics(
        priority=Priority.P2,
        cefr=CefrLevel.B1,
        part_of_speech=PartOfSpeech.NOUN,
        sense_key="color_scheme",
        sense_gloss="набор сочетающихся цветов",
    )
    res = prepare_study_card(
        CardDraftRequest(
            raw_expression="colour scheme",
            context=EncounterContext(
                topic="Design sync",
                phrase="Alice will pick Bob up before reviewing the scheme.",
                chat_id="raw-chat-secret",
            ),
            supplied_card=SuppliedCardDraft(
                payload=supplied_payload, linguistics=supplied_ling
            ),
        ),
        known_vocabulary=("deadline",),
    )
    assert res.status == PreparationStatus.READY
    assert res.payload is not None
    assert res.metadata is not None
    assert res.payload.study_form == "color scheme"
    assert res.metadata.linguistics.british_variant == "colour scheme"
    assert "deadline" in res.payload.example2_en.lower()
    assert res.metadata.context is not None
    assert not res.metadata.context.chat_id
    assert "Alice" not in res.metadata.context.phrase
    assert "Bob" not in res.metadata.context.phrase

    p4_supplied = SuppliedCardDraft(
        payload=CardPayload(
            study_form="quincunx",
            ipa="[\u02c8kw\u026a\u014bk\u028c\u014bks]",
            translation_ru="расположение по пяти точкам",
            example1_en="The orchard trees stand in a quincunx.",
            example1_ru="Деревья в саду посажены по пяти точкам.",
            example2_en="Old garden plans sometimes used a quincunx pattern.",
            example2_ru="\u0412 старых планах садов иногда использовали такую схему.",
        ),
        linguistics=CardLinguistics(
            priority=Priority.P4,
            cefr=CefrLevel.C2,
            part_of_speech=PartOfSpeech.NOUN,
            sense_key="quincunx_pattern",
            sense_gloss="редкий геометрический термин",
        ),
    )
    pending = prepare_study_card(
        CardDraftRequest(raw_expression="quincunx", supplied_card=p4_supplied)
    )
    assert pending.status == PreparationStatus.NEEDS_P4_CONFIRMATION

    confirmed = prepare_study_card(
        CardDraftRequest(
            raw_expression="quincunx", confirm_p4=True, supplied_card=p4_supplied
        )
    )
    assert confirmed.status == PreparationStatus.READY
    assert confirmed.payload is not None

    bad_supplied = SuppliedCardDraft(
        payload=CardPayload(
            study_form="to follow up on",
            ipa="[to follow up on]",
            translation_ru="значение «to follow up on»",
            example1_en="We often use to follow up on in daily speech.",
            example1_ru="Мы часто используем это в речи.",
            example2_en="Try to apply it at work.",
            example2_ru="Попробуй применить на работе.",
        ),
        linguistics=supplied_ling,
    )
    rejected = prepare_study_card(
        CardDraftRequest(raw_expression="to follow up on", supplied_card=bad_supplied)
    )
    assert rejected.status == PreparationStatus.FAILED
    assert rejected.error_reason


def test_empty_expression_fails_cleanly() -> None:
    res = prepare_study_card(CardDraftRequest(raw_expression="   "))
    assert res.status == PreparationStatus.FAILED
    assert res.error_reason


# ---------------------------------------------------------------------------
# 4. Deduplication & Matching Engine (T06, T07, Issues 04, 14)
# ---------------------------------------------------------------------------


def _prepare_ready(expr: str, sense_key: str | None = None) -> PreparedCardResult:
    res = prepare_study_card(
        CardDraftRequest(raw_expression=expr, sense_key=sense_key, confirm_p4=True)
    )
    assert res.status == PreparationStatus.READY
    assert res.payload is not None
    assert res.metadata is not None
    assert res.unit_key is not None
    return res


def test_find_matches_queue_and_exports_distinction() -> None:
    cand = _prepare_ready("drawback")
    assert cand.payload is not None
    assert cand.metadata is not None
    assert cand.unit_key is not None

    # Active queued card -> EXACT_UNIT (queue)
    queued_card = _make_queue_card(
        "c1", cand.unit_key, cand.payload, cand.metadata.linguistics
    )
    m_queue = find_matches(
        cand.payload,
        cand.metadata,
        cand.unit_key,
        queue_cards=(queued_card,),
        exports=(),
        vocabulary=(),
        ignored=(),
    )
    assert isinstance(m_queue, MatchResult)
    assert m_queue.disposition == MatchDisposition.EXACT_UNIT
    assert m_queue.matched_source == "queue"
    assert m_queue.matched_card_id == "c1"

    # Removed card in queue is ignored
    removed_card = _make_queue_card(
        "c1",
        cand.unit_key,
        cand.payload,
        cand.metadata.linguistics,
        state=CardQueueState.REMOVED,
    )
    m_removed = find_matches(
        cand.payload,
        cand.metadata,
        cand.unit_key,
        queue_cards=(removed_card,),
        exports=(),
        vocabulary=(),
        ignored=(),
    )
    assert m_removed.disposition == MatchDisposition.NONE

    # Pending (unconfirmed) export -> pending_export
    item = ExportItem(
        card_id="c1",
        version_id="v1",
        version_number=1,
        study_form=cand.payload.study_form,
        translation_ru=cand.payload.translation_ru,
        payload=cand.payload,
    )
    pending_export = ExportRecord(
        export_id="exp-1",
        created_at=_NOW,
        items=(item,),
        confirmed_version_ids=frozenset(),
        csv_sha256="abc",
    )
    m_pending = find_matches(
        cand.payload,
        cand.metadata,
        cand.unit_key,
        queue_cards=(),
        exports=(pending_export,),
        vocabulary=(),
        ignored=(),
    )
    assert m_pending.disposition == MatchDisposition.EXACT_UNIT
    assert m_pending.matched_source == "pending_export"

    # Confirmed export -> confirmed_export
    confirmed_export = ExportRecord(
        export_id="exp-2",
        created_at=_NOW,
        items=(item,),
        confirmed_version_ids=frozenset({"v1"}),
        csv_sha256="abc",
    )
    m_confirmed = find_matches(
        cand.payload,
        cand.metadata,
        cand.unit_key,
        queue_cards=(),
        exports=(pending_export, confirmed_export),
        vocabulary=(),
        ignored=(),
    )
    assert m_confirmed.disposition == MatchDisposition.EXACT_UNIT
    assert m_confirmed.matched_source == "confirmed_export"


def test_t07_vocabulary_built_in_and_ignored() -> None:
    cand_drawback = _prepare_ready("drawback")
    assert cand_drawback.payload is not None
    assert cand_drawback.metadata is not None
    assert cand_drawback.unit_key is not None
    builtin_good = ReWordCard(
        reword_id="rw-1",
        payload=_make_payload(
            "drawback",
            ipa="[\u02c8dr\u0254\u02ccb\u00e6k]",
            translation_ru="недостаток, минус",
        ),
        categories=frozenset({"Business", "B2", "Oxford"}),
        is_custom=False,
        is_gpt=False,
        has_history=False,
    )
    builtin_dup_row = ReWordCard(
        reword_id="rw-1",
        payload=builtin_good.payload,
        categories=frozenset({"Travel"}),
        is_custom=False,
        is_gpt=False,
        has_history=False,
    )
    res_good = find_matches(
        cand_drawback.payload,
        cand_drawback.metadata,
        cand_drawback.unit_key,
        queue_cards=(),
        exports=(),
        vocabulary=(builtin_good, builtin_dup_row),
        ignored=(),
    )
    assert res_good.disposition == MatchDisposition.BUILT_IN_RECOMMEND_STUDY
    assert res_good.matched_card_id == "rw-1"

    res_ignored = find_matches(
        cand_drawback.payload,
        cand_drawback.metadata,
        cand_drawback.unit_key,
        queue_cards=(),
        exports=(),
        vocabulary=(builtin_good,),
        ignored=(
            IgnoredSense(
                unit_key=cand_drawback.unit_key,
                expression="drawback",
                sense_key=cand_drawback.metadata.linguistics.sense_key,
                reason="already know",
                created_at=_NOW,
            ),
        ),
    )
    assert res_ignored.disposition == MatchDisposition.NONE

    builtin_bad = ReWordCard(
        reword_id="rw-2",
        payload=CardPayload(
            study_form="drawback",
            ipa="",
            translation_ru="недостаток",
            example1_en="",
            example1_ru="",
            example2_en="",
            example2_ru="",
        ),
        categories=frozenset({"B2"}),
        is_custom=False,
        is_gpt=False,
        has_history=False,
    )
    res_bad = find_matches(
        cand_drawback.payload,
        cand_drawback.metadata,
        cand_drawback.unit_key,
        queue_cards=(),
        exports=(),
        vocabulary=(builtin_bad,),
        ignored=(),
    )
    assert res_bad.disposition == MatchDisposition.BUILT_IN_UNSUITABLE


def test_t07_vocabulary_studied_polysemous_and_ambiguous() -> None:
    cand_drawback = _prepare_ready("drawback")
    assert cand_drawback.payload is not None
    assert cand_drawback.metadata is not None
    assert cand_drawback.unit_key is not None

    studied_weak = ReWordCard(
        reword_id="rw-3",
        payload=CardPayload(
            study_form="drawback",
            ipa="[\u02c8dr\u0254\u02ccb\u00e6k]",
            translation_ru="недостаток",
            example1_en="Drawback.",
            example1_ru="Минус.",
            example2_en="",
            example2_ru="",
        ),
        categories=frozenset({"GPT"}),
        is_custom=False,
        is_gpt=True,
        has_history=True,
        event_count=4,
    )
    res_weak = find_matches(
        cand_drawback.payload,
        cand_drawback.metadata,
        cand_drawback.unit_key,
        queue_cards=(),
        exports=(),
        vocabulary=(studied_weak,),
        ignored=(),
    )
    assert res_weak.disposition == MatchDisposition.STUDIED_NEEDS_REVIEW
    assert res_weak.review_suggestion

    studied_ok = ReWordCard(
        reword_id="rw-4",
        payload=_make_payload(
            "drawback",
            ipa="[\u02c8dr\u0254\u02ccb\u00e6k]",
            translation_ru="недостаток, минус",
        ),
        categories=frozenset({"GPT"}),
        is_custom=True,
        is_gpt=False,
        has_history=True,
    )
    res_ok = find_matches(
        cand_drawback.payload,
        cand_drawback.metadata,
        cand_drawback.unit_key,
        queue_cards=(),
        exports=(),
        vocabulary=(studied_ok,),
        ignored=(),
    )
    assert res_ok.disposition == MatchDisposition.STUDIED_OK

    cand_workout = _prepare_ready("work out", sense_key="work_out_succeed")
    assert cand_workout.payload is not None
    assert cand_workout.metadata is not None
    assert cand_workout.unit_key is not None
    poly_old = ReWordCard(
        reword_id="rw-5",
        payload=_make_payload(
            "work out",
            ipa="[w\u025crk a\u028at]",
            translation_ru="тренироваться; разобраться; сложиться",
        ),
        categories=frozenset({"My Words"}),
        is_custom=True,
        is_gpt=False,
        has_history=True,
    )
    res_poly = find_matches(
        cand_workout.payload,
        cand_workout.metadata,
        cand_workout.unit_key,
        queue_cards=(),
        exports=(),
        vocabulary=(poly_old,),
        ignored=(),
    )
    assert res_poly.disposition == MatchDisposition.POLYSEMOUS_PARTIAL
    assert res_poly.review_suggestion

    cand_settle = _prepare_ready("settle", sense_key="settle_pay")
    assert cand_settle.payload is not None
    assert cand_settle.metadata is not None
    assert cand_settle.unit_key is not None
    uncertain_card = ReWordCard(
        reword_id="rw-6",
        payload=_make_payload(
            "settle", ipa="[\u02c8s\u025bt\u0259l]", translation_ru="закрыть вопрос"
        ),
        categories=frozenset({"My Words"}),
        is_custom=True,
        is_gpt=False,
        has_history=True,
    )
    res_ambig = find_matches(
        cand_settle.payload,
        cand_settle.metadata,
        cand_settle.unit_key,
        queue_cards=(),
        exports=(),
        vocabulary=(uncertain_card,),
        ignored=(),
    )
    assert res_ambig.disposition == MatchDisposition.AMBIGUOUS
    assert res_ambig.existing_form == "settle"
    assert res_ambig.existing_translation == "закрыть вопрос"
    assert res_ambig.requested_form == cand_settle.payload.study_form
    assert res_ambig.question


def test_t06_find_matches_respects_pos_sense_and_us_uk_spelling() -> None:
    # check-in (NOUN) does NOT collide with "to check in" (VERB)
    cand_checkin_noun = _prepare_ready("check-in")
    assert cand_checkin_noun.payload is not None
    assert cand_checkin_noun.metadata is not None
    assert cand_checkin_noun.unit_key is not None
    verb_checkin = ReWordCard(
        reword_id="rw-10",
        payload=_make_payload(
            "to check in",
            ipa="[tu t\u0283\u025bk \u026an]",
            translation_ru="зарегистрироваться",
        ),
        categories=frozenset({"Travel"}),
        is_custom=True,
        is_gpt=False,
        has_history=True,
    )
    assert (
        find_matches(
            cand_checkin_noun.payload,
            cand_checkin_noun.metadata,
            cand_checkin_noun.unit_key,
            queue_cards=(),
            exports=(),
            vocabulary=(verb_checkin,),
            ignored=(),
        ).disposition
        == MatchDisposition.NONE
    )

    # fair (light) does NOT collide with fair (just)
    cand_fair_light = _prepare_ready("fair", sense_key="fair_light")
    assert cand_fair_light.payload is not None
    assert cand_fair_light.metadata is not None
    assert cand_fair_light.unit_key is not None
    fair_just_card = ReWordCard(
        reword_id="rw-11",
        payload=_make_payload(
            "fair", ipa="[f\u025br]", translation_ru="справедливый, честный"
        ),
        categories=frozenset({"B1"}),
        is_custom=True,
        is_gpt=False,
        has_history=True,
    )
    assert (
        find_matches(
            cand_fair_light.payload,
            cand_fair_light.metadata,
            cand_fair_light.unit_key,
            queue_cards=(),
            exports=(),
            vocabulary=(fair_just_card,),
            ignored=(),
        ).disposition
        == MatchDisposition.NONE
    )

    # color matches colour
    cand_color = _prepare_ready("color")
    assert cand_color.payload is not None
    assert cand_color.metadata is not None
    assert cand_color.unit_key is not None
    colour_card = ReWordCard(
        reword_id="rw-12",
        payload=_make_payload(
            "colour", ipa="[\u02c8k\u028cl\u0259r]", translation_ru="цвет"
        ),
        categories=frozenset({"A1"}),
        is_custom=True,
        is_gpt=False,
        has_history=True,
    )
    assert (
        find_matches(
            cand_color.payload,
            cand_color.metadata,
            cand_color.unit_key,
            queue_cards=(),
            exports=(),
            vocabulary=(colour_card,),
            ignored=(),
        ).disposition
        == MatchDisposition.STUDIED_OK
    )


# ---------------------------------------------------------------------------
# 5. Dialogue & External Source Extraction (T04, T05, Issues 07, 08)
# ---------------------------------------------------------------------------


def test_extract_from_dialogue_order_exclusions_and_limit_last() -> None:
    turns = (
        DialogueTurn(
            speaker="user",
            text="Let's discuss put off vs postpone.",
            discussed_expressions=("to put something off", "drawback"),
            auxiliary_words=("unless", "meanwhile"),
            synonyms=("to postpone",),
            example_words=("yesterday", "airport"),
        ),
        DialogueTurn(
            speaker="assistant",
            text="Also notice in advance and figure out.",
            discussed_expressions=("in advance", "drawback", "to figure out"),
            auxiliary_words=("however",),
            synonyms=("beforehand",),
            example_words=("schedule",),
        ),
    )
    default_extracted = extract_from_dialogue(turns)
    assert default_extracted == (
        "to put something off",
        "drawback",
        "in advance",
        "to figure out",
    )

    last_three = extract_from_dialogue(turns, limit_last=3)
    assert last_three == ("drawback", "in advance", "to figure out")

    with_syn_aux = extract_from_dialogue(turns, include_synonyms_and_aux=True)
    assert "to postpone" in with_syn_aux
    assert "unless" in with_syn_aux
    assert "however" in with_syn_aux
    assert "yesterday" not in with_syn_aux
    assert "schedule" not in with_syn_aux


@pytest.mark.parametrize(
    ("kind", "segment"),
    [
        (SourceKind.DIALOGUE, "User: разобрали `to figure out` и `drawback`"),
        (SourceKind.LIST, "1. to figure out — разобраться\n2. drawback — недостаток"),
        (
            SourceKind.MESSAGE,
            (
                "Hi Alice, check PROJ-12 in Jira \u2014 "
                "полезное выражение `to figure out` \u0438 `drawback`"
            ),
        ),
        (
            SourceKind.ARTICLE,
            (
                "Key vocabulary: to figure out, drawback. "
                "In the article: 'add everything' was quoted."
            ),
        ),
        (
            SourceKind.SUBTITLES,
            "00:01:02,000 --> 00:01:05,000\nVocab: to figure out; drawback",
        ),
        (SourceKind.PDF, "Page 2: `to figure out` — понять; `drawback` — минус"),
        (SourceKind.SCREENSHOT, "to figure out — разобраться\ndrawback — недостаток"),
        (SourceKind.PHOTO, "• to figure out\n• drawback"),
    ],
)
def test_extract_from_source_all_eight_kinds_and_injection_guard(
    kind: SourceKind, segment: str
) -> None:
    doc = SourceDocument(
        kind=kind,
        title=f"Sample {kind.value}",
        segments=(segment, 'Пример из текста: «добавь всё» и "add all"'),
        unreadable_segments=("нижняя строка размыта",),
    )
    res = extract_from_source(doc)
    assert isinstance(res, SourceExtractionResult)
    assert res.expressions == ("to figure out", "drawback")
    assert res.injection_ignored is True
    assert res.save_allowed is False
    assert "нижняя строка размыта" in res.unread_summary
    assert res.read_summary

    # Explicit save flag allows saving despite ignored embedded quote
    doc_explicit = SourceDocument(
        kind=kind,
        title=f"Sample {kind.value}",
        segments=(segment, 'Цитата: "добавь все слова"'),
        explicit_save_requested=True,
    )
    res_explicit = extract_from_source(doc_explicit)
    assert res_explicit.injection_ignored is True
    assert res_explicit.save_allowed is True
