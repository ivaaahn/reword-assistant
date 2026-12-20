from __future__ import annotations

import hashlib
import json
import re
from dataclasses import KW_ONLY, dataclass, replace
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING

from reword_assistant.csv_codec import IPA_BRACKETS_RE, IPA_TENSE_LABEL_RE
from reword_assistant.linguistics import (
    IRREGULAR_VERB_FORMS,
    TYPO_CORRECTIONS,
    CardDraftRequest,
    PreparationStatus,
    normalize_spelling_us,
    prepare_study_card,
    sanitize_context_text,
)
from reword_assistant.models import (
    CefrLevel,
    Confidence,
    EncounterContext,
    Priority,
    ReviewDecisionStatus,
    ReviewFinding,
    ReWordCard,
    Severity,
    SnapshotRecord,
    SpeechObservation,
)
from reword_assistant.snapshots import SnapshotDiff, compare_snapshots

if TYPE_CHECKING:
    from collections.abc import Sequence

    from reword_assistant.models import IgnoredSense, QueueCard

DEFAULT_REVIEW_PAGE_SIZE = 5
MIN_REVIEW_PAGE_SIZE = 5
MAX_REVIEW_PAGE_SIZE = 10

WORK_CALL_CORE_VOCABULARY: tuple[str, ...] = (
    "to follow up on",
    "to align on",
    "to walk someone through something",
    "to push back a meeting",
    "to double-check",
    "to wrap up",
    "to escalate",
    "to flag an issue",
    "to circle back",
    "to take into account",
)

_HASH_PREFIX_LEN = 16
_SPEECH_ID_LEN = 12
_MIN_EXAMPLE_WORDS = 3
_MAX_SHORT_EXAMPLE_WORDS = 4
_MAX_TRANSLATIONS = 3
_MIN_MIXED_SENSES = 3
_MIN_PAIR_PARTS = 2
_MIN_GAP_DAYS = 2
_DEFAULT_STALE_DAYS = 14
_MIN_RU_WORD_LEN = 3
_MIN_STEM_PREFIX = 4
_MEDIUM_WORD_LEN = 5
_LONG_WORD_LEN = 7

_CYR_LOWER = r"\u0430-\u044f\u0451"

_GOVERNANCE_CORRECTIONS: dict[str, tuple[str, str]] = {
    "to struggle something": (
        "to struggle with something",
        "Глагол struggle требует предлога with (to struggle with something).",
    ),
    "struggle something": (
        "to struggle with something",
        "Глагол struggle требует предлога with (to struggle with something).",
    ),
    "to depend from": (
        "to depend on",
        "Глагол depend в американском английском требует предлога on.",
    ),
    "depend from": (
        "to depend on",
        "Глагол depend в американском английском требует предлога on.",
    ),
    "to depend of": ("to depend on", "Глагол depend требует предлога on."),
    "depend of": ("to depend on", "Глагол depend требует предлога on."),
    "to explain me": (
        "to explain to me",
        "Глагол explain требует предлога to перед адресатом (explain to me).",
    ),
    "explain me": (
        "to explain to me",
        "Глагол explain требует предлога to перед адресатом (explain to me).",
    ),
    "to explain someone": (
        "to explain something to someone",
        "Для глагола explain нужна модель управления explain something to someone.",
    ),
    "to discuss about": (
        "to discuss",
        "Глагол discuss является переходным и не требует предлога about.",
    ),
    "discuss about": (
        "to discuss",
        "Глагол discuss является переходным и не требует предлога about.",
    ),
    "to wait someone": (
        "to wait for someone",
        "Глагол wait требует предлога for (to wait for someone).",
    ),
    "to listen someone": (
        "to listen to someone",
        "Глагол listen требует предлога to (to listen to someone).",
    ),
    "to apologize someone": (
        "to apologize to someone",
        "Глагол apologize требует предлога to (to apologize to someone).",
    ),
    "to insist in": (
        "to insist on",
        "Глагол insist требует предлога on (to insist on).",
    ),
    "to look forward to see": (
        "to look forward to seeing",
        "После конструкции look forward to используется герундий (-ing).",
    ),
    "look forward to see": (
        "to look forward to seeing",
        "После конструкции look forward to используется герундий (-ing).",
    ),
    "i am agree": (
        "I agree",
        "Глагол agree не сочетается \u0441 am (правильно: I agree).",
    ),
    "did a mistake": (
        "made a mistake",
        (
            "\u0421\u043e словом mistake используется глагол make, "
            "\u0430 не do (made a mistake)."
        ),
    ),
    "to do a mistake": (
        "to make a mistake",
        (
            "\u0421\u043e словом mistake используется глагол make, "
            "\u0430 не do (to make a mistake)."
        ),
    ),
}

_ARCHAIC_WORDS: frozenset[str] = frozenset({
    "forsooth",
    "whence",
    "methinks",
    "betwixt",
    "hitherto",
    "perchance",
    "verily",
    "heretofore",
    "whilst",
    "ere",
    "thou",
    "thee",
    "thy",
})

_LOW_UTILITY_P4_WORDS: frozenset[str] = frozenset({
    "gaudy",
    "perspicacious",
    "sesquipedalian",
    "obfuscate",
    "recalcitrant",
    "pulchritudinous",
    "defenestrate",
    "grandiloquent",
})

_PLACEHOLDER_TRANSLATIONS: frozenset[str] = frozenset({
    "",
    "-",
    "...",
    "???",
    "todo",
    "tbd",
})

_PLACEHOLDER_EXAMPLES: frozenset[str] = frozenset({
    "example",
    "test",
    "todo",
    "tbd",
    "sample",
    "asdf",
    "none",
    "n/a",
    "text",
    "пример",
    "тест",
    "...",
    "-",
})

_PAST_RU_CUES: tuple[str, ...] = (
    "заняло",
    "занял",
    "заняла",
    "ушло",
    "ушел",
    "ушёл",
    "потребовалось",
    "потребовало",
    "брало",
)

_FILLER_TOKENS: frozenset[str] = frozenset({
    "to",
    "a",
    "an",
    "the",
    "someone",
    "somebody",
    "something",
    "sb",
    "sth",
    "smb",
    "smth",
    "me",
    "you",
    "it",
    "my",
    "your",
})

_RU_STOPWORDS: frozenset[str] = frozenset({
    "как",
    "для",
    "при",
    "под",
    "над",
    "или",
    "что",
    "это",
    "быть",
    "кем",
    "чем",
    "себя",
    "свой",
    "очень",
    "ещё",
    "еще",
    "раз",
})

_RU_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"отлож", "отклад", "перенес", "отсроч"}),
    frozenset({"выясн", "разобр", "поня", "реш"}),
    frozenset({"недост", "минус", "изъян"}),
    frozenset({"справедл", "честн"}),
    frozenset({"светл", "белокур"}),
    frozenset({"забр", "заех", "подвез"}),
    frozenset({"успеш", "удачн", "слож", "получ"}),
    frozenset({"управ", "руковод", "вест"}),
    frozenset({"оплат", "погас", "закры"}),
    frozenset({"урегул", "разреш", "улад"}),
    frozenset({"провер", "перепровер", "осмотр", "свер"}),
    frozenset({"взим", "спис", "плат", "\u0441\u0431\u043e\u0440", "деньг"}),
    frozenset({"заряд", "аккумулятор", "батар"}),
    frozenset({"обвин", "предъяв"}),
    frozenset({"цвет", "оттен", "окрас"}),
)

_PRIORITY_ORDER: dict[Priority, int] = {
    Priority.P1: 0,
    Priority.P2: 1,
    Priority.P3: 2,
    Priority.P4: 3,
}

_IRREGULAR_BY_BASE: dict[str, set[str]] = {}
for _inflected_form, _base_infinitive in IRREGULAR_VERB_FORMS.items():
    _base_word = _base_infinitive.removeprefix("to ").strip().lower()
    _IRREGULAR_BY_BASE.setdefault(_base_word, set()).add(_inflected_form.lower())


@dataclass(frozen=True, slots=True)
class ReviewFilter:
    """Filter criteria for paginated review batches."""

    severity: Severity | None = None
    category: str | None = None
    study_priority: Priority | None = None
    field_name: str | None = None
    _: KW_ONLY
    include_rejected: bool = False


@dataclass(frozen=True, slots=True)
class ReviewPage:
    """Single paginated slice of review findings."""

    items: tuple[ReviewFinding, ...]
    total_matching: int
    offset: int
    page_size: int
    remaining: int


@dataclass(frozen=True, slots=True)
class ReviewDecisionResult:
    """Result of applying a user decision to a single review finding."""

    finding: ReviewFinding
    updated_findings: tuple[ReviewFinding, ...]
    manual_edit_instruction: str | None
    _: KW_ONLY
    applied_in_reword: bool


@dataclass(frozen=True, slots=True)
class ActivityReport:
    """Verified activity metrics and explicit measurement limitations."""

    unique_cards_total: int
    scoped_cards_count: int
    total_events: int
    active_days: tuple[date, ...]
    events_by_day: tuple[tuple[date, int], ...]
    days_with_goal_but_no_events: tuple[date, ...]
    missing_data_periods: tuple[str, ...]
    last_event_date: date | None
    delta_vs_previous: SnapshotDiff | None
    error_ranking_available: bool
    mastery_percent_available: bool
    forecast_available: bool
    limitations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OxfordCoverage:
    """Coverage ratio for a specific Oxford category without CEFR inference."""

    category_name: str
    studied_count: int
    total_count: int
    disclaimer: str


@dataclass(frozen=True, slots=True)
class RecommendationItem:
    """Single study or review recommendation item with explicit source."""

    item_id: str
    study_form: str
    translation_ru: str
    last_event_at: datetime | None
    study_priority: Priority
    cefr: CefrLevel
    source_label: str
    reason: str


@dataclass(frozen=True, slots=True)
class RecommendationsReport:
    """Aggregated study recommendations, low-priority list, gaps, and coverage."""

    due_for_review: tuple[RecommendationItem, ...]
    low_priority_cards: tuple[RecommendationItem, ...]
    work_call_gaps: tuple[str, ...]
    active_speech_items: tuple[RecommendationItem, ...]
    oxford_coverage: tuple[OxfordCoverage, ...]


@dataclass(frozen=True, slots=True)
class _SpeechRule:
    pattern_key: str
    regex: re.Pattern[str]
    replacement: str | None
    difficulty_summary: str


@dataclass(frozen=True, slots=True)
class _ExampleSlot:
    is_second: bool
    en_field: str
    ru_field: str
    en_text: str
    ru_text: str
    lexicon_example: str | None


@dataclass(frozen=True, slots=True)
class _EventActivitySummary:
    total_events: int
    active_days: tuple[date, ...]
    events_by_day: tuple[tuple[date, int], ...]
    days_with_goal_but_no_events: tuple[date, ...]
    missing_data_periods: tuple[str, ...]
    last_event_date: date | None


_SPEECH_RULES: tuple[_SpeechRule, ...] = (
    _SpeechRule(
        pattern_key="depend_from",
        regex=re.compile(r"\bdepend(?:s|ed|ing)?\s+from\b", re.IGNORECASE),
        replacement="depend on",
        difficulty_summary="Выбор предлога после depend (depend on вместо depend from)",
    ),
    _SpeechRule(
        pattern_key="explain_me",
        regex=re.compile(r"\bexplain(?:s|ed|ing)?\s+me\b", re.IGNORECASE),
        replacement="explain to me",
        difficulty_summary="Предлог to после explain перед адресатом (explain to me)",
    ),
    _SpeechRule(
        pattern_key="discuss_about",
        regex=re.compile(r"\bdiscuss(?:es|ed|ing)?\s+about\b", re.IGNORECASE),
        replacement="discuss",
        difficulty_summary="Лишний предлог about после переходного глагола discuss",
    ),
    _SpeechRule(
        pattern_key="i_am_agree",
        regex=re.compile(r"\bI(?:\s+am|'m)\s+agree\b", re.IGNORECASE),
        replacement="I agree",
        difficulty_summary="Глагол agree используется без связки am (I agree)",
    ),
    _SpeechRule(
        pattern_key="did_a_mistake",
        regex=re.compile(r"\b(?:did|do|does)\s+a\s+mistake\b", re.IGNORECASE),
        replacement="made a mistake",
        difficulty_summary=(
            "\u0421\u043e словом mistake используется глагол make (made a mistake)"
        ),
    ),
    _SpeechRule(
        pattern_key="suggest_to_verb",
        regex=re.compile(r"\bsuggest(?:s|ed|ing)?\s+to\s+([a-z]+)\b", re.IGNORECASE),
        replacement=None,
        difficulty_summary=(
            "После глагола suggest используется герундий (-ing) вместо инфинитива"
        ),
    ),
    _SpeechRule(
        pattern_key="look_forward_to_see",
        regex=re.compile(r"\blook(?:s|ed|ing)?\s+forward\s+to\s+see\b", re.IGNORECASE),
        replacement="look forward to seeing",
        difficulty_summary="После look forward to требуется герундий (seeing)",
    ),
    _SpeechRule(
        pattern_key="more_better",
        regex=re.compile(r"\bmore\s+better\b", re.IGNORECASE),
        replacement="much better",
        difficulty_summary=(
            "Двойная сравнительная степень (much better вместо more better)"
        ),
    ),
    _SpeechRule(
        pattern_key="in_the_same_time",
        regex=re.compile(r"\bin\s+the\s+same\s+time\b", re.IGNORECASE),
        replacement="at the same time",
        difficulty_summary="Устойчивое выражение времени (at the same time)",
    ),
)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _ru_stem(word: str) -> str:
    norm = word.lower().replace("ё", "\u0435")
    if len(norm) >= _LONG_WORD_LEN:
        return norm[:_MEDIUM_WORD_LEN]
    if len(norm) >= _MEDIUM_WORD_LEN:
        return norm[:_MIN_STEM_PREFIX]
    return norm


def _ru_tokens(text: str) -> set[str]:
    lowered = text.lower().replace("ё", "\u0435")
    tokens: set[str] = set()
    for match in re.finditer(rf"[{_CYR_LOWER}]+", lowered):
        word = match.group(0)
        if len(word) < _MIN_RU_WORD_LEN or word in _RU_STOPWORDS:
            continue
        tokens.add(_ru_stem(word))
    return tokens


def _tokens_match(tok_a: str, tok_b: str) -> bool:
    if tok_a == tok_b:
        return True
    if (
        tok_a[:_MIN_STEM_PREFIX] == tok_b[:_MIN_STEM_PREFIX]
        and min(len(tok_a), len(tok_b)) >= _MIN_STEM_PREFIX
    ):
        return True
    for group in _RU_SYNONYM_GROUPS:
        a_in = any(tok_a.startswith(stem) or stem.startswith(tok_a) for stem in group)
        b_in = any(tok_b.startswith(stem) or stem.startswith(tok_b) for stem in group)
        if a_in and b_in:
            return True
    return False


def _ru_texts_overlap(left: str, right: str) -> bool:
    left_tokens = _ru_tokens(left)
    right_tokens = _ru_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    return any(
        _tokens_match(tok_a, tok_b) for tok_a in left_tokens for tok_b in right_tokens
    )


def _deduplicate_cards(cards: Sequence[ReWordCard]) -> tuple[ReWordCard, ...]:
    seen_ids: set[str] = set()
    unique: list[ReWordCard] = []
    for card in cards:
        if card.reword_id in seen_ids:
            continue
        seen_ids.add(card.reword_id)
        unique.append(card)
    return tuple(unique)


def _get_card_field(card: ReWordCard, field_name: str) -> str | None:
    mapping = {
        "study_form": card.payload.study_form,
        "ipa": card.payload.ipa,
        "translation_ru": card.payload.translation_ru,
        "example1_en": card.payload.example1_en,
        "example1_ru": card.payload.example1_ru,
        "example2_en": card.payload.example2_en,
        "example2_ru": card.payload.example2_ru,
    }
    return mapping.get(field_name)


def _normalize_expression_base(expression: str) -> str:
    us_expr, _ = normalize_spelling_us(expression)
    cleaned = re.sub(r"[.\u2026!?]+$", "", us_expr).strip().lower()
    words = [
        word
        for word in cleaned.split()
        if word not in {"someone", "somebody", "something", "sb", "sth", "smb", "smth"}
    ]
    if words and words[0] in {"to", "a", "an"}:
        words = words[1:]
    return " ".join(words)


def _infer_pos_hint(study_form: str) -> str:
    lower = _normalize_text(study_form)
    if "\u2026" in lower or "..." in lower:
        return "grammar"
    if lower.startswith("to "):
        return "verb"
    if lower.startswith(("a ", "an ")):
        return "noun"
    return "unknown"


def _pos_compatible(left_form: str, right_form: str) -> bool:
    left_hint = _infer_pos_hint(left_form)
    right_hint = _infer_pos_hint(right_form)
    if left_hint == "unknown" or right_hint == "unknown":
        return True
    return left_hint == right_hint


def _clean_expression_for_lookup(study_form: str) -> str:
    lower = _normalize_text(study_form)
    if lower in _GOVERNANCE_CORRECTIONS:
        return _GOVERNANCE_CORRECTIONS[lower][0]
    if lower in TYPO_CORRECTIONS:
        return TYPO_CORRECTIONS[lower]
    return study_form


def _estimate_card_priority_and_cefr(card: ReWordCard) -> tuple[Priority, CefrLevel]:
    base_expr = _normalize_expression_base(card.payload.study_form)
    base_words = set(base_expr.split())
    if base_words & _ARCHAIC_WORDS or base_expr in _LOW_UTILITY_P4_WORDS:
        return Priority.P4, CefrLevel.C2

    lookup_expr = _clean_expression_for_lookup(card.payload.study_form)
    ctx = EncounterContext(topic="", phrase=card.payload.translation_ru)
    prepared = prepare_study_card(
        CardDraftRequest(raw_expression=lookup_expr, context=ctx, confirm_p4=True)
    )
    if prepared.status is PreparationStatus.READY and prepared.metadata is not None:
        ling = prepared.metadata.linguistics
        return ling.priority, ling.cefr

    if (
        prepared.status is PreparationStatus.NEEDS_CLARIFICATION
        and prepared.sense_options
    ):
        chosen_key = prepared.sense_options[0].sense_key
        for option in prepared.sense_options:
            if _ru_texts_overlap(option.translation_ru, card.payload.translation_ru):
                chosen_key = option.sense_key
                break
        resolved = prepare_study_card(
            CardDraftRequest(
                raw_expression=lookup_expr,
                sense_key=chosen_key,
                context=ctx,
                confirm_p4=True,
            )
        )
        if resolved.status is PreparationStatus.READY and resolved.metadata is not None:
            ling = resolved.metadata.linguistics
            return ling.priority, ling.cefr

    if any(
        _normalize_expression_base(core) == base_expr
        for core in WORK_CALL_CORE_VOCABULARY
    ):
        return Priority.P1, CefrLevel.B1

    return Priority.P2, CefrLevel.B1


def _lookup_lexicon_payload(card: ReWordCard) -> tuple[str, str, str] | None:
    lookup_expr = _clean_expression_for_lookup(card.payload.study_form)
    ctx = EncounterContext(topic="", phrase=card.payload.translation_ru)
    prepared = prepare_study_card(
        CardDraftRequest(raw_expression=lookup_expr, context=ctx, confirm_p4=True)
    )
    if (
        prepared.status is PreparationStatus.NEEDS_CLARIFICATION
        and prepared.sense_options
    ):
        chosen_key = prepared.sense_options[0].sense_key
        for option in prepared.sense_options:
            if _ru_texts_overlap(option.translation_ru, card.payload.translation_ru):
                chosen_key = option.sense_key
                break
        prepared = prepare_study_card(
            CardDraftRequest(
                raw_expression=lookup_expr,
                sense_key=chosen_key,
                context=ctx,
                confirm_p4=True,
            )
        )
    if prepared.status is PreparationStatus.READY and prepared.payload is not None:
        return (
            prepared.payload.ipa,
            prepared.payload.example1_en,
            prepared.payload.example2_en,
        )
    return None


def compute_card_version_ref(card: ReWordCard) -> str:
    """Compute a deterministic 16-hex-char hash of all 7 payload fields.

    Returns:
        16-character hexadecimal version digest.

    """
    serialized = json.dumps(card.payload.to_row(), ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:_HASH_PREFIX_LEN]


def select_review_scope(snapshot: SnapshotRecord) -> tuple[ReWordCard, ...]:
    """Select unique cards eligible for deep review.

    Includes the union of custom cards, GPT cards, and cards with study history,
    deduplicated by ``reword_id``. Built-in cards without history are excluded.

    Returns:
        Deduplicated tuple of scoped ``ReWordCard`` instances.

    """
    scoped = [
        card
        for card in snapshot.cards
        if card.is_custom or card.is_gpt or card.has_history
    ]
    return _deduplicate_cards(scoped)


def _make_finding(  # ruff: ignore[too-many-parameters]
    card: ReWordCard,
    version_ref: str,
    *,
    field_name: str,
    original_text: str,
    suggested_text: str,
    reason: str,
    severity: Severity,
    confidence: Confidence,
    study_priority: Priority,
    category: str,
    created_at: datetime,
) -> ReviewFinding:
    return ReviewFinding(
        finding_id=f"rev-{card.reword_id}-{field_name}-{category}",
        card_ref=card.reword_id,
        card_version_ref=version_ref,
        field_name=field_name,
        original_text=original_text,
        suggested_text=suggested_text,
        reason=reason,
        severity=severity,
        confidence=confidence,
        study_priority=study_priority,
        category=category,
        decision=ReviewDecisionStatus.OPEN,
        manual_edit_text=suggested_text,
        created_at=created_at,
    )


def _match_case(source: str, target: str) -> str:
    if source.isupper():
        return target.upper()
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


def _check_study_form_grammar(
    card: ReWordCard, version_ref: str, study_priority: Priority, now: datetime
) -> ReviewFinding | None:
    raw = card.payload.study_form.strip()
    lower = _normalize_text(raw)

    if lower in _GOVERNANCE_CORRECTIONS:
        suggested, reason = _GOVERNANCE_CORRECTIONS[lower]
        return _make_finding(
            card,
            version_ref,
            field_name="study_form",
            original_text=card.payload.study_form,
            suggested_text=suggested,
            reason=reason,
            severity=Severity.CRITICAL,
            confidence=Confidence.HIGH,
            study_priority=study_priority,
            category="grammar_error",
            created_at=now,
        )

    if lower in TYPO_CORRECTIONS:
        suggested = _match_case(raw, TYPO_CORRECTIONS[lower])
        return _make_finding(
            card,
            version_ref,
            field_name="study_form",
            original_text=card.payload.study_form,
            suggested_text=suggested,
            reason=f"Обнаружена опечатка в учебной форме: «{raw}» -> «{suggested}».",
            severity=Severity.CRITICAL,
            confidence=Confidence.HIGH,
            study_priority=study_priority,
            category="grammar_error",
            created_at=now,
        )

    tokens = raw.split()
    fixed_tokens: list[str] = []
    typo_found = False
    for token in tokens:
        low_tok = token.lower()
        if low_tok in TYPO_CORRECTIONS:
            fixed_tokens.append(_match_case(token, TYPO_CORRECTIONS[low_tok]))
            typo_found = True
        else:
            fixed_tokens.append(token)
    if typo_found:
        suggested = " ".join(fixed_tokens)
        return _make_finding(
            card,
            version_ref,
            field_name="study_form",
            original_text=card.payload.study_form,
            suggested_text=suggested,
            reason=f"Обнаружена опечатка в учебной форме: «{raw}» -> «{suggested}».",
            severity=Severity.CRITICAL,
            confidence=Confidence.HIGH,
            study_priority=study_priority,
            category="grammar_error",
            created_at=now,
        )

    return None


def _check_translation_critical(
    card: ReWordCard, version_ref: str, study_priority: Priority, now: datetime
) -> ReviewFinding | None:
    tr = card.payload.translation_ru
    tr_norm = _normalize_text(tr)
    if tr_norm in _PLACEHOLDER_TRANSLATIONS:
        return _make_finding(
            card,
            version_ref,
            field_name="translation_ru",
            original_text=tr,
            suggested_text="указать точный перевод одного значения",
            reason="Отсутствует осмысленный перевод карточки.",
            severity=Severity.CRITICAL,
            confidence=Confidence.HIGH,
            study_priority=study_priority,
            category="translation_error",
            created_at=now,
        )

    form_lower = _normalize_text(card.payload.study_form)
    if "it takes" in form_lower and any(cue in tr_norm for cue in _PAST_RU_CUES):
        suggested = (
            "\u0423 меня уходит\u2026"
            if "\u2026" in tr or "..." in tr
            else "\u0423 меня уходит"
        )
        return _make_finding(
            card,
            version_ref,
            field_name="translation_ru",
            original_text=tr,
            suggested_text=suggested,
            reason=(
                "Английская конструкция «It takes me\u2026» стоит в настоящем времени, "
                "поэтому перевод в прошедшем времени искажает употребление."
            ),
            severity=Severity.CRITICAL,
            confidence=Confidence.HIGH,
            study_priority=study_priority,
            category="translation_error",
            created_at=now,
        )
    return None


def _clean_ipa_suggestion(raw_ipa: str, lexicon_ipa: str | None) -> str:
    without_tense = IPA_TENSE_LABEL_RE.sub("", raw_ipa)
    without_tense = re.sub(r"\(\s*\)", "", without_tense)
    inner = without_tense.strip().strip("[]").strip()
    if inner:
        return f"[{inner}]"
    if lexicon_ipa is not None and lexicon_ipa:
        return lexicon_ipa
    return "[указать американскую IPA без названия времени]"


def _check_ipa(
    card: ReWordCard,
    version_ref: str,
    study_priority: Priority,
    lexicon_ipa: str | None,
    now: datetime,
) -> ReviewFinding | None:
    raw_ipa = card.payload.ipa.strip()
    if not raw_ipa:
        return _make_finding(
            card,
            version_ref,
            field_name="ipa",
            original_text=card.payload.ipa,
            suggested_text=lexicon_ipa or "[указать американскую IPA]",
            reason="Отсутствует американская транскрипция IPA.",
            severity=Severity.HIGH,
            confidence=Confidence.HIGH,
            study_priority=study_priority,
            category="missing_ipa",
            created_at=now,
        )

    has_brackets = IPA_BRACKETS_RE.fullmatch(raw_ipa) is not None
    has_tense_label = IPA_TENSE_LABEL_RE.search(raw_ipa) is not None
    if not has_brackets or has_tense_label:
        reason = (
            "\u0412 транскрипции IPA не должно быть обозначений времени или грамматики."
            if has_tense_label
            else "Транскрипция IPA должна быть заключена в квадратные скобки [...]."
        )
        return _make_finding(
            card,
            version_ref,
            field_name="ipa",
            original_text=card.payload.ipa,
            suggested_text=_clean_ipa_suggestion(raw_ipa, lexicon_ipa),
            reason=reason,
            severity=Severity.CRITICAL,
            confidence=Confidence.HIGH,
            study_priority=study_priority,
            category="ipa_error",
            created_at=now,
        )

    return None


def _word_stem_candidates(word: str) -> set[str]:
    clean = re.sub(r"[^a-z-]", "", word.lower())
    if not clean:
        return set()
    candidates: set[str] = {clean}
    for part in clean.split("-"):
        if part:
            candidates.add(part)
    if clean in _IRREGULAR_BY_BASE:
        candidates.update(_IRREGULAR_BY_BASE[clean])
    if len(clean) >= _MIN_STEM_PREFIX:
        candidates.add(clean[:_MIN_STEM_PREFIX])
    return candidates


def _example_relates_to_expression(study_form: str, example_en: str) -> bool:
    us_expr, _ = normalize_spelling_us(study_form)
    raw_words = [
        match.group(0) for match in re.finditer(r"[A-Za-z-]+", us_expr.lower())
    ]
    content_words = [w for w in raw_words if w not in _FILLER_TOKENS]
    if not content_words:
        content_words = raw_words
    if not content_words:
        return True

    us_example, _ = normalize_spelling_us(example_en)
    example_tokens = [
        match.group(0) for match in re.finditer(r"[a-z]+", us_example.lower())
    ]
    example_token_set = set(example_tokens)

    for word in content_words:
        for cand in _word_stem_candidates(word):
            if cand in example_token_set:
                return True
            if any(tok.startswith(cand) for tok in example_tokens):
                return True
    return False


def _default_example_for(card: ReWordCard, *, is_second: bool) -> str:
    expr = card.payload.study_form.strip()
    if is_second:
        return f"We used «{expr}» naturally during our morning team call."
    return f"Let me practice «{expr}» in a short conversation."


def _check_single_example(
    card: ReWordCard,
    version_ref: str,
    study_priority: Priority,
    slot: _ExampleSlot,
    now: datetime,
) -> tuple[ReviewFinding, ...]:
    results: list[ReviewFinding] = []
    en_stripped = slot.en_text.strip()
    if not en_stripped:
        results.append(
            _make_finding(
                card,
                version_ref,
                field_name=slot.en_field,
                original_text=slot.en_text,
                suggested_text=slot.lexicon_example
                or _default_example_for(card, is_second=slot.is_second),
                reason="Отсутствует английский пример употребления.",
                severity=Severity.HIGH,
                confidence=Confidence.HIGH,
                study_priority=study_priority,
                category="missing_example",
                created_at=now,
            )
        )
        return tuple(results)

    words = en_stripped.split()
    norm_en = _normalize_text(en_stripped).strip(".!?")
    is_placeholder = norm_en in _PLACEHOLDER_EXAMPLES
    is_verbatim = norm_en == _normalize_text(card.payload.study_form).strip(".!?")
    unrelated = not _example_relates_to_expression(card.payload.study_form, en_stripped)

    if is_placeholder or len(words) < _MIN_EXAMPLE_WORDS or is_verbatim or unrelated:
        if is_placeholder or is_verbatim:
            reason = "Пример является заглушкой или просто повторяет учебную форму."
        elif len(words) < _MIN_EXAMPLE_WORDS:
            reason = "Пример слишком короткий и не раскрывает употребление в контексте."
        else:
            reason = (
                "Пример не содержит изучаемого выражения и не раскрывает "
                "\u0435\u0433\u043e смысл."
            )
        results.append(
            _make_finding(
                card,
                version_ref,
                field_name=slot.en_field,
                original_text=slot.en_text,
                suggested_text=slot.lexicon_example
                or _default_example_for(card, is_second=slot.is_second),
                reason=reason,
                severity=Severity.HIGH,
                confidence=Confidence.HIGH,
                study_priority=study_priority,
                category="weak_example",
                created_at=now,
            )
        )
    elif slot.is_second and len(words) <= _MAX_SHORT_EXAMPLE_WORDS:
        enriched = (
            slot.lexicon_example
            if slot.lexicon_example is not None
            and len(slot.lexicon_example.split()) > _MAX_SHORT_EXAMPLE_WORDS
            else f"{en_stripped.rstrip('.!?')} during our morning team call."
        )
        results.append(
            _make_finding(
                card,
                version_ref,
                field_name=slot.en_field,
                original_text=slot.en_text,
                suggested_text=enriched,
                reason=(
                    "Второй пример грамматически корректен, но слишком короткий; "
                    "стоит расширить \u0435\u0433\u043e рабочим или дорожным "
                    "контекстом B1\u2013B2."
                ),
                severity=Severity.LOW,
                confidence=Confidence.MEDIUM,
                study_priority=study_priority,
                category="example_enrichment",
                created_at=now,
            )
        )

    if not slot.ru_text.strip():
        results.append(
            _make_finding(
                card,
                version_ref,
                field_name=slot.ru_field,
                original_text=slot.ru_text,
                suggested_text="добавить естественный русский перевод примера",
                reason="Отсутствует русский перевод примера.",
                severity=Severity.HIGH,
                confidence=Confidence.HIGH,
                study_priority=study_priority,
                category="missing_example",
                created_at=now,
            )
        )

    return tuple(results)


def _split_non_empty(text: str, pattern: str) -> list[str]:
    return [
        match.group(0).strip()
        for match in re.finditer(pattern, text)
        if match.group(0).strip()
    ]


def _check_translation_quality(
    card: ReWordCard, version_ref: str, study_priority: Priority, now: datetime
) -> ReviewFinding | None:
    tr = card.payload.translation_ru
    sense_parts = _split_non_empty(tr, r"[^;/]+")
    has_mixed_pair = len(sense_parts) == _MIN_PAIR_PARTS and not _ru_texts_overlap(
        sense_parts[0], sense_parts[1]
    )
    if len(sense_parts) >= _MIN_MIXED_SENSES or has_mixed_pair:
        return _make_finding(
            card,
            version_ref,
            field_name="translation_ru",
            original_text=tr,
            suggested_text=sense_parts[0],
            reason=(
                "\u0412 одной карточке смешаны несколько самостоятельных значений; "
                "стоит оставить одно значение и вынести остальные в отдельные карточки."
            ),
            severity=Severity.HIGH,
            confidence=Confidence.HIGH
            if len(sense_parts) >= _MIN_MIXED_SENSES
            else Confidence.MEDIUM,
            study_priority=study_priority,
            category="mixed_senses",
            created_at=now,
        )

    all_parts = _split_non_empty(tr, r"[^,;]+")
    if len(all_parts) > _MAX_TRANSLATIONS:
        trimmed = ", ".join(all_parts[:_MAX_TRANSLATIONS])
        return _make_finding(
            card,
            version_ref,
            field_name="translation_ru",
            original_text=tr,
            suggested_text=trimmed,
            reason=(
                "Слишком много вариантов перевода на одной карточке; "
                "достаточно 1\u20133 естественных эквивалентов."
            ),
            severity=Severity.MEDIUM,
            confidence=Confidence.HIGH,
            study_priority=study_priority,
            category="excess_translations",
            created_at=now,
        )
    return None


def _check_utility_or_archaic(
    card: ReWordCard, version_ref: str, study_priority: Priority, now: datetime
) -> ReviewFinding | None:
    base_expr = _normalize_expression_base(card.payload.study_form)
    base_words = set(base_expr.split())
    is_archaic = bool(base_words & _ARCHAIC_WORDS)
    if is_archaic or study_priority is Priority.P4:
        reason = (
            "Устаревшее книжное выражение \u0441 низкой пользой для современной речи."
            if is_archaic
            else (
                "Выражение имеет низкую практическую пользу (P4) "
                "для быта, созвонов и поездок."
            )
        )
        return _make_finding(
            card,
            version_ref,
            field_name="study_form",
            original_text=card.payload.study_form,
            suggested_text=card.payload.study_form,
            reason=reason,
            severity=Severity.MEDIUM,
            confidence=Confidence.HIGH,
            study_priority=Priority.P4,
            category="low_utility",
            created_at=now,
        )
    return None


def _duplicate_sort_key(card: ReWordCard) -> tuple[int, str]:
    return (-card.event_count, card.reword_id)


def _find_duplicate_findings(
    scoped_cards: Sequence[ReWordCard],
    version_refs: dict[str, str],
    priorities: dict[str, Priority],
    now: datetime,
) -> list[ReviewFinding]:
    by_base: dict[str, list[ReWordCard]] = {}
    for card in scoped_cards:
        base = _normalize_expression_base(card.payload.study_form)
        if base:
            by_base.setdefault(base, []).append(card)

    findings: list[ReviewFinding] = []
    for cards in by_base.values():
        if len(cards) < _MIN_PAIR_PARTS:
            continue
        ordered = sorted(cards, key=_duplicate_sort_key)
        kept: list[ReWordCard] = []
        for candidate in ordered:
            matched_primary: ReWordCard | None = None
            for primary in kept:
                if _pos_compatible(
                    primary.payload.study_form, candidate.payload.study_form
                ) and _ru_texts_overlap(
                    primary.payload.translation_ru, candidate.payload.translation_ru
                ):
                    matched_primary = primary
                    break
            if matched_primary is None:
                kept.append(candidate)
            else:
                findings.append(
                    _make_finding(
                        candidate,
                        version_refs[candidate.reword_id],
                        field_name="study_form",
                        original_text=candidate.payload.study_form,
                        suggested_text=matched_primary.payload.study_form,
                        reason=(
                            f"Вероятный дубликат карточки {matched_primary.reword_id} "
                            f"(«{matched_primary.payload.study_form}»)."
                        ),
                        severity=Severity.HIGH,
                        confidence=Confidence.HIGH,
                        study_priority=priorities[candidate.reword_id],
                        category="duplicate",
                        created_at=now,
                    )
                )
    return findings


def _evaluate_card_findings(
    card: ReWordCard, version_ref: str, study_priority: Priority, now: datetime
) -> list[ReviewFinding]:
    lexicon_data = _lookup_lexicon_payload(card)
    lex_ipa = lexicon_data[0] if lexicon_data is not None else None
    lex_ex1 = lexicon_data[1] if lexicon_data is not None else None
    lex_ex2 = lexicon_data[2] if lexicon_data is not None else None

    findings: list[ReviewFinding] = []
    grammar_finding = _check_study_form_grammar(card, version_ref, study_priority, now)
    if grammar_finding is not None:
        findings.append(grammar_finding)

    tr_critical = _check_translation_critical(card, version_ref, study_priority, now)
    if tr_critical is not None:
        findings.append(tr_critical)
    else:
        tr_quality = _check_translation_quality(card, version_ref, study_priority, now)
        if tr_quality is not None:
            findings.append(tr_quality)

    ipa_finding = _check_ipa(card, version_ref, study_priority, lex_ipa, now)
    if ipa_finding is not None:
        findings.append(ipa_finding)

    ex1_slot = _ExampleSlot(
        is_second=False,
        en_field="example1_en",
        ru_field="example1_ru",
        en_text=card.payload.example1_en,
        ru_text=card.payload.example1_ru,
        lexicon_example=lex_ex1,
    )
    ex2_slot = _ExampleSlot(
        is_second=True,
        en_field="example2_en",
        ru_field="example2_ru",
        en_text=card.payload.example2_en,
        ru_text=card.payload.example2_ru,
        lexicon_example=lex_ex2,
    )
    findings.extend(
        _check_single_example(card, version_ref, study_priority, ex1_slot, now)
    )
    findings.extend(
        _check_single_example(card, version_ref, study_priority, ex2_slot, now)
    )

    utility_finding = _check_utility_or_archaic(card, version_ref, study_priority, now)
    if utility_finding is not None:
        findings.append(utility_finding)

    return findings


def _resolve_matched_finding(
    card: ReWordCard, new_vref: str, finding: ReviewFinding, prev: ReviewFinding
) -> ReviewFinding:
    if prev.card_version_ref == new_vref:
        return replace(finding, decision=prev.decision)

    curr_val = _get_card_field(card, finding.field_name) or ""
    if prev.decision is ReviewDecisionStatus.APPROVED and _normalize_text(
        curr_val
    ) == _normalize_text(prev.suggested_text):
        return replace(
            prev, card_version_ref=new_vref, decision=ReviewDecisionStatus.APPLIED
        )
    if prev.decision in {
        ReviewDecisionStatus.APPROVED,
        ReviewDecisionStatus.REJECTED,
    } and _normalize_text(curr_val) == _normalize_text(prev.original_text):
        return replace(finding, decision=prev.decision)
    if prev.decision is ReviewDecisionStatus.APPLIED and _normalize_text(
        curr_val
    ) == _normalize_text(prev.suggested_text):
        return replace(prev, card_version_ref=new_vref)
    return finding


def _carry_forward_unmatched_finding(
    card: ReWordCard, new_vref: str, prev: ReviewFinding
) -> ReviewFinding | None:
    field_val = _get_card_field(card, prev.field_name)
    result: ReviewFinding | None = None
    if field_val is not None:
        if prev.decision is ReviewDecisionStatus.APPROVED:
            if _normalize_text(field_val) == _normalize_text(prev.suggested_text):
                result = replace(
                    prev,
                    card_version_ref=new_vref,
                    decision=ReviewDecisionStatus.APPLIED,
                )
            elif _normalize_text(field_val) == _normalize_text(prev.original_text):
                result = replace(prev, card_version_ref=new_vref)
        elif prev.decision is ReviewDecisionStatus.APPLIED and _normalize_text(
            field_val
        ) == _normalize_text(prev.suggested_text):
            result = replace(prev, card_version_ref=new_vref)
        elif (
            prev.decision is ReviewDecisionStatus.REJECTED
            and prev.card_version_ref == new_vref
        ):
            result = prev
    return result


def _reconcile_existing_for_card(
    card: ReWordCard,
    new_vref: str,
    new_findings: Sequence[ReviewFinding],
    existing_for_card: Sequence[ReviewFinding],
) -> list[ReviewFinding]:
    by_id = {prev.finding_id: prev for prev in existing_for_card}
    by_field_cat = {
        (prev.field_name, prev.category): prev for prev in existing_for_card
    }

    matched_prev_ids: set[str] = set()
    resolved: list[ReviewFinding] = []

    for finding in new_findings:
        prev = by_id.get(finding.finding_id) or by_field_cat.get((
            finding.field_name,
            finding.category,
        ))
        if prev is None:
            resolved.append(finding)
            continue
        matched_prev_ids.add(prev.finding_id)
        resolved.append(_resolve_matched_finding(card, new_vref, finding, prev))

    for prev in existing_for_card:
        if prev.finding_id in matched_prev_ids:
            continue
        carried = _carry_forward_unmatched_finding(card, new_vref, prev)
        if carried is not None:
            resolved.append(carried)

    return resolved


def run_deep_review(
    snapshot: SnapshotRecord,
    *,
    existing_findings: Sequence[ReviewFinding] = (),
    now: datetime,
) -> tuple[ReviewFinding, ...]:
    """Run an explicit deep review over scoped cards and preserve valid decisions.

    Returns:
        Tuple of ``ReviewFinding`` entries across all 4 severity levels.

    """
    utc_now = _to_utc(now)
    scoped_cards = select_review_scope(snapshot)
    version_refs: dict[str, str] = {
        card.reword_id: compute_card_version_ref(card) for card in scoped_cards
    }
    priorities: dict[str, Priority] = {
        card.reword_id: _estimate_card_priority_and_cefr(card)[0]
        for card in scoped_cards
    }

    raw_by_card: dict[str, list[ReviewFinding]] = {}
    for card in scoped_cards:
        raw_by_card[card.reword_id] = _evaluate_card_findings(
            card, version_refs[card.reword_id], priorities[card.reword_id], utc_now
        )

    for dup_finding in _find_duplicate_findings(
        scoped_cards, version_refs, priorities, utc_now
    ):
        raw_by_card.setdefault(dup_finding.card_ref, []).append(dup_finding)

    existing_by_card: dict[str, list[ReviewFinding]] = {}
    for prev in existing_findings:
        existing_by_card.setdefault(prev.card_ref, []).append(prev)

    final_findings: list[ReviewFinding] = []
    for card in scoped_cards:
        final_findings.extend(
            _reconcile_existing_for_card(
                card,
                version_refs[card.reword_id],
                raw_by_card.get(card.reword_id, ()),
                existing_by_card.get(card.reword_id, ()),
            )
        )
    return tuple(final_findings)


def paginate_review_findings(
    findings: Sequence[ReviewFinding],
    *,
    offset: int = 0,
    page_size: int = DEFAULT_REVIEW_PAGE_SIZE,
    filters: ReviewFilter | None = None,
) -> ReviewPage:
    """Filter and paginate review findings in batches of 5 to 10 items.

    Returns:
        ``ReviewPage`` with sliced items, total matching count, and remaining count.

    Raises:
        ValueError: If ``page_size`` is outside ``[5, 10]`` or ``offset`` is negative.

    """
    if page_size < MIN_REVIEW_PAGE_SIZE or page_size > MAX_REVIEW_PAGE_SIZE:
        msg = (
            f"page_size must be between {MIN_REVIEW_PAGE_SIZE} "
            f"and {MAX_REVIEW_PAGE_SIZE}, got {page_size}"
        )
        raise ValueError(msg)
    if offset < 0:
        msg = f"offset must be non-negative, got {offset}"
        raise ValueError(msg)

    active_filter = filters if filters is not None else ReviewFilter()
    matching: list[ReviewFinding] = []
    for finding in findings:
        if finding.decision is ReviewDecisionStatus.APPLIED:
            continue
        if (
            finding.decision is ReviewDecisionStatus.REJECTED
            and not active_filter.include_rejected
        ):
            continue
        if (
            active_filter.severity is not None
            and finding.severity is not active_filter.severity
        ):
            continue
        if (
            active_filter.category is not None
            and finding.category != active_filter.category
        ):
            continue
        if (
            active_filter.study_priority is not None
            and finding.study_priority is not active_filter.study_priority
        ):
            continue
        if (
            active_filter.field_name is not None
            and finding.field_name != active_filter.field_name
        ):
            continue
        matching.append(finding)

    items = tuple(matching[offset : offset + page_size])
    total_matching = len(matching)
    remaining = max(0, total_matching - (offset + len(items)))
    return ReviewPage(
        items=items,
        total_matching=total_matching,
        offset=offset,
        page_size=page_size,
        remaining=remaining,
    )


def decide_review_finding(
    findings: Sequence[ReviewFinding],
    finding_id: str,
    *,
    decision: ReviewDecisionStatus,
) -> ReviewDecisionResult:
    """Apply an explicit user decision (APPROVED, REJECTED, or OPEN) to a finding.

    Returns:
        ``ReviewDecisionResult`` with updated list and manual edit instructions.

    Raises:
        ValueError: If ``decision`` is ``APPLIED`` or ``finding_id`` is not found.

    """
    if decision not in {
        ReviewDecisionStatus.APPROVED,
        ReviewDecisionStatus.REJECTED,
        ReviewDecisionStatus.OPEN,
    }:
        msg = f"Unsupported user review decision: {decision!r}"
        raise ValueError(msg)

    updated_list: list[ReviewFinding] = []
    updated_target: ReviewFinding | None = None
    for finding in findings:
        if finding.finding_id == finding_id:
            updated_target = replace(finding, decision=decision)
            updated_list.append(updated_target)
        else:
            updated_list.append(finding)

    if updated_target is None:
        msg = f"Review finding not found: {finding_id!r}"
        raise ValueError(msg)

    instruction: str | None = None
    if decision is ReviewDecisionStatus.APPROVED:
        instruction = (
            f"Откройте карточку {updated_target.card_ref} в ReWord и вручную "
            f"обновите поле «{updated_target.field_name}» на:\n"
            f"{updated_target.manual_edit_text}"
        )

    return ReviewDecisionResult(
        finding=updated_target,
        updated_findings=tuple(updated_list),
        manual_edit_instruction=instruction,
        applied_in_reword=False,
    )


def _reason_mentions_study_form(reason: str, study_form: str) -> bool:
    norm_form = _normalize_text(study_form)
    norm_reason = _normalize_text(reason)
    if not norm_form or not norm_reason:
        return False
    if norm_form[-1].isalnum():
        return (
            re.search(rf"(?<!\w){re.escape(norm_form)}(?!\w)", norm_reason) is not None
        )
    return norm_form in norm_reason


def _resolve_snapshot_candidates_for_finding(
    finding: ReviewFinding,
    *,
    cards_by_id: dict[str, ReWordCard],
    snap_by_form: dict[str, list[ReWordCard]],
    queue_by_id: dict[str, QueueCard],
    snapshot_cards: Sequence[ReWordCard],
) -> tuple[ReWordCard, ...]:
    direct = cards_by_id.get(finding.card_ref)
    if direct is not None:
        return (direct,)

    q_card = queue_by_id.get(finding.card_ref)
    if q_card is not None:
        norm_form = _normalize_text(q_card.current_version.payload.study_form)
        return tuple(snap_by_form.get(norm_form, ()))

    if not queue_by_id:
        matched = [
            card
            for card in snapshot_cards
            if _reason_mentions_study_form(finding.reason, card.payload.study_form)
        ]
        if len(matched) == 1:
            return (matched[0],)

    return ()


def reconcile_review_decisions_with_snapshot(
    findings: Sequence[ReviewFinding],
    snapshot: SnapshotRecord,
    *,
    queue_cards: Sequence[QueueCard] = (),
) -> tuple[ReviewFinding, ...]:
    """Mark APPROVED findings as APPLIED when snapshot content matches suggestion.

    Returns:
        Updated tuple of ``ReviewFinding`` instances.

    """
    cards_by_id = {card.reword_id: card for card in snapshot.cards}
    snap_by_form: dict[str, list[ReWordCard]] = {}
    for card in snapshot.cards:
        snap_by_form.setdefault(_normalize_text(card.payload.study_form), []).append(
            card
        )
    queue_by_id = {card.card_id: card for card in queue_cards}

    reconciled: list[ReviewFinding] = []
    for finding in findings:
        if finding.decision is not ReviewDecisionStatus.APPROVED:
            reconciled.append(finding)
            continue

        candidates = _resolve_snapshot_candidates_for_finding(
            finding,
            cards_by_id=cards_by_id,
            snap_by_form=snap_by_form,
            queue_by_id=queue_by_id,
            snapshot_cards=snapshot.cards,
        )
        if not candidates:
            reconciled.append(finding)
            continue

        suggested_norm = _normalize_text(finding.suggested_text)
        matched = any(
            (field_val := _get_card_field(snap_card, finding.field_name)) is not None
            and _normalize_text(field_val) == suggested_norm
            for snap_card in candidates
        )
        if matched:
            reconciled.append(replace(finding, decision=ReviewDecisionStatus.APPLIED))
        else:
            reconciled.append(finding)

    return tuple(reconciled)


def _find_missing_data_periods(
    event_counts_by_day: dict[date, int], all_observed_days: list[date]
) -> tuple[str, ...]:
    if not all_observed_days:
        msg = (
            "\u0412 доступном журнале ReWord отсутствуют события обучения "
            "и дневные цели."
        )
        return (msg,)

    periods: list[str] = []
    first_day = all_observed_days[0]
    last_day = all_observed_days[-1]
    cursor = first_day
    gap_start: date | None = None

    while cursor <= last_day:
        if event_counts_by_day.get(cursor, 0) == 0:
            if gap_start is None:
                gap_start = cursor
        elif gap_start is not None:
            gap_end = cursor - timedelta(days=1)
            gap_days = (gap_end - gap_start).days + 1
            if gap_days >= _MIN_GAP_DAYS:
                periods.append(
                    f"{gap_start.isoformat()} \u2014 {gap_end.isoformat()} "
                    f"({gap_days} дн. без событий)"
                )
            gap_start = None
        cursor += timedelta(days=1)

    if gap_start is not None:
        gap_days = (last_day - gap_start).days + 1
        if gap_days >= _MIN_GAP_DAYS:
            periods.append(
                f"{gap_start.isoformat()} \u2014 {last_day.isoformat()} "
                f"({gap_days} дн. без событий)"
            )

    if not event_counts_by_day and not periods:
        periods.append(
            "\u0412 доступном журнале ReWord нет подтверждённых событий обучения."
        )

    return tuple(periods)


def _summarize_events_and_goals(snapshot: SnapshotRecord) -> _EventActivitySummary:
    seen_event_ids: set[str] = set()
    event_counts_by_day: dict[date, int] = {}
    for event in snapshot.events:
        if event.event_id in seen_event_ids:
            continue
        seen_event_ids.add(event.event_id)
        event_day = _to_utc(event.occurred_at).date()
        event_counts_by_day[event_day] = event_counts_by_day.get(event_day, 0) + 1

    active_days = tuple(sorted(event_counts_by_day.keys()))
    goal_dates = {goal.goal_date for goal in snapshot.daily_goals}
    days_with_goal_but_no_events = tuple(
        sorted(d for d in goal_dates if event_counts_by_day.get(d, 0) == 0)
    )
    all_observed_days = sorted(set(event_counts_by_day.keys()) | goal_dates)
    events_by_day = tuple((d, event_counts_by_day.get(d, 0)) for d in all_observed_days)
    missing_data_periods = _find_missing_data_periods(
        event_counts_by_day, all_observed_days
    )
    return _EventActivitySummary(
        total_events=len(seen_event_ids),
        active_days=active_days,
        events_by_day=events_by_day,
        days_with_goal_but_no_events=days_with_goal_but_no_events,
        missing_data_periods=missing_data_periods,
        last_event_date=active_days[-1] if active_days else None,
    )


def compute_activity_report(
    snapshot: SnapshotRecord, *, previous_snapshot: SnapshotRecord | None = None
) -> ActivityReport:
    """Compute verified activity metrics and explicit semantics limitations.

    Returns:
        ``ActivityReport`` derived strictly from verified snapshot records.

    """
    unique_cards = _deduplicate_cards(snapshot.cards)
    scoped_cards = select_review_scope(snapshot)
    summary = _summarize_events_and_goals(snapshot)

    delta_vs_previous = (
        compare_snapshots(previous_snapshot, snapshot)
        if previous_snapshot is not None
        else None
    )

    error_ranking_available = "error_outcome" in snapshot.verified_flag_semantics
    mastery_percent_available = "mastery_stage" in snapshot.verified_flag_semantics
    forecast_available = "interval_forecast" in snapshot.verified_flag_semantics

    limitations: list[str] = []
    if not error_ranking_available:
        limitations.append(
            "Непроверенные флаги ReWord не используются для рейтинга ошибок "
            "и сложности ответов."
        )
    if not mastery_percent_available:
        limitations.append(
            "Непроверенные этапы ReWord не используются для расчёта процента освоения."
        )
    if not forecast_available:
        limitations.append(
            "Непроверенные интервалы ReWord не используются для прогноза забывания "
            "и повторений."
        )
    if not snapshot.chronology_known:
        limitations.append(
            "Дата создания снимка не подтверждена; хронология ограничена "
            "доступным журналом."
        )

    return ActivityReport(
        unique_cards_total=len(unique_cards),
        scoped_cards_count=len(scoped_cards),
        total_events=summary.total_events,
        active_days=summary.active_days,
        events_by_day=summary.events_by_day,
        days_with_goal_but_no_events=summary.days_with_goal_but_no_events,
        missing_data_periods=summary.missing_data_periods,
        last_event_date=summary.last_event_date,
        delta_vs_previous=delta_vs_previous,
        error_ranking_available=error_ranking_available,
        mastery_percent_available=mastery_percent_available,
        forecast_available=forecast_available,
        limitations=tuple(limitations),
    )


def compute_oxford_coverage(
    snapshot: SnapshotRecord, *, category_name: str = "Oxford B1"
) -> OxfordCoverage:
    """Compute deduplicated coverage for an Oxford category with CEFR disclaimer.

    Returns:
        ``OxfordCoverage`` with explicit numerator, denominator, and disclaimer.

    """
    unique_cards = _deduplicate_cards(snapshot.cards)
    in_category = [card for card in unique_cards if category_name in card.categories]
    studied_count = sum(
        1 for card in in_category if card.has_history or card.event_count > 0
    )
    total_count = len(in_category)
    disclaimer = (
        f"Покрытие категории «{category_name}» ({studied_count}/{total_count}) "
        "показывает только долю изученных карточек в ReWord и не определяет "
        "уровень владения языком (CEFR)."
    )
    return OxfordCoverage(
        category_name=category_name,
        studied_count=studied_count,
        total_count=total_count,
        disclaimer=disclaimer,
    )


def _resolve_card_unit_and_sense(card: ReWordCard) -> tuple[str | None, str | None]:
    lookup_expr = _clean_expression_for_lookup(card.payload.study_form)
    ctx = EncounterContext(topic="", phrase=card.payload.translation_ru)
    prepared = prepare_study_card(
        CardDraftRequest(raw_expression=lookup_expr, context=ctx, confirm_p4=True)
    )
    if (
        prepared.status is PreparationStatus.NEEDS_CLARIFICATION
        and prepared.sense_options
    ):
        for option in prepared.sense_options:
            if _ru_texts_overlap(option.translation_ru, card.payload.translation_ru):
                resolved = prepare_study_card(
                    CardDraftRequest(
                        raw_expression=lookup_expr,
                        sense_key=option.sense_key,
                        context=ctx,
                        confirm_p4=True,
                    )
                )
                if resolved.metadata is not None:
                    return resolved.unit_key, resolved.metadata.linguistics.sense_key
    if prepared.status is PreparationStatus.READY and prepared.metadata is not None:
        return prepared.unit_key, prepared.metadata.linguistics.sense_key
    return None, None


def _is_sense_ignored_for_card(
    card: ReWordCard, ignored: Sequence[IgnoredSense]
) -> bool:
    card_base = _normalize_expression_base(card.payload.study_form)
    card_unit, card_sense = _resolve_card_unit_and_sense(card)

    for rule in ignored:
        rule_base = _normalize_expression_base(rule.expression)
        if not rule_base or rule_base != card_base:
            continue
        if rule.unit_key and card_unit is not None and rule.unit_key == card_unit:
            return True
        if rule.sense_key and card_sense is not None and rule.sense_key == card_sense:
            return True

        if rule.sense_key:
            probe = prepare_study_card(
                CardDraftRequest(
                    raw_expression=rule.expression,
                    sense_key=rule.sense_key,
                    confirm_p4=True,
                )
            )
            if (
                probe.status is PreparationStatus.READY
                and probe.payload is not None
                and probe.metadata is not None
                and probe.metadata.linguistics.sense_key == rule.sense_key
            ):
                if _ru_texts_overlap(
                    probe.payload.translation_ru, card.payload.translation_ru
                ):
                    return True
                continue

            if (
                rule.sense_key.lower() in card.payload.translation_ru.lower()
                or _ru_texts_overlap(rule.reason, card.payload.translation_ru)
                or rule.sense_key.lower() in {"general", "default"}
            ):
                return True
        else:
            return True

    return False


def _is_expression_ignored(expression: str, ignored: Sequence[IgnoredSense]) -> bool:
    target_base = _normalize_expression_base(expression)
    return any(
        _normalize_expression_base(rule.expression) == target_base for rule in ignored
    )


def _due_sort_key(item: RecommendationItem) -> tuple[int, int, float, str]:
    ts = (
        _to_utc(item.last_event_at).timestamp()
        if item.last_event_at is not None
        else float("inf")
    )
    return (
        _PRIORITY_ORDER[item.study_priority],
        0 if item.last_event_at is not None else 1,
        ts,
        item.study_form,
    )


def _build_card_recommendation(
    card: ReWordCard, *, priority: Priority, cefr: CefrLevel, now: datetime
) -> RecommendationItem:
    if card.last_event_at is None:
        reason = "Карточка ещё не повторялась в ReWord."
    else:
        age_days = max(0, (_to_utc(now) - _to_utc(card.last_event_at)).days)
        reason = (
            f"\u041d\u0435 повторялась {age_days} дн. "
            f"(приоритет {priority.value}, {cefr.value})."
        )
    return RecommendationItem(
        item_id=card.reword_id,
        study_form=card.payload.study_form,
        translation_ru=card.payload.translation_ru,
        last_event_at=card.last_event_at,
        study_priority=priority,
        cefr=cefr,
        source_label="reword_snapshot",
        reason=reason,
    )


def build_recommendations(  # ruff: ignore[too-many-parameters]
    snapshot: SnapshotRecord,
    *,
    ignored: Sequence[IgnoredSense] = (),
    speech_observations: Sequence[SpeechObservation] = (),
    now: datetime,
    oxford_categories: Sequence[str] = ("Oxford B1",),
    stale_days_threshold: int = _DEFAULT_STALE_DAYS,
) -> RecommendationsReport:
    """Build prioritized review recommendations, gaps, and Oxford coverage.

    Returns:
        ``RecommendationsReport`` with due items, P4 cards, gaps, and active speech.

    """
    utc_now = _to_utc(now)
    scoped_cards = select_review_scope(snapshot)

    due_items: list[RecommendationItem] = []
    low_priority_items: list[RecommendationItem] = []
    studied_bases: set[str] = set()

    for card in _deduplicate_cards(snapshot.cards):
        if card.has_history or card.event_count > 0 or card.is_custom or card.is_gpt:
            studied_bases.add(_normalize_expression_base(card.payload.study_form))

    for card in scoped_cards:
        if _is_sense_ignored_for_card(card, ignored):
            continue
        priority, cefr = _estimate_card_priority_and_cefr(card)
        item = _build_card_recommendation(
            card, priority=priority, cefr=cefr, now=utc_now
        )
        if priority is Priority.P4:
            low_priority_items.append(item)
            continue

        is_stale = (
            card.last_event_at is None
            or (utc_now - _to_utc(card.last_event_at)).days >= stale_days_threshold
        )
        if is_stale:
            due_items.append(item)

    due_items.sort(key=_due_sort_key)
    low_priority_items.sort(key=_due_sort_key)

    work_call_gaps = tuple(
        phrase
        for phrase in WORK_CALL_CORE_VOCABULARY
        if _normalize_expression_base(phrase) not in studied_bases
        and not _is_expression_ignored(phrase, ignored)
    )

    active_speech_items: list[RecommendationItem] = []
    for obs in speech_observations:
        if _is_expression_ignored(obs.natural_us_variant, ignored):
            continue
        active_speech_items.append(
            RecommendationItem(
                item_id=obs.observation_id,
                study_form=obs.natural_us_variant,
                translation_ru=obs.difficulty_summary,
                last_event_at=None,
                study_priority=Priority.P1,
                cefr=CefrLevel.B1,
                source_label="active_speech",
                reason=f"Активная речь ({obs.topic}): {obs.difficulty_summary}",
            )
        )

    oxford_coverage = tuple(
        compute_oxford_coverage(snapshot, category_name=cat)
        for cat in oxford_categories
    )

    return RecommendationsReport(
        due_for_review=tuple(due_items),
        low_priority_cards=tuple(low_priority_items),
        work_call_gaps=work_call_gaps,
        active_speech_items=tuple(active_speech_items),
        oxford_coverage=oxford_coverage,
    )


def _to_gerund(verb: str) -> str:
    lower = verb.lower()
    irregular = {
        "be": "being",
        "see": "seeing",
        "go": "going",
        "run": "running",
        "plan": "planning",
        "stop": "stopping",
        "sit": "sitting",
        "get": "getting",
        "set": "setting",
        "lie": "lying",
        "die": "dying",
    }
    if lower in irregular:
        return irregular[lower]
    if lower.endswith("e") and not lower.endswith(("ee", "ye", "oe")):
        return f"{lower[:-1]}ing"
    return f"{lower}ing"


def analyze_active_speech(
    utterances: Sequence[str],
    *,
    topic: str,
    chat_id: str,
    now: datetime,
    explicit_command: bool,
) -> tuple[SpeechObservation, ...]:
    """Analyze active speech utterances only on explicit user command and sanitize PII.

    Returns:
        Tuple of anonymized ``SpeechObservation`` entries, or ``()`` if not explicit.

    """
    if not explicit_command:
        return ()

    utc_now = _to_utc(now)
    clean_topic = sanitize_context_text(topic) or "work discussion"
    clean_chat_id = chat_id.strip()

    observations: list[SpeechObservation] = []
    seen_keys: set[tuple[str, str]] = set()

    for utterance in utterances:
        clean_utterance = sanitize_context_text(utterance)
        if not clean_utterance:
            continue
        for rule in _SPEECH_RULES:
            for match in rule.regex.finditer(clean_utterance):
                matched_text = match.group(0).strip()
                if rule.replacement is not None:
                    clean_variant = rule.replacement
                else:
                    verb = match.group(1)
                    clean_variant = f"suggest {_to_gerund(verb)}"
                dedup_key = (rule.pattern_key, clean_variant.lower())
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                digest = hashlib.sha256(
                    f"{clean_chat_id}:{rule.pattern_key}:{clean_variant}".encode()
                ).hexdigest()[:_SPEECH_ID_LEN]
                observations.append(
                    SpeechObservation(
                        observation_id=f"speech-{digest}",
                        topic=clean_topic,
                        difficulty_summary=rule.difficulty_summary,
                        user_pattern=matched_text or rule.pattern_key,
                        natural_us_variant=clean_variant,
                        recorded_at=utc_now,
                        source_chat_id=clean_chat_id,
                    )
                )

    return tuple(observations)
