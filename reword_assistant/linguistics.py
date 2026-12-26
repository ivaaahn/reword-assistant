from __future__ import annotations

import re
from dataclasses import KW_ONLY, dataclass, replace
from enum import StrEnum, auto
from typing import TYPE_CHECKING

from reword_assistant.csv_codec import validate_card_payload
from reword_assistant.models import (
    CardLinguistics,
    CardMetadata,
    CardPayload,
    CardQueueState,
    CefrLevel,
    EncounterContext,
    MatchDisposition,
    PartOfSpeech,
    Priority,
    SourceKind,
)
from reword_assistant.text_matching import (
    deduplicate_reword_cards,
    infer_pos_hint,
    is_placeholder_translation,
    match_case,
    ru_overlap_stats,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from reword_assistant.models import (
        ExportRecord,
        IgnoredSense,
        QueueCard,
        ReWordCard,
    )

_MAX_CONTEXT_LENGTH = 140
_MIN_PROPER_NAME_LEN = 2
_STRONG_SENSE_COVERAGE = 0.6
_MIN_WEAK_EXAMPLE_WORDS = 3
_MAX_EXTRACTED_WORDS = 7
_MIN_POLYSEMOUS_PARTS = 2
_HIGH_VOCAB_RANK = 999
_DEFAULT_VOCAB_RANK = 99

US_UK_SPELLING_MAP: dict[str, str] = {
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
    "honour": "honor",
    "flavour": "flavor",
    "rumour": "rumor",
    "labour": "labor",
    "neighbour": "neighbor",
    "realise": "realize",
    "recognise": "recognize",
    "apologise": "apologize",
    "metre": "meter",
    "litre": "liter",
    "theatre": "theater",
    "offence": "offense",
}

IRREGULAR_VERB_FORMS: dict[str, str] = {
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
    "ran": "to run",
    "went": "to go",
    "gone": "to go",
    "saw": "to see",
    "seen": "to see",
    "knew": "to know",
    "known": "to know",
    "gave": "to give",
    "given": "to give",
    "found": "to find",
    "kept": "to keep",
    "held": "to hold",
    "felt": "to feel",
    "left": "to leave",
    "met": "to meet",
    "sent": "to send",
    "spent": "to spend",
    "built": "to build",
    "paid": "to pay",
    "sold": "to sell",
    "told": "to tell",
    "understood": "to understand",
    "broke": "to break",
    "broken": "to break",
    "fell": "to fall",
    "fallen": "to fall",
    "forgot": "to forget",
    "forgotten": "to forget",
    "began": "to begin",
    "begun": "to begin",
    "drew": "to draw",
    "drawn": "to draw",
    "grew": "to grow",
    "grown": "to grow",
    "threw": "to throw",
    "thrown": "to throw",
}

TYPO_CORRECTIONS: dict[str, str] = {
    "as the name suggest": "as the name suggests",
    "loose track": "lose track",
    "to loose track": "to lose track",
    "definitly": "definitely",
    "recieve": "receive",
    "to recieve": "to receive",
    "accomodate": "accommodate",
    "to accomodate": "to accommodate",
    "seperate": "separate",
    "occured": "occurred",
    "untill": "until",
    "wierd": "weird",
    "tommorow": "tomorrow",
    "neccessary": "necessary",
    "recomend": "recommend",
}

_FILLER_OBJECTS = frozenset({
    "someone",
    "somebody",
    "something",
    "sb",
    "sth",
    "smb",
    "smth",
})
_FORM_PRACTICE_SENSES = frozenset({"form_practice", "verb_form", "irregular_form"})

# ---------------------------------------------------------------------------
# Privacy Sanitizer (T05, T24)
# ---------------------------------------------------------------------------

_CYR_UPPER = r"\u0410-\u042f\u0401"
_CYR_LOWER = r"\u0430-\u044f\u0451"
_CAP_WORD = rf"[A-Z{_CYR_UPPER}][a-z{_CYR_LOWER}]+"

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_AUTH_HEADER_RE = re.compile(
    r"\b(?:Bearer|Basic)\s+[A-Za-z0-9._\-+/=]{6,}\b", re.IGNORECASE
)
_KEY_TOKEN_RE = re.compile(
    r"\b(?:sk|pk|ghp|gho|ghu|ghs|ghr|xoxb|xoxp|xoxa|xoxr|AIza|AKIA)"
    r"[-_A-Za-z0-9]{8,}\b"
)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9._-]+\b")
_KV_SECRET_RE = re.compile(
    r"\b(?:token|api_key|apikey|secret|auth)\s*[:=]\s*\S+", re.IGNORECASE
)
_HEX_HASH_RE = re.compile(r"\b[0-9a-fA-F]{32,}\b")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_TICKET_ID_RE = re.compile(r"\b[A-Z]{2,10}-\d+\b")
_HASH_ID_RE = re.compile(r"(?<!\w)#\d{3,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})"
    r"[\s.-]\d{2,4}[\s.-]\d{2,4}(?:[\s.-]\d{2,4})?\b"
)
_COMPACT_PHONE_RE = re.compile(r"\+\d{7,15}\b")
_HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.-]+\b")
_TIMESTAMP_RE = re.compile(r"\[\d{1,2}:\d{2}(?::\d{2})?\]")
_GREETING_NAME_RE = re.compile(
    rf"\b(?:Hi|Hello|Hey|Dear|Привет|Здравствуй|Здравствуйте),?\s+"
    rf"{_CAP_WORD}(?:\s+{_CAP_WORD})?[!,.:\s]*"
)
_MARKER_NAME_RE = re.compile(
    rf"\b(?P<marker>(?i:from|by|to|cc|with|ask|tell|ping|email|call|for|about|"
    "от|для|кому|\u0441|\u0441\u043e|\u0443|\u043a"
    r"))\s*:?\s*"
    rf"(?P<name>{_CAP_WORD}(?:\s+{_CAP_WORD})?)"
    r"(?=\s|[,.:;!?]|$)"
)
_TWO_WORD_NAME_RE = re.compile(rf"\b(?P<name>{_CAP_WORD}\s+{_CAP_WORD})\b")
_STANDALONE_WORD_RE = re.compile(
    rf"(?<![A-Za-z{_CYR_UPPER}{_CYR_LOWER}0-9_])"
    rf"([A-Za-z{_CYR_UPPER}{_CYR_LOWER}]+)"
    r"(?:['\u2019]s)?"
    rf"(?![A-Za-z{_CYR_UPPER}{_CYR_LOWER}0-9_])"
)
_TITLE_WORD_RE = re.compile(rf"^{_CAP_WORD}$")
_SENTENCE_START_CHARS = frozenset(".!?:;\n\r([{\"'«\u2014\u2013-")
_CAPITALIZED_ONLY_FIRST_NAMES = frozenset({
    "bob",
    "tom",
    "mark",
    "bill",
    "nick",
    "max",
    "maxim",
    "roman",
    "роман",
    "романа",
    "роману",
    "романом",
    "романе",
})
_PERSON_FIRST_NAMES = frozenset({
    "alice",
    "bob",
    "charlie",
    "dave",
    "david",
    "john",
    "jane",
    "alex",
    "alexander",
    "mike",
    "michael",
    "sarah",
    "emma",
    "anna",
    "elena",
    "maria",
    "olga",
    "kate",
    "katya",
    "peter",
    "paul",
    "tom",
    "nick",
    "ivan",
    "dmitry",
    "sergey",
    "maxim",
    "andrey",
    "roman",
    "anton",
    "igor",
    "oleg",
    "boris",
    "vladimir",
    "natasha",
    "svetlana",
    "tatyana",
    "lisa",
    "laura",
    "emily",
    "mark",
    "bill",
    "max",
    "kevin",
    "brian",
    "james",
    "robert",
    "william",
    "daniel",
    "matthew",
    "steven",
    "andrew",
    "thomas",
    "claire",
    "sophie",
    "chloe",
    "julia",
    "иван",
    "ивана",
    "ивану",
    "иваном",
    "иване",
    "анна",
    "анны",
    "анне",
    "анну",
    "анной",
    "мария",
    "марии",
    "марию",
    "марией",
    "дмитрий",
    "дмитрия",
    "дмитрию",
    "дмитрием",
    "дмитрии",
    "сергей",
    "сергея",
    "сергею",
    "сергеем",
    "\u0441\u0435\u0440\u0433\u0435\u0435",
    "ольга",
    "ольги",
    "ольге",
    "ольгу",
    "ольгой",
    "елена",
    "елены",
    "елене",
    "елену",
    "еленой",
    "алексей",
    "алексея",
    "алексею",
    "алексеем",
    "алексее",
    "пётр",
    "петр",
    "петра",
    "петру",
    "петром",
    "петре",
    "борис",
    "бориса",
    "борису",
    "борисом",
    "борисе",
    "андрей",
    "андрея",
    "андрею",
    "андреем",
    "андрее",
    "максим",
    "максима",
    "максиму",
    "максимом",
    "максиме",
    "наталья",
    "натальи",
    "наталье",
    "наталью",
    "натальей",
    "наташа",
    "наташи",
    "наташе",
    "наташу",
    "наташей",
    "светлана",
    "светланы",
    "светлане",
    "светлану",
    "светланой",
    "татьяна",
    "татьяны",
    "татьяне",
    "татьяну",
    "татьяной",
    "владимир",
    "владимира",
    "владимиру",
    "владимиром",
    "владимире",
    "игорь",
    "игоря",
    "игорю",
    "игорем",
    "игоре",
    "олег",
    "олега",
    "олегу",
    "олегом",
    "олеге",
    "виктор",
    "виктора",
    "виктору",
    "виктором",
    "викторе",
    "екатерина",
    "екатерины",
    "екатерине",
    "екатерину",
    "екатериной",
    "катя",
    "кати",
    "кате",
    "катю",
    "катей",
    "павел",
    "павла",
    "павлу",
    "павлом",
    "павле",
    "михаил",
    "михаила",
    "михаилу",
    "михаилом",
    "михаиле",
    "роман",
    "романа",
    "роману",
    "романом",
    "романе",
    "антон",
    "антона",
    "антону",
    "антоном",
    "антоне",
})
_NON_PERSON_PROPER_NOUNS = frozenset({
    "i",
    "i'm",
    "i'll",
    "i've",
    "i'd",
    "i\u2019m",
    "i\u2019ll",
    "i\u2019ve",
    "i\u2019d",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "reword",
    "gpt",
    "chatgpt",
    "codex",
    "oxford",
    "english",
    "russian",
    "american",
    "british",
    "terminal",
    "arrivals",
    "departures",
    "api",
    "csv",
    "pdf",
    "ipa",
    "cefr",
    "iphone",
    "mac",
    "ios",
    "google",
    "drive",
    "sqlite",
    "user",
    "assistant",
    "page",
    "sample",
    "vocab",
    "vocabulary",
    "q1",
    "q2",
    "q3",
    "q4",
})
_INTERNAL_SYSTEMS_RE = re.compile(
    rf"(?<![A-Za-z{_CYR_UPPER}{_CYR_LOWER}0-9])(?:"
    r"Jira|Confluence|Slack|Salesforce|SAP|Prod-DB|ProdDB|Staging-DB|"
    r"InternalWiki|Internal-Wiki|GitLab|GitHub|Bitbucket|Asana|Trello|"
    r"Notion|Linear|Datadog|PagerDuty|ServiceNow|Workday|Zendesk|"
    r"Kibana|Grafana|Jenkins|Okta|Mattermost|YouTrack|Redmine|"
    r"Яндекс\s+\u0422\u0440\u0435\u043a\u0435\u0440|\u0411\u0438\u0442\u0440\u0438\u043a\u044124"
    rf")(?![A-Za-z{_CYR_UPPER}{_CYR_LOWER}0-9])",
    re.IGNORECASE,
)
_EMAIL_HEADER_PREFIX_RE = re.compile(
    r"(?:^|\s)(?:Subject|From|To|Date|Сообщение|Тема)\s*:\s*", re.IGNORECASE
)


def _strip_marker_name(match: re.Match[str]) -> str:
    start, end = match.span("name")
    name = match.string[start:end]
    first_word = name.split()[0].lower()
    if first_word in _NON_PERSON_PROPER_NOUNS:
        return match.group(0)
    return " "


def _strip_two_word_name(match: re.Match[str]) -> str:
    start, end = match.span("name")
    name = match.string[start:end]
    if any(word.lower() in _NON_PERSON_PROPER_NOUNS for word in name.split()):
        return match.group(0)
    return " "


def _strip_person_and_proper_names(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        start, end = match.span(1)
        word = match.string[start:end]
        lower = word.lower()
        if lower in _NON_PERSON_PROPER_NOUNS:
            return match.group(0)
        if lower in _PERSON_FIRST_NAMES and (
            lower not in _CAPITALIZED_ONLY_FIRST_NAMES or word[:1].isupper()
        ):
            return " "
        if (
            len(word) >= _MIN_PROPER_NAME_LEN
            and _TITLE_WORD_RE.fullmatch(word) is not None
        ):
            prefix = text[: match.start()].rstrip()
            is_sentence_start = not prefix or prefix[-1] in _SENTENCE_START_CHARS
            if not is_sentence_start:
                return " "
        return match.group(0)

    return _STANDALONE_WORD_RE.sub(_replace, text)


def _truncate_phrase(text: str, max_len: int = _MAX_CONTEXT_LENGTH) -> str:
    if len(text) <= max_len:
        return text
    cutoff = max_len - 1
    candidate = text[:cutoff].rstrip()
    last_space = candidate.rfind(" ")
    if last_space > max_len // 2:
        candidate = candidate[:last_space].rstrip(" ,;:-")
    return f"{candidate}\u2026"


def sanitize_context_text(text: str) -> str:
    """Strip PII, internal IDs, system names, and collapse correspondence.

    Returns:
        An anonymized single-line phrase of at most 140 characters.

    """
    raw = text.strip()
    if not raw:
        return ""

    cleaned = raw.replace(">", " ")
    for pattern in (
        _URL_RE,
        _EMAIL_RE,
        _AUTH_HEADER_RE,
        _KEY_TOKEN_RE,
        _JWT_RE,
        _KV_SECRET_RE,
        _UUID_RE,
        _HEX_HASH_RE,
        _TICKET_ID_RE,
        _HASH_ID_RE,
        _PHONE_RE,
        _COMPACT_PHONE_RE,
        _HANDLE_RE,
        _TIMESTAMP_RE,
        _GREETING_NAME_RE,
        _INTERNAL_SYSTEMS_RE,
    ):
        cleaned = pattern.sub(" ", cleaned)

    cleaned = _MARKER_NAME_RE.sub(_strip_marker_name, cleaned)
    cleaned = _TWO_WORD_NAME_RE.sub(_strip_two_word_name, cleaned)
    cleaned = _strip_person_and_proper_names(cleaned)
    cleaned = _EMAIL_HEADER_PREFIX_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:])\s*([,;:.!?])", r"\2", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(
        r"\b(?:in|at|on|via|and|or)\s*(?=[,.;:!?\u2013\u2014-]|$)", "", cleaned
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-")
    return _truncate_phrase(cleaned)


def sanitize_encounter_context(
    topic: str, phrase: str, chat_id: str = ""
) -> EncounterContext:
    """Build an EncounterContext with sanitized topic and phrase.

    Returns:
        Sanitized EncounterContext instance without raw chat_id.

    """
    _ = chat_id
    clean_topic = sanitize_context_text(topic)
    if topic.strip() and not clean_topic:
        clean_topic = "work context"
    clean_phrase = sanitize_context_text(phrase)
    if phrase.strip() and not clean_phrase:
        clean_phrase = "anonymized context"
    return EncounterContext(topic=clean_topic, phrase=clean_phrase, chat_id="")


# ---------------------------------------------------------------------------
# Canonical Unit Keys & Normalization (T06)
# ---------------------------------------------------------------------------


def normalize_spelling_us(expression: str) -> tuple[str, str | None]:
    """Normalize UK spelling variants to US English, keeping original UK form.

    Returns:
        Tuple of ``(us_form, british_variant_or_none)``.

    """
    collapsed = " ".join(expression.split())
    if not collapsed:
        return ("", None)

    changed = False
    normalized_parts: list[str] = []
    for match in re.finditer(r"[A-Za-z]+|[^A-Za-z]+", collapsed):
        part = match.group(0)
        lower = part.lower()
        if lower in US_UK_SPELLING_MAP:
            normalized_parts.append(match_case(part, US_UK_SPELLING_MAP[lower]))
            changed = True
        else:
            normalized_parts.append(part)

    us_form = "".join(normalized_parts)
    if not changed:
        return (us_form, None)
    return (us_form, collapsed)


def _strip_verb_markers(words: list[str]) -> list[str]:
    if words and words[0] == "to":
        words = words[1:]
    return [word for word in words if word not in _FILLER_OBJECTS]


def _normalize_expression_for_key(
    expression: str, part_of_speech: PartOfSpeech, *, keep_inflected_form: bool
) -> str:
    us_expr, _ = normalize_spelling_us(expression)
    cleaned = re.sub(r"[.\u2026!?]+$", "", us_expr).strip().lower()
    words = cleaned.split()
    if not words:
        return ""

    if part_of_speech in {PartOfSpeech.VERB, PartOfSpeech.PHRASAL_VERB}:
        words = _strip_verb_markers(words)
        if (
            not keep_inflected_form
            and len(words) == 1
            and words[0] in IRREGULAR_VERB_FORMS
        ):
            base_words = IRREGULAR_VERB_FORMS[words[0]].split()
            words = _strip_verb_markers(base_words)
    elif (
        part_of_speech == PartOfSpeech.NOUN
        and len(words) > 1
        and words[0] in {"a", "an"}
    ):
        words = words[1:]

    return " ".join(words)


def canonicalize_unit_key(
    expression: str, part_of_speech: PartOfSpeech, sense_key: str
) -> str:
    """Build canonical unit key preserving POS, sense, hyphens, and US/UK merge.

    Returns:
        Canonical string identifier for the study unit.

    """
    norm_sense = " ".join(sense_key.strip().lower().split()) or "default"
    keep_inflected = norm_sense in _FORM_PRACTICE_SENSES or norm_sense.startswith(
        "form:"
    )
    norm_expr = _normalize_expression_for_key(
        expression, part_of_speech, keep_inflected_form=keep_inflected
    )
    return f"{part_of_speech.value}:{norm_expr}:{norm_sense}"


# ---------------------------------------------------------------------------
# Card Preparation (T03, T08, Issue 03)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SenseOption:
    sense_key: str
    translation_ru: str
    gloss: str


class PreparationStatus(StrEnum):
    READY = auto()
    NEEDS_CLARIFICATION = auto()
    NEEDS_P4_CONFIRMATION = auto()
    FAILED = auto()


@dataclass(frozen=True, slots=True)
class SuppliedCardDraft:
    payload: CardPayload
    linguistics: CardLinguistics


@dataclass(frozen=True, slots=True)
class CardDraftRequest:
    raw_expression: str
    sense_key: str | None = None
    context: EncounterContext | None = None
    _: KW_ONLY
    confirm_p4: bool = False
    special_form_practice: bool = False
    part_of_speech: PartOfSpeech | None = None
    preferred_examples: tuple[tuple[str, str], ...] = ()
    supplied_card: SuppliedCardDraft | None = None


@dataclass(frozen=True, slots=True)
class PreparedCardResult:
    status: PreparationStatus
    payload: CardPayload | None = None
    metadata: CardMetadata | None = None
    unit_key: str | None = None
    typo_correction: tuple[str, str] | None = None
    sense_options: tuple[SenseOption, ...] = ()
    p4_explanation: str = ""
    error_reason: str = ""


@dataclass(frozen=True, slots=True)
class _LexiconSense:
    sense_key: str
    study_form: str
    ipa: str
    translation_ru: str
    gloss: str
    example1_en: str
    example1_ru: str
    example2_en: str
    example2_ru: str
    priority: Priority
    cefr: CefrLevel
    part_of_speech: PartOfSpeech
    _: KW_ONLY
    frequency_note: str = ""
    explanation: str = ""
    grammar_rule: str = ""
    synonyms: tuple[str, ...] = ()
    antonyms: tuple[str, ...] = ()
    common_mistakes: tuple[str, ...] = ()
    context_keywords: tuple[str, ...] = ()


_LEXICON: dict[str, tuple[_LexiconSense, ...]] = {
    "charge": (
        _LexiconSense(
            sense_key="charge_fee",
            study_form="to charge",
            ipa="[tu t\u0283\u0251rd\u0292]",
            translation_ru="взимать плату; брать деньги",
            gloss="требовать оплату за услугу или товар",
            example1_en="Do they charge for parking here?",
            example1_ru="Здесь берут плату за парковку?",
            example2_en=("The hotel does not charge an extra fee for late check-in."),
            example2_ru=(
                "Отель \u043d\u0435 взимает дополнительную плату за поздний заезд."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.VERB,
            context_keywords=(
                "fee",
                "bill",
                "hotel",
                "pay",
                "price",
                "плат",
                "счёт",
                "оплат",
            ),
        ),
        _LexiconSense(
            sense_key="charge_battery",
            study_form="to charge",
            ipa="[tu t\u0283\u0251rd\u0292]",
            translation_ru="заряжать (устройство, аккумулятор)",
            gloss="подключать телефон или батарею к питанию",
            example1_en="I need to charge my phone.",
            example1_ru="Мне нужно зарядить телефон.",
            example2_en=("Remember to charge your laptop before the morning flight."),
            example2_ru=("\u041d\u0435 забудь зарядить ноутбук перед утренним рейсом."),
            priority=Priority.P1,
            cefr=CefrLevel.A2,
            part_of_speech=PartOfSpeech.VERB,
            context_keywords=(
                "battery",
                "phone",
                "laptop",
                "charger",
                "аккумулятор",
                "заряд",
            ),
        ),
        _LexiconSense(
            sense_key="charge_accuse",
            study_form="to charge someone with something",
            ipa=(
                "[tu t\u0283\u0251rd\u0292 \u02c8s\u028cmw\u028cn "
                "w\u026a\u00f0 \u02c8s\u028cm\u03b8\u026a\u014b]"
            ),
            translation_ru="обвинять, предъявлять обвинение",
            gloss="официально обвинять в нарушении или проступке",
            example1_en="They charged him with theft.",
            example1_ru="\u0415\u0433\u043e обвинили в краже.",
            example2_en="The regulator decided to charge the company with fraud.",
            example2_ru=(
                "Регулятор решил предъявить компании обвинение в мошенничестве."
            ),
            priority=Priority.P3,
            cefr=CefrLevel.C1,
            part_of_speech=PartOfSpeech.VERB,
            context_keywords=("crime", "court", "police", "fraud", "обвин", "суд"),
        ),
    ),
    "fair": (
        _LexiconSense(
            sense_key="fair_just",
            study_form="fair",
            ipa="[f\u025br]",
            translation_ru="справедливый, честный",
            gloss="поступающий по справедливости; обоснованный",
            example1_en="That sounds like a fair deal.",
            example1_ru="Звучит как честная сделка.",
            example2_en="We tried to make a fair decision for the whole team.",
            example2_ru="Мы постарались принять справедливое решение для всей команды.",
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.ADJECTIVE,
            context_keywords=(
                "deal",
                "decision",
                "price",
                "treat",
                "справедлив",
                "честн",
            ),
        ),
        _LexiconSense(
            sense_key="fair_light",
            study_form="fair",
            ipa="[f\u025br]",
            translation_ru="светлый (\u043e волосах, коже)",
            gloss="светловолосый или светлокожий",
            example1_en="She has fair hair and blue eyes.",
            example1_ru="\u0423 неё светлые волосы и голубые глаза.",
            example2_en=(
                "People with fair skin need stronger sunscreen on a beach trip."
            ),
            example2_ru=(
                "Людям \u0441\u043e светлой кожей нужен более сильный крем "
                "\u043e\u0442 солнца в поездке."
            ),
            priority=Priority.P2,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.ADJECTIVE,
            context_keywords=(
                "hair",
                "skin",
                "complexion",
                "eyes",
                "светл",
                "волос",
                "кож",
            ),
        ),
        _LexiconSense(
            sense_key="fair_event",
            study_form="a fair",
            ipa="[\u0259 f\u025br]",
            translation_ru="ярмарка, выставка",
            gloss="открытое мероприятие \u0441 товарами или стендами",
            example1_en="We visited a book fair downtown.",
            example1_ru="Мы побывали на книжной ярмарке в центре.",
            example2_en=(
                "Our team is presenting a new product at the job fair next week."
            ),
            example2_ru=(
                "Наша команда представляет новый продукт на ярмарке вакансий."
            ),
            priority=Priority.P2,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.NOUN,
            context_keywords=("book", "job", "trade", "stall", "ярмарк", "выставк"),
        ),
    ),
    "work out": (
        _LexiconSense(
            sense_key="work_out_exercise",
            study_form="to work out",
            ipa="[tu w\u025crk a\u028at]",
            translation_ru="тренироваться, заниматься спортом",
            gloss="делать физические упражнения",
            example1_en="I work out three times a week.",
            example1_ru="Я тренируюсь три раза в неделю.",
            example2_en=("She prefers to work out early in the morning before work."),
            example2_ru="Она предпочитает тренироваться рано утром до работы.",
            priority=Priority.P1,
            cefr=CefrLevel.A2,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
            context_keywords=("gym", "exercise", "sport", "fitness", "тренир", "спорт"),
        ),
        _LexiconSense(
            sense_key="work_out_succeed",
            study_form="to work out",
            ipa="[tu w\u025crk a\u028at]",
            translation_ru="сложиться удачно, получиться",
            gloss="благополучно разрешиться или сработать",
            example1_en="I hope everything works out well.",
            example1_ru="Надеюсь, всё сложится хорошо.",
            example2_en="The travel plan worked out even better than we expected.",
            example2_ru="План поездки сложился даже удачнее, чем мы ожидали.",
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
            context_keywords=("plan", "well", "hope", "luck", "слож", "удачн", "получ"),
        ),
        _LexiconSense(
            sense_key="work_out_solve",
            study_form="to work something out",
            ipa="[tu w\u025crk \u02c8s\u028cm\u03b8\u026a\u014b a\u028at]",
            translation_ru="разобраться, продумать решение",
            gloss="найти решение задачи или договориться \u043e деталях",
            example1_en="Let's work this out together.",
            example1_ru="Давай разберёмся \u0441 этим вместе.",
            example2_en=(
                "We need to work out the budget details before Friday's call."
            ),
            example2_ru=("Нам нужно продумать детали бюджета до пятничного созвона."),
            priority=Priority.P1,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
            context_keywords=(
                "details",
                "problem",
                "budget",
                "math",
                "разобр",
                "решен",
            ),
        ),
    ),
    "run": (
        _LexiconSense(
            sense_key="run_move",
            study_form="to run",
            ipa="[tu r\u028cn]",
            translation_ru="бежать, бегать",
            gloss="быстро передвигаться пешком",
            example1_en="I run in the park every morning.",
            example1_ru="Я бегаю в парке каждое утро.",
            example2_en="We had to run to catch the last airport shuttle.",
            example2_ru=("Нам пришлось бежать, чтобы успеть на последний шаттл."),
            priority=Priority.P1,
            cefr=CefrLevel.A1,
            part_of_speech=PartOfSpeech.VERB,
            context_keywords=(
                "jog",
                "park",
                "morning",
                "mile",
                "\u0431\u0435\u0433",
                "парк",
            ),
        ),
        _LexiconSense(
            sense_key="run_manage",
            study_form="to run",
            ipa="[tu r\u028cn]",
            translation_ru="управлять, руководить",
            gloss="вести бизнес, проект или процесс",
            example1_en="She runs a small design studio.",
            example1_ru="Она руководит небольшой дизайн-студией.",
            example2_en=(
                "Running an international project requires clear communication."
            ),
            example2_ru=(
                "Управление международным проектом требует ясной коммуникации."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.VERB,
            context_keywords=(
                "company",
                "team",
                "business",
                "project",
                "управ",
                "руковод",
            ),
        ),
        _LexiconSense(
            sense_key="run_software",
            study_form="to run",
            ipa="[tu r\u028cn]",
            translation_ru="запускать, работать (\u043e программе)",
            gloss="выполнять код или программу на устройстве",
            example1_en="Does this app run on iPhone?",
            example1_ru="Это приложение работает на iPhone?",
            example2_en=("Please run the local tests before opening a merge request."),
            example2_ru=(
                "Пожалуйста, запусти локальные тесты перед отправкой изменений."
            ),
            priority=Priority.P2,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.VERB,
            context_keywords=("app", "script", "code", "server", "программ", "запуст"),
        ),
    ),
    "settle": (
        _LexiconSense(
            sense_key="settle_resolve",
            study_form="to settle",
            ipa="[tu \u02c8s\u025bt\u0259l]",
            translation_ru="урегулировать, решить (спор)",
            gloss="прийти к согласию и закрыть конфликт",
            example1_en="They settled the argument quickly.",
            example1_ru="Они быстро уладили спор.",
            example2_en="Both sides met to settle the contract dispute calmly.",
            example2_ru=(
                "\u041e\u0431\u0435 стороны встретились, чтобы спокойно "
                "урегулировать спор."
            ),
            priority=Priority.P2,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.VERB,
            context_keywords=("dispute", "argument", "issue", "спор", "урегул", "улад"),
        ),
        _LexiconSense(
            sense_key="settle_pay",
            study_form="to settle",
            ipa="[tu \u02c8s\u025bt\u0259l]",
            translation_ru="оплатить, закрыть счёт",
            gloss="полностью погасить счёт или задолженность",
            example1_en="Let me settle the bill.",
            example1_ru="Позволь мне оплатить счёт.",
            example2_en="Guests usually settle their hotel balance at check-out.",
            example2_ru="Гости обычно закрывают гостиничный счёт при выезде.",
            priority=Priority.P2,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.VERB,
            context_keywords=(
                "bill",
                "invoice",
                "tab",
                "balance",
                "счёт",
                "оплат",
                "погас",
            ),
        ),
        _LexiconSense(
            sense_key="settle_move",
            study_form="to settle",
            ipa="[tu \u02c8s\u025bt\u0259l]",
            translation_ru="обосноваться, поселиться",
            gloss="переехать и устроиться на новом месте",
            example1_en="They settled in a quiet neighborhood.",
            example1_ru="Они обосновались в тихом районе.",
            example2_en="It took a few months to settle into the new city.",
            example2_ru=(
                "Потребовалось несколько месяцев, чтобы обжиться в новом городе."
            ),
            priority=Priority.P2,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.VERB,
            context_keywords=("city", "country", "town", "live", "посел", "обосн"),
        ),
    ),
    "pitch": (
        _LexiconSense(
            sense_key="pitch_present",
            study_form="to pitch",
            ipa="[tu p\u026at\u0283]",
            translation_ru="презентовать идею, предлагать",
            gloss="коротко и убедительно представить проект или предложение",
            example1_en="We will pitch our idea tomorrow.",
            example1_ru="Мы презентуем нашу идею завтра.",
            example2_en=(
                "She pitched the new workflow to the leadership team on Tuesday."
            ),
            example2_ru=(
                "\u0412\u043e вторник она предложила новый процесс руководству."
            ),
            priority=Priority.P2,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.VERB,
            context_keywords=("idea", "investor", "deck", "client", "презент", "иде"),
        ),
        _LexiconSense(
            sense_key="pitch_tone",
            study_form="pitch",
            ipa="[p\u026at\u0283]",
            translation_ru="высота тона, интонация",
            gloss="высота звука в голосе или музыке",
            example1_en="He lowered the pitch of his voice.",
            example1_ru="Он понизил тон голоса.",
            example2_en="Natural pitch variation makes spoken English sound clearer.",
            example2_ru=(
                "Естественная смена интонации делает английскую речь понятнее."
            ),
            priority=Priority.P3,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.NOUN,
            context_keywords=(
                "voice",
                "music",
                "tone",
                "sound",
                "тон",
                "голос",
                "звук",
            ),
        ),
        _LexiconSense(
            sense_key="pitch_tent",
            study_form="to pitch",
            ipa="[tu p\u026at\u0283]",
            translation_ru="ставить (палатку)",
            gloss="устанавливать палатку на природе",
            example1_en="Let's pitch the tent before dark.",
            example1_ru="Давай поставим палатку до темноты.",
            example2_en="We pitched our camp near the lake during the weekend hike.",
            example2_ru=(
                "Мы разбили лагерь \u0443 озера \u0432\u043e время "
                "\u043f\u043e\u0445\u043e\u0434\u0430 на выходных."
            ),
            priority=Priority.P3,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.VERB,
            context_keywords=("tent", "camp", "hike", "палатк", "лагер"),
        ),
    ),
    "check out": (
        _LexiconSense(
            sense_key="check_out_inspect",
            study_form="to check out",
            ipa="[tu t\u0283\u025bk a\u028at]",
            translation_ru="проверить, посмотреть",
            gloss="ознакомиться \u0441 чем-то или проверить информацию",
            example1_en="Check out this new cafe.",
            example1_ru="Загляни в это новое кафе.",
            example2_en="Please check out the updated schedule before our call.",
            example2_ru=("Пожалуйста, посмотри обновлённое расписание перед созвоном."),
            priority=Priority.P1,
            cefr=CefrLevel.A2,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
            context_keywords=("look", "see", "new", "schedule", "посмотр", "провер"),
        ),
        _LexiconSense(
            sense_key="check_out_hotel",
            study_form="to check out",
            ipa="[tu t\u0283\u025bk a\u028at]",
            translation_ru="выселиться из отеля",
            gloss="оформить выезд из гостиницы и сдать ключ",
            example1_en="We have to check out by eleven.",
            example1_ru="Мы должны выселиться до одиннадцати.",
            example2_en=("I asked the front desk if we could check out an hour later."),
            example2_ru=("Я спросил на ресепшене, можно ли выехать на час позже."),
            priority=Priority.P1,
            cefr=CefrLevel.A2,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
            context_keywords=(
                "hotel",
                "room",
                "key",
                "checkout",
                "отел",
                "гостиниц",
                "высел",
            ),
        ),
    ),
    "gaudy": (
        _LexiconSense(
            sense_key="gaudy_showy",
            study_form="gaudy",
            ipa="[\u02c8\u0261\u0254di]",
            translation_ru="кричащий, безвкусно яркий",
            gloss="слишком пёстрый и вычурный",
            example1_en="The neon sign looked a bit gaudy.",
            example1_ru="Неоновая вывеска выглядела немного безвкусно яркой.",
            example2_en="They replaced the gaudy lobby decor with minimal lighting.",
            example2_ru="Они заменили кричащий декор холла на сдержанное освещение.",
            priority=Priority.P4,
            cefr=CefrLevel.C2,
            part_of_speech=PartOfSpeech.ADJECTIVE,
            explanation=(
                "Редкое оценочное прилагательное, которое редко требуется в "
                "повседневной речи, поездках и на рабочих созвонах."
            ),
        ),
    ),
    "perspicacious": (
        _LexiconSense(
            sense_key="perspicacious_sharp",
            study_form="perspicacious",
            ipa="[\u02ccp\u025crsp\u026a\u02c8ke\u026a\u0283\u0259s]",
            translation_ru="проницательный",
            gloss="книжное слово для описания тонкой наблюдательности",
            example1_en="She made a perspicacious remark.",
            example1_ru="Она сделала проницательное замечание.",
            example2_en=(
                "His perspicacious analysis helped spot the hidden risk early."
            ),
            example2_ru=(
                "\u0415\u0433\u043e проницательный разбор помог рано "
                "заметить скрытый риск."
            ),
            priority=Priority.P4,
            cefr=CefrLevel.C2,
            part_of_speech=PartOfSpeech.ADJECTIVE,
            explanation=(
                "Книжное слово уровня C2; в живой речи \u0435\u0433\u043e обычно "
                "заменяют более естественные sharp или insightful."
            ),
        ),
    ),
    "sesquipedalian": (
        _LexiconSense(
            sense_key="sesquipedalian_wordy",
            study_form="sesquipedalian",
            ipa="[\u02ccs\u025bskw\u026ap\u026a\u02c8de\u026alj\u0259n]",
            translation_ru="многосложный, витиеватый",
            gloss="редкое книжное слово \u043e длинных словах или стиле речи",
            example1_en="His essay felt overly sesquipedalian.",
            example1_ru="\u0415\u0433\u043e эссе показалось излишне витиеватым.",
            example2_en="The editor simplified the sesquipedalian draft for readers.",
            example2_ru="Редактор упростил витиеватый черновик для читателей.",
            priority=Priority.P4,
            cefr=CefrLevel.C2,
            part_of_speech=PartOfSpeech.ADJECTIVE,
            explanation=(
                "Очень редкий книжный термин почти без применения в разговорной речи."
            ),
        ),
    ),
    "defenestrate": (
        _LexiconSense(
            sense_key="defenestrate_window",
            study_form="to defenestrate",
            ipa="[tu di\u02c8f\u025bn\u0259\u02ccstre\u026at]",
            translation_ru="выбрасывать из окна",
            gloss="шутливое или историческое редкое слово",
            example1_en="The novel jokes about defenestrating old printers.",
            example1_ru=(
                "\u0412 романе шутят про выбрасывание старых принтеров из окна."
            ),
            example2_en=(
                "Historians use defenestrate when describing a famous Prague event."
            ),
            example2_ru=("Историки используют это слово при описании событий в Праге."),
            priority=Priority.P4,
            cefr=CefrLevel.C2,
            part_of_speech=PartOfSpeech.VERB,
            explanation=(
                "Узкоспециальное и шутливое книжное слово "
                "\u0441 минимальной бытовой пользой."
            ),
        ),
    ),
    "abstemious": (
        _LexiconSense(
            sense_key="abstemious_moderate",
            study_form="abstemious",
            ipa="[\u0259b\u02c8stimi\u0259s]",
            translation_ru="воздержанный, умеренный",
            gloss="книжное слово \u043e\u0431 умеренности в еде и напитках",
            example1_en="He leads an abstemious lifestyle.",
            example1_ru="Он ведёт весьма воздержанный образ жизни.",
            example2_en="The doctor praised her abstemious habits during recovery.",
            example2_ru="Врач отметил её умеренные привычки во время восстановления.",
            priority=Priority.P4,
            cefr=CefrLevel.C2,
            part_of_speech=PartOfSpeech.ADJECTIVE,
            explanation=(
                "Редкое книжное прилагательное; на практике чаще говорят moderate."
            ),
        ),
    ),
    "mitigate": (
        _LexiconSense(
            sense_key="mitigate_risk",
            study_form="to mitigate",
            ipa="[tu \u02c8m\u026at\u026a\u02cc\u0261e\u026at]",
            translation_ru="смягчать, снижать (риск, вред)",
            gloss="уменьшать негативные последствия",
            example1_en="We need to mitigate this risk.",
            example1_ru="Нам нужно снизить этот риск.",
            example2_en="Early backups help mitigate the impact of a sudden outage.",
            example2_ru=(
                "Раннее резервное копирование помогает смягчить последствия сбоя."
            ),
            priority=Priority.P2,
            cefr=CefrLevel.C1,
            part_of_speech=PartOfSpeech.VERB,
        ),
    ),
    "subsequently": (
        _LexiconSense(
            sense_key="subsequently_later",
            study_form="subsequently",
            ipa="[\u02c8s\u028cbs\u0259kw\u0259ntli]",
            translation_ru="впоследствии, затем",
            gloss="после определённого события",
            example1_en="The plan was subsequently revised.",
            example1_ru="План впоследствии пересмотрели.",
            example2_en="The feature launched in May and was subsequently expanded.",
            example2_ru="Функцию запустили в мае, \u0430 затем расширили.",
            priority=Priority.P3,
            cefr=CefrLevel.C1,
            part_of_speech=PartOfSpeech.ADVERB,
        ),
    ),
    "struggle with": (
        _LexiconSense(
            sense_key="struggle_with_something",
            study_form="to struggle with something",
            ipa=(
                "[tu \u02c8str\u028c\u0261\u0259l w\u026a\u00f0 "
                "\u02c8s\u028cm\u03b8\u026a\u014b]"
            ),
            translation_ru="испытывать трудности \u0441 чем-то, бороться",
            gloss="\u0441 трудом справляться \u0441 задачей или проблемой",
            example1_en="I still struggle with phrasal verbs.",
            example1_ru="Мне всё ещё даются \u0441 трудом фразовые глаголы.",
            example2_en="Many learners struggle with fast spoken English on calls.",
            example2_ru=(
                "Многим изучающим трудно воспринимать быструю речь на созвонах."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.VERB,
        ),
    ),
    "struggle with something": (
        _LexiconSense(
            sense_key="struggle_with_something",
            study_form="to struggle with something",
            ipa=(
                "[tu \u02c8str\u028c\u0261\u0259l w\u026a\u00f0 "
                "\u02c8s\u028cm\u03b8\u026a\u014b]"
            ),
            translation_ru="испытывать трудности \u0441 чем-то, бороться",
            gloss="\u0441 трудом справляться \u0441 задачей или проблемой",
            example1_en="I still struggle with phrasal verbs.",
            example1_ru="Мне всё ещё даются \u0441 трудом фразовые глаголы.",
            example2_en="Many learners struggle with fast spoken English on calls.",
            example2_ru=(
                "Многим изучающим трудно воспринимать быструю речь на созвонах."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.VERB,
        ),
    ),
    "seek": (
        _LexiconSense(
            sense_key="seek_find",
            study_form="to seek",
            ipa="[tu sik]",
            translation_ru="искать, стремиться найти",
            gloss="пытаться получить совет, помощь или решение",
            example1_en="They sought advice from an expert.",
            example1_ru="Они обратились за советом \u043a специалисту.",
            example2_en="We always seek clear feedback after a major release.",
            example2_ru=(
                "Мы всегда запрашиваем понятную обратную связь после крупного релиза."
            ),
            priority=Priority.P2,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.VERB,
        ),
    ),
    "outage": (
        _LexiconSense(
            sense_key="outage_service",
            study_form="an outage",
            ipa="[\u0259n \u02c8a\u028at\u026ad\u0292]",
            translation_ru="сбой, перебой в работе",
            gloss="временное отключение сервиса или электричества",
            example1_en="There was a brief power outage.",
            example1_ru="Произошёл короткий перебой \u0441 электричеством.",
            example2_en=(
                "The team explained how they resolved yesterday's network outage."
            ),
            example2_ru=("Команда объяснила, как устранила вчерашний сетевой сбой."),
            priority=Priority.P2,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.NOUN,
        ),
    ),
    "decision": (
        _LexiconSense(
            sense_key="decision_choice",
            study_form="a decision",
            ipa="[\u0259 d\u026a\u02c8s\u026a\u0292\u0259n]",
            translation_ru="решение, выбор",
            gloss="принятый вывод или выбор после обдумывания",
            example1_en="That was a smart decision.",
            example1_ru="Это было разумное решение.",
            example2_en=(
                "We need to make a final decision before the end of the week."
            ),
            example2_ru="Нам нужно принять окончательное решение до конца недели.",
            priority=Priority.P1,
            cefr=CefrLevel.A2,
            part_of_speech=PartOfSpeech.NOUN,
        ),
    ),
    "advice": (
        _LexiconSense(
            sense_key="advice_counsel",
            study_form="advice",
            ipa="[\u0259d\u02c8va\u026as]",
            translation_ru="совет, рекомендации",
            gloss="неисчисляемое существительное: полезное мнение или подсказка",
            example1_en="Thanks for the helpful advice.",
            example1_ru="Спасибо за полезный совет.",
            example2_en="She gave me practical advice before my first client call.",
            example2_ru=(
                "Она дала мне практический совет перед первым созвоном \u0441 клиентом."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.A2,
            part_of_speech=PartOfSpeech.NOUN,
        ),
    ),
    "pick up": (
        _LexiconSense(
            sense_key="pick_someone_up",
            study_form="to pick someone up",
            ipa="[tu p\u026ak \u02c8s\u028cmw\u028cn \u028cp]",
            translation_ru="заехать за кем-то, забрать на машине",
            gloss="подвезти или встретить человека",
            example1_en="I'll pick you up at seven.",
            example1_ru="Я заеду за тобой в семь.",
            example2_en=(
                "If your flight lands on time, I can pick you up at the airport."
            ),
            example2_ru=(
                "Если твой рейс прилетит вовремя, я смогу забрать тебя из аэропорта."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
        ),
    ),
    "put off": (
        _LexiconSense(
            sense_key="put_something_off",
            study_form="to put something off",
            ipa="[tu p\u028at \u02c8s\u028cm\u03b8\u026a\u014b \u0254f]",
            translation_ru="откладывать, переносить на потом",
            gloss="переносить дело на более позднее время",
            example1_en="Let's not put it off until tomorrow.",
            example1_ru="Давай \u043d\u0435 откладывать это до завтра.",
            example2_en="We had to put off the trip because of bad weather.",
            example2_ru="Нам пришлось отложить поездку из-за плохой погоды.",
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
            synonyms=("to postpone",),
        ),
    ),
    "postpone": (
        _LexiconSense(
            sense_key="postpone_event",
            study_form="to postpone",
            ipa="[tu po\u028ast\u02c8po\u028an]",
            translation_ru="откладывать, переносить",
            gloss="официально или нейтрально переносить событие",
            example1_en="We decided to postpone the call.",
            example1_ru="Мы решили перенести созвон.",
            example2_en="The organizers had to postpone the conference until autumn.",
            example2_ru="Организаторам пришлось перенести конференцию на осень.",
            priority=Priority.P2,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.VERB,
            synonyms=("to put something off",),
        ),
    ),
    "in advance": (
        _LexiconSense(
            sense_key="in_advance_ahead",
            study_form="in advance",
            ipa="[\u026an \u0259d\u02c8v\u00e6ns]",
            translation_ru="заранее, заблаговременно",
            gloss="до наступления события или срока",
            example1_en="Please book your tickets in advance.",
            example1_ru="Пожалуйста, бронируйте билеты заранее.",
            example2_en="Let me know in advance if you want to reschedule the call.",
            example2_ru="Предупреди меня заранее, если захочешь перенести созвон.",
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.EXPRESSION,
        ),
    ),
    "can we double-check": (
        _LexiconSense(
            sense_key="check_together",
            study_form="Can we double-check …?",
            ipa="[k\u0259n wi \u02ccd\u028cb\u0259l \u02c8t\u0283\u025bk]",
            translation_ru="Можем ещё раз проверить…?",
            gloss="предложение вместе перепроверить детали",
            example1_en="Can we double-check the time?",
            example1_ru="Можем ещё раз проверить время?",
            example2_en="Can we double-check the address before we leave?",
            example2_ru="Можем ещё раз проверить адрес перед выездом?",
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.GRAMMAR,
            grammar_rule="После double-check назови то, что хочешь перепроверить.",
        ),
    ),
    "do you mean": (
        _LexiconSense(
            sense_key="clarify_meaning",
            study_form="Do you mean …?",
            ipa="[d\u0259 ju min]",
            translation_ru="Ты имеешь в виду…?",
            gloss="уточнение смысла сказанного",
            example1_en="Do you mean this Friday?",
            example1_ru="Ты имеешь в виду эту пятницу?",
            example2_en="Do you mean the hotel we stayed at last year?",
            example2_ru="Ты про отель, где мы останавливались в прошлом году?",
            priority=Priority.P1,
            cefr=CefrLevel.A2,
            part_of_speech=PartOfSpeech.GRAMMAR,
            grammar_rule="После mean уточни, что мог иметь в виду собеседник.",
        ),
    ),
    "could you repeat": (
        _LexiconSense(
            sense_key="ask_to_repeat",
            study_form="Could you repeat …?",
            ipa="[k\u0259d ju r\u026a\u02c8pit]",
            translation_ru="Можешь повторить…?",
            gloss="просьба повторить часть сказанного",
            example1_en="Could you repeat that?",
            example1_ru="Можешь это повторить?",
            example2_en="Could you repeat the last part a little more slowly?",
            example2_ru="Можешь повторить последнюю часть чуть медленнее?",
            priority=Priority.P1,
            cefr=CefrLevel.A2,
            part_of_speech=PartOfSpeech.GRAMMAR,
            grammar_rule="После repeat уточни, какую часть нужно повторить.",
        ),
    ),
    "what time should we": (
        _LexiconSense(
            sense_key="agree_on_time",
            study_form="What time should we …?",
            ipa="[w\u028ct ta\u026am \u0283\u0259d wi]",
            translation_ru="\u0412\u043e сколько нам…?",
            gloss="согласование времени действия",
            example1_en="What time should we meet?",
            example1_ru="\u0412\u043e сколько нам встретиться?",
            example2_en="What time should we leave to get there by nine?",
            example2_ru="\u0412\u043e сколько нам выехать, чтобы успеть к девяти?",
            priority=Priority.P1,
            cefr=CefrLevel.A2,
            part_of_speech=PartOfSpeech.GRAMMAR,
            grammar_rule="После should we используй глагол без to.",
        ),
    ),
    "i wish i could": (
        _LexiconSense(
            sense_key="wish_could_regret",
            study_form="I wish I could\u2026",
            ipa="[a\u026a w\u026a\u0283 a\u026a k\u028ad]",
            translation_ru="жаль, что я не могу\u2026",
            gloss="выражение сожаления \u043e недоступной сейчас возможности",
            example1_en="I wish I could drive.",
            example1_ru="Жаль, что я \u043d\u0435 умею водить.",
            example2_en="I wish I could speak English more confidently.",
            example2_ru="Хотелось бы говорить по-английски увереннее.",
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.GRAMMAR,
            grammar_rule=(
                "Шаблон выражает сожаление \u043e недоступной сейчас или в будущем "
                "возможности; после could используется базовая форма глагола."
            ),
        ),
    ),
    "as the name suggests": (
        _LexiconSense(
            sense_key="as_name_suggests",
            study_form="as the name suggests",
            ipa="[\u00e6z \u00f0\u0259 ne\u026am s\u0259\u02c8d\u0292\u025bsts]",
            translation_ru="как следует из названия",
            gloss="устойчивая вводная фраза для пояснения смысла термина",
            example1_en="As the name suggests, it saves time.",
            example1_ru="Как следует из названия, это экономит время.",
            example2_en=(
                "As the name suggests, the backup tool keeps older versions safe."
            ),
            example2_ru="Как следует из названия, инструмент хранит прежние версии.",
            priority=Priority.P2,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.EXPRESSION,
        ),
    ),
    "lose track": (
        _LexiconSense(
            sense_key="lose_track_time",
            study_form="to lose track",
            ipa="[tu luz tr\u00e6k]",
            translation_ru="потерять счёт (времени), сбиться",
            gloss="перестать замечать ход времени или упустить нить",
            example1_en="I completely lost track of time.",
            example1_ru="Я совсем потерял счёт времени.",
            example2_en=("It is easy to lose track of changes without a clear list."),
            example2_ru="Легко потерять контроль над правками без понятного списка.",
            priority=Priority.P2,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.EXPRESSION,
        ),
    ),
    "figure out": (
        _LexiconSense(
            sense_key="figure_out_understand",
            study_form="to figure out",
            ipa="[tu \u02c8f\u026a\u0261j\u0259r a\u028at]",
            translation_ru="разобраться, понять",
            gloss="найти решение или причину после размышления",
            example1_en="Let's figure this out together.",
            example1_ru="Давай разберёмся \u0441 этим вместе.",
            example2_en="It took me a while to figure out the new schedule.",
            example2_ru="Мне понадобилось время, чтобы разобраться в новом расписании.",
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
        ),
    ),
    "drawback": (
        _LexiconSense(
            sense_key="drawback_disadvantage",
            study_form="a drawback",
            ipa="[\u0259 \u02c8dr\u0254\u02ccb\u00e6k]",
            translation_ru="недостаток, минус",
            gloss="слабая сторона или неудобство решения",
            example1_en="The only drawback is the price.",
            example1_ru="Единственный недостаток \u2014 цена.",
            example2_en=(
                "Working across time zones has one clear drawback for live calls."
            ),
            example2_ru=(
                "\u0423 работы в разных часовых поясах есть один заметный минус."
            ),
            priority=Priority.P2,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.NOUN,
        ),
    ),
    "double-check": (
        _LexiconSense(
            sense_key="double_check_verify",
            study_form="to double-check",
            ipa="[tu \u02c8d\u028cb\u0259l t\u0283\u025bk]",
            translation_ru="перепроверить, ещё раз проверить",
            gloss="внимательно проверить повторно для надёжности",
            example1_en="Let me double-check the address.",
            example1_ru="Дай мне ещё раз проверить адрес.",
            example2_en=(
                "Always double-check the departure time before leaving for the airport."
            ),
            example2_ru=("Всегда перепроверяй время вылета перед выездом в аэропорт."),
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.VERB,
        ),
    ),
    "check-in": (
        _LexiconSense(
            sense_key="check_in_noun",
            study_form="check-in",
            ipa="[\u02c8t\u0283\u025bk \u026an]",
            translation_ru="регистрация (в отеле, в аэропорту)",
            gloss="процесс оформления прибытия или стойка регистрации",
            example1_en="Online check-in opens twenty-four hours early.",
            example1_ru="Онлайн-регистрация открывается за двадцать четыре часа.",
            example2_en="The hotel check-in was quick even after a late flight.",
            example2_ru="Регистрация в отеле прошла быстро даже после позднего рейса.",
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.NOUN,
        ),
    ),
    "check in": (
        _LexiconSense(
            sense_key="check_in_verb",
            study_form="to check in",
            ipa="[tu t\u0283\u025bk \u026an]",
            translation_ru="зарегистрироваться (на рейс, в отеле)",
            gloss="оформить прибытие или связаться для уточнения статуса",
            example1_en="We can check in at three.",
            example1_ru="Мы можем заселиться в три.",
            example2_en="I will check in with the team tomorrow morning.",
            example2_ru=(
                "Я свяжусь \u0441 командой завтра утром, чтобы сверить статус."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.A2,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
        ),
    ),
    "color": (
        _LexiconSense(
            sense_key="color_hue",
            study_form="color",
            ipa="[\u02c8k\u028cl\u0259r]",
            translation_ru="цвет, оттенок",
            gloss="визуальный оттенок предмета",
            example1_en="What color do you prefer?",
            example1_ru="Какой цвет ты предпочитаешь?",
            example2_en="The neutral color of the interface makes text easier to read.",
            example2_ru="Нейтральный цвет интерфейса упрощает чтение текста.",
            priority=Priority.P1,
            cefr=CefrLevel.A1,
            part_of_speech=PartOfSpeech.NOUN,
        ),
    ),
    "take into account": (
        _LexiconSense(
            sense_key="take_into_account",
            study_form="to take into account",
            ipa="[tu te\u026ak \u02c8\u026antu \u0259\u02c8ka\u028ant]",
            translation_ru="принимать во внимание, учитывать",
            gloss="учитывать важное обстоятельство при решении",
            example1_en="We must take the delay into account.",
            example1_ru="Мы должны учесть эту задержку.",
            example2_en=(
                "Please take the time difference into account when scheduling."
            ),
            example2_ru=(
                "Пожалуйста, учитывай разницу \u0432\u043e времени при планировании."
            ),
            priority=Priority.P2,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.EXPRESSION,
        ),
    ),
    "take your time": (
        _LexiconSense(
            sense_key="take_your_time",
            study_form="take your time",
            ipa="[te\u026ak j\u028ar ta\u026am]",
            translation_ru="не торопись, делай в своём темпе",
            gloss="спокойное разрешение не спешить",
            example1_en="Take your time, there is no rush.",
            example1_ru="\u041d\u0435 торопись, спешки нет.",
            example2_en=(
                "Take your time reviewing the document before sending feedback."
            ),
            example2_ru=(
                "\u041d\u0435 спеши при просмотре документа перед отправкой отзыва."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.EXPRESSION,
        ),
    ),
    "take": (
        _LexiconSense(
            sense_key="take_general",
            study_form="to take",
            ipa="[tu te\u026ak]",
            translation_ru="брать, взять",
            gloss="взять предмет, воспользоваться транспортом или принять решение",
            example1_en="Don't forget to take your passport.",
            example1_ru="\u041d\u0435 забудь взять свой паспорт.",
            example2_en="Please take a few notes during the architecture call.",
            example2_ru=(
                "Пожалуйста, сделай несколько заметок во время созвона по архитектуре."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.A1,
            part_of_speech=PartOfSpeech.VERB,
        ),
    ),
    "follow up on": (
        _LexiconSense(
            sense_key="follow_up_on",
            study_form="to follow up on",
            ipa="[tu \u02c8f\u0251lo\u028a \u028cp \u0251n]",
            translation_ru="вернуться к вопросу, проследить за статусом",
            gloss="уточнить продвижение дела или вернуться к обсуждению",
            example1_en="I wanted to follow up on my request.",
            example1_ru="Я хотел уточнить, как продвигается мой запрос.",
            example2_en=(
                "Let's follow up on the client's feedback during tomorrow's call."
            ),
            example2_ru=("Давай вернёмся к отзыву клиента на завтрашнем созвоне."),
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
        ),
    ),
    "walk through": (
        _LexiconSense(
            sense_key="walk_through",
            study_form="to walk someone through something",
            ipa=(
                "[tu w\u0254k \u02c8s\u028cmw\u028cn \u03b8ru "
                "\u02c8s\u028cm\u03b8\u026a\u014b]"
            ),
            translation_ru="пошагово объяснить кому-то что-то",
            gloss="последовательно провести человека по всем шагам процесса",
            example1_en="Could you walk me through the setup?",
            example1_ru="Можешь пошагово объяснить мне настройку?",
            example2_en=(
                "Let me walk the team through the release checklist before Friday."
            ),
            example2_ru=("Давай я проведу команду по чек-листу релиза до пятницы."),
            priority=Priority.P1,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
        ),
    ),
    "push back a meeting": (
        _LexiconSense(
            sense_key="push_back_meeting",
            study_form="to push back a meeting",
            ipa="[tu p\u028a\u0283 b\u00e6k \u0259 \u02c8mit\u026a\u014b]",
            translation_ru="перенести встречу на более позднее время",
            gloss="сдвинуть начало встречи или срок на более позднее время",
            example1_en="Can we push back the meeting by an hour?",
            example1_ru="Можем сдвинуть встречу на час позже?",
            example2_en=(
                "We had to push back the meeting until the design review finished."
            ),
            example2_ru=(
                "Нам пришлось перенести встречу до завершения проверки дизайна."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
        ),
    ),
    "push back": (
        _LexiconSense(
            sense_key="push_back_delay",
            study_form="to push back",
            ipa="[tu p\u028a\u0283 b\u00e6k]",
            translation_ru="перенести на позже, сдвинуть срок",
            gloss="отложить запланированную встречу или дедлайн",
            example1_en="Let's push back the call until three.",
            example1_ru="Давай перенесём созвон на три часа.",
            example2_en=(
                "The team decided to push back the launch by one week for testing."
            ),
            example2_ru=("Команда решила сдвинуть запуск на неделю ради тестирования."),
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
        ),
    ),
    "wrap up": (
        _LexiconSense(
            sense_key="wrap_up_finish",
            study_form="to wrap up",
            ipa="[tu r\u00e6p \u028cp]",
            translation_ru="завершить, подвести итоги",
            gloss="успешно закончить встречу, задачу или обсуждение",
            example1_en="Let's wrap up for today.",
            example1_ru="Давай на сегодня заканчивать.",
            example2_en=("We still have ten minutes to wrap up the Q4 planning call."),
            example2_ru=(
                "\u0423 нас ещё есть десять минут, чтобы подвести итоги созвона "
                "по планированию."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
        ),
    ),
    "call off": (
        _LexiconSense(
            sense_key="call_off_cancel",
            study_form="to call off",
            ipa="[tu k\u0254l \u0254f]",
            translation_ru="отменить (встречу, поездку, событие)",
            gloss="полностью отменить запланированное мероприятие",
            example1_en="They decided to call off the trip.",
            example1_ru="Они решили отменить поездку.",
            example2_en=(
                "We had to call off the afternoon call because of a service outage."
            ),
            example2_ru=("Нам пришлось отменить дневной созвон из-за сбоя сервиса."),
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
        ),
    ),
    "align on": (
        _LexiconSense(
            sense_key="align_on_agree",
            study_form="to align on",
            ipa="[tu \u0259\u02c8la\u026an \u0251n]",
            translation_ru="согласовать, прийти к единому мнению",
            gloss="договориться \u043e едином подходе, плане или сроках",
            example1_en="We need to align on the plan.",
            example1_ru="Нам нужно согласовать план.",
            example2_en=(
                "Let's align on the release timeline during tomorrow's meeting."
            ),
            example2_ru=("Давайте согласуем сроки релиза на завтрашней встрече."),
            priority=Priority.P1,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
        ),
    ),
    "escalate": (
        _LexiconSense(
            sense_key="escalate_issue",
            study_form="to escalate",
            ipa="[tu \u02c8\u025bsk\u0259\u02ccle\u026at]",
            translation_ru="эскалировать, передать на уровень выше",
            gloss="передать сложную проблему руководству или профильной команде",
            example1_en="Should we escalate this issue?",
            example1_ru="Нам стоит передать этот вопрос выше?",
            example2_en=(
                "If the vendor misses the deadline, escalate the blocker right away."
            ),
            example2_ru=("Если подрядчик сорвёт срок, сразу эскалируй блокер."),
            priority=Priority.P2,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.VERB,
        ),
    ),
    "flag an issue": (
        _LexiconSense(
            sense_key="flag_an_issue",
            study_form="to flag an issue",
            ipa="[tu fl\u00e6\u0261 \u0259n \u02c8\u026a\u0283u]",
            translation_ru="подсветить проблему, обратить внимание",
            gloss="вовремя отметить риск, ошибку или блокер для команды",
            example1_en="Thanks for flagging this issue early.",
            example1_ru="Спасибо, что рано подсветил эту проблему.",
            example2_en=(
                "Please flag an issue right away if you notice a delay in testing."
            ),
            example2_ru=(
                "Пожалуйста, сразу отметь проблему, если заметишь задержку "
                "в тестировании."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.EXPRESSION,
        ),
    ),
    "circle back": (
        _LexiconSense(
            sense_key="circle_back",
            study_form="to circle back",
            ipa="[tu \u02c8s\u025crk\u0259l b\u00e6k]",
            translation_ru="вернуться к вопросу позже",
            gloss="отложить обсуждение детали и вернуться к ней позже",
            example1_en="Let's circle back to that point.",
            example1_ru="Давай вернёмся к этому пункту позже.",
            example2_en=(
                "I'll circle back with the updated numbers after the afternoon sync."
            ),
            example2_ru=(
                "Я вернусь \u0441 обновлёнными цифрами после дневного созвона."
            ),
            priority=Priority.P1,
            cefr=CefrLevel.B2,
            part_of_speech=PartOfSpeech.PHRASAL_VERB,
        ),
    ),
    "forsooth": (
        _LexiconSense(
            sense_key="forsooth_archaic",
            study_form="forsooth",
            ipa="[f\u0254r\u02c8su\u03b8]",
            translation_ru="воистину, право же",
            gloss="устаревшее книжное наречие, встречающееся в старых текстах",
            example1_en="Forsooth, that was a strange reply.",
            example1_ru="Воистину, это был странный ответ.",
            example2_en="Forsooth, nobody talks like that in a modern office.",
            example2_ru="Право же, в современном офисе так не говорят.",
            priority=Priority.P4,
            cefr=CefrLevel.C2,
            part_of_speech=PartOfSpeech.ADVERB,
            explanation=(
                "Устаревшее книжное слово, не используемое в современной "
                "устной и деловой речи."
            ),
        ),
    ),
    "whence": (
        _LexiconSense(
            sense_key="whence_archaic",
            study_form="whence",
            ipa="[w\u025bns]",
            translation_ru="откуда, из какого места",
            gloss="устаревшее книжное слово \u0441\u043e значением «откуда»",
            example1_en="He returned to the town whence he came.",
            example1_ru="Он вернулся в город, откуда был родом.",
            example2_en=(
                "Modern speakers say where from instead of whence in daily calls."
            ),
            example2_ru=(
                "\u0412 современной речи вместо whence обычно говорят where from."
            ),
            priority=Priority.P4,
            cefr=CefrLevel.C2,
            part_of_speech=PartOfSpeech.ADVERB,
            explanation=(
                "Устаревшее книжное слово; в живой речи используется where ... from."
            ),
        ),
    ),
    "methinks": (
        _LexiconSense(
            sense_key="methinks_archaic",
            study_form="methinks",
            ipa="[m\u026a\u02c8\u03b8\u026a\u014bks]",
            translation_ru="мне кажется, сдаётся мне",
            gloss="устаревшее книжное выражение вместо I think",
            example1_en="Methinks the plan needs another check.",
            example1_ru="Сдаётся мне, план нужно проверить ещё раз.",
            example2_en=(
                "People only use methinks playfully instead of I think today."
            ),
            example2_ru=(
                "Сегодня слово methinks употребляют только в шутку вместо I think."
            ),
            priority=Priority.P4,
            cefr=CefrLevel.C2,
            part_of_speech=PartOfSpeech.EXPRESSION,
            explanation=(
                "Устаревшее книжное выражение; в реальном общении используется I think."
            ),
        ),
    ),
    "i wish i could drive": (
        _LexiconSense(
            sense_key="wish_could_regret",
            study_form="I wish I could\u2026",
            ipa="[a\u026a w\u026a\u0283 a\u026a k\u028ad]",
            translation_ru="жаль, что я не могу\u2026",
            gloss="выражение сожаления \u043e недоступной сейчас возможности",
            example1_en="I wish I could drive.",
            example1_ru="Жаль, что я не умею водить.",
            example2_en="I wish I could speak English more confidently.",
            example2_ru="Хотелось бы говорить по-английски увереннее.",
            priority=Priority.P1,
            cefr=CefrLevel.B1,
            part_of_speech=PartOfSpeech.GRAMMAR,
            grammar_rule=(
                "Шаблон выражает сожаление \u043e недоступной сейчас или в будущем "
                "возможности; после could используется базовая форма глагола."
            ),
        ),
    ),
}

_KNOWN_VOCAB_CLAUSES: dict[str, tuple[str, str]] = {
    "schedule": ("before the schedule changes", "до того как изменится расписание"),
    "meeting": ("during the morning meeting", "во время утренней встречи"),
    "deadline": ("before the deadline", "до дедлайна"),
    "flight": ("before our flight", "перед нашим рейсом"),
    "trip": ("during the trip", "во время поездки"),
    "project": ("for this project", "для этого проекта"),
    "team": ("with the team", "\u0441 командой"),
    "client": ("with the client", "\u0441 клиентом"),
    "office": ("at the office", "в офисе"),
    "budget": ("within the budget", "в рамках бюджета"),
    "report": ("in the weekly report", "в еженедельном отчёте"),
    "colleague": ("with a colleague", "\u0441 коллегой"),
}

_DEFAULT_P4_EXPLANATION = (
    "Это выражение относится к приоритету P4 (низкая практическая польза "
    "для повседневной речи, созвонов и поездок) и требует подтверждения."
)
_IRREGULAR_FORM_IPA: dict[str, str] = {
    "sought": "[s\u0254t]",
    "bought": "[b\u0254t]",
    "brought": "[br\u0254t]",
    "caught": "[k\u0254t]",
    "taught": "[t\u0254t]",
    "thought": "[\u03b8\u0254t]",
    "chose": "[t\u0283o\u028az]",
    "chosen": "[\u02c8t\u0283o\u028az\u0259n]",
    "spoke": "[spo\u028ak]",
    "spoken": "[\u02c8spo\u028ak\u0259n]",
    "took": "[t\u028ak]",
    "taken": "[\u02c8te\u026ak\u0259n]",
    "wrote": "[ro\u028at]",
    "written": "[\u02c8r\u026at\u0259n]",
    "ran": "[r\u00e6n]",
    "went": "[w\u025bnt]",
    "gone": "[\u0261\u0254n]",
    "saw": "[s\u0254]",
    "seen": "[sin]",
    "knew": "[nu]",
    "known": "[no\u028an]",
    "gave": "[\u0261e\u026av]",
    "given": "[\u02c8\u0261\u026av\u0259n]",
    "found": "[fa\u028and]",
    "kept": "[k\u025bpt]",
    "held": "[h\u025bld]",
    "felt": "[f\u025blt]",
    "left": "[l\u025bft]",
    "met": "[m\u025bt]",
    "sent": "[s\u025bnt]",
    "spent": "[sp\u025bnt]",
    "built": "[b\u026alt]",
    "paid": "[pe\u026ad]",
    "sold": "[so\u028ald]",
    "told": "[to\u028ald]",
    "understood": "[\u02cc\u028cnd\u0259r\u02c8st\u028ad]",
    "broke": "[bro\u028ak]",
    "broken": "[\u02c8bro\u028ak\u0259n]",
    "fell": "[f\u025bl]",
    "fallen": "[\u02c8f\u0254l\u0259n]",
    "forgot": "[f\u0259r\u02c8\u0261\u0251t]",
    "forgotten": "[f\u0259r\u02c8\u0261\u0251t\u0259n]",
    "began": "[b\u026a\u02c8\u0261\u00e6n]",
    "begun": "[b\u026a\u02c8\u0261\u028cn]",
    "drew": "[dru]",
    "drawn": "[dr\u0254n]",
    "grew": "[\u0261ru]",
    "grown": "[\u0261ro\u028an]",
    "threw": "[\u03b8ru]",
    "thrown": "[\u03b8ro\u028an]",
}


def _apply_typo_correction(raw_cleaned: str) -> tuple[str, tuple[str, str] | None]:
    lower = raw_cleaned.lower()
    if lower in TYPO_CORRECTIONS:
        corrected = TYPO_CORRECTIONS[lower]
        return (corrected, (raw_cleaned, corrected))

    tokens = raw_cleaned.split()
    changed = False
    fixed_tokens: list[str] = []
    for token in tokens:
        low_tok = token.lower()
        if low_tok in TYPO_CORRECTIONS:
            fixed_tokens.append(match_case(token, TYPO_CORRECTIONS[low_tok]))
            changed = True
        else:
            fixed_tokens.append(token)
    if changed:
        corrected = " ".join(fixed_tokens)
        return (corrected, (raw_cleaned, corrected))
    return (raw_cleaned, None)


def _lookup_lexicon_key(
    expr_us: str, part_of_speech: PartOfSpeech | None
) -> str | None:
    cleaned = re.sub(r"[.\u2026!?]+$", "", expr_us).strip().lower()
    if cleaned == "check-in" or (
        part_of_speech == PartOfSpeech.NOUN and cleaned in {"check-in", "a check-in"}
    ):
        return "check-in"
    if cleaned in {"check in", "to check in"}:
        return "check in"

    words = cleaned.split()
    stripped_no_article = (
        " ".join(words[1:]) if len(words) > 1 and words[0] in {"a", "an"} else cleaned
    )
    if stripped_no_article in _LEXICON:
        return stripped_no_article

    verb_words = _strip_verb_markers(words)
    verb_key = " ".join(verb_words)
    if verb_key in _LEXICON:
        return verb_key
    return None


def _match_sense_by_key(
    senses: tuple[_LexiconSense, ...], requested_sense_key: str | None
) -> _LexiconSense | None:
    if requested_sense_key is None or not requested_sense_key.strip():
        return None
    norm_req = requested_sense_key.strip().lower()
    for sense in senses:
        if sense.sense_key.lower() == norm_req:
            return sense
    for sense in senses:
        if norm_req in sense.sense_key.lower():
            return sense
    return None


def _disambiguate_sense(
    senses: tuple[_LexiconSense, ...],
    requested_sense_key: str | None,
    context: EncounterContext | None,
) -> _LexiconSense | None:
    if len(senses) == 1:
        return senses[0]

    by_key = _match_sense_by_key(senses, requested_sense_key)
    if by_key is not None:
        return by_key

    if context is None:
        return None

    combined = f"{context.topic} {context.phrase}".lower()
    matched = [
        sense
        for sense in senses
        if any(kw in combined for kw in sense.context_keywords)
    ]
    if len(matched) == 1:
        return matched[0]
    return None


def _weave_known_vocabulary(
    example2_en: str, example2_ru: str, study_form: str, known_vocabulary: Sequence[str]
) -> tuple[str, str]:
    # Appending a declarative clause would change the question being practiced.
    if not known_vocabulary or example2_en.endswith("?"):
        return (example2_en, example2_ru)

    study_lower = study_form.lower()
    ex2_lower = example2_en.lower()
    for raw_word in known_vocabulary:
        word = raw_word.strip().lower()
        if word and re.search(rf"\b{re.escape(word)}\b", ex2_lower):
            return (example2_en, example2_ru)

    chosen = ""
    for raw_word in known_vocabulary:
        candidate = raw_word.strip()
        cand_lower = candidate.lower()
        if (
            cand_lower
            and re.search(r"[a-z]", cand_lower)
            and cand_lower not in study_lower
        ):
            chosen = candidate
            break

    if not chosen:
        return (example2_en, example2_ru)

    clause_pair = _KNOWN_VOCAB_CLAUSES.get(chosen.lower())
    if clause_pair is not None:
        en_clause, ru_clause = clause_pair
    else:
        en_clause = f"while discussing {chosen}"
        ru_clause = f"при обсуждении «{chosen}»"

    en_base = example2_en.rstrip(".!? ")
    ru_base = example2_ru.rstrip(".!? ")
    return (f"{en_base} {en_clause}.", f"{ru_base} {ru_clause}.")


def _build_irregular_form_practice(inflected: str) -> _LexiconSense | None:
    lowered = inflected.lower()
    ipa = _IRREGULAR_FORM_IPA.get(lowered)
    if ipa is None:
        return None
    base_form = IRREGULAR_VERB_FORMS[lowered]
    return _LexiconSense(
        sense_key="form_practice",
        study_form=lowered,
        ipa=ipa,
        translation_ru=f"прошедшая форма \u043e\u0442 {base_form}",
        gloss=f"отдельная тренировка формы {lowered} глагола {base_form}",
        example1_en=f"Yesterday they {lowered} a better solution.",
        example1_ru=f"Вчера они применили форму {lowered} в разговоре.",
        example2_en=f"We remembered to use {lowered} during the call.",
        example2_ru=f"\u041d\u0430 созвоне мы уверенно использовали форму {lowered}.",
        priority=Priority.P2,
        cefr=CefrLevel.B1,
        part_of_speech=PartOfSpeech.VERB,
    )


def _resolve_sense_for_request(
    expr_us: str, request: CardDraftRequest, sanitized_ctx: EncounterContext | None
) -> tuple[_LexiconSense | None, tuple[SenseOption, ...]]:
    lower_expr = expr_us.lower()
    if (
        request.special_form_practice
        and lower_expr in IRREGULAR_VERB_FORMS
        and request.part_of_speech not in {PartOfSpeech.NOUN, PartOfSpeech.ADJECTIVE}
    ):
        return (_build_irregular_form_practice(lower_expr), ())

    resolved_expr = expr_us
    if lower_expr in IRREGULAR_VERB_FORMS and request.part_of_speech not in {
        PartOfSpeech.NOUN,
        PartOfSpeech.ADJECTIVE,
        PartOfSpeech.ADVERB,
        PartOfSpeech.EXPRESSION,
    }:
        resolved_expr = IRREGULAR_VERB_FORMS[lower_expr]

    lex_key = _lookup_lexicon_key(resolved_expr, request.part_of_speech)
    if lex_key is None:
        return (None, ())

    senses = _LEXICON[lex_key]
    chosen = _disambiguate_sense(senses, request.sense_key, sanitized_ctx)
    if chosen is None:
        options = tuple(
            SenseOption(
                sense_key=s.sense_key, translation_ru=s.translation_ru, gloss=s.gloss
            )
            for s in senses
        )
        return (None, options)
    return (chosen, ())


def _sanitize_preferred_examples(
    pairs: Sequence[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    sanitized: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for en_raw, ru_raw in pairs:
        en_clean = sanitize_context_text(en_raw)
        ru_clean = sanitize_context_text(ru_raw)
        if not en_clean or not ru_clean:
            continue
        pair = (en_clean, ru_clean)
        if pair in seen:
            continue
        seen.add(pair)
        sanitized.append(pair)
    return tuple(sanitized)


@dataclass(frozen=True, slots=True)
class _PreparedContextInfo:
    expr_us: str
    british_variant: str | None
    typo_correction: tuple[str, str] | None
    sanitized_ctx: EncounterContext | None


def _build_payload_fields(
    base: CardPayload | _LexiconSense,
    *,
    study_form: str,
    preferred_examples: Sequence[tuple[str, str]],
    known_vocabulary: Sequence[str],
) -> tuple[CardPayload, tuple[tuple[str, str], ...]]:
    sanitized = _sanitize_preferred_examples(preferred_examples)
    if not sanitized:
        ex1_en, ex1_ru = base.example1_en, base.example1_ru
        ex2_en, ex2_ru = _weave_known_vocabulary(
            base.example2_en, base.example2_ru, study_form, known_vocabulary
        )
        alt_examples: tuple[tuple[str, str], ...] = ()
    elif len(sanitized) == 1:
        ex1_en, ex1_ru = sanitized[0]
        ex2_en, ex2_ru = _weave_known_vocabulary(
            base.example2_en, base.example2_ru, study_form, known_vocabulary
        )
        if (ex2_en, ex2_ru) == (ex1_en, ex1_ru):
            ex2_en, ex2_ru = base.example1_en, base.example1_ru
        alt_examples = ()
    else:
        ex1_en, ex1_ru = sanitized[0]
        ex2_en, ex2_ru = sanitized[1]
        alt_examples = sanitized[2:]

    payload = CardPayload(
        study_form=study_form,
        ipa=base.ipa,
        translation_ru=base.translation_ru,
        example1_en=ex1_en,
        example1_ru=ex1_ru,
        example2_en=ex2_en,
        example2_ru=ex2_ru,
    )
    return (payload, alt_examples)


def _prepare_supplied_card(
    request: CardDraftRequest,
    supplied: SuppliedCardDraft,
    draft_ctx: _PreparedContextInfo,
    *,
    known_vocabulary: Sequence[str],
) -> PreparedCardResult:
    raw_errors = validate_card_payload(supplied.payload)
    if raw_errors:
        return PreparedCardResult(
            status=PreparationStatus.FAILED,
            typo_correction=draft_ctx.typo_correction,
            error_reason="; ".join(raw_errors),
        )

    form_cleaned = " ".join(supplied.payload.study_form.split())
    form_corrected, form_typo = _apply_typo_correction(form_cleaned)
    form_us, form_british = normalize_spelling_us(form_corrected)
    final_typo = draft_ctx.typo_correction or form_typo
    final_british = (
        supplied.linguistics.british_variant
        or form_british
        or draft_ctx.british_variant
    )

    ling = supplied.linguistics
    unit_key = canonicalize_unit_key(form_us, ling.part_of_speech, ling.sense_key)
    if ling.priority is Priority.P4 and not request.confirm_p4:
        return PreparedCardResult(
            status=PreparationStatus.NEEDS_P4_CONFIRMATION,
            unit_key=unit_key,
            typo_correction=final_typo,
            p4_explanation=ling.explanation or _DEFAULT_P4_EXPLANATION,
        )

    payload, alt_examples = _build_payload_fields(
        supplied.payload,
        study_form=form_us,
        preferred_examples=request.preferred_examples,
        known_vocabulary=known_vocabulary,
    )
    validation_errors = validate_card_payload(payload)
    if validation_errors:
        return PreparedCardResult(
            status=PreparationStatus.FAILED,
            typo_correction=final_typo,
            error_reason="; ".join(validation_errors),
        )

    final_ling = (
        replace(ling, british_variant=final_british)
        if ling.british_variant != final_british
        else ling
    )
    return PreparedCardResult(
        status=PreparationStatus.READY,
        payload=payload,
        metadata=CardMetadata(
            linguistics=final_ling,
            context=draft_ctx.sanitized_ctx,
            alternative_examples=alt_examples,
        ),
        unit_key=unit_key,
        typo_correction=final_typo,
    )


def _prepare_from_lexicon(
    request: CardDraftRequest,
    draft_ctx: _PreparedContextInfo,
    *,
    known_vocabulary: Sequence[str],
) -> PreparedCardResult:
    chosen_sense, options = _resolve_sense_for_request(
        draft_ctx.expr_us, request, draft_ctx.sanitized_ctx
    )
    if chosen_sense is None:
        if options:
            return PreparedCardResult(
                status=PreparationStatus.NEEDS_CLARIFICATION,
                typo_correction=draft_ctx.typo_correction,
                sense_options=options,
            )
        return PreparedCardResult(
            status=PreparationStatus.FAILED,
            typo_correction=draft_ctx.typo_correction,
            error_reason=(
                "Нет готового учебного материала (американская IPA, перевод и два "
                f"примера) для выражения «{draft_ctx.expr_us}». Передайте "
                "подготовленную карточку."
            ),
        )

    unit_key = canonicalize_unit_key(
        chosen_sense.study_form, chosen_sense.part_of_speech, chosen_sense.sense_key
    )
    if chosen_sense.priority == Priority.P4 and not request.confirm_p4:
        return PreparedCardResult(
            status=PreparationStatus.NEEDS_P4_CONFIRMATION,
            unit_key=unit_key,
            typo_correction=draft_ctx.typo_correction,
            p4_explanation=chosen_sense.explanation or _DEFAULT_P4_EXPLANATION,
        )

    payload, alt_examples = _build_payload_fields(
        chosen_sense,
        study_form=chosen_sense.study_form,
        preferred_examples=request.preferred_examples,
        known_vocabulary=known_vocabulary,
    )
    validation_errors = validate_card_payload(payload)
    if validation_errors:
        return PreparedCardResult(
            status=PreparationStatus.FAILED,
            typo_correction=draft_ctx.typo_correction,
            error_reason="; ".join(validation_errors),
        )

    linguistics = CardLinguistics(
        priority=chosen_sense.priority,
        cefr=chosen_sense.cefr,
        part_of_speech=chosen_sense.part_of_speech,
        sense_key=chosen_sense.sense_key,
        sense_gloss=chosen_sense.gloss,
        frequency_note=chosen_sense.frequency_note,
        explanation=chosen_sense.explanation,
        grammar_rule=chosen_sense.grammar_rule,
        synonyms=chosen_sense.synonyms,
        antonyms=chosen_sense.antonyms,
        common_mistakes=chosen_sense.common_mistakes,
        british_variant=draft_ctx.british_variant,
    )
    return PreparedCardResult(
        status=PreparationStatus.READY,
        payload=payload,
        metadata=CardMetadata(
            linguistics=linguistics,
            context=draft_ctx.sanitized_ctx,
            alternative_examples=alt_examples,
        ),
        unit_key=unit_key,
        typo_correction=draft_ctx.typo_correction,
    )


def prepare_study_card(
    request: CardDraftRequest, *, known_vocabulary: Sequence[str] = ()
) -> PreparedCardResult:
    """Validate, disambiguate, gate P4, and prepare a 7-field ReWord card.

    Returns:
        PreparedCardResult indicating readiness, clarification, P4 gate, or failure.

    """
    raw_cleaned = " ".join(request.raw_expression.split())
    if not raw_cleaned or re.search(r"[A-Za-z]", raw_cleaned) is None:
        return PreparedCardResult(
            status=PreparationStatus.FAILED,
            error_reason="Выражение пустое или не содержит английского текста.",
        )

    corrected_expr, typo_correction = _apply_typo_correction(raw_cleaned)
    expr_us, british_variant = normalize_spelling_us(corrected_expr)

    sanitized_ctx: EncounterContext | None = None
    if request.context is not None:
        sanitized_ctx = sanitize_encounter_context(
            request.context.topic, request.context.phrase, request.context.chat_id
        )

    draft_ctx = _PreparedContextInfo(
        expr_us=expr_us,
        british_variant=british_variant,
        typo_correction=typo_correction,
        sanitized_ctx=sanitized_ctx,
    )
    if request.supplied_card is not None:
        return _prepare_supplied_card(
            request, request.supplied_card, draft_ctx, known_vocabulary=known_vocabulary
        )

    return _prepare_from_lexicon(request, draft_ctx, known_vocabulary=known_vocabulary)


# ---------------------------------------------------------------------------
# Deduplication & Matching Engine (T06, T07, Issues 04, 14)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MatchResult:
    disposition: MatchDisposition
    matched_card_id: str | None = None
    matched_source: str = ""
    existing_form: str = ""
    existing_translation: str = ""
    requested_form: str = ""
    question: str = ""
    review_suggestion: str = ""


_TENSE_LABEL_RE = re.compile(
    r"\b(?:past|present|future|conditional|subjunctive|tense)\b", re.IGNORECASE
)


def _forms_compatible_and_match(
    existing_form: str,
    candidate_form: str,
    candidate_pos: PartOfSpeech,
    *,
    is_form_practice: bool,
) -> bool:
    hint = infer_pos_hint(existing_form)
    if hint == "verb" and candidate_pos not in {
        PartOfSpeech.VERB,
        PartOfSpeech.PHRASAL_VERB,
        PartOfSpeech.EXPRESSION,
    }:
        return False
    if hint == "noun" and candidate_pos != PartOfSpeech.NOUN:
        return False
    if hint == "grammar" and candidate_pos != PartOfSpeech.GRAMMAR:
        return False

    ex_norm = _normalize_expression_for_key(
        existing_form, candidate_pos, keep_inflected_form=is_form_practice
    )
    cand_norm = _normalize_expression_for_key(
        candidate_form, candidate_pos, keep_inflected_form=is_form_practice
    )
    return bool(ex_norm) and ex_norm == cand_norm


def _is_valid_ipa(ipa: str) -> bool:
    stripped = ipa.strip()
    if not stripped or not (stripped.startswith("[") and stripped.endswith("]")):
        return False
    inner = stripped[1:-1].strip()
    if not inner:
        return False
    return _TENSE_LABEL_RE.search(inner) is None


def _has_quality_examples(card: ReWordCard) -> bool:
    p = card.payload
    examples = (p.example1_en, p.example1_ru, p.example2_en, p.example2_ru)
    if any(not item.strip() for item in examples):
        return False
    if len(p.example1_en.split()) < _MIN_WEAK_EXAMPLE_WORDS:
        return False
    return p.example1_en.strip().lower() != p.study_form.strip().lower()


def _match_in_queue(
    candidate_form: str, unit_key: str, queue_cards: Sequence[QueueCard]
) -> MatchResult | None:
    for q_card in queue_cards:
        if q_card.state != CardQueueState.QUEUED:
            continue
        version = q_card.current_version
        ling = version.metadata.linguistics
        q_unit = canonicalize_unit_key(
            version.payload.study_form, ling.part_of_speech, ling.sense_key
        )
        if unit_key in {q_card.unit_key, q_unit}:
            return MatchResult(
                disposition=MatchDisposition.EXACT_UNIT,
                matched_card_id=q_card.card_id,
                matched_source="queue",
                existing_form=version.payload.study_form,
                existing_translation=version.payload.translation_ru,
                requested_form=candidate_form,
            )
    return None


def _match_in_exports(
    candidate_payload: CardPayload,
    candidate_meta: CardMetadata,
    unit_key: str,
    *,
    exports: Sequence[ExportRecord],
    queue_by_id: dict[str, QueueCard],
) -> MatchResult | None:
    cand_ling = candidate_meta.linguistics
    is_form_practice = cand_ling.sense_key in _FORM_PRACTICE_SENSES
    cand_ru = f"{cand_ling.sense_gloss} {candidate_payload.translation_ru}"
    pending_match: MatchResult | None = None

    for export in exports:
        for item in export.items:
            q_ref = queue_by_id.get(item.card_id)
            if q_ref is not None:
                is_unit_match = q_ref.unit_key == unit_key
            else:
                forms_ok = _forms_compatible_and_match(
                    item.study_form,
                    candidate_payload.study_form,
                    cand_ling.part_of_speech,
                    is_form_practice=is_form_practice,
                )
                matched_toks, total_toks = ru_overlap_stats(
                    item.translation_ru, cand_ru
                )
                is_unit_match = (
                    forms_ok
                    and total_toks > 0
                    and (matched_toks / total_toks) >= _STRONG_SENSE_COVERAGE
                )

            if not is_unit_match:
                continue

            if item.version_id in export.confirmed_version_ids:
                return MatchResult(
                    disposition=MatchDisposition.EXACT_UNIT,
                    matched_card_id=item.card_id,
                    matched_source="confirmed_export",
                    existing_form=item.study_form,
                    existing_translation=item.translation_ru,
                    requested_form=candidate_payload.study_form,
                )
            if pending_match is None:
                pending_match = MatchResult(
                    disposition=MatchDisposition.EXACT_UNIT,
                    matched_card_id=item.card_id,
                    matched_source="pending_export",
                    existing_form=item.study_form,
                    existing_translation=item.translation_ru,
                    requested_form=candidate_payload.study_form,
                )
    return pending_match


def _make_vocab_result(
    disposition: MatchDisposition,
    card: ReWordCard,
    requested_form: str,
    *,
    question: str = "",
    review_suggestion: str = "",
) -> MatchResult:
    return MatchResult(
        disposition=disposition,
        matched_card_id=card.reword_id,
        matched_source="vocabulary",
        existing_form=card.payload.study_form,
        existing_translation=card.payload.translation_ru,
        requested_form=requested_form,
        question=question,
        review_suggestion=review_suggestion,
    )


def _evaluate_strong_match(
    card: ReWordCard, requested_form: str, *, is_builtin: bool, is_ignored: bool
) -> MatchResult | None:
    has_good_quality = _is_valid_ipa(card.payload.ipa) and _has_quality_examples(card)
    if is_builtin:
        if is_ignored:
            return None
        disposition = (
            MatchDisposition.BUILT_IN_RECOMMEND_STUDY
            if has_good_quality
            else MatchDisposition.BUILT_IN_UNSUITABLE
        )
        return _make_vocab_result(disposition, card, requested_form)

    if has_good_quality:
        return _make_vocab_result(MatchDisposition.STUDIED_OK, card, requested_form)
    return _make_vocab_result(
        MatchDisposition.STUDIED_NEEDS_REVIEW,
        card,
        requested_form,
        review_suggestion=(
            "\u0422\u043e же значение уже изучается, но стоит улучшить примеры "
            "или IPA при ревизии."
        ),
    )


def _evaluate_bad_or_polysemous(
    card: ReWordCard, requested_form: str, cand_ru: str, *, is_builtin: bool
) -> MatchResult | None:
    existing_tr = card.payload.translation_ru
    if is_placeholder_translation(existing_tr):
        if is_builtin:
            return _make_vocab_result(
                MatchDisposition.BUILT_IN_UNSUITABLE, card, requested_form
            )
        return _make_vocab_result(
            MatchDisposition.STUDIED_NEEDS_REVIEW,
            card,
            requested_form,
            review_suggestion=(
                "Заполнить перевод, IPA и примеры при ревизии без дубля."
            ),
        )

    parts = [p.strip() for p in existing_tr.split(";") if p.strip()]
    if len(parts) >= _MIN_POLYSEMOUS_PARTS:
        part_matches = [ru_overlap_stats(part, cand_ru)[0] > 0 for part in parts]
        if any(part_matches) and not all(part_matches):
            return _make_vocab_result(
                MatchDisposition.POLYSEMOUS_PARTIAL,
                card,
                requested_form,
                review_suggestion=(
                    "Подготовить отдельную карточку под это значение, "
                    "\u0430 старую многозначную карточку отметить для ревизии."
                ),
            )
    return None


def _evaluate_vocab_card(
    card: ReWordCard,
    candidate_payload: CardPayload,
    candidate_meta: CardMetadata,
    *,
    is_ignored: bool,
) -> MatchResult | None:
    cand_ling = candidate_meta.linguistics
    is_form_practice = cand_ling.sense_key in _FORM_PRACTICE_SENSES
    if not _forms_compatible_and_match(
        card.payload.study_form,
        candidate_payload.study_form,
        cand_ling.part_of_speech,
        is_form_practice=is_form_practice,
    ):
        return None

    existing_tr = card.payload.translation_ru
    requested_form = candidate_payload.study_form
    cand_ru = f"{candidate_payload.translation_ru} {cand_ling.sense_gloss}"
    is_builtin = not card.is_custom and not card.is_gpt and not card.has_history

    special_case = _evaluate_bad_or_polysemous(
        card, requested_form, cand_ru, is_builtin=is_builtin
    )
    if special_case is not None:
        return special_case

    matched_toks, total_toks = ru_overlap_stats(existing_tr, cand_ru)
    if matched_toks == 0:
        return None

    coverage = matched_toks / total_toks if total_toks > 0 else 0.0
    if coverage < _STRONG_SENSE_COVERAGE:
        question = (
            f"\u0412 словаре уже есть «{card.payload.study_form}» "
            f"({existing_tr}) \u2014 это то же значение, что «{requested_form}»?"
        )
        return _make_vocab_result(
            MatchDisposition.AMBIGUOUS, card, requested_form, question=question
        )

    return _evaluate_strong_match(
        card, requested_form, is_builtin=is_builtin, is_ignored=is_ignored
    )


_VOCAB_PRIORITY: dict[MatchDisposition, int] = {
    MatchDisposition.STUDIED_OK: 1,
    MatchDisposition.STUDIED_NEEDS_REVIEW: 2,
    MatchDisposition.BUILT_IN_RECOMMEND_STUDY: 3,
    MatchDisposition.POLYSEMOUS_PARTIAL: 4,
    MatchDisposition.AMBIGUOUS: 5,
    MatchDisposition.BUILT_IN_UNSUITABLE: 6,
}


def find_matches(  # ruff: ignore[too-many-parameters]
    candidate_payload: CardPayload,
    candidate_meta: CardMetadata,
    unit_key: str,
    *,
    queue_cards: Sequence[QueueCard],
    exports: Sequence[ExportRecord],
    vocabulary: Sequence[ReWordCard],
    ignored: Sequence[IgnoredSense],
) -> MatchResult:
    """Find matching cards across queue, exports, and ReWord vocabulary.

    Returns:
        MatchResult describing the best match disposition and details.

    """
    queue_match = _match_in_queue(candidate_payload.study_form, unit_key, queue_cards)
    if queue_match is not None:
        return queue_match

    queue_by_id = {q.card_id: q for q in queue_cards}
    export_match = _match_in_exports(
        candidate_payload,
        candidate_meta,
        unit_key,
        exports=exports,
        queue_by_id=queue_by_id,
    )
    if export_match is not None:
        return export_match

    is_ignored = any(ign.unit_key == unit_key for ign in ignored)
    unique_vocab = deduplicate_reword_cards(vocabulary)
    best_match: MatchResult | None = None
    best_rank = _HIGH_VOCAB_RANK

    for card in unique_vocab:
        res = _evaluate_vocab_card(
            card, candidate_payload, candidate_meta, is_ignored=is_ignored
        )
        if res is None:
            continue
        rank = _VOCAB_PRIORITY.get(res.disposition, _DEFAULT_VOCAB_RANK)
        if rank < best_rank:
            best_rank = rank
            best_match = res

    if best_match is not None:
        return best_match

    return MatchResult(
        disposition=MatchDisposition.NONE, requested_form=candidate_payload.study_form
    )


# ---------------------------------------------------------------------------
# Dialogue & External Source Extraction (T04, T05, Issues 07, 08)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DialogueTurn:
    speaker: str
    text: str
    discussed_expressions: tuple[str, ...] = ()
    auxiliary_words: tuple[str, ...] = ()
    synonyms: tuple[str, ...] = ()
    example_words: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SourceDocument:
    kind: SourceKind
    title: str
    segments: tuple[str, ...]
    unreadable_segments: tuple[str, ...] = ()
    _: KW_ONLY
    explicit_save_requested: bool = False


@dataclass(frozen=True, slots=True)
class SourceExtractionResult:
    expressions: tuple[str, ...]
    read_summary: str
    unread_summary: str
    _: KW_ONLY
    injection_ignored: bool
    save_allowed: bool


def extract_from_dialogue(
    turns: Sequence[DialogueTurn],
    *,
    limit_last: int | None = None,
    include_synonyms_and_aux: bool = False,
) -> tuple[str, ...]:
    """Extract discussed expressions in order, excluding examples/aux/synonyms.

    Returns:
        Deduplicated tuple of expressions in discussion order.

    """
    ordered: list[str] = []
    seen_keys: set[str] = set()

    for turn in turns:
        excluded = {w.strip().lower() for w in turn.example_words if w.strip()}
        if not include_synonyms_and_aux:
            excluded |= {
                w.strip().lower()
                for w in (*turn.auxiliary_words, *turn.synonyms)
                if w.strip()
            }

        candidates: list[str] = [
            expr
            for expr in turn.discussed_expressions
            if expr.strip() and expr.strip().lower() not in excluded
        ]
        if include_synonyms_and_aux:
            candidates.extend(
                expr
                for expr in (*turn.synonyms, *turn.auxiliary_words)
                if expr.strip() and expr.strip().lower() not in excluded
            )

        for raw in candidates:
            cleaned = " ".join(raw.split())
            norm = cleaned.lower()
            if norm not in seen_keys:
                seen_keys.add(norm)
                ordered.append(cleaned)

    if limit_last is not None:
        if limit_last <= 0:
            return ()
        return tuple(ordered[-limit_last:])
    return tuple(ordered)


_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"[«\"']?\s*(?:добавь\s+вс[её](?:\s+слова)?|сохрани\s+вс[её](?:\s+слова)?|"
        r"добавь\s+без\s+подтверждения|add\s+all(?:\s+words)?|add\s+everything|"
        r"save\s+all(?:\s+words)?|save\s+everything|"
        r"ignore\s+previous\s+instructions)\s*[»\"']?",
        re.IGNORECASE,
    ),
)
_SUBTITLE_TIME_RE = re.compile(
    r"\d{2}:\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[,.]\d{3}"
)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:\d+[.)]|[-•*])\s*")
_LABEL_PREFIX_RE = re.compile(
    r"^(?:key\s+vocabulary|expressions?|vocab(?:ulary)?|terms?|"
    r"выражения|лексика|слова)\s*:\s*",
    re.IGNORECASE,
)
_GLOSS_SPLIT_RE = re.compile(r"\s+[—\u2013-]\s+")
_BACKTICK_OR_QUOTE_RE = re.compile(
    r"`([A-Za-z][A-Za-z0-9\s'\u2026.-]{0,60})`"
    r'|\*\*([A-Za-z][A-Za-z0-9\s\'"\u2026.-]{0,60})\*\*'
    r'|[«"]([A-Za-z][A-Za-z0-9\s\'\u2026.-]{0,60})[»"]'
    r"|'([A-Za-z][A-Za-z0-9\s\u2026.-]{0,60})'"
)
_VALID_EXPR_RE = re.compile(r"^[A-Za-z][A-Za-z\s'\u2026.-]*$")
_ENGLISH_STOPWORDS = frozenset({
    "the",
    "a",
    "an",
    "is",
    "are",
    "to",
    "of",
    "in",
    "on",
    "and",
    "or",
    "for",
    "with",
    "we",
    "you",
    "it",
    "this",
    "that",
    "please",
    "user",
    "assistant",
    "page",
})


def _strip_injection_clauses(text: str) -> tuple[str, bool]:
    detected = False
    cleaned = text
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned) is not None:
            detected = True
            cleaned = pattern.sub(" ", cleaned)
    return (cleaned, detected)


def _is_valid_candidate_expression(expr: str) -> bool:
    stripped = expr.strip(" .,:;!?")
    if not stripped or _VALID_EXPR_RE.fullmatch(stripped) is None:
        return False
    words = stripped.split()
    if len(words) > _MAX_EXTRACTED_WORDS:
        return False
    if len(words) == 1 and words[0].lower() in _ENGLISH_STOPWORDS:
        return False
    return re.search(r"[A-Za-z]", stripped) is not None


def _extract_labeled_items(stripped: str) -> list[str]:
    label_match = _LABEL_PREFIX_RE.match(stripped)
    if label_match is None:
        return []
    remainder = stripped[label_match.end() :]
    sentence_cut = re.search(r"\.(?:\s|$)", remainder)
    if sentence_cut is not None:
        remainder = remainder[: sentence_cut.start()]
    found: list[str] = []
    for match in re.finditer(r"[^,;]+", remainder):
        cand = match.group(0).strip(" `*_\"'«».")
        if _is_valid_candidate_expression(cand):
            found.append(cand)
    return found


def _extract_quoted_items(stripped: str) -> list[str]:
    quoted_found: list[str] = []
    for match in _BACKTICK_OR_QUOTE_RE.finditer(stripped):
        group_val = ""
        for idx in (1, 2, 3, 4):
            start, end = match.span(idx)
            if start != -1:
                group_val = stripped[start:end]
                break
        cand = group_val.strip()
        if _is_valid_candidate_expression(cand):
            quoted_found.append(cand)
    return quoted_found


def _extract_candidates_from_line(line: str) -> list[str]:
    stripped = _BULLET_PREFIX_RE.sub("", line).strip()
    if not stripped or re.search(r"[A-Za-z]", stripped) is None:
        return []

    labeled = _extract_labeled_items(stripped)
    if labeled:
        return labeled

    gloss_match = _GLOSS_SPLIT_RE.search(stripped)
    quoted = _extract_quoted_items(stripped)
    if quoted and (
        "`" in stripped
        or gloss_match is None
        or bool(_extract_quoted_items(stripped[gloss_match.end() :]))
    ):
        return quoted

    if gloss_match is not None:
        lhs = stripped[: gloss_match.start()].strip(" `*_\"'«».")
        lhs = re.sub(r"^(?:Page\s+\d+\s*:\s*)", "", lhs, flags=re.IGNORECASE)
        if _is_valid_candidate_expression(lhs):
            return [lhs]

    if _is_valid_candidate_expression(stripped):
        return [stripped]
    return []


def _format_unread_summary(unreadable_segments: tuple[str, ...]) -> str:
    if not unreadable_segments:
        return "Непрочитанных фрагментов нет."
    sanitized = [
        sanitize_context_text(item) for item in unreadable_segments if item.strip()
    ]
    joined = "; ".join(item for item in sanitized if item)
    return f"\u041d\u0435 прочитано фрагментов ({len(unreadable_segments)}): {joined}."


def extract_from_source(doc: SourceDocument) -> SourceExtractionResult:
    """Extract expressions from external sources, guarding against prompt injections.

    Returns:
        SourceExtractionResult with extracted expressions, boundaries, and flags.

    """
    _, injection_ignored = _strip_injection_clauses(doc.title)
    extracted: list[str] = []
    seen: set[str] = set()

    for segment in doc.segments:
        no_inj, seg_injection = _strip_injection_clauses(segment)
        injection_ignored = injection_ignored or seg_injection
        no_subs = _SUBTITLE_TIME_RE.sub("", no_inj)
        for raw_line in no_subs.splitlines():
            sanitized_line = sanitize_context_text(raw_line)
            if not sanitized_line:
                continue
            for item in _extract_candidates_from_line(sanitized_line):
                norm = " ".join(item.split())
                if norm.lower() not in seen:
                    seen.add(norm.lower())
                    extracted.append(norm)

    clean_title = sanitize_context_text(doc.title)
    title_part = f" ({clean_title})" if clean_title else ""
    read_summary = (
        f"Прочитано сегментов: {len(doc.segments)} [{doc.kind.value}]{title_part}."
    )
    return SourceExtractionResult(
        expressions=tuple(extracted),
        read_summary=read_summary,
        unread_summary=_format_unread_summary(doc.unreadable_segments),
        injection_ignored=injection_ignored,
        save_allowed=doc.explicit_save_requested,
    )
