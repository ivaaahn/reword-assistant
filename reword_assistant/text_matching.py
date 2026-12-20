from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from reword_assistant.models import ReWordCard

_CYR_LOWER = r"\u0430-\u044f\u0451"
_MIN_RU_WORD_LEN = 3
_MIN_STEM_PREFIX = 4
_MEDIUM_WORD_LEN = 5
_LONG_WORD_LEN = 7

RU_STOPWORDS: frozenset[str] = frozenset({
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
    "кемто",
    "чемто",
    "себя",
    "свой",
    "очень",
    "ещё",
    "еще",
    "раз",
})

RU_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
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
    frozenset({"презент", "предлож", "представ"}),
    frozenset({"провер", "перепровер", "осмотр", "свер"}),
    frozenset({"высел", "выех", "съех"}),
    frozenset({"взим", "спис", "плат", "\u0441\u0431\u043e\u0440", "деньг"}),
    frozenset({"заряд", "аккумулятор", "батар"}),
    frozenset({"обвин", "предъяв"}),
    frozenset({"цвет", "оттен", "окрас"}),
    frozenset({"иск", "поиск", "стрем", "обрат"}),
)

PLACEHOLDER_TRANSLATIONS: frozenset[str] = frozenset({
    "",
    "-",
    "...",
    "???",
    "todo",
    "tbd",
})

PLACEHOLDER_TRANSLATION_RE: re.Pattern[str] = re.compile(
    r"(?:^\s*значение\s*[«\"'].+[»\"']\s*$|\b(?:TODO|TBD)\b)", re.IGNORECASE
)


def normalize_text(text: str) -> str:
    """Collapse whitespace and lowercase a text string.

    Returns:
        Normalized single-spaced lowercase string.

    """
    return " ".join(text.strip().lower().split())


def match_case(source: str, target: str) -> str:
    """Apply the casing style of ``source`` onto ``target``.

    Returns:
        ``target`` cased to match ``source``.

    """
    if source.isupper():
        return target.upper()
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


def is_placeholder_translation(translation_ru: str) -> bool:
    """Return True if ``translation_ru`` is empty or a placeholder stub.

    Returns:
        True when the translation matches a placeholder pattern.

    """
    norm = normalize_text(translation_ru)
    if norm in PLACEHOLDER_TRANSLATIONS:
        return True
    return PLACEHOLDER_TRANSLATION_RE.search(translation_ru.strip()) is not None


def ru_stem(word: str) -> str:
    """Compute a lightweight prefix stem for a Russian word.

    Returns:
        Stemmed Russian token.

    """
    norm = word.lower().replace("\u0451", "\u0435")
    if len(norm) >= _LONG_WORD_LEN:
        return norm[:_MEDIUM_WORD_LEN]
    if len(norm) >= _MEDIUM_WORD_LEN:
        return norm[:_MIN_STEM_PREFIX]
    return norm


def ru_tokens(text: str) -> set[str]:
    """Extract normalized Russian content stems from ``text``.

    Returns:
        Set of stemmed Russian content tokens.

    """
    lowered = text.lower().replace("\u0451", "\u0435")
    tokens: set[str] = set()
    for match in re.finditer(rf"[{_CYR_LOWER}]+", lowered):
        word = match.group(0)
        if len(word) < _MIN_RU_WORD_LEN or word in RU_STOPWORDS:
            continue
        tokens.add(ru_stem(word))
    return tokens


def tokens_match(tok_a: str, tok_b: str) -> bool:
    """Return True if two Russian stems match by prefix or synonym group.

    Returns:
        True when the stems are equivalent or synonymous.

    """
    if tok_a == tok_b:
        return True
    if (
        tok_a[:_MIN_STEM_PREFIX] == tok_b[:_MIN_STEM_PREFIX]
        and min(len(tok_a), len(tok_b)) >= _MIN_STEM_PREFIX
    ):
        return True
    for group in RU_SYNONYM_GROUPS:
        a_in = any(tok_a.startswith(stem) or stem.startswith(tok_a) for stem in group)
        b_in = any(tok_b.startswith(stem) or stem.startswith(tok_b) for stem in group)
        if a_in and b_in:
            return True
    return False


def ru_overlap_stats(left: str, right: str) -> tuple[int, int]:
    """Count how many content tokens in ``left`` match tokens in ``right``.

    Returns:
        Tuple of ``(matched_count, total_left_tokens)``.

    """
    left_tokens = ru_tokens(left)
    right_tokens = ru_tokens(right)
    if not left_tokens or not right_tokens:
        return (0, len(left_tokens))
    matched = sum(
        1
        for left_tok in left_tokens
        if any(tokens_match(left_tok, right_tok) for right_tok in right_tokens)
    )
    return (matched, len(left_tokens))


def ru_texts_overlap(left: str, right: str) -> bool:
    """Return True if two Russian texts share at least one matching token.

    Returns:
        True when at least one Russian content token matches.

    """
    matched, _ = ru_overlap_stats(left, right)
    return matched > 0


def infer_pos_hint(study_form: str) -> str:
    """Infer a coarse part-of-speech hint from a study form surface string.

    Returns:
        One of ``"grammar"``, ``"verb"``, ``"noun"``, or ``"unknown"``.

    """
    lower = normalize_text(study_form)
    if "\u2026" in lower or "..." in lower:
        return "grammar"
    if lower.startswith("to "):
        return "verb"
    if lower.startswith(("a ", "an ")):
        return "noun"
    return "unknown"


def deduplicate_reword_cards(cards: Sequence[ReWordCard]) -> tuple[ReWordCard, ...]:
    """Deduplicate ReWord cards by ``reword_id`` while preserving order.

    Returns:
        Tuple of unique ``ReWordCard`` instances.

    """
    seen_ids: set[str] = set()
    unique: list[ReWordCard] = []
    for card in cards:
        if card.reword_id in seen_ids:
            continue
        seen_ids.add(card.reword_id)
        unique.append(card)
    return tuple(unique)
