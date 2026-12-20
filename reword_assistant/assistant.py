from __future__ import annotations

import re
from dataclasses import KW_ONLY, dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from reword_assistant.csv_codec import (
    PAYLOAD_FIELD_NAMES,
    compute_csv_sha256,
    serialize_cards,
    validate_card_payload,
)
from reword_assistant.linguistics import (
    CardDraftRequest,
    DialogueTurn,
    MatchResult,
    PreparationStatus,
    PreparedCardResult,
    SenseOption,
    SourceDocument,
    SourceExtractionResult,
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
    BatchOutcomeKind,
    CardMetadata,
    CardPayload,
    CardQueueState,
    CardVersion,
    Confidence,
    CsvSyncState,
    EncounterContext,
    ExportItem,
    ExportRecord,
    HistoryAction,
    HistoryEntry,
    IgnoredSense,
    MatchDisposition,
    PartOfSpeech,
    QueueCard,
    ReviewDecisionStatus,
    ReviewFinding,
    Severity,
    SnapshotRecord,
    SpeechObservation,
)
from reword_assistant.review_analytics import (
    DEFAULT_REVIEW_PAGE_SIZE,
    ActivityReport,
    RecommendationsReport,
    ReviewDecisionResult,
    ReviewFilter,
    ReviewPage,
    analyze_active_speech,
    build_recommendations,
    compute_activity_report,
    decide_review_finding,
    paginate_review_findings,
    reconcile_review_decisions_with_snapshot,
    run_deep_review,
)
from reword_assistant.snapshots import (
    STALE_SNAPSHOT_DAYS,
    CorruptedSnapshotError,
    ReconcileResult,
    RotationProposal,
    SnapshotError,
    SnapshotIngestResult,
    apply_rotation_decision,
    check_snapshot_staleness,
    ingest_snapshot,
    load_sqlite_snapshot,
    reconcile_queue_with_snapshot,
)
from reword_assistant.storage import (
    AmbiguousWorkspaceError,
    CsvWriteError,
    DriveBackend,
    DriveUnavailableError,
    WorkspaceError,
    WorkspaceSetupResult,
    WorkspaceState,
    WorkspaceStatus,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

CURRENT_QUEUE_EXPORT_ID = "current-queue"
_EXAMPLE_FIELDS: frozenset[str] = frozenset({
    "example1_en",
    "example1_ru",
    "example2_en",
    "example2_ru",
})
_SINGLE_DISAMBIGUATION_COUNT = 2
_MAX_DISAMBIGUATION_ITEMS = 5
_TOP_RECOMMENDATIONS_COUNT = 5
_REWORD_MENTION_RE = re.compile(r"(?:@reword-assistant|\breword\b)", re.IGNORECASE)
_ADD_WITH_REWORD_RE = re.compile(
    r"(?:добавь(?:те)?|добавить|закинь(?:те)?)\s+"
    r"(?:в\s+reword\s*[:\u2014-]?\s*|[:\u2014-]?\s*)(?P<expr>.+)",
    re.IGNORECASE,
)
_GENERIC_ADD_RE = re.compile(
    r"^\s*(?:добавь(?:те)?|добавить|закинь(?:те)?)\b(?:\s*[:\u2014-]?\s*(?P<expr>.+))?",
    re.IGNORECASE,
)
_REMOVE_FROM_QUEUE_RE = re.compile(
    r"^\s*(?:убери|удали)\s+из\s+очереди\b(?:\s*[:\u2014-]?\s*(?P<expr>.+))?",
    re.IGNORECASE,
)
_EDIT_TRANSLATION_RE = re.compile(
    r"^\s*измени\s+перевод\b(?:\s+(?P<rest>.+))?", re.IGNORECASE
)
_EDIT_TRANSLATION_SPLIT_RE = re.compile(r"\s*(?::|->|\u2192)\s*")
_IGNORE_SENSE_RE = re.compile(
    r"^\s*больше\s+не\s+предлагай\b(?:\s*[:\u2014-]?\s*(?P<expr>.+))?", re.IGNORECASE
)
_ANALYZE_SPEECH_RE = re.compile(
    r"^\s*разбери\s+мои\s+ошибки\b(?:\s*[:\u2014-]?\s*(?P<utt>.+))?", re.IGNORECASE
)
_DISCUSSION_RE = re.compile(
    r"^\s*(?:что\s+значит|объясни|разница|почему|как\s+(?:сказать|переводится))\b",
    re.IGNORECASE,
)
_CONFIRM_EXCEPT_RE = re.compile(
    r"импортировал(?:\s+вс[её])?\s*,?\s*кроме\s*[:\u2014-]?\s*(?P<rest>.+)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class AssistantResponse:
    """Unified user-facing response envelope from ReWordAssistant."""

    message: str
    _: KW_ONLY
    wrote_state: bool = False
    needs_clarification: bool = False
    needs_confirmation: bool = False
    queue_size: int | None = None
    csv_link: str | None = None
    csv_stale: bool = False
    emergency_csv: str | None = None
    warnings: tuple[str, ...] = ()
    snapshot_age_days: int | None = None
    snapshot_refresh_reminder: bool = False


@dataclass(frozen=True, slots=True)
class AddCardResponse:
    """Result of processing a single card addition request."""

    response: AssistantResponse
    card: QueueCard | None = None
    match_result: MatchResult | None = None
    sense_options: tuple[SenseOption, ...] = ()
    typo_correction: tuple[str, str] | None = None
    p4_explanation: str = ""


@dataclass(frozen=True, slots=True)
class BatchItemOutcome:
    """Outcome for one expression inside a batch addition request."""

    raw_expression: str
    outcome: BatchOutcomeKind
    detail: str
    card_id: str | None = None
    sense_options: tuple[SenseOption, ...] = ()


@dataclass(frozen=True, slots=True)
class BatchAddResponse:
    """Result of processing a batch of card requests."""

    response: AssistantResponse
    outcomes: tuple[BatchItemOutcome, ...]
    added_count: int
    already_exists_count: int
    needs_clarification_count: int
    needs_p4_count: int
    failed_count: int


@dataclass(frozen=True, slots=True)
class ConfirmImportResponse:
    """Result of confirming a ReWord CSV import."""

    response: AssistantResponse
    confirmed_count: int
    remaining_count: int
    disambiguation_options: tuple[tuple[str, str], ...] = ()
    routed_to_review: tuple[ReviewFinding, ...] = ()


@dataclass(frozen=True, slots=True)
class EditCardResponse:
    """Result of editing a queued card."""

    response: AssistantResponse
    card: QueueCard
    diff_lines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SnapshotUploadResponse:
    """Result of validating, indexing, and reconciling a SQLite snapshot."""

    response: AssistantResponse
    ingest_result: SnapshotIngestResult | None = None
    reconcile_result: ReconcileResult | None = None


@dataclass(frozen=True, slots=True)
class _PreparedCandidate:
    request: CardDraftRequest
    payload: CardPayload
    metadata: CardMetadata
    unit_key: str
    typo_correction: tuple[str, str] | None


@dataclass(frozen=True, slots=True)
class _StalenessInfo:
    should_remind: bool
    age_days: int | None
    active_snap_id: str | None


@dataclass(frozen=True, slots=True)
class _AddContext:
    op_id: str
    now: datetime
    confirm_specialized: bool
    should_remind: bool
    age_days: int | None
    active_snap_id: str | None


@dataclass(frozen=True, slots=True)
class _BatchAccumulator:
    working_cards: list[QueueCard]
    new_history: list[HistoryEntry]
    new_findings: list[ReviewFinding]
    new_payloads: list[CardPayload]
    outcomes: list[BatchItemOutcome]


def _resolve_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(tz=UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def _new_op_id(prefix: str, chat_id: str, operation_id: str | None) -> str:
    if operation_id is not None:
        return operation_id
    return f"{prefix}-{chat_id}-{uuid4().hex[:12]}"


def _queued_cards(state: WorkspaceState) -> tuple[QueueCard, ...]:
    return tuple(c for c in state.cards if c.state is CardQueueState.QUEUED)


def _queue_size(state: WorkspaceState) -> int:
    return sum(1 for c in state.cards if c.state is CardQueueState.QUEUED)


def _serialize_queued(cards: Sequence[QueueCard]) -> str:
    payloads = [
        c.current_version.payload for c in cards if c.state is CardQueueState.QUEUED
    ]
    return serialize_cards(payloads)


def _known_vocabulary(state: WorkspaceState) -> tuple[str, ...]:
    return tuple(
        c.payload.study_form
        for c in state.vocabulary
        if c.has_history or c.is_custom or c.is_gpt
    )


def _active_snapshot(state: WorkspaceState) -> SnapshotRecord | None:
    active_id = state.settings.active_snapshot_id
    if active_id is None:
        return None
    return next((s for s in state.snapshots if s.snapshot_id == active_id), None)


def _require_active_snapshot(state: WorkspaceState) -> SnapshotRecord:
    snap = _active_snapshot(state)
    if snap is None:
        msg = "Active snapshot is required; upload a ReWord backup first"
        raise ValueError(msg)
    return snap


def _find_history_entry(
    state: WorkspaceState, operation_id: str
) -> HistoryEntry | None:
    for entry in reversed(state.history):
        if entry.operation_id == operation_id:
            return entry
    return None


def _build_export_items(cards: Sequence[QueueCard]) -> tuple[ExportItem, ...]:
    return tuple(
        ExportItem(
            card_id=card.card_id,
            version_id=card.current_version.version_id,
            version_number=card.current_version.version_number,
            study_form=card.current_version.payload.study_form,
            translation_ru=card.current_version.payload.translation_ru,
            payload=card.current_version.payload,
        )
        for card in cards
        if card.state is CardQueueState.QUEUED
    )


def _build_export_record(
    cards: Sequence[QueueCard],
    exports: Sequence[ExportRecord],
    csv_sha256: str,
    now: datetime,
) -> ExportRecord:
    return ExportRecord(
        export_id=f"exp-{len(exports) + 1}-{uuid4().hex[:8]}",
        created_at=now,
        items=_build_export_items(cards),
        confirmed_version_ids=frozenset(),
        csv_sha256=csv_sha256,
        is_emergency=False,
    )


def _heal_csv_if_stale(backend: DriveBackend, state: WorkspaceState) -> WorkspaceState:
    if state.settings.csv_sync_state not in {
        CsvSyncState.STALE,
        CsvSyncState.UNVERIFIED,
    }:
        return state
    try:
        backend.rebuild_csv()
    except CsvWriteError:
        return state
    return backend.load_state()


def _write_csv_or_mark_stale(
    backend: DriveBackend, state: WorkspaceState
) -> tuple[str | None, bool, tuple[str, ...]]:
    csv_text = _serialize_queued(state.cards)
    try:
        link = backend.write_csv(csv_text, queue_revision=state.revision)
    except CsvWriteError as exc:
        warning = (
            f"Очередь сохранена, но файл ReWord.csv отстаёт ({exc}). "
            "Выполните «Пересобери CSV» или повторите запрос."
        )
        return None, True, (warning,)
    return link, False, ()


def _make_new_queue_card(
    candidate: _PreparedCandidate, *, operation_id: str, now: datetime
) -> QueueCard:
    card_id = f"card-{uuid4().hex[:12]}"
    version = CardVersion(
        version_id=f"{card_id}-v1",
        version_number=1,
        payload=candidate.payload,
        metadata=candidate.metadata,
        created_at=now,
        operation_id=operation_id,
    )
    return QueueCard(
        card_id=card_id,
        unit_key=candidate.unit_key,
        state=CardQueueState.QUEUED,
        current_version=version,
        versions=(version,),
        request_count=1,
        created_at=now,
        updated_at=now,
    )


def _merge_alternative_examples(
    existing: QueueCard, candidate_payload: CardPayload, candidate_meta: CardMetadata
) -> tuple[tuple[str, str], ...]:
    primary = existing.current_version.payload
    known_pairs: set[tuple[str, str]] = {
        (primary.example1_en, primary.example1_ru),
        (primary.example2_en, primary.example2_ru),
    }
    merged = list(existing.current_version.metadata.alternative_examples)
    seen = set(merged) | known_pairs

    candidate_pairs = [
        (candidate_payload.example1_en, candidate_payload.example1_ru),
        (candidate_payload.example2_en, candidate_payload.example2_ru),
        *candidate_meta.alternative_examples,
    ]
    for pair in candidate_pairs:
        if pair not in seen:
            seen.add(pair)
            merged.append(pair)
    return tuple(merged)


def _merge_extra_contexts(
    existing: QueueCard, context: EncounterContext | None
) -> tuple[EncounterContext, ...]:
    if context is None:
        return existing.extra_contexts
    primary_ctx = existing.current_version.metadata.context
    if primary_ctx == context or context in existing.extra_contexts:
        return existing.extra_contexts
    return (*existing.extra_contexts, context)


def _format_add_summary(
    card: QueueCard,
    queue_size: int,
    csv_link: str | None,
    *,
    typo_correction: tuple[str, str] | None,
    warnings: Sequence[str],
) -> str:
    payload = card.current_version.payload
    ling = card.current_version.metadata.linguistics
    lines = [
        f"**{payload.study_form}** · {ling.priority.value} · {ling.cefr.value}",
        payload.translation_ru,
    ]
    if typo_correction is not None:
        orig, fixed = typo_correction
        lines.append(f"Исправлена опечатка: «{orig}» → «{fixed}».")
    if csv_link is not None:
        lines.append(f"\u0412 очереди {queue_size} карточ. Скачать CSV: {csv_link}")
    else:
        lines.append(
            f"\u0412 очереди {queue_size} карточ. Файл CSV требует обновления."
        )
    lines.extend(warnings)
    return "\n".join(lines)


def _build_polysemous_finding(
    match: MatchResult, candidate: _PreparedCandidate, now: datetime
) -> ReviewFinding | None:
    if match.matched_card_id is None:
        return None
    return ReviewFinding(
        finding_id=f"polysemous-{match.matched_card_id}-{candidate.unit_key}",
        card_ref=match.matched_card_id,
        card_version_ref="snapshot-polysemous",
        field_name="translation_ru",
        original_text=match.existing_translation,
        suggested_text=(
            f"Разделить значения: выделить «{candidate.payload.study_form}» "
            f"({candidate.payload.translation_ru}) в отдельную карточку"
        ),
        reason=(
            match.review_suggestion
            or "Старая многозначная карточка лишь частично объясняет новый смысл."
        ),
        severity=Severity.MEDIUM,
        confidence=Confidence.MEDIUM,
        study_priority=candidate.metadata.linguistics.priority,
        category="polysemous_partial",
        decision=ReviewDecisionStatus.OPEN,
        manual_edit_text=candidate.payload.translation_ru,
        created_at=now,
    )


def _emergency_response_for_request(
    request: CardDraftRequest, *, snapshot_age_days: int | None = None
) -> AddCardResponse:
    prepared = prepare_study_card(request)
    if prepared.status is PreparationStatus.NEEDS_CLARIFICATION:
        return AddCardResponse(
            response=AssistantResponse(
                message="Уточните значение выражения перед сохранением.",
                wrote_state=False,
                needs_clarification=True,
                snapshot_age_days=snapshot_age_days,
            ),
            sense_options=prepared.sense_options,
            typo_correction=prepared.typo_correction,
        )
    if prepared.status is PreparationStatus.NEEDS_P4_CONFIRMATION:
        return AddCardResponse(
            response=AssistantResponse(
                message=prepared.p4_explanation,
                wrote_state=False,
                needs_confirmation=True,
                snapshot_age_days=snapshot_age_days,
            ),
            typo_correction=prepared.typo_correction,
            p4_explanation=prepared.p4_explanation,
        )
    if prepared.status is PreparationStatus.FAILED or prepared.payload is None:
        return AddCardResponse(
            response=AssistantResponse(
                message=(
                    prepared.error_reason
                    or "\u041d\u0435 удалось подготовить карточку."
                ),
                wrote_state=False,
                snapshot_age_days=snapshot_age_days,
            ),
            typo_correction=prepared.typo_correction,
        )

    emergency_csv = serialize_cards((prepared.payload,))
    warning = (
        "Google Диск недоступен: выдана аварийная выгрузка. "
        "Возможна коллизия \u0441 основной очередью при потере ответа записи; "
        "вторая очередь не создавалась."
    )
    return AddCardResponse(
        response=AssistantResponse(
            message=(
                f"Диск недоступен. Аварийная выгрузка для "
                f"«{prepared.payload.study_form}» готова.\n{warning}"
            ),
            wrote_state=False,
            csv_link=None,
            emergency_csv=emergency_csv,
            warnings=(warning,),
            snapshot_age_days=snapshot_age_days,
        ),
        typo_correction=prepared.typo_correction,
    )


def _emergency_batch_response(requests: Sequence[CardDraftRequest]) -> BatchAddResponse:
    payloads: list[CardPayload] = []
    outcomes: list[BatchItemOutcome] = []
    for req in requests:
        prep = prepare_study_card(req)
        if prep.status is PreparationStatus.READY and prep.payload is not None:
            payloads.append(prep.payload)
            outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.FAILED,
                    detail="Диск недоступен; включено \u0432 аварийную выгрузку.",
                )
            )
        elif prep.status is PreparationStatus.NEEDS_CLARIFICATION:
            outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.NEEDS_CLARIFICATION,
                    detail="Требуется уточнение значения.",
                    sense_options=prep.sense_options,
                )
            )
        elif prep.status is PreparationStatus.NEEDS_P4_CONFIRMATION:
            outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.NEEDS_P4_CONFIRMATION,
                    detail=prep.p4_explanation,
                )
            )
        else:
            outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.FAILED,
                    detail=prep.error_reason or "Ошибка подготовки.",
                )
            )

    emergency_csv = serialize_cards(payloads) if payloads else None
    warning = (
        "Google Диск недоступен: выдана аварийная выгрузка без записи \u0432 очередь."
    )
    clarify = sum(
        1 for o in outcomes if o.outcome is BatchOutcomeKind.NEEDS_CLARIFICATION
    )
    p4 = sum(1 for o in outcomes if o.outcome is BatchOutcomeKind.NEEDS_P4_CONFIRMATION)
    failed = sum(1 for o in outcomes if o.outcome is BatchOutcomeKind.FAILED)
    return BatchAddResponse(
        response=AssistantResponse(
            message=warning,
            wrote_state=False,
            emergency_csv=emergency_csv,
            warnings=(warning,),
        ),
        outcomes=tuple(outcomes),
        added_count=0,
        already_exists_count=0,
        needs_clarification_count=clarify,
        needs_p4_count=p4,
        failed_count=failed,
    )


def _match_skipped_expression(study_form: str, skipped: Sequence[str]) -> bool:
    norm_form = " ".join(study_form.strip().lower().split())
    us_form, _ = normalize_spelling_us(norm_form)
    bare_form = re.sub(r"^(?:to|a|an)\s+", "", us_form)

    for raw_skip in skipped:
        norm_skip = " ".join(raw_skip.strip().lower().split())
        if not norm_skip:
            continue
        us_skip, _ = normalize_spelling_us(norm_skip)
        bare_skip = re.sub(r"^(?:to|a|an)\s+", "", us_skip)
        if us_skip == us_form or bare_skip == bare_form:
            return True
    return False


def _export_active_signature(
    export: ExportRecord, cards_by_id: dict[str, QueueCard]
) -> frozenset[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for item in export.items:
        if item.version_id in export.confirmed_version_ids:
            continue
        card = cards_by_id.get(item.card_id)
        if card is not None and card.state is CardQueueState.QUEUED:
            pairs.append((item.card_id, item.version_id))
    return frozenset(pairs)


def _find_unconfirmed_exports(state: WorkspaceState) -> tuple[ExportRecord, ...]:
    cards_by_id = {c.card_id: c for c in state.cards}
    return tuple(
        exp
        for exp in state.exports
        if not exp.is_emergency and bool(_export_active_signature(exp, cards_by_id))
    )


def _deduplicate_export_snapshots(
    exports: Sequence[ExportRecord], cards_by_id: dict[str, QueueCard]
) -> tuple[ExportRecord, ...]:
    by_sig: dict[frozenset[tuple[str, str]], ExportRecord] = {}
    ordered_sigs: list[frozenset[tuple[str, str]]] = []
    for exp in exports:
        sig = _export_active_signature(exp, cards_by_id)
        if not sig:
            continue
        if sig not in by_sig:
            ordered_sigs.append(sig)
        by_sig[sig] = exp
    return tuple(by_sig[sig] for sig in ordered_sigs)


def _format_distinct_size_options(
    distinct: Sequence[ExportRecord], active_items_list: Sequence[Sequence[ExportItem]]
) -> tuple[tuple[tuple[str, str], ...], str]:
    options: list[tuple[str, str]] = []
    sizes: list[int] = []
    for exp, items in zip(distinct, active_items_list, strict=True):
        sizes.append(len(items))
        label = (
            f"Текущая очередь ({len(items)} карточ.)"
            if exp.export_id == CURRENT_QUEUE_EXPORT_ID
            else f"Выгрузка от {exp.created_at.isoformat()} ({len(items)} карточ.)"
        )
        options.append((exp.export_id, label))
    if len(sizes) == _SINGLE_DISAMBIGUATION_COUNT:
        high, low = max(sizes), min(sizes)
        msg = (
            f"Уточните, какую выгрузку вы импортировали: "
            f"все {high} или предыдущие {low}?"
        )
    else:
        size_labels = ", ".join(str(s) for s in sizes)
        msg = (
            f"Найдено несколько выгрузок ({size_labels}). "
            "Уточните, какую вы импортировали."
        )
    return tuple(options), msg


def _build_disambiguation_options(
    distinct: Sequence[ExportRecord], cards_by_id: dict[str, QueueCard]
) -> tuple[tuple[tuple[str, str], ...], str]:
    active_items_list = [
        [
            item
            for item in exp.items
            if item.version_id not in exp.confirmed_version_ids
            and (c := cards_by_id.get(item.card_id)) is not None
            and c.state is CardQueueState.QUEUED
        ]
        for exp in distinct
    ]
    sizes = [len(items) for items in active_items_list]
    if len(set(sizes)) == len(sizes):
        return _format_distinct_size_options(distinct, active_items_list)

    all_pairs = [
        {(item.study_form, item.version_number) for item in items}
        for items in active_items_list
    ]
    common = set.intersection(*all_pairs) if all_pairs else set()
    options: list[tuple[str, str]] = []
    descriptions: list[str] = []
    for exp, items, pair_set in zip(
        distinct, active_items_list, all_pairs, strict=True
    ):
        diff_only = sorted(pair_set - common)
        sample = diff_only or sorted(pair_set)
        summary = ", ".join(
            f"{form} (v{ver})" for form, ver in sample[:_MAX_DISAMBIGUATION_ITEMS]
        )
        desc = f"{len(items)} карточ.: {summary}"
        options.append((exp.export_id, desc))
        descriptions.append(desc)

    joined = " | ".join(descriptions)
    msg = f"Несколько выгрузок одинакового размера. Уточните копию: {joined}"
    return tuple(options), msg


def _build_live_queue_export(
    queued: Sequence[QueueCard], now: datetime
) -> ExportRecord:
    return ExportRecord(
        export_id=CURRENT_QUEUE_EXPORT_ID,
        created_at=now,
        items=_build_export_items(queued),
        confirmed_version_ids=frozenset(),
        csv_sha256=compute_csv_sha256(_serialize_queued(queued)),
        is_emergency=False,
    )


def _stale_snapshot_warning(
    age_days: int | None, *, should_remind: bool
) -> tuple[str, ...]:
    if not should_remind or age_days is None:
        return ()
    return (
        f"Снимку базы ReWord уже {age_days} дн. — рекомендую загрузить свежий бэкап.",
    )


def _resolve_explicit_export(
    *,
    state: WorkspaceState,
    export_id: str,
    cards_by_id: dict[str, QueueCard],
    verified_link: str | None,
    now: datetime,
) -> ExportRecord | ConfirmImportResponse:
    q_size = _queue_size(state)
    if export_id == CURRENT_QUEUE_EXPORT_ID:
        queued = _queued_cards(state)
        if not queued:
            return ConfirmImportResponse(
                response=AssistantResponse(
                    message="\u041d\u0435т неподтверждённых выгрузок для закрытия.",
                    wrote_state=False,
                    queue_size=q_size,
                    csv_link=verified_link,
                ),
                confirmed_count=0,
                remaining_count=q_size,
            )
        return _build_live_queue_export(queued, now)

    target = next((e for e in state.exports if e.export_id == export_id), None)
    if target is None:
        msg = f"Export not found: {export_id}"
        raise ValueError(msg)
    if not _export_active_signature(target, cards_by_id):
        return ConfirmImportResponse(
            response=AssistantResponse(
                message="Эта выгрузка уже была подтверждена ранее.",
                wrote_state=False,
                queue_size=q_size,
                csv_link=verified_link,
            ),
            confirmed_count=0,
            remaining_count=q_size,
        )
    return target


def _resolve_target_export(
    *,
    state: WorkspaceState,
    export_id: str | None,
    q_size: int,
    verified_link: str | None,
    now: datetime,
) -> ExportRecord | ConfirmImportResponse:
    cards_by_id = {c.card_id: c for c in state.cards}
    if export_id is not None:
        return _resolve_explicit_export(
            state=state,
            export_id=export_id,
            cards_by_id=cards_by_id,
            verified_link=verified_link,
            now=now,
        )

    unconfirmed = _find_unconfirmed_exports(state)
    distinct = list(_deduplicate_export_snapshots(unconfirmed, cards_by_id))
    distinct_sigs = {_export_active_signature(exp, cards_by_id) for exp in distinct}
    queued = _queued_cards(state)
    live_sig = frozenset((c.card_id, c.current_version.version_id) for c in queued)
    if live_sig and live_sig not in distinct_sigs:
        distinct.append(_build_live_queue_export(queued, now))

    if not distinct:
        return ConfirmImportResponse(
            response=AssistantResponse(
                message="\u041d\u0435т неподтверждённых выгрузок для закрытия.",
                wrote_state=False,
                queue_size=q_size,
                csv_link=verified_link,
            ),
            confirmed_count=0,
            remaining_count=q_size,
        )
    if len(distinct) > 1:
        options, msg = _build_disambiguation_options(distinct, cards_by_id)
        return ConfirmImportResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=False,
                needs_clarification=True,
                queue_size=q_size,
                csv_link=verified_link,
            ),
            confirmed_count=0,
            remaining_count=q_size,
            disambiguation_options=options,
        )
    return distinct[0]


def _compute_edit_diff_and_warnings(
    reference_payload: CardPayload,
    new_payload: CardPayload,
    *,
    was_exported_unconfirmed: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    diff_lines: list[str] = []
    changed_fields: set[str] = set()
    for field_name, old_val, new_val in zip(
        PAYLOAD_FIELD_NAMES,
        reference_payload.to_row(),
        new_payload.to_row(),
        strict=True,
    ):
        if old_val != new_val:
            changed_fields.add(field_name)
            diff_lines.append(f"{field_name}: {old_val} -> {new_val}")

    warnings: list[str] = []
    if was_exported_unconfirmed and changed_fields:
        if "translation_ru" in changed_fields:
            warnings.append(
                "Карточка уже выгружалась: изменение перевода при повторном "
                "импорте может создать дубликат \u0432 ReWord."
            )
        elif changed_fields & _EXAMPLE_FIELDS:
            warnings.append(
                "Карточка уже выгружалась: если изменились только примеры, "
                "повторный импорт может сохранить прежний текст примеров \u0432 ReWord."
            )
        else:
            warnings.append(
                "Карточка уже выгружалась; ранее скачанная копия содержит "
                "прежнюю редакцию."
            )
    return tuple(diff_lines), tuple(warnings)


def _route_new_edit_findings(
    card: QueueCard, exported_item: ExportItem, *, now: datetime
) -> tuple[ReviewFinding, ...]:
    findings: list[ReviewFinding] = []
    for field_name, old_val, new_val in zip(
        PAYLOAD_FIELD_NAMES,
        exported_item.payload.to_row(),
        card.current_version.payload.to_row(),
        strict=True,
    ):
        if old_val == new_val:
            continue
        reason = (
            f"Импортирована прежняя редакция (v{exported_item.version_number}); "
            f"новая правка (v{card.current_version.version_number}) "
            "перенесена \u0432 ревизию без повторного импорта."
        )
        findings.append(
            ReviewFinding(
                finding_id=(
                    f"import-edit-{card.card_id}-"
                    f"{card.current_version.version_id}-{field_name}"
                ),
                card_ref=card.card_id,
                card_version_ref=card.current_version.version_id,
                field_name=field_name,
                original_text=old_val,
                suggested_text=new_val,
                reason=reason,
                severity=Severity.MEDIUM,
                confidence=Confidence.HIGH,
                study_priority=card.current_version.metadata.linguistics.priority,
                category="GPT",
                decision=ReviewDecisionStatus.OPEN,
                manual_edit_text=new_val,
                created_at=now,
            )
        )
    return tuple(findings)


def _find_latest_undoable_entry(history: Sequence[HistoryEntry]) -> HistoryEntry | None:
    undone_keys: set[tuple[str, str]] = {
        (entry.card_id, entry.version_id)
        for entry in history
        if entry.action is HistoryAction.UNDO
        and entry.card_id is not None
        and entry.version_id is not None
    }
    for entry in reversed(history):
        if entry.action not in {HistoryAction.ADD, HistoryAction.EDIT}:
            continue
        if entry.card_id is None or entry.version_id is None:
            continue
        if (entry.card_id, entry.version_id) in undone_keys:
            continue
        return entry
    return None


def _strip_reword_mention(text: str) -> str:
    return " ".join(_REWORD_MENTION_RE.sub("", text).split()).strip()


def _clean_extracted_expr(raw: str) -> str:
    cleaned = raw.strip().strip("«»\"'`.,;!?")
    return " ".join(cleaned.split())


def _latest_unconfirmed_export_item(
    state: WorkspaceState, card_id: str
) -> ExportItem | None:
    for exp in reversed(state.exports):
        if exp.is_emergency:
            continue
        for item in exp.items:
            if (
                item.card_id == card_id
                and item.version_id not in exp.confirmed_version_ids
            ):
                return item
    return None


def _validate_and_build_edit_payload(
    old_payload: CardPayload, edits: dict[str, str | None]
) -> CardPayload:
    new_payload = CardPayload(
        study_form=old_payload.study_form,
        ipa=edits["ipa"] if edits["ipa"] is not None else old_payload.ipa,
        translation_ru=(
            edits["translation_ru"]
            if edits["translation_ru"] is not None
            else old_payload.translation_ru
        ),
        example1_en=(
            edits["example1_en"]
            if edits["example1_en"] is not None
            else old_payload.example1_en
        ),
        example1_ru=(
            edits["example1_ru"]
            if edits["example1_ru"] is not None
            else old_payload.example1_ru
        ),
        example2_en=(
            edits["example2_en"]
            if edits["example2_en"] is not None
            else old_payload.example2_en
        ),
        example2_ru=(
            edits["example2_ru"]
            if edits["example2_ru"] is not None
            else old_payload.example2_ru
        ),
    )
    errors = validate_card_payload(new_payload)
    if errors:
        msg = f"Invalid edited card payload: {'; '.join(errors)}"
        raise ValueError(msg)
    return new_payload


class ReWordAssistant:  # ruff: ignore[too-many-public-methods]
    """Unified command orchestrator for ReWord Assistant across chats."""

    def __init__(
        self,
        backend: DriveBackend,
        *,
        chat_id: str = "chat-1",
        owner: str = "user@example.com",
    ) -> None:
        self.backend = backend
        self.chat_id = chat_id
        self.owner = owner

    def setup(
        self, *, preferred_folder_id: str | None = None, now: datetime | None = None
    ) -> tuple[WorkspaceSetupResult, AssistantResponse]:
        ts = _resolve_now(now)
        setup_res = self.backend.setup_workspace(
            owner=self.owner, now=ts, preferred_folder_id=preferred_folder_id
        )
        state = self.backend.load_state()
        has_setup_history = any(
            entry.action is HistoryAction.SETUP for entry in state.history
        )
        wrote_state = bool(setup_res.created_resources)
        if not has_setup_history:
            entry = HistoryEntry(
                operation_id=f"setup-{self.chat_id}-initial",
                action=HistoryAction.SETUP,
                timestamp=ts,
                chat_id=self.chat_id,
                summary="Первоначальная настройка рабочей области ReWord.",
            )
            state = self.backend.commit_state(
                replace(state, history=(*state.history, entry))
            )
            wrote_state = True

        q_size = _queue_size(state)
        csv_link = setup_res.settings.csv_link if setup_res.csv_verified else None
        warnings = (
            ()
            if setup_res.csv_verified
            else (
                "\u041d\u0435 удалось проверить целостность ReWord.csv при настройке.",
            )
        )
        parts = [
            "Подключение \u043a Google Диску проверено.",
            f"Созданы: {', '.join(setup_res.created_resources) or 'нет'}.",
            f"Существующие: {', '.join(setup_res.existing_resources) or 'нет'}.",
            f"\u0412 очереди {q_size} карточ.",
        ]
        if setup_res.needs_snapshot_prompt:
            parts.append("Предлагаю загрузить свежий снимок базы ReWord (бэкап).")
        if csv_link is not None:
            parts.append(f"Ссылка на CSV: {csv_link}")

        response = AssistantResponse(
            message=" ".join(parts),
            wrote_state=wrote_state,
            queue_size=q_size,
            csv_link=csv_link,
            csv_stale=not setup_res.csv_verified,
            warnings=warnings,
        )
        return setup_res, response

    def status(
        self, *, now: datetime | None = None
    ) -> tuple[WorkspaceStatus, AssistantResponse]:
        ts = _resolve_now(now)
        ws_status = self.backend.get_status(now=ts)
        csv_stale = ws_status.csv_sync_state in {
            CsvSyncState.STALE,
            CsvSyncState.UNVERIFIED,
            CsvSyncState.MISSING,
        }
        snapshot_desc = (
            "снимок не загружен"
            if ws_status.snapshot_missing
            else f"снимок {ws_status.active_snapshot_id} "
            f"(возраст: {ws_status.snapshot_age_days} дн.)"
        )
        link_desc = (
            f"Ссылка: {ws_status.csv_link}"
            if ws_status.csv_link is not None
            else "Актуальная ссылка недоступна"
        )
        msg = (
            f"База: {'доступна' if ws_status.db_available else 'недоступна'}, "
            f"{snapshot_desc}, \u0432 очереди {ws_status.queue_size}, "
            f"CSV: {ws_status.csv_sync_state.value}. {link_desc}"
        )
        if ws_status.warnings:
            joined_warn = "; ".join(ws_status.warnings)
            msg = f"{msg}\n" + f"Предупреждения: {joined_warn}"
        reminder = (
            ws_status.snapshot_age_days is not None
            and ws_status.snapshot_age_days >= STALE_SNAPSHOT_DAYS
        )
        response = AssistantResponse(
            message=msg,
            wrote_state=False,
            queue_size=ws_status.queue_size if ws_status.db_available else None,
            csv_link=ws_status.csv_link,
            csv_stale=csv_stale,
            warnings=ws_status.warnings,
            snapshot_age_days=ws_status.snapshot_age_days,
            snapshot_refresh_reminder=reminder,
        )
        return ws_status, response

    def rebuild_csv(self, *, now: datetime | None = None) -> AssistantResponse:
        _ = _resolve_now(now)
        state = self.backend.load_state()
        q_size = _queue_size(state)
        try:
            link = self.backend.rebuild_csv()
        except CsvWriteError as exc:
            return AssistantResponse(
                message=f"\u041d\u0435 удалось пересобрать ReWord.csv: {exc}",
                wrote_state=False,
                queue_size=q_size,
                csv_link=None,
                csv_stale=True,
                warnings=(str(exc),),
            )
        return AssistantResponse(
            message=f"Файл ReWord.csv пересобран ({q_size} карточ.). Ссылка: {link}",
            wrote_state=False,
            queue_size=q_size,
            csv_link=link,
            csv_stale=False,
        )

    def restore_deleted_csv(
        self, *, confirmed: bool, now: datetime | None = None
    ) -> AssistantResponse:
        _ = _resolve_now(now)
        if not confirmed:
            return AssistantResponse(
                message=(
                    "Требуется явное подтверждение (confirmed=True) для "
                    "восстановления удалённого ReWord.csv."
                ),
                wrote_state=False,
                needs_confirmation=True,
            )
        link, link_changed = self.backend.restore_deleted_csv(confirmed=True)
        state = self.backend.load_state()
        q_size = _queue_size(state)
        link_changed_warn = (
            "Ссылка на ReWord.csv изменилась после восстановления файла."
        )
        warnings: tuple[str, ...] = (link_changed_warn,) if link_changed else ()
        msg = (
            f"Файл ReWord.csv восстановлен из очереди ({q_size} карточ.). "
            f"Ссылка: {link}"
        )
        if link_changed:
            msg = f"{msg}\n{link_changed_warn}"
        return AssistantResponse(
            message=msg,
            wrote_state=True,
            queue_size=q_size,
            csv_link=link,
            csv_stale=False,
            warnings=warnings,
        )

    def restore_database(
        self, *, version_index: int = -1, confirmed: bool, now: datetime | None = None
    ) -> AssistantResponse:
        _ = _resolve_now(now)
        if not confirmed:
            return AssistantResponse(
                message=(
                    "Требуется явное подтверждение (confirmed=True) для "
                    "восстановления базы ReWord Database."
                ),
                wrote_state=False,
                needs_confirmation=True,
            )
        restored = self.backend.restore_database_from_version(
            version_index, confirmed=True
        )
        q_size = _queue_size(restored)
        csv_link: str | None = None
        csv_stale = restored.settings.csv_sync_state is not CsvSyncState.SYNCED
        warnings: tuple[str, ...] = ()
        if restored.settings.csv_sync_state is CsvSyncState.STALE:
            csv_link, csv_stale, warnings = _write_csv_or_mark_stale(
                self.backend, restored
            )
        elif restored.settings.csv_sync_state is CsvSyncState.SYNCED:
            csv_link = restored.settings.csv_link
        else:
            missing_csv_warn = (
                "Файл ReWord.csv отсутствует; восстановите \u0435\u0433\u043e отдельно."
            )
            warnings = (missing_csv_warn,)

        return AssistantResponse(
            message=(
                f"База данных восстановлена (версия ревизии {restored.revision}, "
                f"\u0432 очереди {q_size} карточ.)."
            ),
            wrote_state=True,
            queue_size=q_size,
            csv_link=csv_link,
            csv_stale=csv_stale,
            warnings=warnings,
        )

    def handle_message(
        self,
        text: str,
        *,
        other_services_present: bool = False,
        now: datetime | None = None,
        operation_id: str | None = None,
    ) -> AssistantResponse:
        ts = _resolve_now(now)
        stripped = text.strip()
        if not stripped:
            return AssistantResponse(
                message="Напишите команду или выражение для разбора.", wrote_state=False
            )

        reword_mentioned = _REWORD_MENTION_RE.search(stripped) is not None
        normalized = _strip_reword_mention(stripped)
        lower = normalized.lower()

        if _DISCUSSION_RE.match(lower) is not None:
            return AssistantResponse(
                message=(
                    "Это обычный разбор лексики без добавления \u0432 очередь. "
                    "Если нужно сохранить выражение, напишите "
                    "«Добавь \u0432 ReWord: ...»."
                ),
                wrote_state=False,
            )

        if (
            other_services_present
            and not reword_mentioned
            and _GENERIC_ADD_RE.match(lower) is not None
        ):
            return AssistantResponse(
                message=(
                    "\u0412 чате подключено несколько сервисов. Уточните, куда "
                    "добавить выражение (например: «Добавь \u0432 ReWord: ...»)."
                ),
                wrote_state=False,
                needs_clarification=True,
            )

        return self._dispatch_command(
            normalized, lower, now=ts, operation_id=operation_id
        )

    def _dispatch_regex_command(
        self, normalized: str, *, now: datetime, operation_id: str | None
    ) -> AssistantResponse | None:
        add_match = _ADD_WITH_REWORD_RE.match(normalized)
        if add_match is not None:
            expr = _clean_extracted_expr(add_match.group("expr"))
            if not expr:
                return AssistantResponse(
                    message="Укажите выражение после команды «Добавь \u0432 ReWord».",
                    wrote_state=False,
                    needs_clarification=True,
                )
            return self.add_expression(
                CardDraftRequest(raw_expression=expr),
                operation_id=operation_id,
                now=now,
            ).response

        patterns: tuple[
            tuple[re.Pattern[str], str, Callable[[str], AssistantResponse]], ...
        ] = (
            (
                _REMOVE_FROM_QUEUE_RE,
                "expr",
                lambda val: self._handle_remove_command(
                    val, operation_id=operation_id, now=now
                ),
            ),
            (
                _EDIT_TRANSLATION_RE,
                "rest",
                lambda val: self._handle_edit_translation_command(
                    val, operation_id=operation_id, now=now
                ),
            ),
            (
                _IGNORE_SENSE_RE,
                "expr",
                lambda val: self._handle_ignore_command(
                    val, operation_id=operation_id, now=now
                ),
            ),
            (
                _ANALYZE_SPEECH_RE,
                "utt",
                lambda val: self._handle_analyze_speech_command(
                    val, operation_id=operation_id, now=now
                ),
            ),
        )
        for pattern, group_name, handler in patterns:
            match = pattern.match(normalized)
            if match is not None:
                return handler(match.group(group_name) or "")
        return None

    def _dispatch_command(
        self, normalized: str, lower: str, *, now: datetime, operation_id: str | None
    ) -> AssistantResponse:
        regex_response = self._dispatch_regex_command(
            normalized, now=now, operation_id=operation_id
        )
        if regex_response is not None:
            return regex_response

        routes: tuple[tuple[str, Callable[[], AssistantResponse]], ...] = (
            ("настрой", lambda: self._handle_setup_command(now=now)),
            ("покажи статус", lambda: self.status(now=now)[1]),
            ("что в очереди", self._handle_queue_summary),
            ("пересобери csv", lambda: self.rebuild_csv(now=now)),
            (
                "выгрузи",
                lambda: self.export_queue(operation_id=operation_id, now=now)[1],
            ),
            (
                "импортировал",
                lambda: self._handle_import_command(
                    normalized, now=now, operation_id=operation_id
                ),
            ),
            (
                "отмени последнее действие",
                lambda: self.undo_last_action(operation_id=operation_id, now=now),
            ),
            ("обнови базу", self._handle_update_db_command),
            ("проведи ревизию", lambda: self._handle_review_command(now=now)),
            ("покажи прогресс", self._handle_progress_command),
            ("что повторить", lambda: self._handle_recommendations_command(now=now)),
        )
        for trigger, handler in routes:
            if trigger in lower:
                return handler()
        if lower == "статус":
            return self.status(now=now)[1]

        return AssistantResponse(
            message=(
                "Команда на запись не распознана; обсуждение не изменяет очередь "
                "и словарь ReWord."
            ),
            wrote_state=False,
        )

    def _resolve_single_queued_card(
        self, expr: str
    ) -> tuple[QueueCard | None, AssistantResponse | None]:
        queued = self.get_queue()
        matches = tuple(
            card
            for card in queued
            if _match_skipped_expression(
                card.current_version.payload.study_form, (expr,)
            )
        )
        link = self.backend.get_verified_csv_link()
        if not matches:
            return None, AssistantResponse(
                message=f"Выражение «{expr}» не найдено в очереди.",
                wrote_state=False,
                queue_size=len(queued),
                csv_link=link,
            )
        if len(matches) > 1:
            forms = ", ".join(
                f"{c.current_version.payload.study_form} "
                f"({c.current_version.metadata.linguistics.sense_key})"
                for c in matches
            )
            return None, AssistantResponse(
                message=(
                    f"Найдено несколько карточек в очереди: {forms}. Уточните смысл."
                ),
                wrote_state=False,
                needs_clarification=True,
                queue_size=len(queued),
                csv_link=link,
            )
        return matches[0], None

    def _handle_remove_command(
        self, raw_expr: str, *, operation_id: str | None, now: datetime
    ) -> AssistantResponse:
        expr = _clean_extracted_expr(raw_expr)
        if not expr:
            return AssistantResponse(
                message="Укажите выражение, которое нужно убрать из очереди.",
                wrote_state=False,
                needs_clarification=True,
            )
        card, err_resp = self._resolve_single_queued_card(expr)
        if err_resp is not None or card is None:
            return err_resp or AssistantResponse(
                message=f"Выражение «{expr}» не найдено в очереди.", wrote_state=False
            )
        return self.remove_from_queue(card.card_id, operation_id=operation_id, now=now)

    def _handle_edit_translation_command(
        self, raw_rest: str, *, operation_id: str | None, now: datetime
    ) -> AssistantResponse:
        stripped = raw_rest.strip()
        split_match = _EDIT_TRANSLATION_SPLIT_RE.search(stripped)
        if split_match is None:
            return AssistantResponse(
                message=(
                    "Укажите выражение и новый перевод в формате: "
                    "«Измени перевод <выражение>: <новый перевод>»."
                ),
                wrote_state=False,
                needs_clarification=True,
            )
        expr = _clean_extracted_expr(stripped[: split_match.start()])
        new_translation = stripped[split_match.end() :].strip().strip("«»\"'")
        if not expr or not new_translation:
            return AssistantResponse(
                message="Укажите выражение и новый перевод для обновления карточки.",
                wrote_state=False,
                needs_clarification=True,
            )
        card, err_resp = self._resolve_single_queued_card(expr)
        if err_resp is not None or card is None:
            return err_resp or AssistantResponse(
                message=f"Выражение «{expr}» не найдено в очереди.", wrote_state=False
            )
        return self.edit_card(
            card.card_id,
            translation_ru=new_translation,
            operation_id=operation_id,
            now=now,
        ).response

    def _handle_ignore_command(
        self, raw_expr: str, *, operation_id: str | None, now: datetime
    ) -> AssistantResponse:
        expr = _clean_extracted_expr(raw_expr)
        if not expr:
            return AssistantResponse(
                message="Укажите выражение, которое больше не нужно предлагать.",
                wrote_state=False,
                needs_clarification=True,
            )
        prepared = prepare_study_card(
            CardDraftRequest(raw_expression=expr, confirm_p4=True)
        )
        if prepared.status is PreparationStatus.READY and prepared.metadata is not None:
            pos = prepared.metadata.linguistics.part_of_speech
            sense_key = prepared.metadata.linguistics.sense_key
            study_form = (
                prepared.payload.study_form if prepared.payload is not None else expr
            )
        else:
            pos = PartOfSpeech.EXPRESSION
            sense_key = "default"
            study_form = expr
        return self.ignore_sense(
            study_form, pos, sense_key, operation_id=operation_id, now=now
        )

    def _handle_analyze_speech_command(
        self, raw_utterance: str, *, operation_id: str | None, now: datetime
    ) -> AssistantResponse:
        utterance = raw_utterance.strip()
        if not utterance:
            return AssistantResponse(
                message=(
                    "Укажите реплику или фрагмент речи после команды "
                    "«Разбери мои ошибки»."
                ),
                wrote_state=False,
                needs_clarification=True,
            )
        state_before = self.backend.load_state()
        count_before = len(state_before.speech_observations)
        observations = self.analyze_speech(
            [utterance],
            topic="active speech",
            explicit_command=True,
            operation_id=operation_id,
            now=now,
        )
        state_after = self.backend.load_state()
        wrote_state = len(state_after.speech_observations) > count_before
        q_size = _queue_size(state_after)
        link = self.backend.get_verified_csv_link()
        if not observations:
            return AssistantResponse(
                message=(
                    "Выраженных ошибок грамматики или управления в реплике не найдено."
                ),
                wrote_state=False,
                queue_size=q_size,
                csv_link=link,
            )
        details = "; ".join(
            f"«{obs.user_pattern}» -> «{obs.natural_us_variant}»"
            for obs in observations
        )
        return AssistantResponse(
            message=f"Наблюдения \u043e\u0431 активной речи сохранены: {details}.",
            wrote_state=wrote_state,
            queue_size=q_size,
            csv_link=link,
        )

    @staticmethod
    def _handle_update_db_command() -> AssistantResponse:
        return AssistantResponse(
            message=(
                "Для обновления базы укажите путь к файлу резервной копии ReWord "
                "(.sqlite / .db) или загрузите бэкап через upload_snapshot."
            ),
            wrote_state=False,
            needs_clarification=True,
        )

    def _handle_setup_command(self, *, now: datetime) -> AssistantResponse:
        try:
            _, response = self.setup(now=now)
        except AmbiguousWorkspaceError as exc:
            return AssistantResponse(
                message=(
                    f"{exc}. Укажите идентификатор нужной папки ReWord для продолжения."
                ),
                wrote_state=False,
                needs_clarification=True,
            )
        except WorkspaceError as exc:
            return AssistantResponse(
                message=f"Ошибка настройки рабочей области: {exc}",
                wrote_state=False,
                warnings=(str(exc),),
            )
        return response

    def _handle_queue_summary(self) -> AssistantResponse:
        queued = self.get_queue()
        link = self.backend.get_verified_csv_link()
        if not queued:
            return AssistantResponse(
                message="Очередь на импорт пуста.",
                wrote_state=False,
                queue_size=0,
                csv_link=link,
            )
        items = ", ".join(c.current_version.payload.study_form for c in queued)
        return AssistantResponse(
            message=f"\u0412 очереди {len(queued)} карточ.: {items}.",
            wrote_state=False,
            queue_size=len(queued),
            csv_link=link,
        )

    def _handle_import_command(
        self, normalized: str, *, now: datetime, operation_id: str | None
    ) -> AssistantResponse:
        except_match = _CONFIRM_EXCEPT_RE.search(normalized)
        skipped: tuple[str, ...] = ()
        if except_match is not None:
            raw_rest = except_match.group("rest")
            skipped = tuple(
                _clean_extracted_expr(part)
                for part in re.split(r"[,;]+", raw_rest)
                if _clean_extracted_expr(part)
            )
        return self.confirm_import(
            skipped_expressions=skipped, operation_id=operation_id, now=now
        ).response

    def _handle_review_command(self, *, now: datetime) -> AssistantResponse:
        state = self.backend.load_state()
        if _active_snapshot(state) is None:
            return AssistantResponse(
                message="Сначала загрузите снимок базы ReWord для проведения ревизии.",
                wrote_state=False,
                queue_size=_queue_size(state),
            )
        findings = self.run_review(now=now)
        open_count = sum(1 for f in findings if f.decision is ReviewDecisionStatus.OPEN)
        return AssistantResponse(
            message=(
                f"Ревизия завершена: всего замечаний {len(findings)}, "
                f"открытых {open_count}."
            ),
            wrote_state=True,
            queue_size=_queue_size(state),
            csv_link=self.backend.get_verified_csv_link(),
        )

    def _handle_progress_command(self) -> AssistantResponse:
        state = self.backend.load_state()
        if _active_snapshot(state) is None:
            return AssistantResponse(
                message=(
                    "Сначала загрузите снимок базы ReWord для отчёта \u043e прогрессе."
                ),
                wrote_state=False,
                queue_size=_queue_size(state),
            )
        report = self.get_activity()
        return AssistantResponse(
            message=(
                f"Карточек \u0432 снимке: {report.unique_cards_total}, "
                f"подтверждённых событий: {report.total_events}, "
                f"активных дней: {len(report.active_days)}."
            ),
            wrote_state=False,
            queue_size=_queue_size(state),
        )

    def _handle_recommendations_command(self, *, now: datetime) -> AssistantResponse:
        state = self.backend.load_state()
        if _active_snapshot(state) is None:
            return AssistantResponse(
                message="Сначала загрузите снимок базы ReWord для подбора повторений.",
                wrote_state=False,
                queue_size=_queue_size(state),
            )
        recs = self.get_recommendations(now=now)
        top = (
            ", ".join(
                item.study_form
                for item in recs.due_for_review[:_TOP_RECOMMENDATIONS_COUNT]
            )
            or "нет"
        )
        return AssistantResponse(
            message=(
                f"Рекомендую повторить ({len(recs.due_for_review)}): {top}. "
                f"Пробелов рабочей лексики: {len(recs.work_call_gaps)}."
            ),
            wrote_state=False,
            queue_size=_queue_size(state),
        )

    def _persist_staleness_reminder(
        self, state: WorkspaceState, *, should_remind: bool, active_snap_id: str | None
    ) -> WorkspaceState:
        if not should_remind or active_snap_id is None:
            return state
        return self.backend.commit_state(
            replace(
                state,
                settings=replace(
                    state.settings, stale_snapshot_reminded_for=active_snap_id
                ),
            )
        )

    def add_expression(
        self,
        request: CardDraftRequest,
        *,
        operation_id: str | None = None,
        now: datetime | None = None,
        confirm_specialized: bool = False,
    ) -> AddCardResponse:
        ts = _resolve_now(now)
        try:
            state = self.backend.load_state()
        except DriveUnavailableError:
            return _emergency_response_for_request(request)

        if operation_id is not None:
            existing_entry = _find_history_entry(state, operation_id)
            if existing_entry is not None and existing_entry.card_id is not None:
                return self._handle_idempotent_add_retry(state, existing_entry.card_id)

        state = _heal_csv_if_stale(self.backend, state)
        active_snap = _active_snapshot(state)
        should_remind, age_days = check_snapshot_staleness(
            active_snap,
            now=ts,
            already_reminded_for=state.settings.stale_snapshot_reminded_for,
        )
        staleness = _StalenessInfo(
            should_remind=should_remind,
            age_days=age_days,
            active_snap_id=active_snap.snapshot_id if active_snap else None,
        )

        prepared = prepare_study_card(
            request, known_vocabulary=_known_vocabulary(state)
        )
        if (
            prepared.status is not PreparationStatus.READY
            or prepared.payload is None
            or prepared.metadata is None
            or prepared.unit_key is None
        ):
            return self._build_unready_add_response(
                prepared, state=state, staleness=staleness
            )

        candidate = _PreparedCandidate(
            request=request,
            payload=prepared.payload,
            metadata=prepared.metadata,
            unit_key=prepared.unit_key,
            typo_correction=prepared.typo_correction,
        )
        match = find_matches(
            candidate.payload,
            candidate.metadata,
            candidate.unit_key,
            queue_cards=state.cards,
            exports=state.exports,
            vocabulary=state.vocabulary,
            ignored=state.ignored,
        )
        ctx = _AddContext(
            op_id=_new_op_id("add", self.chat_id, operation_id),
            now=ts,
            confirm_specialized=confirm_specialized,
            should_remind=should_remind,
            age_days=age_days,
            active_snap_id=staleness.active_snap_id,
        )
        return self._resolve_matched_add(
            state=state, candidate=candidate, match=match, ctx=ctx
        )

    def _handle_idempotent_add_retry(
        self, state: WorkspaceState, card_id: str
    ) -> AddCardResponse:
        card = next((c for c in state.cards if c.card_id == card_id), None)
        if self.backend.get_verified_csv_link() is None:
            try:
                self.backend.rebuild_csv()
                state = self.backend.load_state()
            except CsvWriteError:
                pass
        link = self.backend.get_verified_csv_link()
        q_size = _queue_size(state)
        msg = (
            f"Операция уже выполнена ранее: карточка "
            f"«{card.current_version.payload.study_form}» \u0432 очереди ({q_size})."
            if card is not None
            else f"Операция уже выполнена ранее; \u0432 очереди {q_size} карточ."
        )
        return AddCardResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=False,
                queue_size=q_size,
                csv_link=link,
                csv_stale=link is None,
            ),
            card=card,
        )

    def _build_unready_add_response(
        self,
        prepared: PreparedCardResult,
        *,
        state: WorkspaceState,
        staleness: _StalenessInfo,
    ) -> AddCardResponse:
        state = self._persist_staleness_reminder(
            state,
            should_remind=staleness.should_remind,
            active_snap_id=staleness.active_snap_id,
        )
        stale_warnings = _stale_snapshot_warning(
            staleness.age_days, should_remind=staleness.should_remind
        )
        q_size = _queue_size(state)
        link = self.backend.get_verified_csv_link()
        suffix = f"\n{stale_warnings[0]}" if stale_warnings else ""
        if prepared.status is PreparationStatus.NEEDS_CLARIFICATION:
            opts = ", ".join(
                f"{opt.sense_key}: {opt.translation_ru}"
                for opt in prepared.sense_options
            )
            return AddCardResponse(
                response=AssistantResponse(
                    message=f"Уточните значение: {opts}{suffix}",
                    wrote_state=False,
                    needs_clarification=True,
                    queue_size=q_size,
                    csv_link=link,
                    warnings=stale_warnings,
                    snapshot_age_days=staleness.age_days,
                    snapshot_refresh_reminder=staleness.should_remind,
                ),
                sense_options=prepared.sense_options,
                typo_correction=prepared.typo_correction,
            )
        if prepared.status is PreparationStatus.NEEDS_P4_CONFIRMATION:
            return AddCardResponse(
                response=AssistantResponse(
                    message=f"{prepared.p4_explanation}{suffix}",
                    wrote_state=False,
                    needs_confirmation=True,
                    queue_size=q_size,
                    csv_link=link,
                    warnings=stale_warnings,
                    snapshot_age_days=staleness.age_days,
                    snapshot_refresh_reminder=staleness.should_remind,
                ),
                typo_correction=prepared.typo_correction,
                p4_explanation=prepared.p4_explanation,
            )
        base_msg = prepared.error_reason or "\u041d\u0435 удалось подготовить карточку."
        return AddCardResponse(
            response=AssistantResponse(
                message=f"{base_msg}{suffix}",
                wrote_state=False,
                queue_size=q_size,
                csv_link=link,
                warnings=stale_warnings,
                snapshot_age_days=staleness.age_days,
                snapshot_refresh_reminder=staleness.should_remind,
            ),
            typo_correction=prepared.typo_correction,
        )

    def _resolve_matched_add(
        self,
        *,
        state: WorkspaceState,
        candidate: _PreparedCandidate,
        match: MatchResult,
        ctx: _AddContext,
    ) -> AddCardResponse:
        if match.disposition is MatchDisposition.EXACT_UNIT:
            if match.matched_source == "queue" and match.matched_card_id is not None:
                return self._handle_repeat_queue_match(
                    state=state, candidate=candidate, match=match, ctx=ctx
                )
            return self._handle_non_queue_exact_match(
                state=state, candidate=candidate, match=match, ctx=ctx
            )

        if match.disposition in {
            MatchDisposition.BUILT_IN_RECOMMEND_STUDY,
            MatchDisposition.STUDIED_OK,
            MatchDisposition.STUDIED_NEEDS_REVIEW,
            MatchDisposition.AMBIGUOUS,
        }:
            return self._handle_vocab_stop_disposition(
                state=state, match=match, candidate=candidate, ctx=ctx
            )

        extra_findings = state.review_findings
        if match.disposition is MatchDisposition.POLYSEMOUS_PARTIAL:
            poly_resp, extra_findings = self._handle_polysemous_partial(
                state=state,
                candidate=candidate,
                match=match,
                extra_findings=extra_findings,
                ctx=ctx,
            )
            if poly_resp is not None:
                return poly_resp

        return self._commit_new_card(
            state=state,
            candidate=candidate,
            match=match,
            extra_findings=extra_findings,
            ctx=ctx,
        )

    def _handle_non_queue_exact_match(
        self,
        *,
        state: WorkspaceState,
        candidate: _PreparedCandidate,
        match: MatchResult,
        ctx: _AddContext,
    ) -> AddCardResponse:
        if match.matched_source == "pending_export":
            msg = (
                f"Выражение «{match.existing_form}» уже есть в выгрузке, "
                "но \u0435\u0433\u043e импорт в ReWord ещё не подтверждён."
            )
        elif match.matched_source == "confirmed_export":
            msg = (
                f"Импорт выражения «{match.existing_form}» в ReWord "
                "уже подтверждён ранее."
            )
        else:
            msg = (
                f"Выражение «{match.existing_form}» уже зафиксировано "
                f"({match.matched_source})."
            )
        return self._non_writing_match_response(
            state=state, match=match, candidate=candidate, message=msg, ctx=ctx
        )

    def _handle_polysemous_partial(
        self,
        *,
        state: WorkspaceState,
        candidate: _PreparedCandidate,
        match: MatchResult,
        extra_findings: tuple[ReviewFinding, ...],
        ctx: _AddContext,
    ) -> tuple[AddCardResponse | None, tuple[ReviewFinding, ...]]:
        poly_finding = _build_polysemous_finding(match, candidate, ctx.now)
        if poly_finding is not None and not any(
            f.finding_id == poly_finding.finding_id for f in extra_findings
        ):
            extra_findings = (*extra_findings, poly_finding)
        if ctx.confirm_specialized:
            return None, extra_findings

        new_settings = (
            replace(state.settings, stale_snapshot_reminded_for=ctx.active_snap_id)
            if ctx.should_remind and ctx.active_snap_id is not None
            else state.settings
        )
        if extra_findings != state.review_findings or new_settings != state.settings:
            state = self.backend.commit_state(
                replace(state, settings=new_settings, review_findings=extra_findings)
            )
        stale_warnings = _stale_snapshot_warning(
            ctx.age_days, should_remind=ctx.should_remind
        )
        msg = (
            f"Карточка «{match.existing_form}» многозначна и частично "
            f"совпадает \u0441\u043e смыслом "
            f"«{candidate.payload.translation_ru}». "
            "Старая карточка отмечена для ревизии; подтвердите "
            "добавление отдельной специализированной карточки "
            "(confirm_specialized=True)."
        )
        if stale_warnings:
            msg = f"{msg}\n{stale_warnings[0]}"
        return (
            AddCardResponse(
                response=AssistantResponse(
                    message=msg,
                    wrote_state=False,
                    needs_confirmation=True,
                    queue_size=_queue_size(state),
                    csv_link=self.backend.get_verified_csv_link(),
                    warnings=stale_warnings,
                    snapshot_age_days=ctx.age_days,
                    snapshot_refresh_reminder=ctx.should_remind,
                ),
                match_result=match,
                typo_correction=candidate.typo_correction,
            ),
            extra_findings,
        )

    def _non_writing_match_response(  # ruff: ignore[too-many-parameters]
        self,
        *,
        state: WorkspaceState,
        match: MatchResult,
        candidate: _PreparedCandidate,
        message: str,
        ctx: _AddContext,
        needs_clarification: bool = False,
    ) -> AddCardResponse:
        state = self._persist_staleness_reminder(
            state, should_remind=ctx.should_remind, active_snap_id=ctx.active_snap_id
        )
        stale_warnings = _stale_snapshot_warning(
            ctx.age_days, should_remind=ctx.should_remind
        )
        full_msg = f"{message}\n{stale_warnings[0]}" if stale_warnings else message
        return AddCardResponse(
            response=AssistantResponse(
                message=full_msg,
                wrote_state=False,
                needs_clarification=needs_clarification,
                queue_size=_queue_size(state),
                csv_link=self.backend.get_verified_csv_link(),
                warnings=stale_warnings,
                snapshot_age_days=ctx.age_days,
                snapshot_refresh_reminder=ctx.should_remind,
            ),
            match_result=match,
            typo_correction=candidate.typo_correction,
        )

    def _handle_vocab_stop_disposition(
        self,
        *,
        state: WorkspaceState,
        match: MatchResult,
        candidate: _PreparedCandidate,
        ctx: _AddContext,
    ) -> AddCardResponse:
        if match.disposition is MatchDisposition.BUILT_IN_RECOMMEND_STUDY:
            msg = (
                f"\u0412 ReWord уже есть подходящая встроенная карточка "
                f"«{match.existing_form}» ({match.existing_translation}) без истории "
                "— начните её изучение \u0432 ReWord."
            )
            return self._non_writing_match_response(
                state=state, match=match, candidate=candidate, message=msg, ctx=ctx
            )
        if match.disposition is MatchDisposition.STUDIED_OK:
            msg = (
                f"Карточка «{match.existing_form}» ({match.existing_translation}) "
                "уже изучается \u0432 ReWord."
            )
            return self._non_writing_match_response(
                state=state, match=match, candidate=candidate, message=msg, ctx=ctx
            )
        if match.disposition is MatchDisposition.STUDIED_NEEDS_REVIEW:
            msg = (
                f"Карточка «{match.existing_form}» уже изучается \u0432 ReWord. "
                f"Дубликат не создаётся: {match.review_suggestion}"
            )
            return self._non_writing_match_response(
                state=state, match=match, candidate=candidate, message=msg, ctx=ctx
            )
        return self._non_writing_match_response(
            state=state,
            match=match,
            candidate=candidate,
            message=match.question
            or f"Уточните, отличается ли смысл от «{match.existing_form}».",
            ctx=ctx,
            needs_clarification=True,
        )

    def _handle_repeat_queue_match(
        self,
        *,
        state: WorkspaceState,
        candidate: _PreparedCandidate,
        match: MatchResult,
        ctx: _AddContext,
    ) -> AddCardResponse:
        target_card, updated_cards = self._apply_repeat_to_cards(
            state.cards,
            target_id=match.matched_card_id or "",
            candidate=candidate,
            now=ctx.now,
        )
        new_settings = (
            replace(state.settings, stale_snapshot_reminded_for=ctx.active_snap_id)
            if ctx.should_remind and ctx.active_snap_id is not None
            else state.settings
        )
        study_form = target_card.current_version.payload.study_form
        entry = HistoryEntry(
            operation_id=ctx.op_id,
            action=HistoryAction.REPEAT_REQUEST,
            timestamp=ctx.now,
            chat_id=self.chat_id,
            summary=f"Повторный запрос выражения «{study_form}».",
            card_id=target_card.card_id,
            version_id=target_card.current_version.version_id,
        )
        new_state = replace(
            state,
            settings=new_settings,
            cards=updated_cards,
            history=(*state.history, entry),
        )
        try:
            committed = self.backend.commit_state(new_state)
        except DriveUnavailableError:
            return _emergency_response_for_request(
                candidate.request, snapshot_age_days=ctx.age_days
            )

        csv_link, csv_stale, csv_warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        warnings = list(csv_warnings)
        if ctx.should_remind and ctx.age_days is not None:
            warnings.append(
                f"Снимку базы ReWord уже {ctx.age_days} дн. "
                "— рекомендую загрузить свежий бэкап."
            )
        q_size = _queue_size(committed)
        msg = (
            f"Выражение «{study_form}» уже \u0432 очереди "
            f"(запросов: {target_card.request_count}). "
            "Контекст и примеры дополнены без дубликата.\n"
            + _format_add_summary(
                target_card,
                q_size,
                csv_link,
                typo_correction=candidate.typo_correction,
                warnings=warnings,
            )
        )
        return AddCardResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                queue_size=q_size,
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=tuple(warnings),
                snapshot_age_days=ctx.age_days,
                snapshot_refresh_reminder=ctx.should_remind,
            ),
            card=target_card,
            match_result=match,
            typo_correction=candidate.typo_correction,
        )

    @staticmethod
    def _apply_repeat_to_cards(
        cards: Sequence[QueueCard],
        *,
        target_id: str,
        candidate: _PreparedCandidate,
        now: datetime,
    ) -> tuple[QueueCard, tuple[QueueCard, ...]]:
        updated_cards: list[QueueCard] = []
        target_card: QueueCard | None = None
        for card in cards:
            if card.card_id != target_id:
                updated_cards.append(card)
                continue
            merged_alts = _merge_alternative_examples(
                card, candidate.payload, candidate.metadata
            )
            merged_ctx = _merge_extra_contexts(card, candidate.metadata.context)
            new_meta = replace(
                card.current_version.metadata, alternative_examples=merged_alts
            )
            updated_ver = replace(card.current_version, metadata=new_meta)
            updated_versions = tuple(
                updated_ver if v.version_id == updated_ver.version_id else v
                for v in card.versions
            )
            target_card = replace(
                card,
                current_version=updated_ver,
                versions=updated_versions,
                request_count=card.request_count + 1,
                updated_at=now,
                extra_contexts=merged_ctx,
            )
            updated_cards.append(target_card)
        if target_card is None:
            msg = f"Queued card not found: {target_id}"
            raise ValueError(msg)
        return target_card, tuple(updated_cards)

    def _commit_new_card(
        self,
        *,
        state: WorkspaceState,
        candidate: _PreparedCandidate,
        match: MatchResult,
        extra_findings: tuple[ReviewFinding, ...],
        ctx: _AddContext,
    ) -> AddCardResponse:
        new_card = _make_new_queue_card(candidate, operation_id=ctx.op_id, now=ctx.now)
        all_cards = (*state.cards, new_card)
        new_settings = (
            replace(state.settings, stale_snapshot_reminded_for=ctx.active_snap_id)
            if ctx.should_remind and ctx.active_snap_id is not None
            else state.settings
        )
        entry = HistoryEntry(
            operation_id=ctx.op_id,
            action=HistoryAction.ADD,
            timestamp=ctx.now,
            chat_id=self.chat_id,
            summary=f"Добавлена карточка «{candidate.payload.study_form}».",
            card_id=new_card.card_id,
            version_id=new_card.current_version.version_id,
        )
        new_state = replace(
            state,
            settings=new_settings,
            cards=all_cards,
            history=(*state.history, entry),
            review_findings=extra_findings,
        )
        try:
            committed = self.backend.commit_state(new_state)
        except DriveUnavailableError:
            return _emergency_response_for_request(
                candidate.request, snapshot_age_days=ctx.age_days
            )

        csv_link, csv_stale, csv_warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        warnings = (
            *csv_warnings,
            *_stale_snapshot_warning(ctx.age_days, should_remind=ctx.should_remind),
        )
        q_size = _queue_size(committed)
        msg = _format_add_summary(
            new_card,
            q_size,
            csv_link,
            typo_correction=candidate.typo_correction,
            warnings=warnings,
        )
        return AddCardResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                queue_size=q_size,
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=warnings,
                snapshot_age_days=ctx.age_days,
                snapshot_refresh_reminder=ctx.should_remind,
            ),
            card=new_card,
            match_result=match,
            typo_correction=candidate.typo_correction,
        )

    def add_batch(
        self,
        requests: Sequence[CardDraftRequest],
        *,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> BatchAddResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("batch", self.chat_id, operation_id)
        try:
            state = self.backend.load_state()
        except DriveUnavailableError:
            return _emergency_batch_response(requests)

        if operation_id is not None and any(
            e.operation_id == operation_id
            or e.operation_id.startswith(f"{operation_id}:")
            for e in state.history
        ):
            q_size = _queue_size(state)
            link = self.backend.get_verified_csv_link()
            return BatchAddResponse(
                response=AssistantResponse(
                    message=(
                        f"Пакетная операция уже выполнена ранее. "
                        f"\u0412 очереди {q_size} карточ."
                    ),
                    wrote_state=False,
                    queue_size=q_size,
                    csv_link=link,
                    csv_stale=link is None,
                ),
                outcomes=(),
                added_count=0,
                already_exists_count=0,
                needs_clarification_count=0,
                needs_p4_count=0,
                failed_count=0,
            )

        state = _heal_csv_if_stale(self.backend, state)
        active_snap = _active_snapshot(state)
        should_remind, age_days = check_snapshot_staleness(
            active_snap,
            now=ts,
            already_reminded_for=state.settings.stale_snapshot_reminded_for,
        )
        staleness = _StalenessInfo(
            should_remind=should_remind,
            age_days=age_days,
            active_snap_id=active_snap.snapshot_id if active_snap else None,
        )
        acc = _BatchAccumulator(
            working_cards=list(state.cards),
            new_history=[],
            new_findings=list(state.review_findings),
            new_payloads=[],
            outcomes=[],
        )
        known_vocab = _known_vocabulary(state)
        for idx, req in enumerate(requests):
            self._process_batch_item(
                req=req,
                item_op_id=f"{op_id}:{idx}",
                state=state,
                known_vocab=known_vocab,
                now=ts,
                acc=acc,
            )

        return self._finalize_batch(state=state, acc=acc, staleness=staleness)

    def _process_batch_item(  # ruff: ignore[too-many-parameters]
        self,
        *,
        req: CardDraftRequest,
        item_op_id: str,
        state: WorkspaceState,
        known_vocab: tuple[str, ...],
        now: datetime,
        acc: _BatchAccumulator,
    ) -> None:
        prepared = prepare_study_card(req, known_vocabulary=known_vocab)
        if (
            prepared.status is not PreparationStatus.READY
            or prepared.payload is None
            or prepared.metadata is None
            or prepared.unit_key is None
        ):
            acc.outcomes.append(self._unready_batch_outcome(req, prepared))
            return

        candidate = _PreparedCandidate(
            request=req,
            payload=prepared.payload,
            metadata=prepared.metadata,
            unit_key=prepared.unit_key,
            typo_correction=prepared.typo_correction,
        )
        match = find_matches(
            candidate.payload,
            candidate.metadata,
            candidate.unit_key,
            queue_cards=acc.working_cards,
            exports=state.exports,
            vocabulary=state.vocabulary,
            ignored=state.ignored,
        )
        if match.disposition in {
            MatchDisposition.NONE,
            MatchDisposition.BUILT_IN_UNSUITABLE,
        }:
            new_card = _make_new_queue_card(candidate, operation_id=item_op_id, now=now)
            acc.working_cards.append(new_card)
            acc.new_payloads.append(candidate.payload)
            acc.new_history.append(
                HistoryEntry(
                    operation_id=item_op_id,
                    action=HistoryAction.ADD,
                    timestamp=now,
                    chat_id=self.chat_id,
                    summary=f"Добавлена карточка «{candidate.payload.study_form}».",
                    card_id=new_card.card_id,
                    version_id=new_card.current_version.version_id,
                )
            )
            acc.outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.ADDED,
                    detail=f"Добавлено: {candidate.payload.study_form}",
                    card_id=new_card.card_id,
                )
            )
            return

        if match.disposition in {
            MatchDisposition.POLYSEMOUS_PARTIAL,
            MatchDisposition.AMBIGUOUS,
        }:
            if match.disposition is MatchDisposition.POLYSEMOUS_PARTIAL:
                finding = _build_polysemous_finding(match, candidate, now)
                if finding is not None and not any(
                    f.finding_id == finding.finding_id for f in acc.new_findings
                ):
                    acc.new_findings.append(finding)
            acc.outcomes.append(
                BatchItemOutcome(
                    raw_expression=req.raw_expression,
                    outcome=BatchOutcomeKind.NEEDS_CLARIFICATION,
                    detail=(
                        match.question
                        or match.review_suggestion
                        or "Требуется уточнение."
                    ),
                    card_id=match.matched_card_id,
                )
            )
            return

        acc.outcomes.append(
            BatchItemOutcome(
                raw_expression=req.raw_expression,
                outcome=BatchOutcomeKind.ALREADY_EXISTS,
                detail=f"Уже есть ({match.matched_source}): {match.existing_form}",
                card_id=match.matched_card_id,
            )
        )

    @staticmethod
    def _unready_batch_outcome(
        req: CardDraftRequest, prepared: PreparedCardResult
    ) -> BatchItemOutcome:
        if prepared.status is PreparationStatus.NEEDS_CLARIFICATION:
            return BatchItemOutcome(
                raw_expression=req.raw_expression,
                outcome=BatchOutcomeKind.NEEDS_CLARIFICATION,
                detail="Требуется уточнение значения.",
                sense_options=prepared.sense_options,
            )
        if prepared.status is PreparationStatus.NEEDS_P4_CONFIRMATION:
            return BatchItemOutcome(
                raw_expression=req.raw_expression,
                outcome=BatchOutcomeKind.NEEDS_P4_CONFIRMATION,
                detail=prepared.p4_explanation,
            )
        return BatchItemOutcome(
            raw_expression=req.raw_expression,
            outcome=BatchOutcomeKind.FAILED,
            detail=(
                prepared.error_reason or "\u041d\u0435 удалось подготовить карточку."
            ),
        )

    def _commit_batch_state(
        self,
        *,
        state: WorkspaceState,
        acc: _BatchAccumulator,
        staleness: _StalenessInfo,
    ) -> WorkspaceState:
        new_settings = (
            replace(
                state.settings, stale_snapshot_reminded_for=staleness.active_snap_id
            )
            if staleness.should_remind and staleness.active_snap_id is not None
            else state.settings
        )
        return self.backend.commit_state(
            replace(
                state,
                settings=new_settings,
                cards=tuple(acc.working_cards),
                history=(*state.history, *acc.new_history),
                review_findings=tuple(acc.new_findings),
            )
        )

    def _finalize_batch(
        self,
        *,
        state: WorkspaceState,
        acc: _BatchAccumulator,
        staleness: _StalenessInfo,
    ) -> BatchAddResponse:
        outcomes = tuple(acc.outcomes)
        added, exists, clarify, p4, failed = self._count_batch_outcomes(outcomes)

        if added == 0:
            return self._build_empty_batch_response(
                state=state,
                outcomes=outcomes,
                counts=(added, exists, clarify, p4, failed),
                staleness=staleness,
            )

        try:
            committed = self._commit_batch_state(
                state=state, acc=acc, staleness=staleness
            )
        except DriveUnavailableError:
            warning = (
                "Google Диск недоступен: выдана аварийная выгрузка новых карточек. "
                "Возможна коллизия \u0441 основной очередью."
            )
            return BatchAddResponse(
                response=AssistantResponse(
                    message=warning,
                    wrote_state=False,
                    emergency_csv=serialize_cards(acc.new_payloads),
                    warnings=(warning,),
                    snapshot_age_days=staleness.age_days,
                ),
                outcomes=outcomes,
                added_count=0,
                already_exists_count=exists,
                needs_clarification_count=clarify,
                needs_p4_count=p4,
                failed_count=added + failed,
            )

        csv_link, csv_stale, csv_warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        stale_warnings = _stale_snapshot_warning(
            staleness.age_days, should_remind=staleness.should_remind
        )
        q_size = _queue_size(committed)
        msg = (
            f"Пакет обработан ({len(outcomes)}): добавлено {added}, уже есть {exists}, "
            f"требуют уточнения {clarify}, ждут подтверждения P4 {p4}, "
            f"ошибок {failed}. \u0412 очереди {q_size} карточ."
        )
        if csv_link is not None:
            msg = f"{msg} Ссылка на CSV: {csv_link}"
        if stale_warnings:
            msg = f"{msg}\n{stale_warnings[0]}"
        return BatchAddResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                needs_clarification=clarify > 0,
                needs_confirmation=p4 > 0,
                queue_size=q_size,
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=(*csv_warnings, *stale_warnings),
                snapshot_age_days=staleness.age_days,
                snapshot_refresh_reminder=staleness.should_remind,
            ),
            outcomes=outcomes,
            added_count=added,
            already_exists_count=exists,
            needs_clarification_count=clarify,
            needs_p4_count=p4,
            failed_count=failed,
        )

    def _build_empty_batch_response(
        self,
        *,
        state: WorkspaceState,
        outcomes: tuple[BatchItemOutcome, ...],
        counts: tuple[int, int, int, int, int],
        staleness: _StalenessInfo,
    ) -> BatchAddResponse:
        state = self._persist_staleness_reminder(
            state,
            should_remind=staleness.should_remind,
            active_snap_id=staleness.active_snap_id,
        )
        stale_warnings = _stale_snapshot_warning(
            staleness.age_days, should_remind=staleness.should_remind
        )
        added, exists, clarify, p4, failed = counts
        msg = (
            f"Пакет обработан ({len(outcomes)}): добавлено {added}, "
            f"уже есть {exists}, уточнение {clarify}, "
            f"P4 {p4}, ошибок {failed}."
        )
        if stale_warnings:
            msg = f"{msg}\n{stale_warnings[0]}"
        return BatchAddResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=False,
                needs_clarification=clarify > 0,
                needs_confirmation=p4 > 0,
                queue_size=_queue_size(state),
                csv_link=self.backend.get_verified_csv_link(),
                warnings=stale_warnings,
                snapshot_age_days=staleness.age_days,
                snapshot_refresh_reminder=staleness.should_remind,
            ),
            outcomes=outcomes,
            added_count=added,
            already_exists_count=exists,
            needs_clarification_count=clarify,
            needs_p4_count=p4,
            failed_count=failed,
        )

    @staticmethod
    def _count_batch_outcomes(
        outcomes: Sequence[BatchItemOutcome],
    ) -> tuple[int, int, int, int, int]:
        return (
            sum(1 for o in outcomes if o.outcome is BatchOutcomeKind.ADDED),
            sum(1 for o in outcomes if o.outcome is BatchOutcomeKind.ALREADY_EXISTS),
            sum(
                1 for o in outcomes if o.outcome is BatchOutcomeKind.NEEDS_CLARIFICATION
            ),
            sum(
                1
                for o in outcomes
                if o.outcome is BatchOutcomeKind.NEEDS_P4_CONFIRMATION
            ),
            sum(1 for o in outcomes if o.outcome is BatchOutcomeKind.FAILED),
        )

    def add_from_dialogue(
        self,
        turns: Sequence[DialogueTurn],
        *,
        limit_last: int | None = None,
        include_synonyms_and_aux: bool = False,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> BatchAddResponse:
        expressions = extract_from_dialogue(
            turns,
            limit_last=limit_last,
            include_synonyms_and_aux=include_synonyms_and_aux,
        )
        requests = [
            CardDraftRequest(
                raw_expression=expr,
                context=sanitize_encounter_context("dialogue", expr, self.chat_id),
            )
            for expr in expressions
        ]
        return self.add_batch(requests, operation_id=operation_id, now=now)

    def add_from_source(
        self,
        doc: SourceDocument,
        *,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> tuple[SourceExtractionResult, BatchAddResponse | None]:
        extraction = extract_from_source(doc)
        if not doc.explicit_save_requested or not extraction.save_allowed:
            return extraction, None

        requests = [
            CardDraftRequest(
                raw_expression=expr,
                context=sanitize_encounter_context(doc.title, expr, self.chat_id),
            )
            for expr in extraction.expressions
        ]
        batch_resp = self.add_batch(requests, operation_id=operation_id, now=now)
        enriched_msg = (
            f"{extraction.read_summary} {extraction.unread_summary}\n"
            f"{batch_resp.response.message}"
        )
        enriched = replace(
            batch_resp, response=replace(batch_resp.response, message=enriched_msg)
        )
        return extraction, enriched

    def get_queue(self) -> tuple[QueueCard, ...]:
        state = self.backend.load_state()
        return _queued_cards(state)

    def export_queue(
        self, *, operation_id: str | None = None, now: datetime | None = None
    ) -> tuple[ExportRecord, AssistantResponse]:
        ts = _resolve_now(now)
        op_id = _new_op_id("export", self.chat_id, operation_id)
        state = self.backend.load_state()
        if operation_id is not None and _find_history_entry(state, operation_id):
            latest_export = state.exports[-1]
            q_size = _queue_size(state)
            link = self.backend.get_verified_csv_link()
            return latest_export, AssistantResponse(
                message=(
                    f"Выгрузка уже зафиксирована ({len(latest_export.items)} карточ.)."
                ),
                wrote_state=False,
                queue_size=q_size,
                csv_link=link,
                csv_stale=link is None,
            )

        state = _heal_csv_if_stale(self.backend, state)
        queued = _queued_cards(state)
        export_rec = _build_export_record(
            queued, state.exports, compute_csv_sha256(_serialize_queued(queued)), ts
        )
        entry = HistoryEntry(
            operation_id=op_id,
            action=HistoryAction.EXPORT,
            timestamp=ts,
            chat_id=self.chat_id,
            summary=f"Выгрузка очереди ({len(queued)} карточ.).",
        )
        committed = self.backend.commit_state(
            replace(
                state,
                exports=(*state.exports, export_rec),
                history=(*state.history, entry),
            )
        )
        csv_link, csv_stale, warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        msg = (
            f"Подготовлена актуальная выгрузка: {len(queued)} карточ. "
            "Очередь сохранена до подтверждения импорта."
        )
        if csv_link is not None:
            msg = f"{msg} Ссылка: {csv_link}"
        return export_rec, AssistantResponse(
            message=msg,
            wrote_state=True,
            queue_size=len(queued),
            csv_link=csv_link,
            csv_stale=csv_stale,
            warnings=warnings,
        )

    def confirm_import(
        self,
        *,
        export_id: str | None = None,
        skipped_expressions: Sequence[str] = (),
        unknown_skip_count: int | None = None,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> ConfirmImportResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("confirm", self.chat_id, operation_id)
        state = self.backend.load_state()
        q_size = _queue_size(state)
        verified_link = self.backend.get_verified_csv_link()

        if operation_id is not None and _find_history_entry(state, operation_id):
            return ConfirmImportResponse(
                response=AssistantResponse(
                    message="Подтверждение импорта уже выполнено ранее.",
                    wrote_state=False,
                    queue_size=q_size,
                    csv_link=verified_link,
                ),
                confirmed_count=0,
                remaining_count=q_size,
            )

        if (
            unknown_skip_count is not None
            and unknown_skip_count > 0
            and not skipped_expressions
        ):
            return ConfirmImportResponse(
                response=AssistantResponse(
                    message=(
                        f"Вся очередь ({q_size} карточ.) сохранена без изменений: "
                        f"назовите {unknown_skip_count} пропущенных карточек или "
                        "загрузите свежий снимок ReWord для сверки."
                    ),
                    wrote_state=False,
                    needs_clarification=True,
                    queue_size=q_size,
                    csv_link=verified_link,
                ),
                confirmed_count=0,
                remaining_count=q_size,
            )

        target_or_resp = _resolve_target_export(
            state=state,
            export_id=export_id,
            q_size=q_size,
            verified_link=verified_link,
            now=ts,
        )
        if isinstance(target_or_resp, ConfirmImportResponse):
            return target_or_resp

        return self._apply_export_confirmation(
            state=state,
            target=target_or_resp,
            skipped_expressions=skipped_expressions,
            op_id=op_id,
            now=ts,
        )

    @staticmethod
    def _update_exports_after_confirm(
        exports: Sequence[ExportRecord],
        target: ExportRecord,
        confirmed_set: frozenset[str],
    ) -> tuple[str, tuple[ExportRecord, ...]]:
        if target.export_id == CURRENT_QUEUE_EXPORT_ID:
            if not confirmed_set:
                return target.export_id, tuple(exports)
            persisted_id = f"exp-{len(exports) + 1}-{uuid4().hex[:8]}"
            persisted_export = replace(
                target, export_id=persisted_id, confirmed_version_ids=confirmed_set
            )
            return persisted_id, (*exports, persisted_export)
        updated_exports = tuple(
            replace(
                exp, confirmed_version_ids=(exp.confirmed_version_ids | confirmed_set)
            )
            if exp.export_id == target.export_id
            else exp
            for exp in exports
        )
        return target.export_id, updated_exports

    def _apply_export_confirmation(
        self,
        *,
        state: WorkspaceState,
        target: ExportRecord,
        skipped_expressions: Sequence[str],
        op_id: str,
        now: datetime,
    ) -> ConfirmImportResponse:
        updated_card_map = {c.card_id: c for c in state.cards}
        newly_confirmed_vids: set[str] = set()
        routed_findings: list[ReviewFinding] = []
        confirmed_count = 0

        for item in target.items:
            if item.version_id in target.confirmed_version_ids:
                continue
            card = updated_card_map.get(item.card_id)
            if card is None or card.state is not CardQueueState.QUEUED:
                continue
            if _match_skipped_expression(item.study_form, skipped_expressions):
                continue

            newly_confirmed_vids.add(item.version_id)
            confirmed_count += 1
            if card.current_version.version_id != item.version_id:
                routed_findings.extend(_route_new_edit_findings(card, item, now=now))
            updated_card_map[card.card_id] = replace(
                card, state=CardQueueState.IMPORTED, updated_at=now
            )

        updated_cards = tuple(updated_card_map[c.card_id] for c in state.cards)
        persisted_id, updated_exports = self._update_exports_after_confirm(
            state.exports, target, frozenset(newly_confirmed_vids)
        )
        entry = HistoryEntry(
            operation_id=op_id,
            action=HistoryAction.CONFIRM_IMPORT,
            timestamp=now,
            chat_id=self.chat_id,
            summary=(
                f"Подтверждён импорт {confirmed_count} карточ. "
                f"из выгрузки {persisted_id}."
            ),
        )
        committed = self.backend.commit_state(
            replace(
                state,
                cards=updated_cards,
                exports=updated_exports,
                history=(*state.history, entry),
                review_findings=(*state.review_findings, *routed_findings),
            )
        )
        csv_link, csv_stale, warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        remaining_count = _queue_size(committed)
        msg = (
            f"Подтверждён импорт {confirmed_count} карточ. "
            f"\u0412 очереди осталось {remaining_count}."
        )
        if routed_findings:
            msg = f"{msg} Изменённые после выгрузки правки переданы \u0432 ревизию."
        if csv_link is not None:
            msg = f"{msg} Ссылка: {csv_link}"
        return ConfirmImportResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                queue_size=remaining_count,
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=warnings,
            ),
            confirmed_count=confirmed_count,
            remaining_count=remaining_count,
            routed_to_review=tuple(routed_findings),
        )

    def edit_card(  # ruff: ignore[too-many-parameters]
        self,
        card_id: str,
        *,
        translation_ru: str | None = None,
        example1_en: str | None = None,
        example1_ru: str | None = None,
        example2_en: str | None = None,
        example2_ru: str | None = None,
        ipa: str | None = None,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> EditCardResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("edit", self.chat_id, operation_id)
        state = self.backend.load_state()
        card = next((c for c in state.cards if c.card_id == card_id), None)
        if card is None:
            msg = f"Card not found: {card_id}"
            raise ValueError(msg)

        if operation_id is not None and _find_history_entry(state, operation_id):
            return EditCardResponse(
                response=AssistantResponse(
                    message=(
                        f"Правка карточки «{card.current_version.payload.study_form}» "
                        "уже применена."
                    ),
                    wrote_state=False,
                    queue_size=_queue_size(state),
                    csv_link=self.backend.get_verified_csv_link(),
                ),
                card=card,
                diff_lines=(),
            )

        new_payload = _validate_and_build_edit_payload(
            card.current_version.payload,
            {
                "translation_ru": translation_ru,
                "example1_en": example1_en,
                "example1_ru": example1_ru,
                "example2_en": example2_en,
                "example2_ru": example2_ru,
                "ipa": ipa,
            },
        )
        return self._commit_card_edit(
            state=state, card=card, new_payload=new_payload, op_id=op_id, now=ts
        )

    def _commit_card_edit(
        self,
        *,
        state: WorkspaceState,
        card: QueueCard,
        new_payload: CardPayload,
        op_id: str,
        now: datetime,
    ) -> EditCardResponse:
        old_ver = card.current_version
        exported_ref = _latest_unconfirmed_export_item(state, card.card_id)
        ref_payload = (
            exported_ref.payload if exported_ref is not None else old_ver.payload
        )
        diff_lines, export_warnings = _compute_edit_diff_and_warnings(
            ref_payload, new_payload, was_exported_unconfirmed=exported_ref is not None
        )
        next_num = old_ver.version_number + 1
        new_ver = CardVersion(
            version_id=f"{card.card_id}-v{next_num}-{uuid4().hex[:6]}",
            version_number=next_num,
            payload=new_payload,
            metadata=old_ver.metadata,
            created_at=now,
            operation_id=op_id,
        )
        updated_card = replace(
            card,
            current_version=new_ver,
            versions=(*card.versions, new_ver),
            updated_at=now,
        )
        entry = HistoryEntry(
            operation_id=op_id,
            action=HistoryAction.EDIT,
            timestamp=now,
            chat_id=self.chat_id,
            summary=(
                f"Отредактирована карточка «{new_payload.study_form}» "
                f"(v{new_ver.version_number})."
            ),
            card_id=card.card_id,
            version_id=new_ver.version_id,
            previous_version_id=old_ver.version_id,
            previous_state=card.state,
        )
        committed = self.backend.commit_state(
            replace(
                state,
                cards=tuple(
                    updated_card if c.card_id == card.card_id else c
                    for c in state.cards
                ),
                history=(*state.history, entry),
            )
        )
        csv_link, csv_stale, csv_warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        all_warnings = (*export_warnings, *csv_warnings)
        msg = (
            f"Карточка «{new_payload.study_form}» обновлена "
            f"(v{new_ver.version_number})."
        )
        if all_warnings:
            msg = f"{msg}\n" + "\n".join(all_warnings)
        return EditCardResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                queue_size=_queue_size(committed),
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=all_warnings,
            ),
            card=updated_card,
            diff_lines=diff_lines,
        )

    def remove_from_queue(
        self,
        card_id: str,
        *,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> AssistantResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("remove", self.chat_id, operation_id)
        state = self.backend.load_state()
        if operation_id is not None and _find_history_entry(state, operation_id):
            return AssistantResponse(
                message="Удаление уже было обработано ранее.",
                wrote_state=False,
                queue_size=_queue_size(state),
                csv_link=self.backend.get_verified_csv_link(),
            )

        card = next((c for c in state.cards if c.card_id == card_id), None)
        if card is None:
            msg = f"Card not found: {card_id}"
            raise ValueError(msg)

        study_form = card.current_version.payload.study_form
        if card.state is CardQueueState.IMPORTED:
            entry = HistoryEntry(
                operation_id=op_id,
                action=HistoryAction.REMOVE,
                timestamp=ts,
                chat_id=self.chat_id,
                summary=(
                    f"Запрос удаления уже импортированной карточки «{study_form}»; "
                    "выдана ручная инструкция."
                ),
                card_id=card.card_id,
                version_id=card.current_version.version_id,
                previous_state=CardQueueState.IMPORTED,
            )
            committed = self.backend.commit_state(
                replace(state, history=(*state.history, entry))
            )
            return AssistantResponse(
                message=(
                    f"Карточка «{study_form}» уже импортирована \u0432 ReWord и не "
                    "удаляется автоматически. Откройте приложение ReWord на iPhone, "
                    f"найдите карточку «{study_form}» и удалите её вручную."
                ),
                wrote_state=True,
                queue_size=_queue_size(committed),
                csv_link=self.backend.get_verified_csv_link(),
            )

        if card.state is CardQueueState.REMOVED:
            return AssistantResponse(
                message=f"Карточка «{study_form}» уже убрана из очереди.",
                wrote_state=False,
                queue_size=_queue_size(state),
                csv_link=self.backend.get_verified_csv_link(),
            )

        updated_cards = tuple(
            replace(c, state=CardQueueState.REMOVED, updated_at=ts)
            if c.card_id == card_id
            else c
            for c in state.cards
        )
        entry = HistoryEntry(
            operation_id=op_id,
            action=HistoryAction.REMOVE,
            timestamp=ts,
            chat_id=self.chat_id,
            summary=f"Убрана из очереди карточка «{study_form}».",
            card_id=card.card_id,
            version_id=card.current_version.version_id,
            previous_state=CardQueueState.QUEUED,
        )
        committed = self.backend.commit_state(
            replace(state, cards=updated_cards, history=(*state.history, entry))
        )
        csv_link, csv_stale, csv_warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        copy_warn = (
            "Уже скачанная копия CSV на устройстве не изменилась; при импорте "
            "используйте обновлённый файл."
        )
        q_size = _queue_size(committed)
        return AssistantResponse(
            message=(
                f"Карточка «{study_form}» убрана из очереди (осталось {q_size}).\n"
                f"{copy_warn}"
            ),
            wrote_state=True,
            queue_size=q_size,
            csv_link=csv_link,
            csv_stale=csv_stale,
            warnings=(copy_warn, *csv_warnings),
        )

    def undo_last_action(
        self, *, operation_id: str | None = None, now: datetime | None = None
    ) -> AssistantResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("undo", self.chat_id, operation_id)
        state = self.backend.load_state()
        if operation_id is not None and _find_history_entry(state, operation_id):
            return AssistantResponse(
                message="Отмена уже была выполнена ранее.",
                wrote_state=False,
                queue_size=_queue_size(state),
                csv_link=self.backend.get_verified_csv_link(),
            )

        target_entry = _find_latest_undoable_entry(state.history)
        if target_entry is None or target_entry.card_id is None:
            return AssistantResponse(
                message="\u041d\u0435т доступных действий для отмены.",
                wrote_state=False,
                queue_size=_queue_size(state),
                csv_link=self.backend.get_verified_csv_link(),
            )

        card = next((c for c in state.cards if c.card_id == target_entry.card_id), None)
        if card is None:
            return AssistantResponse(
                message="Целевая карточка для отмены не найдена.",
                wrote_state=False,
                queue_size=_queue_size(state),
                csv_link=self.backend.get_verified_csv_link(),
            )

        study_form = card.current_version.payload.study_form
        if card.state is CardQueueState.IMPORTED:
            undo_entry = HistoryEntry(
                operation_id=op_id,
                action=HistoryAction.UNDO,
                timestamp=ts,
                chat_id=self.chat_id,
                summary=(
                    f"Запрос отмены после импорта для «{study_form}»; "
                    "выдана ручная инструкция."
                ),
                card_id=card.card_id,
                version_id=target_entry.version_id,
                previous_state=CardQueueState.IMPORTED,
            )
            committed = self.backend.commit_state(
                replace(state, history=(*state.history, undo_entry))
            )
            return AssistantResponse(
                message=(
                    f"Карточка «{study_form}» уже импортирована \u0432 ReWord, поэтому "
                    "история и факт импорта сохранены. Откройте ReWord на iPhone и "
                    f"удалите или исправьте карточку «{study_form}» вручную."
                ),
                wrote_state=True,
                queue_size=_queue_size(committed),
                csv_link=self.backend.get_verified_csv_link(),
            )

        return self._undo_queued_entry(
            state=state, card=card, target_entry=target_entry, op_id=op_id, now=ts
        )

    def _undo_queued_entry(
        self,
        *,
        state: WorkspaceState,
        card: QueueCard,
        target_entry: HistoryEntry,
        op_id: str,
        now: datetime,
    ) -> AssistantResponse:
        study_form = card.current_version.payload.study_form
        if target_entry.action is HistoryAction.ADD:
            updated_card = replace(card, state=CardQueueState.REMOVED, updated_at=now)
            desc = f"Отменено добавление карточки «{study_form}»."
        else:
            prev_ver = next(
                (
                    v
                    for v in card.versions
                    if v.version_id == target_entry.previous_version_id
                ),
                None,
            )
            if prev_ver is None:
                return AssistantResponse(
                    message="Предыдущая редакция карточки не найдена для отката.",
                    wrote_state=False,
                    queue_size=_queue_size(state),
                    csv_link=self.backend.get_verified_csv_link(),
                )
            updated_card = replace(card, current_version=prev_ver, updated_at=now)
            desc = (
                f"Отменена правка карточки «{study_form}»; "
                f"восстановлена редакция v{prev_ver.version_number}."
            )

        updated_cards = tuple(
            updated_card if c.card_id == card.card_id else c for c in state.cards
        )
        undo_entry = HistoryEntry(
            operation_id=op_id,
            action=HistoryAction.UNDO,
            timestamp=now,
            chat_id=self.chat_id,
            summary=desc,
            card_id=card.card_id,
            version_id=target_entry.version_id,
            previous_version_id=target_entry.previous_version_id,
            previous_state=card.state,
        )
        committed = self.backend.commit_state(
            replace(state, cards=updated_cards, history=(*state.history, undo_entry))
        )
        csv_link, csv_stale, csv_warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        copy_warn = (
            "Уже скачанная копия CSV не изменилась; используйте обновлённую выгрузку."
        )
        return AssistantResponse(
            message=f"{desc}\n{copy_warn}",
            wrote_state=True,
            queue_size=_queue_size(committed),
            csv_link=csv_link,
            csv_stale=csv_stale,
            warnings=(copy_warn, *csv_warnings),
        )

    def upload_snapshot(
        self,
        db_path: Path,
        *,
        snapshot_id: str,
        chronology_choice: str | None = None,
        now: datetime | None = None,
    ) -> SnapshotUploadResponse:
        ts = _resolve_now(now)
        state = self.backend.load_state()
        q_size = _queue_size(state)
        verified_link = self.backend.get_verified_csv_link()

        try:
            candidate = load_sqlite_snapshot(
                db_path, snapshot_id=snapshot_id, file_id=f"pending-{snapshot_id}"
            )
        except (CorruptedSnapshotError, SnapshotError) as exc:
            return SnapshotUploadResponse(
                response=AssistantResponse(
                    message=f"\u041d\u0435 удалось прочитать снимок: {exc}",
                    wrote_state=False,
                    queue_size=q_size,
                    csv_link=verified_link,
                    warnings=(str(exc),),
                )
            )

        current_active = _active_snapshot(state)
        try:
            ingest_result = ingest_snapshot(
                candidate,
                current_active=current_active,
                stored_backups=state.snapshots,
                chronology_choice=chronology_choice,
            )
        except SnapshotError as exc:
            return SnapshotUploadResponse(
                response=AssistantResponse(
                    message=str(exc),
                    wrote_state=False,
                    queue_size=q_size,
                    csv_link=verified_link,
                    warnings=(str(exc),),
                )
            )

        if ingest_result.needs_chronology_choice:
            return SnapshotUploadResponse(
                response=AssistantResponse(
                    message=ingest_result.reason,
                    wrote_state=False,
                    needs_clarification=True,
                    queue_size=q_size,
                    csv_link=verified_link,
                ),
                ingest_result=ingest_result,
            )

        if not ingest_result.accepted:
            return SnapshotUploadResponse(
                response=AssistantResponse(
                    message=ingest_result.reason,
                    wrote_state=False,
                    queue_size=q_size,
                    csv_link=verified_link,
                ),
                ingest_result=ingest_result,
            )

        if current_active is not None and candidate.sha256 == current_active.sha256:
            return SnapshotUploadResponse(
                response=AssistantResponse(
                    message=(
                        f"Снимок {current_active.snapshot_id} совпадает \u0441 "
                        "текущим активным снимком; повторная индексация не требуется."
                    ),
                    wrote_state=False,
                    queue_size=q_size,
                    csv_link=verified_link,
                ),
                ingest_result=ingest_result,
            )

        return self._commit_accepted_snapshot(
            state=state,
            db_path=db_path,
            candidate=candidate,
            ingest_result=ingest_result,
            now=ts,
        )

    def _commit_accepted_snapshot(
        self,
        *,
        state: WorkspaceState,
        db_path: Path,
        candidate: SnapshotRecord,
        ingest_result: SnapshotIngestResult,
        now: datetime,
    ) -> SnapshotUploadResponse:
        accepted_snap, new_snapshots = self._persist_snapshot_backup(
            state, db_path, candidate
        )
        final_ingest = self._rebind_ingest_snapshot(ingest_result, accepted_snap)
        reconcile_result = reconcile_queue_with_snapshot(
            state.cards, state.exports, accepted_snap, now=now
        )
        reconciled_findings = reconcile_review_decisions_with_snapshot(
            state.review_findings, accepted_snap, queue_cards=state.cards
        )
        existing_fids = {f.finding_id for f in reconciled_findings}
        merged_findings = (
            *reconciled_findings,
            *(
                f
                for f in reconcile_result.new_review_findings
                if f.finding_id not in existing_fids
            ),
        )
        entry = HistoryEntry(
            operation_id=f"snap-{accepted_snap.snapshot_id}-{uuid4().hex[:8]}",
            action=HistoryAction.SNAPSHOT_IMPORT,
            timestamp=now,
            chat_id=self.chat_id,
            summary=(
                f"Индексирован снимок {accepted_snap.snapshot_id}; "
                f"подтверждено из очереди: {len(reconcile_result.matched_card_ids)}."
            ),
        )
        committed = self.backend.commit_state(
            replace(
                state,
                settings=replace(
                    state.settings,
                    active_snapshot_id=accepted_snap.snapshot_id,
                    stale_snapshot_reminded_for=None,
                ),
                cards=reconcile_result.updated_cards,
                vocabulary=accepted_snap.cards,
                history=(*state.history, entry),
                review_findings=merged_findings,
                snapshots=new_snapshots,
            )
        )
        csv_link, csv_stale, warnings = _write_csv_or_mark_stale(
            self.backend, committed
        )
        remaining_q = _queue_size(committed)
        proposal = final_ingest.rotation_proposal
        msg = (
            f"Снимок {accepted_snap.snapshot_id} принят. "
            f"Сверка очереди: закрыто {len(reconcile_result.matched_card_ids)}, "
            f"конфликтов {len(reconcile_result.conflicts)}, осталось {remaining_q}."
        )
        if proposal is not None:
            msg = f"{msg}\n{proposal.message}"
        return SnapshotUploadResponse(
            response=AssistantResponse(
                message=msg,
                wrote_state=True,
                needs_confirmation=proposal is not None,
                queue_size=remaining_q,
                csv_link=csv_link,
                csv_stale=csv_stale,
                warnings=warnings,
            ),
            ingest_result=final_ingest,
            reconcile_result=reconcile_result,
        )

    def _persist_snapshot_backup(
        self, state: WorkspaceState, db_path: Path, candidate: SnapshotRecord
    ) -> tuple[SnapshotRecord, tuple[SnapshotRecord, ...]]:
        existing_same = next(
            (s for s in state.snapshots if s.sha256 == candidate.sha256), None
        )
        if existing_same is not None:
            return existing_same, state.snapshots
        backup_res = self.backend.save_backup_copy(
            db_path.name, db_path.read_bytes(), owner=self.owner
        )
        accepted = replace(candidate, file_id=backup_res.resource_id)
        return accepted, (*state.snapshots, accepted)

    @staticmethod
    def _rebind_ingest_snapshot(
        ingest_result: SnapshotIngestResult, accepted_snap: SnapshotRecord
    ) -> SnapshotIngestResult:
        proposal = ingest_result.rotation_proposal
        if proposal is not None:
            updated_kept = tuple(
                accepted_snap if b.snapshot_id == accepted_snap.snapshot_id else b
                for b in proposal.kept_backups
            )
            proposal = replace(proposal, kept_backups=updated_kept)
        return replace(
            ingest_result, active_snapshot=accepted_snap, rotation_proposal=proposal
        )

    def confirm_backup_rotation(
        self,
        proposal: RotationProposal,
        *,
        confirmed: bool,
        now: datetime | None = None,
    ) -> AssistantResponse:
        ts = _resolve_now(now)
        state = self.backend.load_state()
        q_size = _queue_size(state)
        link = self.backend.get_verified_csv_link()
        remaining, trashed = apply_rotation_decision(
            state.snapshots, proposal, confirmed=confirmed
        )
        if not confirmed or trashed is None:
            return AssistantResponse(
                message="Ротация бэкапов отменена; все резервные копии сохранены.",
                wrote_state=False,
                queue_size=q_size,
                csv_link=link,
            )

        self.backend.trash_backup_copy(trashed.file_id, confirmed=True)
        entry = HistoryEntry(
            operation_id=f"rotate-{trashed.snapshot_id}-{uuid4().hex[:8]}",
            action=HistoryAction.SNAPSHOT_ROTATE,
            timestamp=ts,
            chat_id=self.chat_id,
            summary=(
                f"Перемещена \u0432 корзину старая резервная копия {trashed.filename}."
            ),
        )
        self.backend.commit_state(
            replace(state, snapshots=remaining, history=(*state.history, entry))
        )
        return AssistantResponse(
            message=(
                f"Резервная копия «{trashed.filename}» перемещена \u0432 корзину; "
                f"сохранено {len(remaining)} копий."
            ),
            wrote_state=True,
            queue_size=q_size,
            csv_link=link,
        )

    def run_review(self, *, now: datetime | None = None) -> tuple[ReviewFinding, ...]:
        ts = _resolve_now(now)
        state = self.backend.load_state()
        active_snap = _require_active_snapshot(state)
        findings = run_deep_review(
            active_snap, existing_findings=state.review_findings, now=ts
        )
        snap_ids = {c.reword_id for c in active_snap.cards}
        carried_external = tuple(
            f for f in state.review_findings if f.card_ref not in snap_ids
        )
        merged = (*carried_external, *findings)
        self.backend.commit_state(replace(state, review_findings=merged))
        return merged

    def get_review_page(
        self,
        *,
        offset: int = 0,
        page_size: int = DEFAULT_REVIEW_PAGE_SIZE,
        filters: ReviewFilter | None = None,
    ) -> ReviewPage:
        state = self.backend.load_state()
        return paginate_review_findings(
            state.review_findings, offset=offset, page_size=page_size, filters=filters
        )

    def decide_review(
        self,
        finding_id: str,
        *,
        decision: ReviewDecisionStatus,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> ReviewDecisionResult:
        ts = _resolve_now(now)
        op_id = _new_op_id("review-decision", self.chat_id, operation_id)
        state = self.backend.load_state()
        if operation_id is not None and _find_history_entry(state, operation_id):
            existing_f = next(
                (f for f in state.review_findings if f.finding_id == finding_id), None
            )
            if existing_f is not None:
                return ReviewDecisionResult(
                    finding=existing_f,
                    updated_findings=state.review_findings,
                    manual_edit_instruction=None,
                    applied_in_reword=False,
                )

        result = decide_review_finding(
            state.review_findings, finding_id, decision=decision
        )
        entry = HistoryEntry(
            operation_id=op_id,
            action=HistoryAction.REVIEW_DECISION,
            timestamp=ts,
            chat_id=self.chat_id,
            summary=f"Решение по замечанию {finding_id}: {decision.value}.",
            card_id=result.finding.card_ref,
            version_id=result.finding.card_version_ref,
        )
        self.backend.commit_state(
            replace(
                state,
                review_findings=result.updated_findings,
                history=(*state.history, entry),
            )
        )
        return result

    def get_activity(self) -> ActivityReport:
        state = self.backend.load_state()
        active_snap = _require_active_snapshot(state)
        previous_snap: SnapshotRecord | None = None
        for idx, snap in enumerate(state.snapshots):
            if snap.snapshot_id == active_snap.snapshot_id and idx > 0:
                previous_snap = state.snapshots[idx - 1]
                break
        return compute_activity_report(active_snap, previous_snapshot=previous_snap)

    def get_recommendations(
        self,
        *,
        oxford_categories: Sequence[str] = ("Oxford B1",),
        now: datetime | None = None,
    ) -> RecommendationsReport:
        ts = _resolve_now(now)
        state = self.backend.load_state()
        active_snap = _require_active_snapshot(state)
        return build_recommendations(
            active_snap,
            ignored=state.ignored,
            speech_observations=state.speech_observations,
            now=ts,
            oxford_categories=oxford_categories,
        )

    def ignore_sense(  # ruff: ignore[too-many-parameters]
        self,
        expression: str,
        part_of_speech: PartOfSpeech,
        sense_key: str,
        *,
        reason: str = "",
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> AssistantResponse:
        ts = _resolve_now(now)
        op_id = _new_op_id("ignore", self.chat_id, operation_id)
        state = self.backend.load_state()
        q_size = _queue_size(state)
        link = self.backend.get_verified_csv_link()
        if operation_id is not None and _find_history_entry(state, operation_id):
            return AssistantResponse(
                message="Исключение значения уже сохранено ранее.",
                wrote_state=False,
                queue_size=q_size,
                csv_link=link,
            )

        unit_key = canonicalize_unit_key(expression, part_of_speech, sense_key)
        if any(ign.unit_key == unit_key for ign in state.ignored):
            return AssistantResponse(
                message=f"Значение «{expression}» ({sense_key}) уже исключено.",
                wrote_state=False,
                queue_size=q_size,
                csv_link=link,
            )

        ignored_item = IgnoredSense(
            unit_key=unit_key,
            expression=expression.strip(),
            sense_key=sense_key.strip(),
            reason=sanitize_context_text(reason) or "Исключено по просьбе пользователя",
            created_at=ts,
        )
        entry = HistoryEntry(
            operation_id=op_id,
            action=HistoryAction.IGNORE,
            timestamp=ts,
            chat_id=self.chat_id,
            summary=f"Исключено из рекомендаций «{expression}» ({sense_key}).",
        )
        self.backend.commit_state(
            replace(
                state,
                ignored=(*state.ignored, ignored_item),
                history=(*state.history, entry),
            )
        )
        return AssistantResponse(
            message=(
                f"Значение «{expression}» ({sense_key}) исключено из "
                "будущих рекомендаций."
            ),
            wrote_state=True,
            queue_size=q_size,
            csv_link=link,
        )

    def analyze_speech(
        self,
        utterances: Sequence[str],
        *,
        topic: str,
        explicit_command: bool = True,
        operation_id: str | None = None,
        now: datetime | None = None,
    ) -> tuple[SpeechObservation, ...]:
        ts = _resolve_now(now)
        observations = analyze_active_speech(
            utterances,
            topic=topic,
            chat_id=self.chat_id,
            now=ts,
            explicit_command=explicit_command,
        )
        if not explicit_command or not observations:
            return observations

        op_id = _new_op_id("speech", self.chat_id, operation_id)
        state = self.backend.load_state()
        if operation_id is not None and _find_history_entry(state, operation_id):
            return observations

        existing_ids = {obs.observation_id for obs in state.speech_observations}
        new_obs = tuple(
            obs for obs in observations if obs.observation_id not in existing_ids
        )
        if not new_obs:
            return observations

        entry = HistoryEntry(
            operation_id=op_id,
            action=HistoryAction.SPEECH_OBSERVATION,
            timestamp=ts,
            chat_id=self.chat_id,
            summary=(
                f"Сохранены наблюдения \u043e\u0431 активной речи ({len(new_obs)})."
            ),
        )
        self.backend.commit_state(
            replace(
                state,
                speech_observations=(*state.speech_observations, *new_obs),
                history=(*state.history, entry),
            )
        )
        return observations
