from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from reword_assistant.csv_codec import CsvFormatError, parse_cards
from reword_assistant.models import CardQueueState, CsvSyncState

if TYPE_CHECKING:
    from datetime import datetime

    from reword_assistant.models import QueueCard
    from reword_assistant.storage import InMemoryDriveBackend, WorkspaceState


@dataclass(frozen=True, slots=True)
class UpgradeCheckResult:
    """Result of T25 upgrade and reconnect preservation verification."""

    preserved_ids: bool
    preserved_csv_link: bool
    preserved_queue: bool
    preserved_revisions: bool
    preserved_history: bool
    preserved_review_decisions: bool
    preserved_ignored: bool
    duplicate_entries_found: bool
    csv_matches_queue: bool
    details: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return (
            self.preserved_ids
            and self.preserved_csv_link
            and self.preserved_queue
            and self.preserved_revisions
            and self.preserved_history
            and self.preserved_review_decisions
            and self.preserved_ignored
            and not self.duplicate_entries_found
            and self.csv_matches_queue
        )


def _has_duplicates(state: WorkspaceState) -> tuple[bool, list[str]]:
    issues: list[str] = []
    card_ids = [card.card_id for card in state.cards]
    if len(card_ids) != len(set(card_ids)):
        issues.append("Duplicate card_id entries detected in Cards")

    for card in state.cards:
        version_ids = [version.version_id for version in card.versions]
        if len(version_ids) != len(set(version_ids)):
            issues.append(
                f"Duplicate version_id entries detected in card {card.card_id}"
            )

    op_ids = [entry.operation_id for entry in state.history]
    if len(op_ids) != len(set(op_ids)):
        issues.append("Duplicate operation_id entries detected in History")

    finding_ids = [finding.finding_id for finding in state.review_findings]
    if len(finding_ids) != len(set(finding_ids)):
        issues.append("Duplicate finding_id entries detected in Review")

    obs_ids = [obs.observation_id for obs in state.speech_observations]
    if len(obs_ids) != len(set(obs_ids)):
        issues.append("Duplicate observation_id entries detected in Review")

    ignored_keys = [(item.unit_key, item.sense_key) for item in state.ignored]
    if len(ignored_keys) != len(set(ignored_keys)):
        issues.append("Duplicate ignored sense entries detected in Ignored")

    export_ids = [exp.export_id for exp in state.exports]
    if len(export_ids) != len(set(export_ids)):
        issues.append("Duplicate export_id entries detected in Exports")

    return bool(issues), issues


def _compare_cards_and_revisions(
    pre_cards: tuple[QueueCard, ...], post_cards: tuple[QueueCard, ...]
) -> tuple[bool, bool, list[str]]:
    details: list[str] = []
    pre_by_id = {card.card_id: card for card in pre_cards}
    post_by_id = {card.card_id: card for card in post_cards}

    preserved_queue = len(pre_cards) == len(post_cards) and set(pre_by_id) == set(
        post_by_id
    )
    if not preserved_queue:
        details.append("Queue card set changed during upgrade")

    preserved_revisions = preserved_queue
    for card_id, pre_card in pre_by_id.items():
        post_card = post_by_id.get(card_id)
        if post_card is None:
            continue
        if (
            post_card.state != pre_card.state
            or post_card.current_version != pre_card.current_version
            or post_card.request_count != pre_card.request_count
            or post_card.extra_contexts != pre_card.extra_contexts
        ):
            preserved_queue = False
            details.append(f"Queue state changed for card {card_id}")
        if post_card.versions != pre_card.versions:
            preserved_revisions = False
            details.append(f"Revisions changed for card {card_id}")

    return preserved_queue, preserved_revisions, details


def _verify_csv_alignment(
    post_state: WorkspaceState, csv_text: str
) -> tuple[bool, list[str]]:
    expected_payloads = tuple(
        card.current_version.payload
        for card in post_state.cards
        if card.state == CardQueueState.QUEUED
    )
    try:
        parsed_payloads = parse_cards(csv_text, strict_quoting=True)
    except CsvFormatError as exc:
        return False, [f"CSV contract error after upgrade: {exc}"]

    if parsed_payloads != expected_payloads:
        return False, ["CSV content does not match queued cards after upgrade"]
    if post_state.settings.csv_sync_state != CsvSyncState.SYNCED:
        return False, [f"CSV sync state is {post_state.settings.csv_sync_state}"]
    return True, []


def _resource_ids_tuple(state: WorkspaceState) -> tuple[str, str, str, str, str]:
    settings = state.settings
    return (
        settings.folder_id,
        settings.database_id,
        settings.csv_file_id,
        settings.backup_folder_id,
        settings.archive_folder_id,
    )


@dataclass(frozen=True, slots=True)
class _PostUpgradeReadback:
    state: WorkspaceState
    rebuilt_link: str
    csv_text: str
    verified_link: str | None


def _evaluate_upgrade_result(
    pre_state: WorkspaceState, post: _PostUpgradeReadback, *, new_schema_version: str
) -> UpgradeCheckResult:
    post_state = post.state
    details: list[str] = []
    preserved_ids = (
        _resource_ids_tuple(post_state) == _resource_ids_tuple(pre_state)
        and post_state.settings.schema_version == new_schema_version
    )
    if not preserved_ids:
        details.append("Workspace resource IDs or schema_version were not preserved")

    pre_link = pre_state.settings.csv_link
    preserved_csv_link = (
        post_state.settings.csv_link == pre_link
        and post.rebuilt_link == pre_link
        and post.verified_link == pre_link
    )
    if not preserved_csv_link:
        details.append("Permanent CSV link changed during upgrade")

    preserved_queue, preserved_revisions, card_details = _compare_cards_and_revisions(
        pre_state.cards, post_state.cards
    )
    details.extend(card_details)

    if (
        post_state.vocabulary != pre_state.vocabulary
        or post_state.snapshots != pre_state.snapshots
    ):
        preserved_revisions = False
        details.append("Vocabulary index or snapshots changed during upgrade")

    preserved_history = (
        post_state.history == pre_state.history
        and post_state.exports == pre_state.exports
    )
    if not preserved_history:
        details.append("History or export records changed during upgrade")

    preserved_review_decisions = (
        post_state.review_findings == pre_state.review_findings
        and post_state.speech_observations == pre_state.speech_observations
    )
    if not preserved_review_decisions:
        details.append("Review decisions or speech observations changed during upgrade")

    preserved_ignored = post_state.ignored == pre_state.ignored
    if not preserved_ignored:
        details.append("Ignored senses changed during upgrade")

    duplicate_entries_found, dup_details = _has_duplicates(post_state)
    details.extend(dup_details)

    csv_matches_queue, csv_details = _verify_csv_alignment(post_state, post.csv_text)
    details.extend(csv_details)

    if not details:
        details.append("All workspace IDs, data, and permanent CSV link preserved")

    return UpgradeCheckResult(
        preserved_ids=preserved_ids,
        preserved_csv_link=preserved_csv_link,
        preserved_queue=preserved_queue,
        preserved_revisions=preserved_revisions,
        preserved_history=preserved_history,
        preserved_review_decisions=preserved_review_decisions,
        preserved_ignored=preserved_ignored,
        duplicate_entries_found=duplicate_entries_found,
        csv_matches_queue=csv_matches_queue,
        details=tuple(details),
    )


def verify_upgrade_preserves_workspace(
    backend: InMemoryDriveBackend, *, new_schema_version: str, owner: str, now: datetime
) -> UpgradeCheckResult:
    """Verify T25: upgrading schema and reconnecting preserves all workspace state.

    Returns:
        Structured check result across IDs, CSV link, queue, history, and review state.

    """
    pre_state = backend.load_state()
    backend.setup_workspace(owner=owner, now=now)
    after_setup = backend.load_state()
    if after_setup.settings.schema_version != new_schema_version:
        updated_settings = replace(
            after_setup.settings, schema_version=new_schema_version
        )
        backend.commit_state(replace(after_setup, settings=updated_settings))

    rebuilt_link = backend.rebuild_csv()

    # Read back state as seen from a second chat.
    readback = _PostUpgradeReadback(
        state=backend.load_state(),
        rebuilt_link=rebuilt_link,
        csv_text=backend.read_csv(),
        verified_link=backend.get_verified_csv_link(),
    )
    return _evaluate_upgrade_result(
        pre_state, readback, new_schema_version=new_schema_version
    )


__all__ = ["UpgradeCheckResult", "verify_upgrade_preserves_workspace"]
