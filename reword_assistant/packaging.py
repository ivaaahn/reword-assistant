import argparse
import fnmatch
import hashlib
import re
import sys
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Self

from reword_assistant.csv_codec import CsvFormatError, parse_cards
from reword_assistant.models import CardQueueState, CsvSyncState
from reword_assistant.storage import SHEET_NAMES

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from reword_assistant.models import QueueCard
    from reword_assistant.storage import InMemoryDriveBackend, WorkspaceState

FIXED_ZIP_TIMESTAMP: tuple[int, int, int, int, int, int] = (2026, 12, 20, 0, 0, 0)

REQUIRED_PACKAGE_ENTRIES: tuple[str, ...] = (
    "plugin/plugin.json",
    "plugin/instructions.md",
    "plugin/schema/sheets_schema.json",
    "plugin/skills/reword-assistant/SKILL.md",
    "plugin/examples/synthetic-pilot.csv",
)

OPTIONAL_DOC_ENTRIES: tuple[str, ...] = (
    "README.md",
    "CONTEXT.md",
    "docs/card-contract.md",
    "docs/plugin.md",
    "docs/review.md",
    "docs/iphone-verification.md",
)

_POSIX_FILE_MODE_ATTR = 0o644 << 16
_UNIX_CREATE_SYSTEM = 3

_FORBIDDEN_SEGMENTS: frozenset[str] = frozenset({
    ".git",
    ".venv",
    ".scratch",
    "private",
    "backup",
    "backups",
    "archive",
    "exports",
    "data",
    ".reword-work",
})

_FORBIDDEN_EXTENSIONS: tuple[str, ...] = (
    ".sqlite",
    ".sqlite3",
    ".db",
    ".backup",
    ".env",
    ".pem",
    ".key",
    ".xlsx",
    ".zip",
)

_CREDENTIAL_GLOBS: tuple[str, ...] = (
    "credentials*.json",
    "client_secret*.json",
    "token*.json",
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sk- secret token", re.compile(r"\bsk-[A-Za-z0-9_-]{6,}\b")),
    ("AIza Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{8,}\b")),
    ("AKIA AWS access key", re.compile(r"\bAKIA[0-9A-Z]{8,}\b")),
    ("ghp_ GitHub token", re.compile(r"\bghp_[A-Za-z0-9]{8,}\b")),
    ("private key block", re.compile(r"BEGIN (?:[A-Z]+ )?PRIVATE KEY")),
    ("Bearer authorization token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{8,}")),
)

_LOCAL_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/Users/"),
    re.compile(r"C:\\Users\\", re.IGNORECASE),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)\b")
_ALLOWED_EMAIL_DOMAINS: frozenset[str] = frozenset({"example.com", "example.org"})

_HEX_DIGITS = 4
_CONTROL_CHAR_LIMIT = 0x20
_SURROGATE_HIGH_START = 0xD800
_SURROGATE_HIGH_END = 0xDBFF
_SURROGATE_LOW_START = 0xDC00
_SURROGATE_LOW_END = 0xDFFF

type JsonValue = (
    dict[str, JsonValue] | list[JsonValue] | str | int | float | bool | None
)


class PackageValidationError(ValueError):
    """Raised when building or validating a plugin ZIP fails."""

    def __init__(self, message: str = "", *, errors: tuple[str, ...] = ()) -> None:
        effective_message = message or "; ".join(errors) or "Package validation failed"
        super().__init__(effective_message)
        self.errors = errors

    @classmethod
    def from_errors(cls, errors: tuple[str, ...]) -> Self:
        return cls(errors=errors)


@dataclass(frozen=True, slots=True)
class PackageVerification:
    """Result of verifying a built plugin ZIP archive."""

    valid: bool
    entries: tuple[str, ...]
    errors: tuple[str, ...]
    sha256: str


@dataclass(frozen=True, slots=True)
class PackageBuildReport:
    """Summary of a reproducible plugin ZIP build."""

    output_path: Path
    sha256: str
    entries: tuple[str, ...]
    verification: PackageVerification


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


class _JsonSyntaxError(ValueError):
    """Internal error raised on malformed JSON input."""

    @classmethod
    def at(cls, pos: int, reason: str) -> Self:
        return cls(f"Invalid JSON at position {pos}: {reason}")


class _JsonParser:
    """Strict RFC 8259 JSON parser returning statically typed JsonValue."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._length = len(text)
        self._pos = 0

    def parse(self) -> JsonValue:
        self._skip_ws()
        value = self._parse_value()
        self._skip_ws()
        if self._pos != self._length:
            raise _JsonSyntaxError.at(self._pos, "trailing content")
        return value

    def _skip_ws(self) -> None:
        while self._pos < self._length and self._text[self._pos] in " \t\r\n":
            self._pos += 1

    def _peek(self) -> str:
        if self._pos >= self._length:
            raise _JsonSyntaxError.at(self._pos, "unexpected end of input")
        return self._text[self._pos]

    def _parse_value(self) -> JsonValue:
        ch = self._peek()
        if ch == "{":
            return self._parse_object()
        if ch == "[":
            return self._parse_array()
        if ch == '"':
            return self._parse_string()
        if ch in {"t", "f", "n"}:
            return self._parse_literal()
        if ch == "-" or ch.isdigit():
            return self._parse_number()
        raise _JsonSyntaxError.at(self._pos, f"unexpected character {ch!r}")

    def _parse_literal(self) -> bool | None:
        for literal, value in (("true", True), ("false", False), ("null", None)):
            if self._text.startswith(literal, self._pos):
                self._pos += len(literal)
                return value
        raise _JsonSyntaxError.at(self._pos, "invalid literal")

    def _parse_object(self) -> dict[str, JsonValue]:
        self._pos += 1
        self._skip_ws()
        result: dict[str, JsonValue] = {}
        if self._peek() == "}":
            self._pos += 1
            return result
        while True:
            self._skip_ws()
            if self._peek() != '"':
                raise _JsonSyntaxError.at(self._pos, "expected string key")
            key = self._parse_string()
            self._skip_ws()
            if self._peek() != ":":
                raise _JsonSyntaxError.at(self._pos, "expected ':'")
            self._pos += 1
            self._skip_ws()
            result[key] = self._parse_value()
            self._skip_ws()
            sep = self._peek()
            self._pos += 1
            if sep == "}":
                return result
            if sep != ",":
                raise _JsonSyntaxError.at(self._pos - 1, "expected ',' or '}'")

    def _parse_array(self) -> list[JsonValue]:
        self._pos += 1
        self._skip_ws()
        result: list[JsonValue] = []
        if self._peek() == "]":
            self._pos += 1
            return result
        while True:
            self._skip_ws()
            result.append(self._parse_value())
            self._skip_ws()
            sep = self._peek()
            self._pos += 1
            if sep == "]":
                return result
            if sep != ",":
                raise _JsonSyntaxError.at(self._pos - 1, "expected ',' or ']'")

    def _parse_string(self) -> str:
        self._pos += 1
        chars: list[str] = []
        escapes = {
            '"': '"',
            "\\": "\\",
            "/": "/",
            "b": "\b",
            "f": "\f",
            "n": "\n",
            "r": "\r",
            "t": "\t",
        }
        while self._pos < self._length:
            ch = self._text[self._pos]
            self._pos += 1
            if ch == '"':
                return "".join(chars)
            if ord(ch) < _CONTROL_CHAR_LIMIT:
                raise _JsonSyntaxError.at(self._pos - 1, "unescaped control char")
            if ch != "\\":
                chars.append(ch)
                continue
            esc = self._peek()
            self._pos += 1
            if esc in escapes:
                chars.append(escapes[esc])
            elif esc == "u":
                chars.append(self._parse_unicode_escape())
            else:
                raise _JsonSyntaxError.at(self._pos - 1, f"bad escape \\{esc}")
        raise _JsonSyntaxError.at(self._pos, "unterminated string")

    def _parse_unicode_escape(self) -> str:
        code = self._read_hex4()
        if _SURROGATE_HIGH_START <= code <= _SURROGATE_HIGH_END:
            if not self._text.startswith("\\u", self._pos):
                raise _JsonSyntaxError.at(self._pos, "missing low surrogate")
            self._pos += 2
            low = self._read_hex4()
            if not (_SURROGATE_LOW_START <= low <= _SURROGATE_LOW_END):
                raise _JsonSyntaxError.at(self._pos - _HEX_DIGITS, "bad low surrogate")
            combined = (
                0x10000
                + ((code - _SURROGATE_HIGH_START) << 10)
                + (low - _SURROGATE_LOW_START)
            )
            return chr(combined)
        return chr(code)

    def _read_hex4(self) -> int:
        end = self._pos + _HEX_DIGITS
        if end > self._length:
            raise _JsonSyntaxError.at(self._pos, "truncated unicode escape")
        chunk = self._text[self._pos : end]
        self._pos = end
        try:
            return int(chunk, 16)
        except ValueError as exc:
            raise _JsonSyntaxError.at(self._pos - _HEX_DIGITS, "bad hex") from exc

    def _parse_number(self) -> int | float:
        match = re.match(
            r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", self._text[self._pos :]
        )
        if match is None:
            raise _JsonSyntaxError.at(self._pos, "invalid number")
        token = match.group(0)
        self._pos += len(token)
        if "." in token or "e" in token or "E" in token:
            return float(token)
        return int(token)


def _parse_json(text: str) -> JsonValue:
    return _JsonParser(text).parse()


def _check_leaf_name(entry: str, leaf: str) -> list[str]:
    errors: list[str] = []
    if leaf in _FORBIDDEN_SEGMENTS:
        errors.append(f"Forbidden path segment '{leaf}' in entry: {entry}")
    if leaf == ".env" or leaf.startswith(".env."):
        errors.append(f"Forbidden .env file in entry: {entry}")
    errors.extend(
        f"Forbidden extension '{ext}' in entry: {entry}"
        for ext in _FORBIDDEN_EXTENSIONS
        if leaf.endswith(ext)
    )
    errors.extend(
        f"Forbidden credential filename '{pattern}' in entry: {entry}"
        for pattern in _CREDENTIAL_GLOBS
        if fnmatch.fnmatch(leaf, pattern)
    )
    return errors


def _check_entry_path(entry: str) -> list[str]:
    if entry.startswith("/") or "\\" in entry:
        return [f"Forbidden non-relative entry path: {entry}"]

    parts = PurePosixPath(entry).parts
    errors: list[str] = []
    if ".." in parts:
        errors.append(f"Forbidden parent traversal in entry path: {entry}")

    lower_parts = [part.lower() for part in parts]
    dir_parts = lower_parts if entry.endswith("/") else lower_parts[:-1]
    errors.extend(
        f"Forbidden directory segment '{seg}' in entry: {entry}"
        for seg in dir_parts
        if seg in _FORBIDDEN_SEGMENTS
    )
    if lower_parts:
        errors.extend(_check_leaf_name(entry, lower_parts[-1]))
    return errors


def _validate_manifest(raw_bytes: bytes) -> list[str]:
    try:
        parsed = _parse_json(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, _JsonSyntaxError) as exc:
        return [f"Invalid plugin/plugin.json: {exc}"]

    if not isinstance(parsed, dict):
        return ["plugin/plugin.json must be a JSON object"]

    errors: list[str] = []
    if parsed.get("name") != "reword-assistant":
        errors.append("plugin/plugin.json 'name' must equal 'reword-assistant'")

    for str_key in ("version", "schema_version"):
        val = parsed.get(str_key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"plugin/plugin.json '{str_key}' must be a non-empty string")

    storage = parsed.get("storage")
    if not isinstance(storage, dict) or not storage:
        errors.append("plugin/plugin.json 'storage' must be a non-empty object")

    commands = parsed.get("commands")
    if not isinstance(commands, list) or not commands:
        errors.append("plugin/plugin.json 'commands' must be a non-empty array")

    return errors


def _validate_sheets_schema(raw_bytes: bytes) -> list[str]:
    try:
        parsed = _parse_json(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, _JsonSyntaxError) as exc:
        return [f"Invalid plugin/schema/sheets_schema.json: {exc}"]

    if not isinstance(parsed, dict):
        return ["plugin/schema/sheets_schema.json must be a JSON object"]

    sheets = parsed.get("sheets")
    if not isinstance(sheets, list):
        return ["plugin/schema/sheets_schema.json must contain a 'sheets' array"]

    found_names: set[str] = set()
    for item in sheets:
        if isinstance(item, dict):
            name = item.get("name")
            if isinstance(name, str):
                found_names.add(name)

    missing = [sheet for sheet in SHEET_NAMES if sheet not in found_names]
    if missing:
        joined = ", ".join(missing)
        return [f"plugin/schema/sheets_schema.json is missing sheets: {joined}"]
    return []


def _validate_pilot_csv(raw_bytes: bytes) -> list[str]:
    try:
        text = raw_bytes.decode("utf-8")
        cards = parse_cards(text, strict_quoting=True)
    except (UnicodeDecodeError, CsvFormatError) as exc:
        return [f"Invalid plugin/examples/synthetic-pilot.csv: {exc}"]

    if not cards:
        return ["plugin/examples/synthetic-pilot.csv must contain at least one card"]
    return []


def _scan_text_for_leaks(entry: str, raw_bytes: bytes) -> list[str]:
    if b"\x00" in raw_bytes:
        return []
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return []

    errors: list[str] = []
    errors.extend(
        f"Potential leaked secret ({label}) in entry: {entry}"
        for label, pattern in _SECRET_PATTERNS
        if pattern.search(text) is not None
    )
    errors.extend(
        f"Personal local path detected in entry: {entry}"
        for path_pattern in _LOCAL_PATH_PATTERNS
        if path_pattern.search(text) is not None
    )

    for match in _EMAIL_RE.finditer(text):
        full_email = match.group(0)
        _, _, domain_part = full_email.partition("@")
        if domain_part.lower() not in _ALLOWED_EMAIL_DOMAINS:
            errors.append(
                f"Non-example email address '{full_email}' detected in entry: {entry}"
            )

    return errors


def build_plugin_zip(repo_root: Path, output_path: Path) -> PackageBuildReport:
    """Build a reproducible, whitelisted, and safety-verified plugin ZIP.

    Returns:
        Report containing output path, SHA-256, entries, and verification result.

    Raises:
        PackageValidationError: If required entries are missing or verification fails.

    """
    missing_errors = [
        f"Missing required entry in repository: {entry}"
        for entry in REQUIRED_PACKAGE_ENTRIES
        if not (repo_root / entry).is_file()
    ]
    if missing_errors:
        raise PackageValidationError(errors=tuple(missing_errors))

    optional_entries = [
        entry for entry in OPTIONAL_DOC_ENTRIES if (repo_root / entry).is_file()
    ]
    selected_entries = tuple(sorted((*REQUIRED_PACKAGE_ENTRIES, *optional_entries)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w") as zf:
        for rel_path in selected_entries:
            info = zipfile.ZipInfo(filename=rel_path, date_time=FIXED_ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = _POSIX_FILE_MODE_ATTR
            info.create_system = _UNIX_CREATE_SYSTEM
            zf.writestr(info, (repo_root / rel_path).read_bytes())

    sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    verification = verify_package_zip(output_path)
    if not verification.valid:
        output_path.unlink(missing_ok=True)
        raise PackageValidationError(errors=verification.errors)

    return PackageBuildReport(
        output_path=output_path,
        sha256=sha256,
        entries=selected_entries,
        verification=verification,
    )


def _inspect_zip_archive(zf: zipfile.ZipFile) -> tuple[tuple[str, ...], list[str]]:
    entries = tuple(zf.namelist())
    errors: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        if entry in seen:
            errors.append(f"Duplicate ZIP entry: {entry}")
        seen.add(entry)
        errors.extend(_check_entry_path(entry))
        if not entry.endswith("/"):
            errors.extend(_scan_text_for_leaks(entry, zf.read(entry)))

    entry_set = set(entries)
    errors.extend(
        f"Missing required entry: {required}"
        for required in REQUIRED_PACKAGE_ENTRIES
        if required not in entry_set
    )

    if "plugin/plugin.json" in entry_set:
        errors.extend(_validate_manifest(zf.read("plugin/plugin.json")))
    if "plugin/schema/sheets_schema.json" in entry_set:
        errors.extend(
            _validate_sheets_schema(zf.read("plugin/schema/sheets_schema.json"))
        )
    if "plugin/examples/synthetic-pilot.csv" in entry_set:
        errors.extend(
            _validate_pilot_csv(zf.read("plugin/examples/synthetic-pilot.csv"))
        )

    return entries, errors


def verify_package_zip(zip_path: Path) -> PackageVerification:
    """Verify plugin ZIP structure, manifest, schema, pilot CSV, and safety rules.

    Returns:
        Verification summary with validity flag, entries, errors, and SHA-256.

    """
    if not zip_path.is_file():
        return PackageVerification(
            valid=False,
            entries=(),
            errors=(f"ZIP file does not exist: {zip_path}",),
            sha256="",
        )

    sha256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            entries, errors = _inspect_zip_archive(zf)
    except (zipfile.BadZipFile, OSError) as exc:
        return PackageVerification(
            valid=False,
            entries=(),
            errors=(f"Failed to read ZIP archive '{zip_path}': {exc}",),
            sha256=sha256,
        )

    return PackageVerification(
        valid=not errors, entries=entries, errors=tuple(errors), sha256=sha256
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


class _CliArgs(argparse.Namespace):
    command: str = ""
    repo_root: Path | None = None
    output: Path | None = None
    zip_path: Path | None = None


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reword-packaging",
        description="Build and verify ReWord Assistant plugin ZIP archives.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser(
        "build", help="Build a reproducible plugin ZIP."
    )
    build_parser.add_argument(
        "--repo-root",
        type=Path,
        required=True,
        help="Path to repository root containing plugin/ and docs/.",
    )
    build_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path for the built plugin ZIP.",
    )

    verify_parser = subparsers.add_parser(
        "verify", help="Verify an existing plugin ZIP."
    )
    verify_parser.add_argument("zip_path", type=Path, help="Path to plugin ZIP.")
    return parser


def _run_build(repo_root: Path | None, output: Path | None) -> int:
    if repo_root is None or output is None:
        sys.stderr.write("Invalid path arguments\n")
        return 1
    try:
        report = build_plugin_zip(repo_root, output)
    except (PackageValidationError, OSError) as exc:
        sys.stderr.write(f"Build failed: {exc}\n")
        return 1
    sys.stdout.write(
        f"Built {report.output_path} ({len(report.entries)} entries, "
        f"sha256={report.sha256})\n"
    )
    return 0


def _run_verify(zip_path: Path | None) -> int:
    if zip_path is None:
        sys.stderr.write("Invalid zip_path argument\n")
        return 1
    result = verify_package_zip(zip_path)
    if result.valid:
        sys.stdout.write(
            f"Package valid: {zip_path} ({len(result.entries)} entries, "
            f"sha256={result.sha256})\n"
        )
        return 0
    for error in result.errors:
        sys.stderr.write(f"Verification error: {error}\n")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building and verifying plugin ZIP packages.

    Returns:
        Exit code 0 on success, 1 on validation or argument errors.

    """
    parser = _build_arg_parser()
    cli_args = _CliArgs()
    parser.parse_args(list(argv) if argv is not None else None, namespace=cli_args)

    if cli_args.command == "build":
        return _run_build(cli_args.repo_root, cli_args.output)
    if cli_args.command == "verify":
        return _run_verify(cli_args.zip_path)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
