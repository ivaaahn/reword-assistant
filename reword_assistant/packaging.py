import argparse
import fnmatch
import hashlib
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Self

from reword_assistant.csv_codec import CsvFormatError, parse_cards
from reword_assistant.json_codec import JsonSyntaxError, parse_json
from reword_assistant.storage import SHEET_NAMES
from reword_assistant.upgrade_check import (
    UpgradeCheckResult,
    verify_upgrade_preserves_workspace,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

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
        parsed = parse_json(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, JsonSyntaxError) as exc:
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
        parsed = parse_json(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, JsonSyntaxError) as exc:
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


__all__ = [
    "FIXED_ZIP_TIMESTAMP",
    "OPTIONAL_DOC_ENTRIES",
    "REQUIRED_PACKAGE_ENTRIES",
    "PackageBuildReport",
    "PackageValidationError",
    "PackageVerification",
    "UpgradeCheckResult",
    "build_plugin_zip",
    "main",
    "verify_package_zip",
    "verify_upgrade_preserves_workspace",
]

if __name__ == "__main__":
    raise SystemExit(main())
