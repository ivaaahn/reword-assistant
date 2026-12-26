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
from reword_assistant.json_codec import JsonSyntaxError, JsonValue, parse_json
from reword_assistant.storage import SHEET_NAMES
from reword_assistant.upgrade_check import (
    UpgradeCheckResult,
    verify_upgrade_preserves_workspace,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

FIXED_ZIP_TIMESTAMP: tuple[int, int, int, int, int, int] = (2026, 12, 20, 0, 0, 0)

REQUIRED_PACKAGE_ENTRIES: tuple[str, ...] = (
    ".codex-plugin/plugin.json",
    "assets/reword-assistant.svg",
    "skills/reword-assistant/SKILL.md",
    "plugin/plugin.json",
    "plugin/instructions.md",
    "plugin/schema/sheets_schema.json",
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
_EXPECTED_CSV_FIELDS_COUNT = 7
_MAX_INTERFACE_LABEL_LEN = 30
_MAX_AUTHOR_NAME_LEN = 120
_MAX_CAPABILITIES = 20
_MAX_CAPABILITY_LEN = 120
_ICON_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".svg")
_MAX_DEFAULT_PROMPTS = 3
_MAX_DEFAULT_PROMPT_LEN = 128
_CODEX_MANIFEST_ENTRY = ".codex-plugin/plugin.json"
_SKILL_ENTRY = "skills/reword-assistant/SKILL.md"
_INSTRUCTIONS_ENTRY = "plugin/instructions.md"
_MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")
_IGNORED_LINK_SCHEMES: tuple[str, ...] = ("http://", "https://", "mailto:")
_YAML_DOUBLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "0": "\0",
    "a": "\a",
    "b": "\b",
    "t": "\t",
    "\t": "\t",
    "n": "\n",
    "v": "\v",
    "f": "\f",
    "r": "\r",
    "e": "\x1b",
    " ": " ",
    "N": "\x85",
    "_": "\xa0",
    "L": "\u2028",
    "P": "\u2029",
}
_YAML_HEX_LENGTHS: dict[str, int] = {"x": 2, "u": 4, "U": 8}
_YAML_FORBIDDEN_KEY_CHARS = frozenset(" \t#[]{}\"'")
_YAML_PLAIN_INVALID_STARTS = frozenset("]}&*!%@`,")
_YAML_FLOW_PAIRS: dict[str, str] = {"[": "]", "{": "}"}
_YAML_FRONTMATTER_CLOSERS = frozenset({"---", "..."})
_FRONTMATTER_LINE_OFFSET = 2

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


def _validate_manifest_files(files: JsonValue, entry_set: set[str]) -> list[str]:
    """Validate that plugin.json 'files' maps keys to existing archive files.

    Returns:
        List of validation error messages.

    """
    if not isinstance(files, dict) or not files:
        return ["plugin/plugin.json 'files' must be a non-empty object"]

    errors: list[str] = []
    for key, rel_path in files.items():
        if not isinstance(rel_path, str) or not rel_path.strip():
            errors.append(
                f"plugin/plugin.json 'files.{key}' must be a non-empty string"
            )
            continue
        if (
            rel_path.startswith("/")
            or rel_path.endswith("/")
            or "\\" in rel_path
            or ".." in PurePosixPath(rel_path).parts
        ):
            errors.append(
                f"plugin/plugin.json 'files.{key}' must be a relative path "
                f"under plugin/: {rel_path}"
            )
            continue
        target = PurePosixPath("plugin", rel_path).as_posix()
        if target == "plugin" or target not in entry_set:
            errors.append(
                f"plugin/plugin.json 'files.{key}' target '{target}' "
                "is missing from archive"
            )
    return errors


def _validate_manifest(raw_bytes: bytes, entry_set: set[str]) -> list[str]:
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

    errors.extend(_validate_manifest_files(parsed.get("files"), entry_set))
    return errors


def _validate_codex_interface_prompts(prompts: JsonValue) -> list[str]:
    if prompts is None:
        return []
    if isinstance(prompts, str):
        if not prompts.strip() or len(prompts) > _MAX_DEFAULT_PROMPT_LEN:
            return [
                (
                    f"{_CODEX_MANIFEST_ENTRY} 'interface.defaultPrompt' must be a "
                    f"non-empty string of at most {_MAX_DEFAULT_PROMPT_LEN} chars"
                )
            ]
        return []
    if not isinstance(prompts, list) or not (1 <= len(prompts) <= _MAX_DEFAULT_PROMPTS):
        return [
            (
                f"{_CODEX_MANIFEST_ENTRY} 'interface.defaultPrompt' must contain "
                f"1..{_MAX_DEFAULT_PROMPTS} strings"
            )
        ]
    errors: list[str] = []
    for idx, item in enumerate(prompts):
        if (
            not isinstance(item, str)
            or not item.strip()
            or len(item) > _MAX_DEFAULT_PROMPT_LEN
        ):
            errors.append(
                f"{_CODEX_MANIFEST_ENTRY} 'interface.defaultPrompt[{idx}]' must be a "
                f"non-empty string of at most {_MAX_DEFAULT_PROMPT_LEN} chars"
            )
    return errors


def _validate_codex_author(author: JsonValue) -> list[str]:
    if not isinstance(author, dict):
        return [f"{_CODEX_MANIFEST_ENTRY} 'author' must be a JSON object"]
    name = author.get("name")
    if (
        not isinstance(name, str)
        or not name.strip()
        or len(name) > _MAX_AUTHOR_NAME_LEN
    ):
        return [
            (
                f"{_CODEX_MANIFEST_ENTRY} 'author.name' must be a non-empty string "
                f"of at most {_MAX_AUTHOR_NAME_LEN} chars"
            )
        ]
    return []


def _validate_codex_interface(interface: JsonValue, entry_set: set[str]) -> list[str]:
    if not isinstance(interface, dict):
        return [f"{_CODEX_MANIFEST_ENTRY} 'interface' must be a JSON object"]

    errors: list[str] = []
    for field, limit in (
        ("displayName", _MAX_INTERFACE_LABEL_LEN),
        ("shortDescription", _MAX_INTERFACE_LABEL_LEN),
        ("developerName", 80),
        ("longDescription", 4000),
    ):
        value = interface.get(field)
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            errors.append(
                f"{_CODEX_MANIFEST_ENTRY} 'interface.{field}' must be a non-empty "
                f"string of at most {limit} chars"
            )
        elif field == "shortDescription" and ("\n" in value or "\r" in value):
            errors.append(
                f"{_CODEX_MANIFEST_ENTRY} 'interface.{field}' must fit on one line"
            )

    capabilities = interface.get("capabilities")
    if (
        not isinstance(capabilities, list)
        or len(capabilities) > _MAX_CAPABILITIES
        or any(
            not isinstance(item, str)
            or not item.strip()
            or len(item) > _MAX_CAPABILITY_LEN
            for item in capabilities
        )
    ):
        errors.append(
            f"{_CODEX_MANIFEST_ENTRY} 'interface.capabilities' must be an array of "
            f"up to {_MAX_CAPABILITIES} non-empty strings of at most "
            f"{_MAX_CAPABILITY_LEN} chars"
        )

    for field in ("logo", "composerIcon"):
        path = interface.get(field)
        if (
            not isinstance(path, str)
            or not path.startswith("./")
            or not path.lower().endswith(_ICON_EXTENSIONS)
            or path.removeprefix("./") not in entry_set
        ):
            errors.append(
                f"{_CODEX_MANIFEST_ENTRY} 'interface.{field}' must reference "
                "an image in the archive using a './' path"
            )

    errors.extend(_validate_codex_interface_prompts(interface.get("defaultPrompt")))
    return errors


def _validate_codex_skills_dir(
    skills_path: JsonValue, entry_set: set[str]
) -> list[str]:
    if not isinstance(skills_path, str) or not skills_path.startswith("./"):
        return [
            (
                f"{_CODEX_MANIFEST_ENTRY} 'skills' must be a relative path "
                "starting with './'"
            )
        ]
    rel_dir = skills_path.removeprefix("./").rstrip("/")
    parts = PurePosixPath(rel_dir).parts
    if not rel_dir or "\\" in rel_dir or ".." in parts:
        return [f"{_CODEX_MANIFEST_ENTRY} 'skills' path is invalid: {skills_path}"]
    prefix = f"{rel_dir}/"
    has_skill = any(
        entry.startswith(prefix) and entry.endswith("/SKILL.md") for entry in entry_set
    )
    if not has_skill:
        return [
            (
                f"{_CODEX_MANIFEST_ENTRY} 'skills' directory '{skills_path}' contains "
                "no SKILL.md entries in archive"
            )
        ]
    return []


def _validate_codex_manifest(raw_bytes: bytes, entry_set: set[str]) -> list[str]:
    try:
        parsed = parse_json(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, JsonSyntaxError) as exc:
        return [f"Invalid {_CODEX_MANIFEST_ENTRY}: {exc}"]

    if not isinstance(parsed, dict):
        return [f"{_CODEX_MANIFEST_ENTRY} must be a JSON object"]

    errors: list[str] = []
    if parsed.get("name") != "reword-assistant":
        errors.append(f"{_CODEX_MANIFEST_ENTRY} 'name' must equal 'reword-assistant'")

    for str_key in ("version", "description"):
        val = parsed.get(str_key)
        if not isinstance(val, str) or not val.strip():
            errors.append(
                f"{_CODEX_MANIFEST_ENTRY} '{str_key}' must be a non-empty string"
            )

    errors.extend(_validate_codex_skills_dir(parsed.get("skills"), entry_set))
    errors.extend(_validate_codex_author(parsed.get("author")))
    errors.extend(_validate_codex_interface(parsed.get("interface"), entry_set))
    return errors


def _validate_csv_contract(csv_contract: JsonValue) -> list[str]:
    """Validate csv_contract fields_count and fields array in sheets_schema.json.

    Returns:
        List of validation error messages.

    """
    if not isinstance(csv_contract, dict):
        return ["plugin/schema/sheets_schema.json 'csv_contract' must be a JSON object"]

    errors: list[str] = []
    fields_count = csv_contract.get("fields_count")
    if (
        isinstance(fields_count, bool)
        or not isinstance(fields_count, int)
        or fields_count != _EXPECTED_CSV_FIELDS_COUNT
    ):
        errors.append(
            "plugin/schema/sheets_schema.json 'csv_contract.fields_count' "
            f"must equal {_EXPECTED_CSV_FIELDS_COUNT}"
        )

    fields = csv_contract.get("fields")
    if not isinstance(fields, list) or len(fields) != _EXPECTED_CSV_FIELDS_COUNT:
        errors.append(
            "plugin/schema/sheets_schema.json 'csv_contract.fields' "
            f"must be an array of length {_EXPECTED_CSV_FIELDS_COUNT}"
        )
    return errors


def _validate_sheets_list(sheets: JsonValue) -> list[str]:
    """Validate each sheet entry and required sheet names in sheets_schema.json.

    Returns:
        List of validation error messages.

    """
    if not isinstance(sheets, list):
        return ["plugin/schema/sheets_schema.json must contain a 'sheets' array"]

    errors: list[str] = []
    found_names: set[str] = set()
    for idx, item in enumerate(sheets):
        if not isinstance(item, dict):
            errors.append(
                f"plugin/schema/sheets_schema.json 'sheets[{idx}]' "
                "must be a JSON object"
            )
            continue
        name = item.get("name")
        if isinstance(name, str) and name.strip():
            found_names.add(name)
            sheet_label = name
        else:
            sheet_label = f"sheets[{idx}]"
            errors.append(
                f"plugin/schema/sheets_schema.json '{sheet_label}' "
                "must have a non-empty 'name' string"
            )

        primary_key = item.get("primary_key")
        if not isinstance(primary_key, str) or not primary_key.strip():
            errors.append(
                f"plugin/schema/sheets_schema.json sheet '{sheet_label}' "
                "must have a non-empty 'primary_key' string"
            )

        columns = item.get("columns")
        if not isinstance(columns, list) or not columns:
            errors.append(
                f"plugin/schema/sheets_schema.json sheet '{sheet_label}' "
                "must have a non-empty 'columns' array"
            )

    missing = [sheet for sheet in SHEET_NAMES if sheet not in found_names]
    if missing:
        joined = ", ".join(missing)
        errors.append(f"plugin/schema/sheets_schema.json is missing sheets: {joined}")
    return errors


def _validate_sheets_schema(raw_bytes: bytes) -> list[str]:
    try:
        parsed = parse_json(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, JsonSyntaxError) as exc:
        return [f"Invalid plugin/schema/sheets_schema.json: {exc}"]

    if not isinstance(parsed, dict):
        return ["plugin/schema/sheets_schema.json must be a JSON object"]

    errors = _validate_csv_contract(parsed.get("csv_contract"))
    errors.extend(_validate_sheets_list(parsed.get("sheets")))
    return errors


def _parse_block_header(header_raw: str) -> tuple[str, int | None] | None:
    """Parse YAML block scalar chomp/indent indicators and optional comment.

    Returns:
        Tuple of (chomp_mode, explicit_indent), or None if invalid.

    """
    comment_split = header_raw.split("#", maxsplit=1)
    indicator_part = comment_split[0]
    if len(comment_split) > 1 and (
        not indicator_part or indicator_part[-1] not in {" ", "\t"}
    ):
        return None

    tokens = indicator_part.strip(" \t")
    chomp = "clip"
    explicit_indent: int | None = None
    seen_chomp = False
    for ch in tokens:
        if ch in {"-", "+"} and not seen_chomp:
            chomp = "strip" if ch == "-" else "keep"
            seen_chomp = True
        elif ch.isdigit() and ch != "0" and explicit_indent is None:
            explicit_indent = int(ch)
        else:
            return None
    return chomp, explicit_indent


def _fold_block_lines(content: list[str]) -> str:
    """Fold YAML block scalar lines with '>' semantics.

    Returns:
        Folded string body.

    """
    paragraphs: list[str] = []
    current: list[str] = []
    for item in content:
        if not item:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            paragraphs.append("")
        else:
            current.append(item)
    if current:
        paragraphs.append(" ".join(current))
    return "\n".join(paragraphs)


class _YamlFrontmatterParser:
    """Strict stdlib YAML frontmatter parser with zero third-party deps."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = lines
        self._count = len(lines)
        self._idx = 0
        self._seen_keys: set[str] = set()
        self.mappings: dict[str, str] = {}
        self.flow_keys: set[str] = set()
        self.errors: list[str] = []

    @staticmethod
    def _has_leading_tab(line: str) -> bool:
        return line.lstrip(" ").startswith("\t")

    def parse(self) -> None:
        """Parse all top-level YAML frontmatter key/value mappings."""
        while self._idx < self._count:
            line = self._lines[self._idx]
            line_no = self._idx + _FRONTMATTER_LINE_OFFSET
            if self._has_leading_tab(line):
                self.errors.append(
                    "Tab indentation is forbidden in YAML frontmatter "
                    f"on line {line_no}"
                )
                self._idx += 1
                continue

            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                self._idx += 1
                continue

            if line.startswith(" "):
                self.errors.append(
                    f"Unexpected indentation in YAML frontmatter on line {line_no}"
                )
                self._idx += 1
                continue

            self._parse_mapping_entry(line, line_no)

    def _parse_mapping_entry(self, line: str, line_no: int) -> None:
        if ":" not in line:
            self.errors.append(
                f"Malformed YAML frontmatter line {line_no} (missing ':')"
            )
            self._idx += 1
            return

        colon_idx = line.index(":")
        raw_key = line[:colon_idx]
        after_colon = line[colon_idx + 1 :]
        if after_colon and after_colon[0] not in {" ", "\t"}:
            self.errors.append(
                f"Malformed YAML frontmatter line {line_no} (expected ': ' separator)"
            )
            self._idx += 1
            return

        key = raw_key.strip()
        if not key or any(ch in _YAML_FORBIDDEN_KEY_CHARS for ch in key):
            self.errors.append(
                f"Invalid YAML key '{raw_key}' on frontmatter line {line_no}"
            )
            self._idx += 1
            return

        if key in self._seen_keys:
            self.errors.append(f"Duplicate YAML frontmatter key '{key}'")
        self._seen_keys.add(key)

        rest = after_colon.lstrip(" \t")
        value, is_flow = self._parse_value(rest, line_no)
        if is_flow:
            self.flow_keys.add(key)
        elif key not in self.mappings:
            self.mappings[key] = value

    def _parse_value(self, rest: str, line_no: int) -> tuple[str, bool]:
        if rest.startswith('"'):
            result = (self._parse_double_quoted(rest, line_no), False)
        elif rest.startswith("'"):
            result = (self._parse_single_quoted(rest, line_no), False)
        elif rest.startswith(("|", ">")):
            result = (self._parse_block_scalar(rest, line_no), False)
        elif rest.startswith(("[", "{")):
            self._validate_flow_value(rest, line_no)
            result = ("", True)
        elif rest.startswith("#"):
            self.errors.append(
                f"Unquoted '#' inline comment on frontmatter line {line_no}"
            )
            self._idx += 1
            result = ("", False)
        elif not rest:
            self._idx += 1
            result = (self._consume_plain_continuations([]), False)
        else:
            result = (self._parse_plain_scalar(rest, line_no), False)
        return result

    def _check_trailing_after_quote(self, trailing: str, line_no: int) -> None:
        if not trailing:
            return
        if trailing[0] in {" ", "\t"}:
            stripped = trailing.lstrip(" \t")
            if not stripped or stripped.startswith("#"):
                return
        self.errors.append(
            f"Unexpected trailing content after closing quote on line {line_no}"
        )

    def _advance_quoted_line(self, start_line: int) -> str | None:
        self._idx += 1
        if self._idx >= self._count:
            self.errors.append(
                f"Unclosed quoted YAML scalar starting on line {start_line}"
            )
            return None
        next_line = self._lines[self._idx]
        if self._has_leading_tab(next_line):
            self.errors.append(
                "Tab indentation is forbidden in YAML frontmatter "
                f"on line {self._idx + _FRONTMATTER_LINE_OFFSET}"
            )
        return next_line.lstrip(" ")

    def _read_double_escape(
        self, text: str, pos: int, line_no: int
    ) -> tuple[str, int, bool]:
        if pos + 1 >= len(text):
            return "", pos + 1, True
        esc = text[pos + 1]
        if esc in _YAML_DOUBLE_ESCAPES:
            return _YAML_DOUBLE_ESCAPES[esc], pos + 2, False
        if esc in _YAML_HEX_LENGTHS:
            width = _YAML_HEX_LENGTHS[esc]
            hex_part = text[pos + 2 : pos + 2 + width]
            if len(hex_part) != width:
                self.errors.append(
                    f"Truncated '\\{esc}' escape in YAML scalar on line {line_no}"
                )
                return "", pos + 2 + len(hex_part), False
            try:
                return chr(int(hex_part, 16)), pos + 2 + width, False
            except ValueError:
                self.errors.append(f"Invalid hex in '\\{esc}' escape on line {line_no}")
                return "", pos + 2 + width, False
        self.errors.append(f"Invalid YAML escape sequence '\\{esc}' on line {line_no}")
        return "", pos + 2, False

    def _parse_double_quoted(self, rest: str, start_line: int) -> str:
        chars: list[str] = []
        text = rest
        pos = 1
        while True:
            if pos >= len(text):
                next_text = self._advance_quoted_line(start_line)
                if next_text is None:
                    return ""
                if chars and chars[-1] not in {" ", "\n"}:
                    chars.append(" ")
                text = next_text
                pos = 0
                continue
            ch = text[pos]
            if ch == '"':
                self._check_trailing_after_quote(
                    text[pos + 1 :], self._idx + _FRONTMATTER_LINE_OFFSET
                )
                self._idx += 1
                return "".join(chars)
            if ch == "\\":
                escaped, pos, continued = self._read_double_escape(
                    text, pos, self._idx + _FRONTMATTER_LINE_OFFSET
                )
                if continued:
                    next_text = self._advance_quoted_line(start_line)
                    if next_text is None:
                        return ""
                    text = next_text
                    pos = 0
                else:
                    chars.append(escaped)
                continue
            chars.append(ch)
            pos += 1

    def _parse_single_quoted(self, rest: str, start_line: int) -> str:
        chars: list[str] = []
        text = rest
        pos = 1
        while True:
            if pos >= len(text):
                next_text = self._advance_quoted_line(start_line)
                if next_text is None:
                    return ""
                if chars and chars[-1] not in {" ", "\n"}:
                    chars.append(" ")
                text = next_text
                pos = 0
                continue
            ch = text[pos]
            if ch == "'":
                if pos + 1 < len(text) and text[pos + 1] == "'":
                    chars.append("'")
                    pos += 2
                    continue
                self._check_trailing_after_quote(
                    text[pos + 1 :], self._idx + _FRONTMATTER_LINE_OFFSET
                )
                self._idx += 1
                return "".join(chars)
            chars.append(ch)
            pos += 1

    def _collect_block_lines(self, explicit_indent: int | None) -> list[str]:
        raw_lines: list[str] = []
        block_indent = explicit_indent
        while self._idx < self._count:
            line = self._lines[self._idx]
            cur_no = self._idx + _FRONTMATTER_LINE_OFFSET
            leading_spaces = len(line) - len(line.lstrip(" "))
            has_tab = line[leading_spaces:].startswith("\t")
            if has_tab and (block_indent is None or leading_spaces < block_indent):
                self.errors.append(
                    f"Tab indentation is forbidden in YAML frontmatter on line {cur_no}"
                )
                self._idx += 1
                continue
            if not line.strip(" "):
                raw_lines.append("")
                self._idx += 1
                continue
            if block_indent is None:
                if leading_spaces == 0:
                    break
                block_indent = leading_spaces
            if leading_spaces < block_indent:
                break
            raw_lines.append(line[block_indent:])
            self._idx += 1
        return raw_lines

    def _parse_block_scalar(self, rest: str, line_no: int) -> str:
        style = rest[0]
        header = _parse_block_header(rest[1:])
        if header is None:
            self.errors.append(
                f"Invalid YAML block scalar header on frontmatter line {line_no}"
            )
            self._idx += 1
            return ""
        chomp, explicit_indent = header
        self._idx += 1
        raw_lines = self._collect_block_lines(explicit_indent)

        while raw_lines and not raw_lines[-1]:
            if chomp == "keep":
                break
            raw_lines.pop()

        if not raw_lines:
            return ""
        body = "\n".join(raw_lines) if style == "|" else _fold_block_lines(raw_lines)
        return body if chomp == "strip" else f"{body}\n"

    def _scan_flow_line(
        self, text: str, stack: list[str], quote: str | None, *, escaped: bool
    ) -> tuple[str | None, bool, bool]:
        for ch in text:
            if quote is not None:
                quote, escaped = self._advance_flow_quote(ch, quote, escaped=escaped)
                continue
            if ch in {'"', "'"}:
                quote = ch
            elif ch == "#":
                break
            elif ch in _YAML_FLOW_PAIRS:
                stack.append(_YAML_FLOW_PAIRS[ch])
            elif ch in {"]", "}"}:
                if not stack or stack[-1] != ch:
                    self.errors.append(
                        f"Mismatched YAML flow indicator '{ch}' on line "
                        f"{self._idx + _FRONTMATTER_LINE_OFFSET}"
                    )
                    return quote, escaped, False
                stack.pop()
        return quote, escaped, True

    @staticmethod
    def _advance_flow_quote(
        ch: str, quote: str, *, escaped: bool
    ) -> tuple[str | None, bool]:
        if quote == '"':
            if escaped:
                return quote, False
            if ch == "\\":
                return quote, True
        return (None, False) if ch == quote else (quote, False)

    def _validate_flow_value(self, rest: str, start_line: int) -> None:
        stack: list[str] = []
        quote: str | None = None
        escaped = False
        text = rest
        while True:
            quote, escaped, ok = self._scan_flow_line(
                text, stack, quote, escaped=escaped
            )
            self._idx += 1
            if not ok or (not stack and quote is None):
                return
            if self._idx >= self._count:
                self.errors.append(
                    f"Unclosed YAML flow indicator starting on line {start_line}"
                )
                return
            text = self._lines[self._idx]
            if self._has_leading_tab(text):
                self.errors.append(
                    "Tab indentation is forbidden in YAML frontmatter "
                    f"on line {self._idx + _FRONTMATTER_LINE_OFFSET}"
                )

    def _validate_plain_segment(self, segment: str, line_no: int) -> None:
        if ": " in segment or ":\t" in segment or segment.rstrip(" \t").endswith(":"):
            self.errors.append(
                f"Unquoted ': ' or trailing ':' in plain YAML scalar on line {line_no}"
            )
        if segment.startswith("#") or " #" in segment or "\t#" in segment:
            self.errors.append(
                f"Unquoted '#' inline comment in plain YAML scalar on line {line_no}"
            )

    def _consume_plain_continuations(self, parts: list[str]) -> str:
        while self._idx < self._count:
            cont = self._lines[self._idx]
            cont_no = self._idx + _FRONTMATTER_LINE_OFFSET
            if self._has_leading_tab(cont):
                self.errors.append(
                    "Tab indentation is forbidden in YAML frontmatter "
                    f"on line {cont_no}"
                )
                self._idx += 1
                continue
            if not cont.strip():
                self._idx += 1
                continue
            if cont.lstrip(" ").startswith("#") or not cont.startswith(" "):
                break
            segment = cont.lstrip(" ")
            self._validate_plain_segment(segment, cont_no)
            parts.append(segment.strip())
            self._idx += 1
        return " ".join(parts)

    def _parse_plain_scalar(self, rest: str, line_no: int) -> str:
        if (
            rest[0] in _YAML_PLAIN_INVALID_STARTS
            or rest.startswith(("- ", "-\t", "? ", "?\t", ": ", ":\t"))
            or rest in {"-", "?", ":"}
        ):
            self.errors.append(
                f"Invalid unquoted YAML indicator in plain scalar on line {line_no}"
            )
        self._validate_plain_segment(rest, line_no)
        self._idx += 1
        return self._consume_plain_continuations([rest.strip()])


def _resolve_relative_markdown_link(entry: str, target_path: str) -> str | None:
    """Resolve a relative markdown link against entry's directory inside ZIP.

    Returns:
        Normalized POSIX archive path, or None if invalid/escaping root.

    """
    if target_path.startswith("/") or "\\" in target_path:
        return None
    resolved_parts = list(PurePosixPath(entry).parent.parts)
    for part in PurePosixPath(target_path).parts:
        if part in {"", "."}:
            continue
        if part == "..":
            if not resolved_parts:
                return None
            resolved_parts.pop()
        else:
            resolved_parts.append(part)
    if not resolved_parts:
        return None
    return "/".join(resolved_parts)


def _validate_markdown_links(
    entry: str, raw_bytes: bytes, entry_set: set[str]
) -> list[str]:
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [f"Invalid UTF-8 in markdown entry '{entry}': {exc}"]

    if not text.strip():
        return [f"Markdown entry '{entry}' must not be empty"]

    errors: list[str] = []
    for match in _MARKDOWN_LINK_RE.finditer(text):
        _, _, target_with_paren = match.group(0).partition("](")
        raw_target = target_with_paren[:-1].strip()
        if (
            not raw_target
            or raw_target.startswith("#")
            or raw_target.lower().startswith(_IGNORED_LINK_SCHEMES)
        ):
            continue
        target_path, _, _ = raw_target.partition("#")
        target_path = target_path.strip()
        if not target_path:
            continue
        resolved = _resolve_relative_markdown_link(entry, target_path)
        if resolved is None:
            errors.append(
                f"Markdown link '{raw_target}' in '{entry}' escapes archive root"
            )
            continue
        if resolved not in entry_set:
            errors.append(
                f"Broken markdown link '{raw_target}' in '{entry}': "
                f"target '{resolved}' not in archive"
            )
    return errors


def _validate_skill_markdown(raw_bytes: bytes, entry_set: set[str]) -> list[str]:
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [f"Invalid {_SKILL_ENTRY} encoding: {exc}"]

    lines = text.splitlines()
    if not lines or lines[0].rstrip(" \t") != "---":
        return [f"{_SKILL_ENTRY} must open YAML frontmatter on line 1 with '---'"]

    close_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].rstrip(" \t") in _YAML_FRONTMATTER_CLOSERS:
            close_idx = idx
            break

    if close_idx is None:
        return [f"{_SKILL_ENTRY} has unclosed YAML frontmatter (missing '---')"]

    errors: list[str] = []
    fm_lines = lines[1:close_idx]
    parser = _YamlFrontmatterParser(fm_lines)
    parser.parse()
    errors.extend(parser.errors)

    if not parser.mappings and not parser.flow_keys and not parser.errors:
        errors.append(f"{_SKILL_ENTRY} YAML frontmatter must not be empty")

    if "name" in parser.flow_keys or parser.mappings.get("name") != "reword-assistant":
        errors.append(
            f"{_SKILL_ENTRY} YAML frontmatter 'name' must equal 'reword-assistant'"
        )

    description = parser.mappings.get("description")
    if (
        "description" in parser.flow_keys
        or not isinstance(description, str)
        or not description.strip()
    ):
        errors.append(
            f"{_SKILL_ENTRY} YAML frontmatter 'description' must be a non-empty string"
        )

    body = "\n".join(lines[close_idx + 1 :])
    if not body.strip():
        errors.append(
            f"{_SKILL_ENTRY} markdown body after frontmatter must not be empty"
        )

    errors.extend(_validate_markdown_links(_SKILL_ENTRY, raw_bytes, entry_set))
    return errors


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

    if _CODEX_MANIFEST_ENTRY in entry_set:
        errors.extend(
            _validate_codex_manifest(zf.read(_CODEX_MANIFEST_ENTRY), entry_set)
        )
    if "plugin/plugin.json" in entry_set:
        errors.extend(_validate_manifest(zf.read("plugin/plugin.json"), entry_set))
    if "plugin/schema/sheets_schema.json" in entry_set:
        errors.extend(
            _validate_sheets_schema(zf.read("plugin/schema/sheets_schema.json"))
        )
    if "plugin/examples/synthetic-pilot.csv" in entry_set:
        errors.extend(
            _validate_pilot_csv(zf.read("plugin/examples/synthetic-pilot.csv"))
        )
    if _SKILL_ENTRY in entry_set:
        errors.extend(_validate_skill_markdown(zf.read(_SKILL_ENTRY), entry_set))
    if _INSTRUCTIONS_ENTRY in entry_set:
        errors.extend(
            _validate_markdown_links(
                _INSTRUCTIONS_ENTRY, zf.read(_INSTRUCTIONS_ENTRY), entry_set
            )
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
