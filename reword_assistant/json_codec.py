import re
from typing import Self

_HEX_DIGITS = 4
_CONTROL_CHAR_LIMIT = 0x20
_SURROGATE_HIGH_START = 0xD800
_SURROGATE_HIGH_END = 0xDBFF
_SURROGATE_LOW_START = 0xDC00
_SURROGATE_LOW_END = 0xDFFF

type JsonValue = (
    dict[str, JsonValue] | list[JsonValue] | str | int | float | bool | None
)


class JsonSyntaxError(ValueError):
    """Error raised on malformed JSON input or unexpected JSON value type."""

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
            raise JsonSyntaxError.at(self._pos, "trailing content")
        return value

    def _skip_ws(self) -> None:
        while self._pos < self._length and self._text[self._pos] in " \t\r\n":
            self._pos += 1

    def _peek(self) -> str:
        if self._pos >= self._length:
            raise JsonSyntaxError.at(self._pos, "unexpected end of input")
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
        raise JsonSyntaxError.at(self._pos, f"unexpected character {ch!r}")

    def _parse_literal(self) -> bool | None:
        for literal, value in (("true", True), ("false", False), ("null", None)):
            if self._text.startswith(literal, self._pos):
                self._pos += len(literal)
                return value
        raise JsonSyntaxError.at(self._pos, "invalid literal")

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
                raise JsonSyntaxError.at(self._pos, "expected string key")
            key = self._parse_string()
            self._skip_ws()
            if self._peek() != ":":
                raise JsonSyntaxError.at(self._pos, "expected ':'")
            self._pos += 1
            self._skip_ws()
            result[key] = self._parse_value()
            self._skip_ws()
            sep = self._peek()
            self._pos += 1
            if sep == "}":
                return result
            if sep != ",":
                raise JsonSyntaxError.at(self._pos - 1, "expected ',' or '}'")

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
                raise JsonSyntaxError.at(self._pos - 1, "expected ',' or ']'")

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
                raise JsonSyntaxError.at(self._pos - 1, "unescaped control char")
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
                raise JsonSyntaxError.at(self._pos - 1, f"bad escape \\{esc}")
        raise JsonSyntaxError.at(self._pos, "unterminated string")

    def _parse_unicode_escape(self) -> str:
        code = self._read_hex4()
        if _SURROGATE_HIGH_START <= code <= _SURROGATE_HIGH_END:
            if not self._text.startswith("\\u", self._pos):
                raise JsonSyntaxError.at(self._pos, "missing low surrogate")
            self._pos += 2
            low = self._read_hex4()
            if not (_SURROGATE_LOW_START <= low <= _SURROGATE_LOW_END):
                raise JsonSyntaxError.at(self._pos - _HEX_DIGITS, "bad low surrogate")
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
            raise JsonSyntaxError.at(self._pos, "truncated unicode escape")
        chunk = self._text[self._pos : end]
        self._pos = end
        try:
            return int(chunk, 16)
        except ValueError as exc:
            raise JsonSyntaxError.at(self._pos - _HEX_DIGITS, "bad hex") from exc

    def _parse_number(self) -> int | float:
        match = re.match(
            r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", self._text[self._pos :]
        )
        if match is None:
            raise JsonSyntaxError.at(self._pos, "invalid number")
        token = match.group(0)
        self._pos += len(token)
        if "." in token or "e" in token or "E" in token:
            return float(token)
        return int(token)


def parse_json(text: str) -> JsonValue:
    """Parse strict RFC 8259 JSON text into a statically typed JsonValue.

    Returns:
        Parsed JSON value tree.

    """
    return _JsonParser(text).parse()


def expect_object(
    value: JsonValue, *, context: str = "JSON value"
) -> dict[str, JsonValue]:
    """Validate and narrow a JsonValue to a JSON object dictionary.

    Returns:
        Narrowed string-keyed dictionary.

    Raises:
        JsonSyntaxError: If value is not a dictionary.

    """
    if not isinstance(value, dict):
        msg = f"{context} must be a JSON object"
        raise JsonSyntaxError(msg)
    return value


def expect_array(value: JsonValue, *, context: str = "JSON value") -> list[JsonValue]:
    """Validate and narrow a JsonValue to a JSON array list.

    Returns:
        Narrowed list of JsonValue items.

    Raises:
        JsonSyntaxError: If value is not a list.

    """
    if not isinstance(value, list):
        msg = f"{context} must be a JSON array"
        raise JsonSyntaxError(msg)
    return value


def expect_str(value: JsonValue, *, context: str = "JSON value") -> str:
    """Validate and narrow a JsonValue to a string.

    Returns:
        Narrowed string value.

    Raises:
        JsonSyntaxError: If value is not a string.

    """
    if not isinstance(value, str):
        msg = f"{context} must be a JSON string"
        raise JsonSyntaxError(msg)
    return value


def expect_int(value: JsonValue, *, context: str = "JSON value") -> int:
    """Validate and narrow a JsonValue to an integer, rejecting booleans.

    Returns:
        Narrowed integer value.

    Raises:
        JsonSyntaxError: If value is a boolean or not an integer.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{context} must be a JSON integer"
        raise JsonSyntaxError(msg)
    return value


__all__ = [
    "JsonSyntaxError",
    "JsonValue",
    "expect_array",
    "expect_int",
    "expect_object",
    "expect_str",
    "parse_json",
]
