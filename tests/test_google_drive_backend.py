import hashlib
import io
import threading
import urllib.parse
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from http import HTTPStatus
from json import dumps as json_dumps
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

from reword_assistant.assistant import ReWordAssistant
from reword_assistant.cli import run_cli
from reword_assistant.csv_codec import parse_cards
from reword_assistant.google_drive import (
    GoogleDriveSheetsBackend,
    HttpRequest,
    HttpResponse,
    UrllibHttpTransport,
)
from reword_assistant.json_codec import (
    JsonValue,
    expect_array,
    expect_object,
    expect_str,
    parse_json,
)
from reword_assistant.linguistics import CardDraftRequest
from reword_assistant.models import (
    CardLinguistics,
    CardMetadata,
    CardPayload,
    CardQueueState,
    CardVersion,
    CefrLevel,
    Confidence,
    CsvSyncState,
    DailyGoalRecord,
    DriveResourceKind,
    EncounterContext,
    ExportItem,
    ExportItemStatus,
    ExportRecord,
    HistoryAction,
    HistoryEntry,
    IgnoredSense,
    PartOfSpeech,
    Priority,
    QueueCard,
    ReviewDecisionStatus,
    ReviewFinding,
    ReWordCard,
    Severity,
    SnapshotRecord,
    SpeechObservation,
    StudyEvent,
)
from reword_assistant.storage import (
    SHEET_NAMES,
    AmbiguousWorkspaceError,
    CsvWriteError,
    DatabaseRecoveryRequiredError,
    DestructiveConfirmationRequiredError,
    DriveBackend,
    DriveUnavailableError,
    InMemoryDriveBackend,
    OptimisticLockError,
    ResourceIntegrityError,
    WorkspaceError,
    WorkspaceState,
)

_NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
_OWNER = "user@example.com"
_EXPECTED_CONCURRENT_CARDS = 2
_EXPECTED_CONCURRENT_REVISION = 2
_EXPECTED_VERSION_HISTORY_COUNT = 3
_EXPECTED_RESTORED_REVISION = 3
_EXPECTED_POST_RESTORE_HISTORY_COUNT = 4
_EXPECTED_LEGACY_MIGRATED_CARDS = 3
_EXPECTED_LEGACY_FINAL_CARDS = 4
_EXPECTED_LEGACY_FINAL_REVISION = 4
_SETTINGS_LOG_START_COL = 4
_SETTINGS_PENDING_START_COL = 11
_SETTINGS_PENDING_END_COL = 14
_COMMIT_LOG_COL_COUNT = 6
_COMMIT_LOG_MIN_ROW_LEN = 10
_COMMIT_LOG_PAYLOAD_COL = 9
_EXPECTED_CSV_FIELD_COUNT = 7
_FOLDER_MIME = "application/vnd.google-apps.folder"
_SPREADSHEET_MIME = "application/vnd.google-apps.spreadsheet"
_CSV_MIME = "text/csv"


@dataclass
class _FakeDriveFile:
    file_id: str
    name: str
    mime_type: str
    owner: str
    parents: list[str] = field(default_factory=list)
    trashed: bool = False
    content: bytes = b""
    sheets: dict[str, list[list[str]]] = field(default_factory=dict)

    def to_meta_dict(self) -> dict[str, object]:
        return {
            "id": self.file_id,
            "name": self.name,
            "mimeType": self.mime_type,
            "owners": [{"emailAddress": self.owner}],
            "parents": list(self.parents),
            "trashed": self.trashed,
        }


def _json_resp(status: int, payload: object) -> HttpResponse:
    body = json_dumps(payload, ensure_ascii=False).encode("utf-8")
    return HttpResponse(
        status_code=status,
        headers={"Content-Type": "application/json; charset=utf-8"},
        body=body,
    )


def _parse_multipart_related(
    content_type: str, body: bytes
) -> tuple[dict[str, JsonValue], bytes]:
    boundary = ""
    for part in content_type.split(";"):
        stripped = part.strip()
        if stripped.startswith("boundary="):
            boundary = stripped.removeprefix("boundary=").strip('"')
    delimiter = f"--{boundary}".encode()
    sections = [
        sec for sec in body.split(delimiter) if sec and not sec.startswith(b"--")
    ]
    meta_section = sections[0].split(b"\r\n\r\n", 1)[1].rstrip(b"\r\n")
    media_section = sections[1].split(b"\r\n\r\n", 1)[1].rstrip(b"\r\n")
    meta_obj = expect_object(
        parse_json(meta_section.decode("utf-8")), context="multipart_meta"
    )
    return meta_obj, media_section


def _parse_col_index(col_letters: str) -> int:
    index = 0
    for ch in col_letters:
        index = index * 26 + (ord(ch.upper()) - ord("A") + 1)
    return index - 1


def _split_col_row(token: str) -> tuple[str, int | None]:
    letters = "".join(ch for ch in token if ch.isalpha())
    digits = "".join(ch for ch in token if ch.isdigit())
    return letters, (int(digits) - 1 if digits else None)


def _parse_a1_range(range_str: str) -> tuple[str, int, int, int | None]:
    if "!" in range_str:
        sheet_name, coords = range_str.split("!", 1)
    else:
        sheet_name, coords = range_str, "A1"
    if ":" in coords:
        start_tok, end_tok = coords.split(":", 1)
        start_letters, start_row = _split_col_row(start_tok)
        end_letters, _ = _split_col_row(end_tok)
        return (
            sheet_name,
            start_row or 0,
            _parse_col_index(start_letters),
            _parse_col_index(end_letters),
        )
    start_letters, start_row = _split_col_row(coords)
    return (sheet_name, start_row or 0, _parse_col_index(start_letters), None)


class FakeGoogleTransport:
    """Thread-safe in-process fake Google Drive v3 + Sheets v4 HTTP server."""

    def __init__(self, *, owner: str = _OWNER) -> None:
        self.owner = owner
        self._lock = threading.RLock()
        self.files: dict[str, _FakeDriveFile] = {}
        self.requests: list[HttpRequest] = []
        self.raise_os_error = False
        self.raise_os_error_on_append = False
        self.raise_os_error_on_batch_update = False
        self.force_status_code: int | None = None
        self.corrupt_next_csv_download = False
        self.before_append_hook: Callable[[HttpRequest], None] | None = None
        self.before_batch_update_hook: Callable[[HttpRequest], None] | None = None
        self.before_read_commit_log_hook: Callable[[HttpRequest], None] | None = None
        self.after_request_hook: Callable[[HttpRequest, HttpResponse], None] | None = (
            None
        )
        self._seq = 0

    def next_id(self, prefix: str) -> str:
        with self._lock:
            self._seq += 1
            return f"{prefix}-{self._seq}"

    def add_folder(
        self, name: str, *, parents: list[str] | None = None, owner: str | None = None
    ) -> _FakeDriveFile:
        with self._lock:
            fid = self.next_id("folder")
            rec = _FakeDriveFile(
                file_id=fid,
                name=name,
                mime_type=_FOLDER_MIME,
                owner=owner or self.owner,
                parents=list(parents) if parents is not None else ["root"],
            )
            self.files[fid] = rec
            return rec

    def _run_transport_hooks(
        self, request: HttpRequest, parsed: urllib.parse.SplitResult
    ) -> None:
        if parsed.netloc != "sheets.googleapis.com":
            return
        if request.method == "POST":
            if parsed.path.endswith(":append") and self.before_append_hook is not None:
                self.before_append_hook(request)
            elif (
                parsed.path.endswith("/values:batchUpdate")
                and self.before_batch_update_hook is not None
            ):
                self.before_batch_update_hook(request)
        elif (
            request.method == "GET"
            and self.before_read_commit_log_hook is not None
            and urllib.parse.unquote(parsed.path).endswith("/values/Settings!E:J")
        ):
            self.before_read_commit_log_hook(request)

    def send(self, request: HttpRequest) -> HttpResponse:
        parsed = urllib.parse.urlsplit(request.url)
        self._run_transport_hooks(request, parsed)

        with self._lock:
            self.requests.append(request)
            if self.raise_os_error:
                msg = "Simulated network outage"
                raise OSError(msg)
            if self.force_status_code is not None:
                return _json_resp(
                    self.force_status_code, {"error": {"code": self.force_status_code}}
                )

            query = urllib.parse.parse_qs(parsed.query)
            if parsed.netloc == "www.googleapis.com":
                response = self._route_drive(request, parsed.path, query)
            elif parsed.netloc == "sheets.googleapis.com":
                response = self._route_sheets(request, parsed.path)
            else:
                response = _json_resp(HTTPStatus.NOT_FOUND, {"error": "unknown host"})
        if self.after_request_hook is not None:
            self.after_request_hook(request, response)
        return response

    def _route_drive(
        self, request: HttpRequest, path: str, query: dict[str, list[str]]
    ) -> HttpResponse:
        if path.startswith("/upload/drive/v3/files"):
            return self._handle_drive_upload(request, path)
        if path == "/drive/v3/files":
            return self._handle_drive_collection(request, query)
        if path.startswith("/drive/v3/files/"):
            file_id = path.removeprefix("/drive/v3/files/")
            return self._handle_drive_file(request, file_id, query)
        return _json_resp(HTTPStatus.NOT_FOUND, {"error": "unknown drive path"})

    def _handle_drive_upload(self, request: HttpRequest, path: str) -> HttpResponse:
        if path == "/upload/drive/v3/files" and request.method == "POST":
            meta_obj, media_bytes = _parse_multipart_related(
                request.headers.get("Content-Type", ""), request.body
            )
            parents = [
                expect_str(p, context="parent")
                for p in expect_array(meta_obj.get("parents", []), context="parents")
            ]
            rec = _FakeDriveFile(
                file_id=self.next_id("file"),
                name=expect_str(meta_obj["name"], context="name"),
                mime_type=expect_str(meta_obj["mimeType"], context="mimeType"),
                owner=self.owner,
                parents=parents,
                content=media_bytes,
            )
            self.files[rec.file_id] = rec
            return _json_resp(HTTPStatus.OK, rec.to_meta_dict())

        if path.startswith("/upload/drive/v3/files/") and request.method == "PATCH":
            file_id = path.removeprefix("/upload/drive/v3/files/")
            target = self.files.get(file_id)
            if target is None:
                return _json_resp(HTTPStatus.NOT_FOUND, {"error": "not found"})
            target.content = request.body
            return _json_resp(HTTPStatus.OK, target.to_meta_dict())
        return _json_resp(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method"})

    def _handle_drive_collection(
        self, request: HttpRequest, query: dict[str, list[str]]
    ) -> HttpResponse:
        if request.method == "GET":
            q_str = query.get("q", [""])[0]
            matched = [
                f.to_meta_dict()
                for f in self.files.values()
                if self._matches_query(f, q_str)
            ]
            return _json_resp(HTTPStatus.OK, {"files": matched})
        if request.method == "POST":
            payload = expect_object(
                parse_json(request.body.decode("utf-8")), context="create"
            )
            mime_type = expect_str(payload["mimeType"], context="mimeType")
            parents_raw = payload.get("parents")
            parents = (
                [
                    expect_str(p, context="parent")
                    for p in expect_array(parents_raw, context="parents")
                ]
                if parents_raw is not None
                else ["root"]
            )
            sheets: dict[str, list[list[str]]] = (
                {"Sheet1": []} if mime_type == _SPREADSHEET_MIME else {}
            )
            rec = _FakeDriveFile(
                file_id=self.next_id("file"),
                name=expect_str(payload["name"], context="name"),
                mime_type=mime_type,
                owner=self.owner,
                parents=parents,
                sheets=sheets,
            )
            self.files[rec.file_id] = rec
            return _json_resp(HTTPStatus.OK, rec.to_meta_dict())
        return _json_resp(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method"})

    def _handle_drive_file(
        self, request: HttpRequest, file_id: str, query: dict[str, list[str]]
    ) -> HttpResponse:
        rec = self.files.get(file_id)
        if rec is None:
            return _json_resp(HTTPStatus.NOT_FOUND, {"error": "not found"})
        if request.method == "GET" and query.get("alt", [""])[0] == "media":
            if self.corrupt_next_csv_download and rec.mime_type == _CSV_MIME:
                self.corrupt_next_csv_download = False
                return HttpResponse(status_code=HTTPStatus.OK, body=b"corrupted;")
            return HttpResponse(status_code=HTTPStatus.OK, body=rec.content)
        if request.method == "GET":
            return _json_resp(HTTPStatus.OK, rec.to_meta_dict())
        if request.method == "PATCH":
            payload = expect_object(
                parse_json(request.body.decode("utf-8")), context="patch"
            )
            if "trashed" in payload:
                trashed_val = payload["trashed"]
                assert isinstance(trashed_val, bool)
                rec.trashed = trashed_val
            if "name" in payload:
                rec.name = expect_str(payload["name"], context="name")
            return _json_resp(HTTPStatus.OK, rec.to_meta_dict())
        return _json_resp(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method"})

    @staticmethod
    def _matches_query(rec: _FakeDriveFile, q_str: str) -> bool:
        if "trashed = false" in q_str and rec.trashed:
            return False
        if "'root' in parents" in q_str and "root" not in rec.parents:
            return False
        if "in parents" in q_str and "'root' in parents" not in q_str:
            parent_id = q_str.split("'")[1]
            if parent_id not in rec.parents:
                return False
        if "name = '" in q_str:
            name = q_str.split("name = '", 1)[1].split("'", 1)[0]
            if rec.name != name:
                return False
        if "mimeType = '" in q_str:
            mime = q_str.split("mimeType = '", 1)[1].split("'", 1)[0]
            if rec.mime_type != mime:
                return False
        return True

    def _route_sheets(self, request: HttpRequest, path: str) -> HttpResponse:
        prefix = "/v4/spreadsheets/"
        if not path.startswith(prefix):
            return _json_resp(HTTPStatus.NOT_FOUND, {"error": "bad sheets path"})
        rest = path.removeprefix(prefix)
        if ":" in rest and "/" not in rest:
            spreadsheet_id, action = rest.split(":", 1)
            return self._handle_sheets_action(request, spreadsheet_id, action)
        if "/" in rest:
            spreadsheet_id, sub = rest.split("/", 1)
            return self._handle_sheets_values(request, spreadsheet_id, sub)
        rec = self.files.get(rest)
        if rec is None or rec.trashed:
            return _json_resp(HTTPStatus.NOT_FOUND, {"error": "not found"})
        sheets_meta = [
            {"properties": {"sheetId": idx, "title": title}}
            for idx, title in enumerate(rec.sheets)
        ]
        return _json_resp(
            HTTPStatus.OK,
            {
                "spreadsheetId": rec.file_id,
                "properties": {"title": rec.name},
                "sheets": sheets_meta,
            },
        )

    def _handle_sheets_action(
        self, request: HttpRequest, spreadsheet_id: str, action: str
    ) -> HttpResponse:
        rec = self.files.get(spreadsheet_id)
        if rec is None or rec.trashed:
            return _json_resp(HTTPStatus.NOT_FOUND, {"error": "not found"})
        if action != "batchUpdate":
            return _json_resp(HTTPStatus.BAD_REQUEST, {"error": "unsupported action"})
        payload = expect_object(
            parse_json(request.body.decode("utf-8")), context="batchUpdate"
        )
        for req_val in expect_array(payload.get("requests", []), context="requests"):
            req_obj = expect_object(req_val, context="req")
            if "addSheet" in req_obj:
                add_obj = expect_object(req_obj["addSheet"], context="addSheet")
                props = expect_object(add_obj["properties"], context="properties")
                title = expect_str(props["title"], context="title")
                rec.sheets.setdefault(title, [])
        return _json_resp(HTTPStatus.OK, {"spreadsheetId": rec.file_id})

    def _handle_sheets_values(
        self, request: HttpRequest, spreadsheet_id: str, sub: str
    ) -> HttpResponse:
        rec = self.files.get(spreadsheet_id)
        if rec is None or rec.trashed:
            return _json_resp(HTTPStatus.NOT_FOUND, {"error": "not found"})
        if sub == "values:batchClear" and request.method == "POST":
            return self._handle_values_batch_clear(request, rec)
        if sub == "values:batchUpdate" and request.method == "POST":
            return self._handle_values_batch_update(request, rec)
        if (
            sub.startswith("values/")
            and sub.endswith(":append")
            and request.method == "POST"
        ):
            range_str = urllib.parse.unquote(
                sub.removeprefix("values/").removesuffix(":append")
            )
            return self._handle_values_append(request, rec, range_str)
        if sub.startswith("values/") and request.method == "GET":
            range_str = urllib.parse.unquote(sub.removeprefix("values/"))
            return self._handle_values_get(rec, range_str)
        return _json_resp(HTTPStatus.NOT_FOUND, {"error": "unknown values path"})

    @staticmethod
    def _handle_values_get(rec: _FakeDriveFile, range_str: str) -> HttpResponse:
        sheet_name, start_row, start_col, end_col = _parse_a1_range(range_str)
        rows = rec.sheets.get(sheet_name, [])
        sliced: list[list[str]] = []
        for row in rows[start_row:]:
            end_idx = end_col + 1 if end_col is not None else len(row)
            sub_row = list(row[start_col:end_idx]) if start_col < len(row) else []
            while sub_row and not sub_row[-1]:
                sub_row.pop()
            sliced.append(sub_row)
        while sliced and not sliced[-1]:
            sliced.pop()
        return _json_resp(HTTPStatus.OK, {"range": range_str, "values": sliced})

    def _handle_values_append(
        self, request: HttpRequest, rec: _FakeDriveFile, range_str: str
    ) -> HttpResponse:
        if self.raise_os_error_on_append:
            msg = "Simulated network failure during values:append"
            raise OSError(msg)
        sheet_name, _, start_col, end_col = _parse_a1_range(range_str)
        payload = expect_object(
            parse_json(request.body.decode("utf-8")), context="append"
        )
        incoming_rows = [
            [expect_str(cell, context="cell") for cell in expect_array(r)]
            for r in expect_array(payload.get("values", []), context="values")
        ]
        sheet_grid = rec.sheets.setdefault(sheet_name, [])
        last_non_empty = -1
        for idx, existing_row in enumerate(sheet_grid):
            end_idx = end_col + 1 if end_col is not None else len(existing_row)
            if any(existing_row[start_col:end_idx]):
                last_non_empty = idx
        write_idx = last_non_empty + 1
        for new_row in incoming_rows:
            while len(sheet_grid) <= write_idx:
                sheet_grid.append([])
            target_row = sheet_grid[write_idx]
            needed = start_col + len(new_row)
            if len(target_row) < needed:
                target_row.extend([""] * (needed - len(target_row)))
            target_row[start_col : start_col + len(new_row)] = new_row
            write_idx += 1
        return _json_resp(
            HTTPStatus.OK,
            {
                "spreadsheetId": rec.file_id,
                "updates": {"updatedRows": len(incoming_rows)},
            },
        )

    @staticmethod
    def _handle_values_batch_clear(
        request: HttpRequest, rec: _FakeDriveFile
    ) -> HttpResponse:
        payload = expect_object(
            parse_json(request.body.decode("utf-8")), context="batchClear"
        )
        for rng in expect_array(payload.get("ranges", []), context="ranges"):
            sheet_name = expect_str(rng, context="range").split("!", 1)[0]
            rec.sheets[sheet_name] = []
        return _json_resp(HTTPStatus.OK, {"spreadsheetId": rec.file_id})

    def _handle_values_batch_update(
        self, request: HttpRequest, rec: _FakeDriveFile
    ) -> HttpResponse:
        if self.raise_os_error_on_batch_update:
            msg = "Simulated network failure during values:batchUpdate"
            raise OSError(msg)

        payload = expect_object(
            parse_json(request.body.decode("utf-8")), context="batchUpdate"
        )
        pending_updates: list[tuple[str, int, int, int | None, list[list[str]]]] = []
        for item in expect_array(payload.get("data", []), context="data"):
            item_obj = expect_object(item, context="value_range")
            sheet_name, start_row, start_col, end_col = _parse_a1_range(
                expect_str(item_obj["range"], context="range")
            )
            rows = [
                [expect_str(cell, context="cell") for cell in expect_array(r)]
                for r in expect_array(item_obj["values"], context="values")
            ]
            pending_updates.append((sheet_name, start_row, start_col, end_col, rows))

        for sheet_name, start_row, start_col, end_col, rows in pending_updates:
            sheet_grid = rec.sheets.setdefault(sheet_name, [])
            for offset, new_row in enumerate(rows):
                target_idx = start_row + offset
                while len(sheet_grid) <= target_idx:
                    sheet_grid.append([])
                target_row = sheet_grid[target_idx]
                write_width = (
                    min(len(new_row), end_col - start_col + 1)
                    if end_col is not None
                    else len(new_row)
                )
                needed = start_col + write_width
                if len(target_row) < needed:
                    target_row.extend([""] * (needed - len(target_row)))
                target_row[start_col : start_col + write_width] = new_row[:write_width]
        return _json_resp(HTTPStatus.OK, {"spreadsheetId": rec.file_id})


def _make_payload(study_form: str, translation_ru: str) -> CardPayload:
    return CardPayload(
        study_form=study_form,
        ipa="[\u02c8s\u026an\u03b8\u026at\u026ak]",
        translation_ru=translation_ru,
        example1_en=f"We use {study_form} in practice.",
        example1_ru="Мы применяем это на практике.",
        example2_en=f"Remember {study_form} for tomorrow's meeting.",
        example2_ru="Запомни это выражение к завтрашней встрече.",
    )


def _make_rich_card() -> QueueCard:
    payload_v1 = _make_payload("to follow up on", "уточнить")
    payload_v2 = _make_payload("to follow up on", "уточнить статус позже")
    ling = CardLinguistics(
        priority=Priority.P1,
        cefr=CefrLevel.B1,
        part_of_speech=PartOfSpeech.PHRASAL_VERB,
        sense_key="check_status",
        sense_gloss="уточнить статус",
        frequency_note="common in workplace meetings",
        explanation="To check progress after an earlier discussion.",
        grammar_rule="Separable only when object is omitted? Keep object after on.",
        synonyms=("to check in on",),
        antonyms=("to drop",),
        common_mistakes=("to follow up about",),
        british_variant="to chase up",
    )
    meta_v1 = CardMetadata(
        linguistics=ling,
        context=EncounterContext(
            topic="planning", phrase="Let's follow up on this.", chat_id="chat-1"
        ),
        alternative_examples=(
            ("Can you follow up on that?", "Уточни это, пожалуйста."),
        ),
    )
    v1 = CardVersion(
        version_id="c-1-v1",
        version_number=1,
        payload=payload_v1,
        metadata=meta_v1,
        created_at=_NOW,
        operation_id="op-1",
    )
    v2 = CardVersion(
        version_id="c-1-v2",
        version_number=2,
        payload=payload_v2,
        metadata=meta_v1,
        created_at=_NOW + timedelta(minutes=5),
        operation_id="op-2",
    )
    return QueueCard(
        card_id="c-1",
        unit_key="to follow up on|phrasal_verb|check_status",
        state=CardQueueState.QUEUED,
        current_version=v2,
        versions=(v1, v2),
        request_count=2,
        created_at=_NOW,
        updated_at=_NOW + timedelta(minutes=5),
        extra_contexts=(
            EncounterContext(
                topic="release sync",
                phrase="We'll follow up on the ticket.",
                chat_id="chat-secret-2",
            ),
        ),
    )


def test_google_drive_backend_conforms_to_protocol() -> None:
    transport = FakeGoogleTransport()
    backend: DriveBackend = GoogleDriveSheetsBackend(transport)
    assert isinstance(backend.faults.drive_unavailable, bool)


def test_setup_creates_all_resources_and_repeat_setup_reuses_ids_across_sessions() -> (
    None
):
    transport = FakeGoogleTransport()
    backend1 = GoogleDriveSheetsBackend(transport)
    first = backend1.setup_workspace(owner=_OWNER, now=_NOW)

    assert set(first.created_resources) == {
        "ReWord",
        "backup",
        "archive",
        "ReWord Database",
        "ReWord.csv",
    }
    assert first.existing_resources == ()
    assert first.csv_verified is True
    assert first.needs_snapshot_prompt is True
    assert first.settings.csv_link == (
        f"https://drive.google.com/uc?export=download&id={first.settings.csv_file_id}"
    )

    db_file = transport.files[first.settings.database_id]
    assert set(SHEET_NAMES).issubset(set(db_file.sheets))

    backend2 = GoogleDriveSheetsBackend(transport)
    second = backend2.setup_workspace(owner=_OWNER, now=_NOW + timedelta(hours=1))
    assert second.created_resources == ()
    assert set(second.existing_resources) == {
        "ReWord",
        "backup",
        "archive",
        "ReWord Database",
        "ReWord.csv",
    }
    assert second.settings.folder_id == first.settings.folder_id
    assert second.settings.database_id == first.settings.database_id
    assert second.settings.csv_file_id == first.settings.csv_file_id
    assert second.settings.csv_link == first.settings.csv_link


def test_ambiguous_root_folders_raise_and_preferred_resolves() -> None:
    transport = FakeGoogleTransport()
    transport.add_folder("ReWord")
    folder_b = transport.add_folder("ReWord")
    backend = GoogleDriveSheetsBackend(transport)

    with pytest.raises(AmbiguousWorkspaceError):
        backend.setup_workspace(owner=_OWNER, now=_NOW)

    resolved = backend.setup_workspace(
        owner=_OWNER, now=_NOW, preferred_folder_id=folder_b.file_id
    )
    assert resolved.settings.folder_id == folder_b.file_id


def _build_rich_state(base: WorkspaceState) -> WorkspaceState:
    card = _make_rich_card()
    vocab_card = ReWordCard(
        reword_id="rw-10",
        payload=_make_payload("to look up", "искать в словаре"),
        categories=frozenset({"GPT", "Work"}),
        is_custom=True,
        is_gpt=True,
        has_history=True,
        event_count=4,
        last_event_at=_NOW,
        raw_flags=(("stage", "2"),),
    )
    export_rec = ExportRecord(
        export_id="exp-1",
        created_at=_NOW,
        items=(
            ExportItem(
                card_id="c-1",
                version_id="c-1-v1",
                version_number=1,
                study_form="to follow up on",
                translation_ru="уточнить",
                payload=card.versions[0].payload,
            ),
            ExportItem(
                card_id="c-1",
                version_id="c-1-v2",
                version_number=2,
                study_form="to follow up on",
                translation_ru="уточнить статус позже",
                payload=card.current_version.payload,
            ),
        ),
        confirmed_version_ids=frozenset({"c-1-v1"}),
        csv_sha256="abc123",
        is_emergency=False,
        item_statuses=(
            ("c-1-v1", ExportItemStatus.CONFIRMED),
            ("c-1-v2", ExportItemStatus.PENDING),
        ),
    )
    history = HistoryEntry(
        operation_id="op-2",
        action=HistoryAction.EDIT,
        timestamp=_NOW,
        chat_id="chatgpt-ios",
        summary="Edited translation",
        card_id="c-1",
        version_id="c-1-v2",
        previous_version_id="c-1-v1",
        previous_state=CardQueueState.QUEUED,
    )
    finding = ReviewFinding(
        finding_id="rf-1",
        card_ref="rw-10",
        card_version_ref="v1",
        field_name="translation_ru",
        original_text="старый",
        suggested_text="точный",
        reason="Уточнение смысла",
        severity=Severity.HIGH,
        confidence=Confidence.HIGH,
        study_priority=Priority.P2,
        category="GPT",
        decision=ReviewDecisionStatus.APPROVED,
        manual_edit_text="точный",
        created_at=_NOW,
    )
    observation = SpeechObservation(
        observation_id="obs-1",
        topic="standup",
        difficulty_summary="Conditionals",
        user_pattern="If I would know",
        natural_us_variant="If I knew",
        recorded_at=_NOW,
        source_chat_id="chatgpt-ios",
    )
    ignored = IgnoredSense(
        unit_key="gaudy|adjective|showy",
        expression="gaudy",
        sense_key="showy",
        reason="Rare",
        created_at=_NOW,
    )
    snapshot = SnapshotRecord(
        snapshot_id="snap-1",
        file_id="backup-1",
        filename="backup.sqlite",
        captured_at=_NOW - timedelta(days=5),
        sha256="snapsha",
        cards=(vocab_card,),
        events=(
            StudyEvent(
                event_id="ev-1",
                reword_id="rw-10",
                occurred_at=_NOW - timedelta(days=1),
                raw_outcome="ok",
            ),
        ),
        daily_goals=(DailyGoalRecord(goal_date=date(2026, 12, 20), target_count=10),),
        chronology_known=True,
        verified_flag_semantics=frozenset({"event_count"}),
    )
    return replace(
        base,
        settings=replace(base.settings, active_snapshot_id="snap-1"),
        cards=(card,),
        vocabulary=(vocab_card,),
        exports=(export_rec,),
        history=(history,),
        review_findings=(finding,),
        speech_observations=(observation,),
        ignored=(ignored,),
        snapshots=(snapshot,),
    )


def test_commit_and_load_state_round_trip_losslessly_across_all_models() -> None:
    transport = FakeGoogleTransport()
    backend1 = GoogleDriveSheetsBackend(transport)
    setup = backend1.setup_workspace(owner=_OWNER, now=_NOW)

    rich_state = _build_rich_state(backend1.load_state())
    committed = backend1.commit_state(rich_state)
    assert committed.revision == 1

    db_sheets = transport.files[setup.settings.database_id].sheets
    for row in db_sheets["Cards"][1:]:
        joined = "|".join(row)
        assert "chat_id" not in joined
        assert "chat-secret-2" not in joined

    backend2 = GoogleDriveSheetsBackend(transport, settings=setup.settings)
    reloaded = backend2.load_state()
    expected_card = committed.cards[0]
    sanitized_versions = tuple(
        replace(
            ver,
            metadata=replace(
                ver.metadata,
                context=(
                    replace(ver.metadata.context, chat_id="")
                    if ver.metadata.context is not None
                    else None
                ),
            ),
        )
        for ver in expected_card.versions
    )
    expected_sanitized_card = replace(
        expected_card,
        current_version=sanitized_versions[-1],
        versions=sanitized_versions,
        extra_contexts=tuple(
            replace(ctx, chat_id="") for ctx in expected_card.extra_contexts
        ),
    )
    assert reloaded == replace(committed, cards=(expected_sanitized_card,))


def test_raw_chat_ids_never_leak_into_settings_sheet() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    card = _make_rich_card()
    secret_ctx = EncounterContext(
        topic="retro", phrase="Let's wrap up.", chat_id="private-chat-xyz"
    )
    secret_v = replace(
        card.current_version,
        metadata=replace(card.current_version.metadata, context=secret_ctx),
    )
    secret_card = replace(
        card,
        current_version=secret_v,
        versions=(card.versions[0], secret_v),
        extra_contexts=(secret_ctx,),
    )
    state = replace(
        backend.load_state(),
        cards=(secret_card,),
        history=(
            HistoryEntry(
                operation_id="op-secret",
                action=HistoryAction.ADD,
                timestamp=_NOW,
                chat_id="private-chat-xyz",
                summary="Added card",
                card_id=secret_card.card_id,
                version_id=secret_v.version_id,
            ),
            HistoryEntry(
                operation_id="op-allowed",
                action=HistoryAction.EXPORT,
                timestamp=_NOW,
                chat_id="chatgpt-ios",
                summary="Exported",
            ),
        ),
        speech_observations=(
            SpeechObservation(
                observation_id="obs-secret",
                topic="standup",
                difficulty_summary="Tense",
                user_pattern="I am agree",
                natural_us_variant="I agree",
                recorded_at=_NOW,
                source_chat_id="private-chat-xyz",
            ),
        ),
    )
    backend.commit_state(state)

    db_sheets = transport.files[setup.settings.database_id].sheets
    for row in db_sheets["Settings"]:
        for cell in row:
            assert "private-chat-xyz" not in cell
    for row in db_sheets["Cards"]:
        for cell in row:
            assert "private-chat-xyz" not in cell

    reloaded = GoogleDriveSheetsBackend(transport, settings=setup.settings).load_state()
    history_by_op = {entry.operation_id: entry for entry in reloaded.history}
    obs_by_id = {obs.observation_id: obs for obs in reloaded.speech_observations}
    cards_by_id = {c.card_id: c for c in reloaded.cards}
    assert not history_by_op["op-secret"].chat_id
    assert history_by_op["op-allowed"].chat_id == "chatgpt-ios"
    assert not obs_by_id["obs-secret"].source_chat_id
    reloaded_card = cards_by_id[secret_card.card_id]
    assert reloaded_card.current_version.metadata.context is not None
    assert not reloaded_card.current_version.metadata.context.chat_id
    assert not reloaded_card.extra_contexts[0].chat_id


def test_sheets_write_uses_single_batch_update_without_batch_clear() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    card = _make_rich_card()
    rich_state = replace(_build_rich_state(backend.load_state()), cards=(card,))
    committed = backend.commit_state(rich_state)
    assert committed.revision == 1
    assert all("/values:batchClear" not in req.url for req in transport.requests)

    db_file = transport.files[setup.settings.database_id]
    snapshot_before_failure = {
        name: [list(row) for row in rows] for name, rows in db_file.sheets.items()
    }

    transport.raise_os_error_on_append = True
    with pytest.raises(DriveUnavailableError):
        backend.commit_state(replace(committed, cards=(), vocabulary=()))
    transport.raise_os_error_on_append = False

    assert db_file.sheets == snapshot_before_failure
    assert all("/values:batchClear" not in req.url for req in transport.requests)

    # Shrinking overwrites trailing rows with empty cells in one batchUpdate.
    shrunk = backend.commit_state(replace(committed, cards=()))
    assert shrunk.revision == _EXPECTED_CONCURRENT_REVISION
    cards_header = db_file.sheets["Cards"][0]
    cards_data_rows = db_file.sheets["Cards"][1:]
    assert cards_data_rows
    assert all(row == [""] * len(cards_header) for row in cards_data_rows)
    reloaded = GoogleDriveSheetsBackend(transport, settings=setup.settings).load_state()
    assert reloaded.cards == ()
    assert all("/values:batchClear" not in req.url for req in transport.requests)


def test_write_and_read_csv_sha256_verification_and_restore() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    card = _make_rich_card()
    backend.commit_state(replace(backend.load_state(), cards=(card,)))
    link = backend.rebuild_csv()

    assert link == setup.settings.csv_link
    assert backend.get_verified_csv_link() == link
    parsed = parse_cards(backend.read_csv(), strict_quoting=True)
    assert parsed == (card.current_version.payload,)

    transport.corrupt_next_csv_download = True
    with pytest.raises(CsvWriteError):
        backend.rebuild_csv()
    assert backend.load_state().settings.csv_sync_state == CsvSyncState.UNVERIFIED
    assert backend.get_verified_csv_link() is None

    # Restore deleted CSV
    transport.files.pop(setup.settings.csv_file_id)
    with pytest.raises(CsvWriteError):
        backend.read_csv()
    with pytest.raises(DestructiveConfirmationRequiredError):
        backend.restore_deleted_csv(confirmed=False)

    new_link, changed = backend.restore_deleted_csv(confirmed=True)
    assert changed is True
    assert new_link != link
    assert backend.get_verified_csv_link() == new_link
    assert parse_cards(backend.read_csv(), strict_quoting=True) == (
        card.current_version.payload,
    )


def _run_append_race(
    transport: FakeGoogleTransport,
    client_a: GoogleDriveSheetsBackend,
    client_b: GoogleDriveSheetsBackend,
    state_a: WorkspaceState,
    state_b: WorkspaceState,
) -> list[WorkspaceState | OptimisticLockError]:
    append_barrier = threading.Barrier(2)
    waited_threads: set[int] = set()
    hook_lock = threading.Lock()

    def _barrier_before_append(_request: HttpRequest) -> None:
        tid = threading.get_ident()
        with hook_lock:
            if tid in waited_threads:
                return
            waited_threads.add(tid)
        append_barrier.wait(timeout=5.0)

    transport.before_append_hook = _barrier_before_append
    outcomes: list[WorkspaceState | OptimisticLockError] = []
    outcomes_lock = threading.Lock()

    def _commit_race(
        client: GoogleDriveSheetsBackend, target_state: WorkspaceState
    ) -> None:
        try:
            res = client.commit_state(target_state)
        except OptimisticLockError as exc:
            with outcomes_lock:
                outcomes.append(exc)
        else:
            with outcomes_lock:
                outcomes.append(res)

    try:
        t1 = threading.Thread(
            target=_commit_race, args=(client_a, replace(state_a, ignored=()))
        )
        t2 = threading.Thread(
            target=_commit_race, args=(client_b, replace(state_b, cards=()))
        )
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
    finally:
        transport.before_append_hook = None
    return outcomes


def test_optimistic_lock_conflict_and_append_log_race_without_custom_headers() -> None:
    transport = FakeGoogleTransport()
    client_a = GoogleDriveSheetsBackend(transport)
    setup = client_a.setup_workspace(owner=_OWNER, now=_NOW)
    client_b = GoogleDriveSheetsBackend(transport, settings=setup.settings)

    state_a = client_a.load_state()
    state_b = client_b.load_state()
    assert state_a.revision == 0
    assert state_b.revision == 0

    card_a = _make_rich_card()
    committed_a = client_a.commit_state(replace(state_a, cards=(card_a,)))
    assert committed_a.revision == 1

    with pytest.raises(OptimisticLockError) as exc_info:
        client_b.commit_state(replace(state_b, cards=()))
    assert exc_info.value.expected_revision == 0
    assert exc_info.value.actual_revision == 1

    # Two clients both pass pre-check at rev 1 and call values:append simultaneously.
    outcomes = _run_append_race(
        transport, client_a, client_b, client_a.load_state(), client_b.load_state()
    )
    winners = [item for item in outcomes if isinstance(item, WorkspaceState)]
    losers = [item for item in outcomes if isinstance(item, OptimisticLockError)]
    assert len(winners) == 1
    assert len(losers) == 1
    assert winners[0].revision == _EXPECTED_CONCURRENT_REVISION
    assert losers[0].expected_revision == 1
    assert losers[0].actual_revision == _EXPECTED_CONCURRENT_REVISION

    for req in transport.requests:
        assert all(k.lower() != "x-expected-revision" for k in req.headers)


def _make_once_barrier_hook(
    barrier: threading.Barrier,
) -> Callable[[WorkspaceState], None]:
    hook_lock = threading.Lock()
    waited_threads: set[int] = set()

    def _barrier_once(_state: WorkspaceState) -> None:
        tid = threading.get_ident()
        with hook_lock:
            if tid in waited_threads:
                return
            waited_threads.add(tid)
        barrier.wait(timeout=5.0)

    return _barrier_once


def _assert_concurrent_persisted(
    transport: FakeGoogleTransport, database_id: str
) -> None:
    verifier = GoogleDriveSheetsBackend(transport)
    connected = verifier.connect_existing(owner=_OWNER)
    assert connected is not None
    assert connected.revision == _EXPECTED_CONCURRENT_REVISION

    study_forms = {card.current_version.payload.study_form for card in connected.cards}
    assert study_forms == {"to follow up on", "to wrap up"}

    db_sheets = transport.files[database_id].sheets
    cards_header = db_sheets["Cards"][0]
    study_form_col = cards_header.index("study_form")
    cards_sheet_forms = {
        row[study_form_col]
        for row in db_sheets["Cards"][1:]
        if len(row) > study_form_col and row[study_form_col]
    }
    assert {"to follow up on", "to wrap up"}.issubset(cards_sheet_forms)

    csv_forms = {
        item.study_form
        for item in parse_cards(verifier.read_csv(), strict_quoting=True)
    }
    assert csv_forms == study_forms

    add_entries = [
        entry for entry in connected.history if entry.action == HistoryAction.ADD
    ]
    assert len(add_entries) == _EXPECTED_CONCURRENT_CARDS
    assert {entry.chat_id for entry in add_entries} == {"chatgpt-ios", "codex-desktop"}


def test_concurrent_two_clients_with_barrier_preserve_both_cards_and_history() -> None:
    transport = FakeGoogleTransport()
    setup = GoogleDriveSheetsBackend(transport).setup_workspace(owner=_OWNER, now=_NOW)
    hook = _make_once_barrier_hook(threading.Barrier(2))
    backend_a = GoogleDriveSheetsBackend(
        transport, settings=setup.settings, before_commit_hook=hook
    )
    backend_b = GoogleDriveSheetsBackend(
        transport, settings=setup.settings, before_commit_hook=hook
    )

    results: dict[str, tuple[bool, str | None]] = {}
    errors: list[BaseException] = []
    results_lock = threading.Lock()

    def _run_client(name: str, backend: DriveBackend, chat_id: str, expr: str) -> None:
        try:
            assistant = ReWordAssistant(backend, chat_id=chat_id, owner=_OWNER)
            resp = assistant.handle_message(f"Добавь в ReWord: {expr}", now=_NOW)
            with results_lock:
                results[name] = (resp.wrote_state, resp.csv_link)
        except BaseException as exc:  # ruff: ignore[catch-exception-or-base-exception]
            with results_lock:
                errors.append(exc)

    threads = (
        threading.Thread(
            target=_run_client, args=("a", backend_a, "chatgpt-ios", "to follow up on")
        ),
        threading.Thread(
            target=_run_client, args=("b", backend_b, "codex-desktop", "to wrap up")
        ),
    )
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)

    assert not errors
    assert results == {
        "a": (True, setup.settings.csv_link),
        "b": (True, setup.settings.csv_link),
    }
    _assert_concurrent_persisted(transport, setup.settings.database_id)


def _active_ids_by_mime(transport: FakeGoogleTransport, mime_type: str) -> set[str]:
    return {
        fid
        for fid, rec in transport.files.items()
        if rec.mime_type == mime_type and not rec.trashed
    }


def test_renamed_database_status_via_cli_does_not_create_duplicate_or_zero_csv() -> (
    None
):
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    assistant = ReWordAssistant(backend, chat_id="chatgpt-web", owner=_OWNER)
    assert assistant.handle_message(
        "Добавь в ReWord: to follow up on", now=_NOW
    ).wrote_state
    original_csv = backend.read_csv()
    assert len(parse_cards(original_csv, strict_quoting=True)) == 1

    transport.files[setup.settings.database_id].name = "Personal Vocabulary DB"
    transport.files[setup.settings.csv_file_id].name = "Personal Export.csv"
    spreadsheets_before = _active_ids_by_mime(transport, _SPREADSHEET_MIME)
    csv_files_before = _active_ids_by_mime(transport, _CSV_MIME)

    out = io.StringIO()
    err = io.StringIO()
    assert (
        run_cli(["--json", "status"], transport=transport, stdout=out, stderr=err) == 0
    )
    assert not err.getvalue()
    status_payload = expect_object(parse_json(out.getvalue()), context="cli_status")
    assert status_payload["queue_size"] == 1
    assert status_payload["csv_link"] == setup.settings.csv_link

    assert _active_ids_by_mime(transport, _SPREADSHEET_MIME) == spreadsheets_before
    assert _active_ids_by_mime(transport, _CSV_MIME) == csv_files_before
    assert (
        transport.files[setup.settings.csv_file_id].content.decode("utf-8")
        == original_csv
    )

    fresh = GoogleDriveSheetsBackend(transport)
    repeat = fresh.setup_workspace(owner=_OWNER, now=_NOW)
    assert repeat.created_resources == ()
    assert repeat.settings.database_id == setup.settings.database_id
    assert repeat.settings.csv_file_id == setup.settings.csv_file_id
    assert len(fresh.load_state().cards) == 1


def test_cli_command_drive_unavailable_outputs_emergency_csv_and_exits_zero() -> None:
    down_transport = FakeGoogleTransport()
    down_transport.raise_os_error = True

    out_plain = io.StringIO()
    err_plain = io.StringIO()
    rc_plain = run_cli(
        ["command", "Добавь в ReWord: to follow up on"],
        transport=down_transport,
        stdout=out_plain,
        stderr=err_plain,
    )
    assert rc_plain == 0
    assert not err_plain.getvalue()
    plain_text = out_plain.getvalue()
    assert "to follow up on" in plain_text
    csv_lines = [
        line for line in plain_text.splitlines() if line.startswith('"to follow up on"')
    ]
    assert len(csv_lines) == 1
    parsed_plain = parse_cards(csv_lines[0], strict_quoting=True)
    assert len(parsed_plain) == 1
    assert len(parsed_plain[0].to_row()) == _EXPECTED_CSV_FIELD_COUNT

    out_json = io.StringIO()
    err_json = io.StringIO()
    rc_json = run_cli(
        ["--json", "command", "Добавь в ReWord: to follow up on"],
        transport=down_transport,
        stdout=out_json,
        stderr=err_json,
    )
    assert rc_json == 0
    assert not err_json.getvalue()
    payload = expect_object(parse_json(out_json.getvalue()), context="cli_emergency")
    emergency_csv = expect_str(payload["emergency_csv"], context="emergency_csv")
    parsed_json = parse_cards(emergency_csv, strict_quoting=True)
    assert len(parsed_json) == 1
    assert len(parsed_json[0].to_row()) == _EXPECTED_CSV_FIELD_COUNT


def test_restore_database_rejects_moved_or_foreign_owned_spreadsheet() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    card = _make_rich_card()
    backend.commit_state(replace(backend.load_state(), cards=(card,)))

    db_file = transport.files[setup.settings.database_id]
    db_file.parents = ["external-folder"]
    snapshot_sheets = {
        name: [list(row) for row in rows] for name, rows in db_file.sheets.items()
    }
    with pytest.raises(ResourceIntegrityError):
        backend.restore_database_from_version(confirmed=True)
    assert db_file.sheets == snapshot_sheets

    db_file.parents = [setup.settings.folder_id]
    db_file.owner = "stranger@example.com"
    with pytest.raises(ResourceIntegrityError):
        backend.restore_database_from_version(confirmed=True)
    assert db_file.sheets == snapshot_sheets

    # InMemoryDriveBackend also rejects restoring onto a moved or foreign-owned DB.
    mem_backend = InMemoryDriveBackend()
    mem_setup = mem_backend.setup_workspace(owner=_OWNER, now=_NOW)
    mem_backend.commit_state(replace(mem_backend.load_state(), cards=(card,)))
    mem_backend.move_resource_outside_workspace(
        mem_setup.settings.database_id, "external-folder"
    )
    with pytest.raises(ResourceIntegrityError):
        mem_backend.restore_database_from_version(confirmed=True)
    mem_res = mem_backend.get_resource(mem_setup.settings.database_id)
    assert mem_res is not None
    assert mem_res.parent_id == "external-folder"


def test_resource_guards_allow_rename_and_block_owner_move_swap_and_missing_db() -> (
    None
):
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    # Rename inside workspace is allowed
    transport.files[setup.settings.database_id].name = "Renamed DB"
    transport.files[setup.settings.csv_file_id].name = "Renamed.csv"
    backend.verify_resource_guards()

    # Owner change blocks writes
    transport.files[setup.settings.csv_file_id].owner = "stranger@example.com"
    with pytest.raises(ResourceIntegrityError):
        backend.verify_resource_guards()
    transport.files[setup.settings.csv_file_id].owner = _OWNER

    # Move outside ReWord folder blocks writes
    transport.files[setup.settings.database_id].parents = ["external-folder"]
    with pytest.raises(ResourceIntegrityError):
        backend.verify_resource_guards()
    transport.files[setup.settings.database_id].parents = [setup.settings.folder_id]

    # ID swap blocks writes
    transport.files["rogue-db"] = _FakeDriveFile(
        file_id="rogue-db",
        name="ReWord Database",
        mime_type=_SPREADSHEET_MIME,
        owner=_OWNER,
        parents=[setup.settings.folder_id],
    )
    with pytest.raises(ResourceIntegrityError):
        backend.verify_resource_guards()
    transport.files.pop("rogue-db")

    # Trashed DB raises DatabaseRecoveryRequiredError
    transport.files[setup.settings.database_id].trashed = True
    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.load_state()


def test_backup_save_and_trash_requires_confirmation_and_patches_trashed() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    backup = backend.save_backup_copy("snap.sqlite", b"SQLite format 3", owner=_OWNER)
    assert backup.kind == DriveResourceKind.BACKUP_FILE
    assert backup.parent_id == setup.settings.backup_folder_id
    assert backup.trashed is False

    req_count_before = len(transport.requests)
    with pytest.raises(DestructiveConfirmationRequiredError):
        backend.trash_backup_copy(backup.resource_id, confirmed=False)
    assert len(transport.requests) == req_count_before

    trashed = backend.trash_backup_copy(backup.resource_id, confirmed=True)
    assert trashed.trashed is True
    assert transport.files[backup.resource_id].trashed is True
    patch_reqs = [
        req
        for req in transport.requests[req_count_before:]
        if req.method == "PATCH" and backup.resource_id in req.url
    ]
    assert len(patch_reqs) == 1
    assert parse_json(patch_reqs[0].body.decode("utf-8")) == {"trashed": True}

    with pytest.raises(ResourceIntegrityError):
        backend.trash_backup_copy(setup.settings.csv_file_id, confirmed=True)


def test_network_and_http_errors_map_to_domain_exceptions() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    backend.setup_workspace(owner=_OWNER, now=_NOW)

    transport.raise_os_error = True
    with pytest.raises(DriveUnavailableError):
        backend.load_state()
    status = backend.get_status(now=_NOW)
    assert status.db_available is False
    assert status.warnings

    transport.raise_os_error = False
    transport.force_status_code = HTTPStatus.SERVICE_UNAVAILABLE
    with pytest.raises(DriveUnavailableError):
        backend.load_state()

    transport.force_status_code = HTTPStatus.FORBIDDEN
    with pytest.raises(ResourceIntegrityError):
        backend.load_state()

    transport.force_status_code = None
    assert backend.load_state().revision == 0


def test_urllib_transport_requires_https_and_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("REWORD_GOOGLE_ACCESS_TOKEN", raising=False)
    transport = UrllibHttpTransport()

    with pytest.raises(WorkspaceError):
        transport.send(HttpRequest(method="GET", url="http://example.com/test"))

    with pytest.raises(DriveUnavailableError):
        transport.send(
            HttpRequest(method="GET", url="https://www.googleapis.com/drive/v3/files")
        )


def _make_second_card() -> QueueCard:
    payload = _make_payload("to wrap up", "подвести итог")
    ling = CardLinguistics(
        priority=Priority.P2,
        cefr=CefrLevel.B2,
        part_of_speech=PartOfSpeech.PHRASAL_VERB,
        sense_key="finish_up",
        sense_gloss="завершить",
        frequency_note="common in meetings",
        explanation="To finish a discussion or task.",
        grammar_rule="Separable with noun or pronoun object.",
    )
    meta = CardMetadata(linguistics=ling)
    version = CardVersion(
        version_id="c-2-v1",
        version_number=1,
        payload=payload,
        metadata=meta,
        created_at=_NOW + timedelta(minutes=10),
        operation_id="op-wrap",
    )
    return QueueCard(
        card_id="c-2",
        unit_key="to wrap up|phrasal_verb|finish_up",
        state=CardQueueState.QUEUED,
        current_version=version,
        versions=(version,),
        request_count=1,
        created_at=_NOW + timedelta(minutes=10),
        updated_at=_NOW + timedelta(minutes=10),
    )


def test_cross_process_database_version_history_and_restore() -> None:
    transport = FakeGoogleTransport()
    writer = GoogleDriveSheetsBackend(transport)
    setup = writer.setup_workspace(owner=_OWNER, now=_NOW)

    card1 = _make_rich_card()
    card2 = _make_second_card()
    writer.commit_state(replace(writer.load_state(), cards=(card1,)))
    writer.commit_state(replace(writer.load_state(), cards=(card1, card2)))

    # Brand-new backend instance (empty _version_history) reconnects and restores v1.
    fresh_backend = GoogleDriveSheetsBackend(transport)
    connected = fresh_backend.connect_existing(owner=_OWNER)
    assert connected is not None
    assert {c.card_id for c in connected.cards} == {card1.card_id, card2.card_id}

    versions = fresh_backend.list_database_versions()
    assert len(versions) == _EXPECTED_VERSION_HISTORY_COUNT
    assert [v.revision for v in versions] == [0, 1, 2]

    restored = fresh_backend.restore_database_from_version(
        version_index=-2, confirmed=True
    )
    assert restored.revision == _EXPECTED_RESTORED_REVISION
    assert {c.card_id for c in restored.cards} == {card1.card_id}

    # Materialized Cards sheet and fresh reader both reflect restored v1.
    db_sheets = transport.files[setup.settings.database_id].sheets
    cards_header = db_sheets["Cards"][0]
    card_id_col = cards_header.index("card_id")
    materialized_ids = {
        row[card_id_col]
        for row in db_sheets["Cards"][1:]
        if len(row) > card_id_col and row[card_id_col]
    }
    assert materialized_ids == {card1.card_id}

    verifier = GoogleDriveSheetsBackend(transport)
    reloaded = verifier.connect_existing(owner=_OWNER)
    assert reloaded is not None
    assert reloaded.revision == _EXPECTED_RESTORED_REVISION
    assert {c.card_id for c in reloaded.cards} == {card1.card_id}
    assert (
        len(verifier.list_database_versions()) == _EXPECTED_POST_RESTORE_HISTORY_COUNT
    )


def test_delayed_csv_write_detected_and_never_returns_stale_link() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    backend.setup_workspace(owner=_OWNER, now=_NOW)

    card1 = _make_rich_card()
    card2 = _make_second_card()
    backend.commit_state(replace(backend.load_state(), cards=(card1,)))

    backend.faults.delay_next_csv_write = True
    with pytest.raises(CsvWriteError):
        backend.rebuild_csv()

    backend.commit_state(replace(backend.load_state(), cards=(card1, card2)))
    link2 = backend.rebuild_csv()
    assert (
        len(parse_cards(backend.read_csv(), strict_quoting=True))
        == _EXPECTED_CONCURRENT_CARDS
    )

    # Delayed 1-card CSV write now lands on Drive after 2-card CSV write.
    flushed = backend.flush_delayed_csv_write()
    assert flushed is CsvSyncState.STALE

    csv_payloads = parse_cards(backend.read_csv(), strict_quoting=True)
    assert len(csv_payloads) == 1
    assert len(backend.load_state().cards) == _EXPECTED_CONCURRENT_CARDS
    assert backend.get_verified_csv_link() is None

    status = backend.get_status(now=_NOW)
    assert status.csv_sync_state is CsvSyncState.STALE
    assert status.csv_link is None
    assert status.warnings

    rebuilt_link = backend.rebuild_csv()
    assert rebuilt_link == link2
    assert backend.get_verified_csv_link() == link2
    assert (
        len(parse_cards(backend.read_csv(), strict_quoting=True))
        == _EXPECTED_CONCURRENT_CARDS
    )
    assert backend.get_status(now=_NOW).csv_sync_state is CsvSyncState.SYNCED


def test_repeat_setup_after_deleted_db_does_not_zero_csv() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    card1 = _make_rich_card()
    backend.commit_state(replace(backend.load_state(), cards=(card1,)))
    backend.rebuild_csv()
    expected_csv = backend.read_csv()
    assert len(parse_cards(expected_csv, strict_quoting=True)) == 1

    transport.files.pop(setup.settings.database_id)

    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.setup_workspace(owner=_OWNER, now=_NOW)
    assert (
        transport.files[setup.settings.csv_file_id].content.decode("utf-8")
        == expected_csv
    )

    fresh_backend = GoogleDriveSheetsBackend(transport)
    with pytest.raises(DatabaseRecoveryRequiredError):
        fresh_backend.setup_workspace(owner=_OWNER, now=_NOW)
    assert (
        transport.files[setup.settings.csv_file_id].content.decode("utf-8")
        == expected_csv
    )


def test_repeat_setup_after_cleared_settings_does_not_zero_csv() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    card1 = _make_rich_card()
    backend.commit_state(replace(backend.load_state(), cards=(card1,)))
    backend.rebuild_csv()
    expected_csv = backend.read_csv()

    db_file = transport.files[setup.settings.database_id]
    db_file.sheets["Settings"] = []

    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.setup_workspace(owner=_OWNER, now=_NOW)
    assert (
        transport.files[setup.settings.csv_file_id].content.decode("utf-8")
        == expected_csv
    )

    fresh_backend = GoogleDriveSheetsBackend(transport)
    with pytest.raises(DatabaseRecoveryRequiredError):
        fresh_backend.setup_workspace(owner=_OWNER, now=_NOW)
    assert (
        transport.files[setup.settings.csv_file_id].content.decode("utf-8")
        == expected_csv
    )


def test_impostor_csv_blocks_writes_and_setup_without_overwriting() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    card1 = _make_rich_card()
    backend.commit_state(replace(backend.load_state(), cards=(card1,)))
    backend.rebuild_csv()

    # Replace ReWord.csv with an impostor file sharing the same name and folder.
    transport.files.pop(setup.settings.csv_file_id)
    impostor = _FakeDriveFile(
        file_id="impostor-csv-id",
        name="ReWord.csv",
        mime_type=_CSV_MIME,
        owner=_OWNER,
        parents=[setup.settings.folder_id],
        content=b"IMPOSTOR_SENTINEL",
    )
    transport.files[impostor.file_id] = impostor

    with pytest.raises(ResourceIntegrityError):
        backend.verify_resource_guards()
    with pytest.raises(ResourceIntegrityError):
        backend.rebuild_csv()
    with pytest.raises(ResourceIntegrityError):
        backend.setup_workspace(owner=_OWNER, now=_NOW)
    assert impostor.content == b"IMPOSTOR_SENTINEL"

    fresh_backend = GoogleDriveSheetsBackend(transport)
    with pytest.raises(ResourceIntegrityError):
        fresh_backend.setup_workspace(owner=_OWNER, now=_NOW)
    assert impostor.content == b"IMPOSTOR_SENTINEL"

    # Root ReWord folder ID swap also blocks guards.
    transport.files["rogue-root-folder"] = _FakeDriveFile(
        file_id="rogue-root-folder",
        name="ReWord",
        mime_type=_FOLDER_MIME,
        owner=_OWNER,
        parents=["root"],
    )
    with pytest.raises(ResourceIntegrityError):
        backend.verify_resource_guards()


def _make_extra_card(card_id: str, study_form: str, translation_ru: str) -> QueueCard:
    payload = _make_payload(study_form, translation_ru)
    ling = CardLinguistics(
        priority=Priority.P2,
        cefr=CefrLevel.B2,
        part_of_speech=PartOfSpeech.PHRASAL_VERB,
        sense_key="default",
        sense_gloss=translation_ru,
    )
    version = CardVersion(
        version_id=f"{card_id}-v1",
        version_number=1,
        payload=payload,
        metadata=CardMetadata(linguistics=ling),
        created_at=_NOW,
        operation_id=f"op-{card_id}",
    )
    return QueueCard(
        card_id=card_id,
        unit_key=f"{study_form}|phrasal_verb|default",
        state=CardQueueState.QUEUED,
        current_version=version,
        versions=(version,),
        request_count=1,
        created_at=_NOW,
        updated_at=_NOW,
    )


def _settings_kv_map(db_file: _FakeDriveFile) -> dict[str, str]:
    result: dict[str, str] = {}
    for row in db_file.sheets["Settings"][1:]:
        if len(row) >= _EXPECTED_CONCURRENT_CARDS and row[0]:
            result[row[0]] = row[1]
    return result


def test_pending_disambiguation_persists_across_processes_and_concurrent_commits() -> (
    None
):
    transport = FakeGoogleTransport()
    chat1 = GoogleDriveSheetsBackend(transport)
    assert chat1.load_pending_disambiguation() == ()

    setup = chat1.setup_workspace(owner=_OWNER, now=_NOW)
    assert chat1.load_pending_disambiguation() == ()

    db_file = transport.files[setup.settings.database_id]
    cards_before = [list(r) for r in db_file.sheets["Cards"]]
    exports_before = [list(r) for r in db_file.sheets["Exports"]]
    history_before = [list(r) for r in db_file.sheets["History"]]
    log_before = [list(r[4:10]) for r in db_file.sheets["Settings"] if any(r[4:10])]
    csv_before = transport.files[setup.settings.csv_file_id].content

    chat1.save_pending_disambiguation(("exp-1", "exp-2"))
    assert db_file.sheets["Cards"] == cards_before
    assert db_file.sheets["Exports"] == exports_before
    assert db_file.sheets["History"] == history_before
    assert [
        list(r[4:10]) for r in db_file.sheets["Settings"] if any(r[4:10])
    ] == log_before
    assert transport.files[setup.settings.csv_file_id].content == csv_before
    assert chat1.load_state().revision == 0

    # Concurrent card add from Chat 2 must preserve pending_disambiguation_export_ids.
    chat2 = GoogleDriveSheetsBackend(transport)
    connected2 = chat2.connect_existing(owner=_OWNER)
    assert connected2 is not None
    card1 = _make_rich_card()
    chat2.commit_state(replace(connected2, cards=(card1,)))

    cli_call2 = GoogleDriveSheetsBackend(transport)
    assert cli_call2.connect_existing(owner=_OWNER) is not None
    assert cli_call2.load_pending_disambiguation() == ("exp-1", "exp-2")

    cli_call2.save_pending_disambiguation(())
    assert cli_call2.load_pending_disambiguation() == ()
    assert (
        "pending_disambiguation_export_ids" not in _settings_kv_map(db_file)
        or not _settings_kv_map(db_file)["pending_disambiguation_export_ids"]
    )


def _find_commit_log_row_indices(
    db_file: _FakeDriveFile, *, target_rev: int, base_rev: int | None = None
) -> list[int]:
    indices: list[int] = []
    for idx, row in enumerate(db_file.sheets["Settings"]):
        if len(row) < _COMMIT_LOG_MIN_ROW_LEN or not row[_SETTINGS_LOG_START_COL]:
            continue
        row_base = int(row[_SETTINGS_LOG_START_COL])
        row_target = int(row[_SETTINGS_LOG_START_COL + 1])
        if row_target == target_rev and (base_rev is None or row_base == base_rev):
            indices.append(idx)
    return indices


def _extract_commit_log_payload(db_file: _FakeDriveFile, *, target_rev: int) -> str:
    indices = _find_commit_log_row_indices(db_file, target_rev=target_rev)
    assert indices
    chunks: dict[int, str] = {}
    for idx in indices:
        row = db_file.sheets["Settings"][idx]
        chunk_idx = int(row[_SETTINGS_LOG_START_COL + 3])
        chunks[chunk_idx] = row[_COMMIT_LOG_PAYLOAD_COL]
    return "".join(chunks[i] for i in range(len(chunks)))


def _setup_legacy_aa7b6db_db(
    transport: FakeGoogleTransport,
    card1: QueueCard,
    card2: QueueCard,
    *,
    exports: tuple[ExportRecord, ...] = (),
) -> _FakeDriveFile:
    seed_backend = GoogleDriveSheetsBackend(transport)
    setup = seed_backend.setup_workspace(owner=_OWNER, now=_NOW)
    seed_backend.commit_state(replace(seed_backend.load_state(), cards=(card1,)))
    seed_backend.commit_state(
        replace(seed_backend.load_state(), cards=(card1, card2), exports=exports)
    )
    seed_backend.rebuild_csv()

    # Convert spreadsheet into exact aa7b6db legacy state:
    # Settings!A:C has state_revision="2" & state_snapshot_json; Settings!E:J is empty.
    db_file = transport.files[setup.settings.database_id]
    serialized_rev2 = _extract_commit_log_payload(db_file, target_rev=2)
    for row in db_file.sheets["Settings"]:
        del row[_SETTINGS_LOG_START_COL:]
    settings_rows = db_file.sheets["Settings"]
    assert any(r[0] == "state_revision" and r[1] == "2" for r in settings_rows[1:])
    settings_rows.append(["state_snapshot_json", serialized_rev2, _NOW.isoformat()])
    while not any(cell for cell in settings_rows[-1]):
        settings_rows.pop()
    return db_file


def test_p0_1_seamless_migration_from_aa7b6db_legacy_database() -> None:
    transport = FakeGoogleTransport()
    card1 = _make_rich_card()
    card2 = _make_second_card()
    _setup_legacy_aa7b6db_db(transport, card1, card2)

    migrator = GoogleDriveSheetsBackend(transport)
    connected = migrator.connect_existing(owner=_OWNER)
    assert connected is not None
    assert connected.revision == _EXPECTED_CONCURRENT_REVISION
    assert {c.card_id for c in connected.cards} == {card1.card_id, card2.card_id}

    req_idx = len(transport.requests)
    card3 = _make_extra_card("c-3", "to iron out", "урегулировать")
    committed3 = migrator.commit_state(
        replace(connected, cards=(*connected.cards, card3))
    )
    assert committed3.revision == _EXPECTED_RESTORED_REVISION

    append_reqs = [
        req
        for req in transport.requests[req_idx:]
        if req.method == "POST" and ":append" in req.url
    ]
    assert len(append_reqs) == 1
    appended_payload = expect_object(
        parse_json(append_reqs[0].body.decode("utf-8")), context="legacy_append"
    )
    appended_rows = expect_array(appended_payload["values"], context="values")
    assert len(appended_rows) == _EXPECTED_CONCURRENT_CARDS
    assert {
        (
            expect_str(expect_array(r, context="row")[0], context="base_rev"),
            expect_str(expect_array(r, context="row")[1], context="target_rev"),
        )
        for r in appended_rows
    } == {("-1", "2"), ("2", "3")}

    reloaded3 = migrator.load_state()
    assert len(reloaded3.cards) == _EXPECTED_LEGACY_MIGRATED_CARDS
    assert {c.card_id for c in reloaded3.cards} == {
        card1.card_id,
        card2.card_id,
        card3.card_id,
    }

    card4 = _make_extra_card("c-4", "to zero in on", "сосредоточиться на")
    committed4 = migrator.commit_state(
        replace(reloaded3, cards=(*reloaded3.cards, card4))
    )
    assert committed4.revision == _EXPECTED_LEGACY_FINAL_REVISION

    reader_state = GoogleDriveSheetsBackend(transport).connect_existing(owner=_OWNER)
    assert reader_state is not None
    assert reader_state.revision == _EXPECTED_LEGACY_FINAL_REVISION
    assert {c.card_id for c in reader_state.cards} == {
        card1.card_id,
        card2.card_id,
        card3.card_id,
        card4.card_id,
    }


def _make_legacy_export(export_id: str, *cards: QueueCard) -> ExportRecord:
    return ExportRecord(
        export_id=export_id,
        created_at=_NOW,
        items=tuple(
            ExportItem(
                card_id=card.card_id,
                version_id=card.current_version.version_id,
                version_number=card.current_version.version_number,
                study_form=card.current_version.payload.study_form,
                translation_ru=card.current_version.payload.translation_ru,
                payload=card.current_version.payload,
            )
            for card in cards
        ),
        confirmed_version_ids=frozenset(),
        csv_sha256=f"sha-{export_id}",
    )


def _assert_legacy_db_migrated_and_readable(
    transport: FakeGoogleTransport, db_file: _FakeDriveFile, expected_card_ids: set[str]
) -> GoogleDriveSheetsBackend:
    assert _find_commit_log_row_indices(db_file, target_rev=2, base_rev=-1)
    fresh = GoogleDriveSheetsBackend(transport)
    reloaded = fresh.connect_existing(owner=_OWNER)
    assert reloaded is not None
    assert {c.card_id for c in reloaded.cards} == expected_card_ids
    return fresh


def test_p0_1_legacy_migration_before_settings_write_rebuild_and_pending() -> None:
    card1 = _make_rich_card()
    card2 = _make_second_card()
    exp1 = _make_legacy_export("exp-legacy-1", card1)
    exp2 = _make_legacy_export("exp-legacy-2", card2)
    expected_ids = {card1.card_id, card2.card_id}

    # 1. First command: rebuild_csv()
    t_rebuild = FakeGoogleTransport()
    db_rebuild = _setup_legacy_aa7b6db_db(t_rebuild, card1, card2)
    b_rebuild = GoogleDriveSheetsBackend(t_rebuild)
    assert b_rebuild.connect_existing(owner=_OWNER) is not None
    b_rebuild.rebuild_csv()
    _assert_legacy_db_migrated_and_readable(t_rebuild, db_rebuild, expected_ids)

    # 2. First command: save_pending_disambiguation()
    t_pending = FakeGoogleTransport()
    db_pending = _setup_legacy_aa7b6db_db(t_pending, card1, card2, exports=(exp1, exp2))
    b_pending = GoogleDriveSheetsBackend(t_pending)
    assert b_pending.connect_existing(owner=_OWNER) is not None
    b_pending.save_pending_disambiguation((exp1.export_id, exp2.export_id))
    fresh_pending = _assert_legacy_db_migrated_and_readable(
        t_pending, db_pending, expected_ids
    )
    assert fresh_pending.load_pending_disambiguation() == (
        exp1.export_id,
        exp2.export_id,
    )

    # 3. First command: setup_workspace() reusing a legacy DB
    t_setup = FakeGoogleTransport()
    db_setup = _setup_legacy_aa7b6db_db(t_setup, card1, card2)
    GoogleDriveSheetsBackend(t_setup).setup_workspace(owner=_OWNER, now=_NOW)
    _assert_legacy_db_migrated_and_readable(t_setup, db_setup, expected_ids)


def _run_legacy_import_message(
    card1: QueueCard, card2: QueueCard, exports: tuple[ExportRecord, ...], message: str
) -> tuple[FakeGoogleTransport, GoogleDriveSheetsBackend, _FakeDriveFile, bool]:
    transport = FakeGoogleTransport()
    db_file = _setup_legacy_aa7b6db_db(transport, card1, card2, exports=exports)
    backend = GoogleDriveSheetsBackend(transport)
    assert backend.connect_existing(owner=_OWNER) is not None
    assistant = ReWordAssistant(backend, chat_id="chatgpt-ios", owner=_OWNER)
    resp = assistant.handle_message(message, now=_NOW)
    return transport, backend, db_file, resp.wrote_state


def test_p0_1_legacy_migration_before_settings_write_import_commands() -> None:
    card1 = _make_rich_card()
    card2 = _make_second_card()
    exp1 = _make_legacy_export("exp-legacy-1", card1)
    exp2 = _make_legacy_export("exp-legacy-2", card1, card2)
    expected_ids = {card1.card_id, card2.card_id}
    ios_scope = hashlib.sha256(b"chatgpt-ios").hexdigest()[:16]

    # 1. handle_message("Импортировал") with disambiguation (2 exports)
    t_ambig, b_ambig, db_ambig, wrote_ambig = _run_legacy_import_message(
        card1, card2, (exp1, exp2), "Импортировал"
    )
    assert wrote_ambig is False
    assert b_ambig.load_pending_disambiguation(chat_scope=ios_scope) == (
        exp1.export_id,
        exp2.export_id,
    )
    _assert_legacy_db_migrated_and_readable(t_ambig, db_ambig, expected_ids)

    # 2. Unambiguous "Импортировал" & "Я ещё не импортировал" on legacy DB
    for exports, phrase, expected_wrote in (
        ((exp2,), "Импортировал", True),
        ((exp2,), "Я ещё не импортировал", False),
    ):
        transport, _, db_id, wrote = _run_legacy_import_message(
            card1, card2, exports, phrase
        )
        assert wrote is expected_wrote
        _assert_legacy_db_migrated_and_readable(transport, db_id, expected_ids)


def test_p0_2_commit_log_gap_or_truncation_raises_corrupted_without_zeroing_csv() -> (
    None
):
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    card1 = _make_rich_card()
    card2 = _make_second_card()
    backend.commit_state(replace(backend.load_state(), cards=(card1,)))
    backend.commit_state(replace(backend.load_state(), cards=(card1, card2)))
    backend.rebuild_csv()
    expected_csv = backend.read_csv()

    db_file = transport.files[setup.settings.database_id]
    # Delete rev 1 from 0->1->2 commit log (leaving gap 0 -> 2).
    rev1_rows = _find_commit_log_row_indices(db_file, target_rev=1)
    assert len(rev1_rows) == 1
    rev1_idx = rev1_rows[0]
    saved_rev1_tail = list(
        db_file.sheets["Settings"][rev1_idx][_SETTINGS_LOG_START_COL:]
    )
    db_file.sheets["Settings"][rev1_idx][_SETTINGS_LOG_START_COL:] = [
        ""
    ] * _COMMIT_LOG_COL_COUNT

    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.load_state()
    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.setup_workspace(owner=_OWNER, now=_NOW)
    assert (
        transport.files[setup.settings.csv_file_id].content.decode("utf-8")
        == expected_csv
    )

    # Restore rev 1, then truncate tail rev 2 while Settings!A:C says state_revision=2.
    db_file.sheets["Settings"][rev1_idx][_SETTINGS_LOG_START_COL:] = saved_rev1_tail
    rev2_rows = _find_commit_log_row_indices(db_file, target_rev=2)
    assert len(rev2_rows) == 1
    rev2_idx = rev2_rows[0]
    db_file.sheets["Settings"][rev2_idx][_SETTINGS_LOG_START_COL:] = [
        ""
    ] * _COMMIT_LOG_COL_COUNT

    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.load_state()
    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.setup_workspace(owner=_OWNER, now=_NOW)
    assert (
        transport.files[setup.settings.csv_file_id].content.decode("utf-8")
        == expected_csv
    )


def test_p0_3_deleted_db_with_empty_csv_never_creates_replacement_db() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    assistant = ReWordAssistant(backend, chat_id="chatgpt-ios", owner=_OWNER)
    assert assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-p03-add",
        now=_NOW,
    ).response.wrote_state
    assert assistant.confirm_import(
        operation_id="op-p03-confirm", now=_NOW
    ).response.wrote_state
    assert transport.files[setup.settings.csv_file_id].content == b""

    spreadsheets_before = _active_ids_by_mime(transport, _SPREADSHEET_MIME)
    transport.files.pop(setup.settings.database_id)

    with pytest.raises(DatabaseRecoveryRequiredError):
        backend.setup_workspace(owner=_OWNER, now=_NOW)
    assert _active_ids_by_mime(transport, _SPREADSHEET_MIME) == (
        spreadsheets_before - {setup.settings.database_id}
    )

    fresh_backend = GoogleDriveSheetsBackend(transport)
    with pytest.raises(DatabaseRecoveryRequiredError):
        fresh_backend.setup_workspace(owner=_OWNER, now=_NOW)
    assert _active_ids_by_mime(transport, _SPREADSHEET_MIME) == (
        spreadsheets_before - {setup.settings.database_id}
    )


def test_p0_4_copied_db_and_tampered_csv_file_id_raise_integrity_error() -> None:
    # (a) Copying ReWord Database to a new Drive ID and deleting the original.
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)
    card1 = _make_rich_card()
    backend.commit_state(replace(backend.load_state(), cards=(card1,)))
    backend.rebuild_csv()

    orig_db = transport.files.pop(setup.settings.database_id)
    copied_db = _FakeDriveFile(
        file_id="copied-db-id",
        name=orig_db.name,
        mime_type=orig_db.mime_type,
        owner=orig_db.owner,
        parents=list(orig_db.parents),
        sheets={k: [list(r) for r in v] for k, v in orig_db.sheets.items()},
    )
    transport.files[copied_db.file_id] = copied_db
    req_count_before = len(transport.requests)

    fresh_reader = GoogleDriveSheetsBackend(transport)
    with pytest.raises(ResourceIntegrityError):
        fresh_reader.connect_existing(owner=_OWNER)
    with pytest.raises(ResourceIntegrityError):
        fresh_reader.setup_workspace(owner=_OWNER, now=_NOW)
    write_reqs = [
        req
        for req in transport.requests[req_count_before:]
        if req.method in {"POST", "PATCH"}
    ]
    assert not write_reqs

    # (b) Tampering Settings!A:C csv_file_id to point to a victim file ID.
    transport2 = FakeGoogleTransport()
    backend2 = GoogleDriveSheetsBackend(transport2)
    setup2 = backend2.setup_workspace(owner=_OWNER, now=_NOW)
    backend2.commit_state(replace(backend2.load_state(), cards=(card1,)))
    backend2.rebuild_csv()

    victim = _FakeDriveFile(
        file_id="victim-file-id",
        name="Secret.csv",
        mime_type=_CSV_MIME,
        owner=_OWNER,
        parents=["external-folder"],
        content=b"VICTIM_UNTOUCHED",
    )
    transport2.files[victim.file_id] = victim

    db2 = transport2.files[setup2.settings.database_id]
    for row in db2.sheets["Settings"]:
        if row and row[0] == "csv_file_id":
            row[1] = victim.file_id

    with pytest.raises(ResourceIntegrityError):
        backend2.load_state()
    with pytest.raises(ResourceIntegrityError):
        backend2.rebuild_csv()
    with pytest.raises(ResourceIntegrityError):
        GoogleDriveSheetsBackend(transport2).connect_existing(owner=_OWNER)
    assert victim.content == b"VICTIM_UNTOUCHED"


def test_p1_1_restore_repairs_corrupted_commit_log_tail_atomically() -> None:
    transport = FakeGoogleTransport()
    writer = GoogleDriveSheetsBackend(transport)
    setup = writer.setup_workspace(owner=_OWNER, now=_NOW)

    card1 = _make_rich_card()
    card2 = _make_second_card()
    writer.commit_state(replace(writer.load_state(), cards=(card1,)))
    writer.commit_state(replace(writer.load_state(), cards=(card1, card2)))

    # Corrupt the rev 2 row of Settings!E:J semantically.
    db_file = transport.files[setup.settings.database_id]
    rev2_indices = _find_commit_log_row_indices(db_file, target_rev=2)
    assert len(rev2_indices) == 1
    db_file.sheets["Settings"][rev2_indices[0]][_COMMIT_LOG_PAYLOAD_COL] = (
        "{corrupted-tail-json"
    )

    fresh = GoogleDriveSheetsBackend(transport)
    with pytest.raises(DatabaseRecoveryRequiredError):
        fresh.connect_existing(owner=_OWNER)

    versions = fresh.list_database_versions()
    assert len(versions) == _EXPECTED_CONCURRENT_CARDS
    assert [v.revision for v in versions] == [0, 1]

    restored = fresh.restore_database_from_version(version_index=-1, confirmed=True)
    assert {c.card_id for c in restored.cards} == {card1.card_id}
    assert restored.revision >= _EXPECTED_CONCURRENT_CARDS

    verifier = GoogleDriveSheetsBackend(transport)
    reloaded = verifier.connect_existing(owner=_OWNER)
    assert reloaded is not None
    assert reloaded.revision == restored.revision
    assert {c.card_id for c in reloaded.cards} == {card1.card_id}

    cards_header = db_file.sheets["Cards"][0]
    card_id_col = cards_header.index("card_id")
    materialized_ids = {
        row[card_id_col]
        for row in db_file.sheets["Cards"][1:]
        if len(row) > card_id_col and row[card_id_col]
    }
    assert materialized_ids == {card1.card_id}


def test_p1_2_batch_update_failure_after_append_auto_heals_sheets_on_retry() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)
    assistant = ReWordAssistant(backend, chat_id="chatgpt-ios", owner=_OWNER)

    transport.raise_os_error_on_batch_update = True
    failed = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-heal-1",
        now=_NOW,
    )
    assert failed.response.wrote_state is False
    assert failed.response.emergency_csv is not None

    db_file = transport.files[setup.settings.database_id]
    assert len(db_file.sheets["Cards"]) == 1
    assert _settings_kv_map(db_file)["state_revision"] == "0"

    transport.raise_os_error_on_batch_update = False
    retried = assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-heal-1",
        now=_NOW,
    )
    assert retried.response.wrote_state is False
    assert retried.response.emergency_csv is None
    assert retried.response.queue_size == 1
    assert retried.response.csv_link == setup.settings.csv_link

    csv_forms = {
        item.study_form for item in parse_cards(backend.read_csv(), strict_quoting=True)
    }
    assert csv_forms == {"to follow up on"}
    assert _settings_kv_map(db_file)["state_revision"] == "1"

    cards_col = db_file.sheets["Cards"][0].index("study_form")
    assert any(
        len(row) > cards_col and row[cards_col] == "to follow up on"
        for row in db_file.sheets["Cards"][1:]
    )
    hist_col = db_file.sheets["History"][0].index("operation_id")
    assert any(
        len(row) > hist_col and row[hist_col] == "op-heal-1"
        for row in db_file.sheets["History"][1:]
    )
    exp_col = db_file.sheets["Exports"][0].index("card_id")
    assert any(
        len(row) > exp_col and row[exp_col] for row in db_file.sheets["Exports"][1:]
    )


def test_p0_2_moved_or_reowned_spreadsheet_blocks_pending_disambiguation_writes() -> (
    None
):
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)
    assistant = ReWordAssistant(backend, chat_id="chatgpt-ios", owner=_OWNER)
    assert assistant.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-moved-1",
        now=_NOW,
    ).response.wrote_state

    db_file = transport.files[setup.settings.database_id]
    sheets_before = {k: [list(r) for r in v] for k, v in db_file.sheets.items()}

    # Move spreadsheet outside ReWord folder -> zero writes to Sheets/Drive!
    db_file.parents = ["external-folder"]
    req_idx = len(transport.requests)
    with pytest.raises(ResourceIntegrityError):
        backend.save_pending_disambiguation(("exp-1",))
    with pytest.raises(ResourceIntegrityError):
        backend.save_pending_disambiguation(())
    with pytest.raises(ResourceIntegrityError):
        backend.load_pending_disambiguation()
    with pytest.raises(ResourceIntegrityError):
        assistant.handle_message("Я ещё не импортировал", now=_NOW)

    write_reqs = [
        req
        for req in transport.requests[req_idx:]
        if req.method in {"POST", "PATCH", "PUT", "DELETE"}
    ]
    assert not write_reqs
    assert db_file.sheets == sheets_before

    # Owner change also blocks pending disambiguation reads/writes.
    db_file.parents = [setup.settings.folder_id]
    db_file.owner = "stranger@example.com"
    req_idx2 = len(transport.requests)
    with pytest.raises(ResourceIntegrityError):
        backend.save_pending_disambiguation(("exp-1",))
    with pytest.raises(ResourceIntegrityError):
        backend.load_pending_disambiguation()
    assert not [
        req
        for req in transport.requests[req_idx2:]
        if req.method in {"POST", "PATCH", "PUT", "DELETE"}
    ]


def test_p0_3_pending_disambiguation_isolated_by_chat_scope_in_sheets() -> None:
    transport = FakeGoogleTransport()
    backend1 = GoogleDriveSheetsBackend(transport)
    setup = backend1.setup_workspace(owner=_OWNER, now=_NOW)

    backend1.save_pending_disambiguation(("exp-1", "exp-2"), chat_scope="scope-1")
    backend1.save_pending_disambiguation(("exp-3",), chat_scope="scope-2")

    # Concurrent card commit from another backend instance must preserve all scopes.
    backend2 = GoogleDriveSheetsBackend(transport)
    connected2 = backend2.connect_existing(owner=_OWNER)
    assert connected2 is not None
    card1 = _make_rich_card()
    backend2.commit_state(replace(connected2, cards=(card1,)))

    reader = GoogleDriveSheetsBackend(transport, settings=setup.settings)
    assert reader.load_pending_disambiguation(chat_scope="scope-1") == (
        "exp-1",
        "exp-2",
    )
    assert reader.load_pending_disambiguation(chat_scope="scope-2") == ("exp-3",)
    assert reader.load_pending_disambiguation(chat_scope="scope-other") == ()

    # Clearing scope-1 leaves scope-2 untouched.
    reader.save_pending_disambiguation((), chat_scope="scope-1")
    assert reader.load_pending_disambiguation(chat_scope="scope-1") == ()
    assert reader.load_pending_disambiguation(chat_scope="scope-2") == ("exp-3",)

    # Legacy pending_disambiguation_export_ids key works when chat_scope == "" and
    # no Settings!L:N entry exists for chat_scope == "".
    db_file = transport.files[setup.settings.database_id]
    db_file.sheets["Settings"].append([
        "pending_disambiguation_export_ids",
        "exp-legacy-a|exp-legacy-b",
        _NOW.isoformat(),
    ])
    assert reader.load_pending_disambiguation(chat_scope="") == (
        "exp-legacy-a",
        "exp-legacy-b",
    )
    assert reader.load_pending_disambiguation(chat_scope="scope-2") == ("exp-3",)


def test_p1_1_concurrent_write_between_settings_and_log_read() -> None:
    transport = FakeGoogleTransport()
    reader = GoogleDriveSheetsBackend(transport)
    setup = reader.setup_workspace(owner=_OWNER, now=_NOW)
    writer = GoogleDriveSheetsBackend(transport, settings=setup.settings)
    card1 = _make_rich_card()

    hook_fired = False
    hook_lock = threading.Lock()

    def _concurrent_commit_before_log(_request: HttpRequest) -> None:
        nonlocal hook_fired
        with hook_lock:
            if hook_fired:
                return
            hook_fired = True
        writer_state = writer.load_state()
        writer.commit_state(replace(writer_state, cards=(card1,)))

    transport.before_read_commit_log_hook = _concurrent_commit_before_log
    try:
        loaded = reader.load_state()
    finally:
        transport.before_read_commit_log_hook = None

    assert hook_fired is True
    assert loaded.revision == 1
    assert {c.card_id for c in loaded.cards} == {card1.card_id}


def test_p1_2_restore_deleted_csv_recovers_after_failed_cleanup() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    card1 = _make_rich_card()
    backend.commit_state(replace(backend.load_state(), cards=(card1,)))
    old_link = backend.rebuild_csv()

    # Delete ReWord.csv permanently.
    transport.files.pop(setup.settings.csv_file_id)

    # First attempt: drive_upload_multipart succeeds, then commit_state fails AND
    # Drive stays offline so best-effort cleanup (drive_patch_metadata) ALSO fails!
    def _drop_network_on_append(_request: HttpRequest) -> None:
        transport.raise_os_error = True
        msg = "Simulated network outage during commit_state after CSV upload"
        raise OSError(msg)

    transport.before_append_hook = _drop_network_on_append
    with pytest.raises(DriveUnavailableError):
        backend.restore_deleted_csv(confirmed=True)
    transport.before_append_hook = None
    transport.raise_os_error = False

    # First attempt leaves only a staged .tmp file, NEVER a colliding ReWord.csv.
    colliding_csvs = [
        f
        for f in transport.files.values()
        if not f.trashed
        and f.name == "ReWord.csv"
        and setup.settings.folder_id in f.parents
    ]
    assert not colliding_csvs

    # Retry succeeds, commits a new CSV, renames it to ReWord.csv, and rebuilds CSV.
    new_link, changed = backend.restore_deleted_csv(confirmed=True)
    assert changed is True
    assert new_link != old_link
    restored_id = backend.load_state().settings.csv_file_id
    assert transport.files[restored_id].name == "ReWord.csv"
    assert new_link == f"https://drive.google.com/uc?export=download&id={restored_id}"
    assert backend.get_verified_csv_link() == new_link
    assert parse_cards(backend.read_csv(), strict_quoting=True) == (
        card1.current_version.payload,
    )

    # Both empty AND non-empty stranger ReWord.csv files MUST raise integrity error!
    for impostor_id, impostor_body in (
        ("impostor-empty-csv", b""),
        ("impostor-nonempty-csv", b"DO_NOT_OVERWRITE"),
    ):
        current_csv_id = backend.load_state().settings.csv_file_id
        transport.files.pop(current_csv_id)
        impostor = _FakeDriveFile(
            file_id=impostor_id,
            name="ReWord.csv",
            mime_type=_CSV_MIME,
            owner=_OWNER,
            parents=[setup.settings.folder_id],
            content=impostor_body,
        )
        transport.files[impostor.file_id] = impostor
        with pytest.raises(ResourceIntegrityError):
            backend.restore_deleted_csv(confirmed=True)
        assert impostor.content == impostor_body
        transport.files.pop(impostor.file_id)
        _, _ = backend.restore_deleted_csv(confirmed=True)


def test_p0_1_csv_restore_post_append_failure_never_blocks_status_or_setup() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)
    card1 = _make_rich_card()
    backend.commit_state(replace(backend.load_state(), cards=(card1,)))
    old_link = backend.rebuild_csv()

    transport.files.pop(setup.settings.csv_file_id)

    # Fail batchUpdate AFTER Settings!E:J already appended the new csv_file_id!
    transport.raise_os_error_on_batch_update = True
    with pytest.raises(DriveUnavailableError):
        backend.restore_deleted_csv(confirmed=True)
    transport.raise_os_error_on_batch_update = False

    # status, connect_existing, setup_workspace, and retry MUST all work cleanly!
    fresh_reader = GoogleDriveSheetsBackend(transport)
    connected = fresh_reader.connect_existing(owner=_OWNER)
    assert connected is not None
    assert connected.settings.csv_file_id != setup.settings.csv_file_id
    committed_csv = transport.files[connected.settings.csv_file_id]
    assert committed_csv.trashed is False

    status_asst = ReWordAssistant(fresh_reader, chat_id="status-chat", owner=_OWNER)
    _, status_resp = status_asst.status(now=_NOW)
    assert status_resp.queue_size == 1

    fresh_setup = GoogleDriveSheetsBackend(transport).setup_workspace(
        owner=_OWNER, now=_NOW
    )
    assert fresh_setup.settings.csv_file_id == committed_csv.file_id
    assert fresh_setup.settings.csv_link != old_link
    assert transport.files[committed_csv.file_id].name == "ReWord.csv"
    assert parse_cards(fresh_reader.read_csv(), strict_quoting=True) == (
        card1.current_version.payload,
    )


def test_p0_2_concurrent_csv_restore_never_trashes_winner_file() -> None:
    transport = FakeGoogleTransport()
    backend1 = GoogleDriveSheetsBackend(transport)
    setup = backend1.setup_workspace(owner=_OWNER, now=_NOW)
    card1 = _make_rich_card()
    backend1.commit_state(replace(backend1.load_state(), cards=(card1,)))
    old_link = backend1.rebuild_csv()

    backend2 = GoogleDriveSheetsBackend(transport, settings=setup.settings)
    transport.files.pop(setup.settings.csv_file_id)

    barrier = threading.Barrier(2)

    def _sync_before_commit(_state: WorkspaceState) -> None:
        barrier.wait(timeout=5)

    backend1.set_before_commit_hook(_sync_before_commit)
    backend2.set_before_commit_hook(_sync_before_commit)

    results: list[tuple[str, bool]] = []
    errors: list[Exception] = []
    res_lock = threading.Lock()

    def _run_restore(b: GoogleDriveSheetsBackend) -> None:
        try:
            res = b.restore_deleted_csv(confirmed=True)
            with res_lock:
                results.append(res)
        except Exception as exc:  # ruff: ignore[catch-exception-or-base-exception]
            with res_lock:
                errors.append(exc)

    threads = [
        threading.Thread(target=_run_restore, args=(b,)) for b in (backend1, backend2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors
    assert len(results) == _EXPECTED_CONCURRENT_CARDS
    assert results[0][0] == results[1][0]
    assert results[0][0] != old_link
    assert results[0][1] is True
    assert results[1][1] is True

    winner_id = backend1.load_state().settings.csv_file_id
    assert transport.files[winner_id].trashed is False
    assert transport.files[winner_id].name == "ReWord.csv"
    assert parse_cards(backend1.read_csv(), strict_quoting=True) == (
        card1.current_version.payload,
    )
    active_csvs = [
        f
        for f in transport.files.values()
        if not f.trashed
        and f.mime_type == _CSV_MIME
        and setup.settings.folder_id in f.parents
    ]
    assert [f.file_id for f in active_csvs] == [winner_id]


def test_p0_5_concurrent_chat_disambiguation_saves_never_overwrite_each_other() -> None:
    transport = FakeGoogleTransport()
    setup = GoogleDriveSheetsBackend(transport).setup_workspace(owner=_OWNER, now=_NOW)

    b1 = GoogleDriveSheetsBackend(transport, settings=setup.settings)
    b2 = GoogleDriveSheetsBackend(transport, settings=setup.settings)
    chat1 = ReWordAssistant(b1, chat_id="concurrent-chat-1", owner=_OWNER)
    chat2 = ReWordAssistant(b2, chat_id="concurrent-chat-2", owner=_OWNER)

    chat1.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-cdis-1",
        now=_NOW,
    )
    chat1.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-cdis-2",
        now=_NOW + timedelta(minutes=1),
    )
    exp1_id, exp2_id = (exp.export_id for exp in b1.load_state().exports[:2])

    barrier = threading.Barrier(2)
    barrier_hits: list[int] = []

    def _sync_append(request: HttpRequest) -> None:
        if "Settings!L:N:append" in urllib.parse.unquote(request.url):
            barrier_hits.append(1)
            barrier.wait(timeout=5)

    transport.before_append_hook = _sync_append
    errors: list[Exception] = []

    def _save_scope(
        b: GoogleDriveSheetsBackend, ids: tuple[str, ...], scope: str
    ) -> None:
        try:
            b.save_pending_disambiguation(ids, chat_scope=scope)
        except Exception as exc:  # ruff: ignore[catch-exception-or-base-exception]
            errors.append(exc)

    scope1 = hashlib.sha256(b"concurrent-chat-1").hexdigest()[:16]
    scope2 = hashlib.sha256(b"concurrent-chat-2").hexdigest()[:16]

    threads = [
        threading.Thread(target=_save_scope, args=(b1, (exp1_id, exp2_id), scope1)),
        threading.Thread(
            target=_save_scope, args=(b2, (exp1_id, exp2_id, "exp-3"), scope2)
        ),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    transport.before_append_hook = None

    assert not errors
    assert len(barrier_hits) == _EXPECTED_CONCURRENT_CARDS
    assert b1.load_pending_disambiguation(chat_scope=scope1) == (exp1_id, exp2_id)
    assert b2.load_pending_disambiguation(chat_scope=scope2) == (
        exp1_id,
        exp2_id,
        "exp-3",
    )

    # Chat 2 adds a 3rd card; Chat 1 replies "Последнюю" -> staleness MUST fire!
    chat2.add_expression(
        CardDraftRequest(raw_expression="to double-check"),
        operation_id="op-cdis-3",
        now=_NOW + timedelta(minutes=2),
    )
    stale = chat1.handle_message("Последнюю", now=_NOW + timedelta(minutes=3))
    assert stale.wrote_state is False
    assert stale.needs_clarification is True
    assert len(chat1.get_queue()) == _EXPECTED_VERSION_HISTORY_COUNT


def test_p0_3_confirm_with_skips_persists_across_sheets_disambiguation_reply() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    backend.setup_workspace(owner=_OWNER, now=_NOW)

    chat1 = ReWordAssistant(backend, chat_id="sheets-skip-chat", owner=_OWNER)
    chat1.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-shskip-1",
        now=_NOW,
    )
    chat1.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-shskip-2",
        now=_NOW + timedelta(minutes=1),
    )

    ask = chat1.handle_message(
        "Импортировал всё, кроме to wrap up", now=_NOW + timedelta(minutes=2)
    )
    assert ask.wrote_state is False
    assert ask.needs_clarification is True

    # Fresh backend / process replies "Последнюю" -> MUST keep "to wrap up" in queue!
    fresh_backend = GoogleDriveSheetsBackend(transport)
    assert fresh_backend.connect_existing(owner=_OWNER) is not None
    fresh_chat = ReWordAssistant(
        fresh_backend, chat_id="sheets-skip-chat", owner=_OWNER
    )
    confirm = fresh_chat.handle_message(
        "Последнюю", operation_id="op-shskip-conf", now=_NOW + timedelta(minutes=3)
    )
    assert confirm.wrote_state is True
    assert confirm.queue_size == 1
    assert [c.current_version.payload.study_form for c in fresh_chat.get_queue()] == [
        "to wrap up"
    ]
    assert [
        c.study_form for c in parse_cards(fresh_backend.read_csv(), strict_quoting=True)
    ] == ["to wrap up"]


def test_standards_p1_unknown_skip_pii_never_written_to_sheets() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    chat = ReWordAssistant(backend, chat_id="pii-guard-chat", owner=_OWNER)
    chat.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-pii-1",
        now=_NOW,
    )
    chat.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-pii-2",
        now=_NOW + timedelta(minutes=1),
    )

    req_before = len(transport.requests)
    pii_phrase = "Импортировал всё, кроме sample@example.invalid"
    resp = chat.handle_message(pii_phrase, now=_NOW + timedelta(minutes=2))
    assert resp.wrote_state is False
    assert resp.needs_clarification is True
    assert len(chat.get_queue()) == _EXPECTED_CONCURRENT_CARDS

    # Zero writes to Sheets/Drive when an unknown skip expression is rejected.
    write_reqs = [
        req
        for req in transport.requests[req_before:]
        if req.method in {"POST", "PATCH", "PUT", "DELETE"}
    ]
    assert not write_reqs

    db_file = transport.files[setup.settings.database_id]
    all_cells = "\n".join(
        "\t".join(row) for rows in db_file.sheets.values() for row in rows
    )
    assert "sample@example.invalid" not in all_cells

    # Even for a valid skip, Settings!L:N persists ONLY opaque card_id (no study_form).
    valid_ask = chat.handle_message(
        "Импортировал всё, кроме to wrap up", now=_NOW + timedelta(minutes=3)
    )
    assert valid_ask.wrote_state is False
    assert valid_ask.needs_clarification is True
    pending_cells = "\n".join(
        "\t".join(row[_SETTINGS_PENDING_START_COL:_SETTINGS_PENDING_END_COL])
        for row in db_file.sheets["Settings"]
        if len(row) > _SETTINGS_PENDING_START_COL
    )
    assert "to wrap up" not in pending_cells
    wrap_card = next(
        c
        for c in chat.get_queue()
        if c.current_version.payload.study_form == "to wrap up"
    )
    assert wrap_card.card_id in pending_cells


def test_p0_1_concurrent_rebuild_csv_and_restore_never_corrupts_settings() -> None:
    transport = FakeGoogleTransport()
    b_restore = GoogleDriveSheetsBackend(transport)
    setup = b_restore.setup_workspace(owner=_OWNER, now=_NOW)
    card1 = _make_rich_card()
    b_restore.commit_state(replace(b_restore.load_state(), cards=(card1,)))
    old_link = b_restore.rebuild_csv()

    b_rebuild = GoogleDriveSheetsBackend(transport, settings=setup.settings)
    old_csv_id = setup.settings.csv_file_id
    restore_done = False

    # Semantically hook right after write_csv's media read-back (alt=media),
    # right before write_csv persists SYNCED — delete old CSV and restore a new one!
    def _restore_after_media_read(request: HttpRequest, _resp: HttpResponse) -> None:
        nonlocal restore_done
        if (
            not restore_done
            and request.method == "GET"
            and f"/drive/v3/files/{old_csv_id}" in request.url
            and "alt=media" in request.url
        ):
            restore_done = True
            transport.files.pop(old_csv_id)
            b_restore.restore_deleted_csv(confirmed=True)

    transport.after_request_hook = _restore_after_media_read
    try:
        with pytest.raises(CsvWriteError):
            b_rebuild.rebuild_csv()
    finally:
        transport.after_request_hook = None

    assert restore_done is True

    # Subsequent connect_existing, status, setup_workspace, and read_csv MUST succeed
    # and never return the stale link to the deleted CSV!
    fresh = GoogleDriveSheetsBackend(transport)
    connected = fresh.connect_existing(owner=_OWNER)
    assert connected is not None
    assert connected.settings.csv_file_id != old_csv_id
    assert connected.settings.csv_link != old_link
    _, status_resp = ReWordAssistant(fresh, chat_id="s", owner=_OWNER).status(now=_NOW)
    assert status_resp.queue_size == 1
    assert status_resp.csv_link == connected.settings.csv_link
    re_setup = GoogleDriveSheetsBackend(transport).setup_workspace(
        owner=_OWNER, now=_NOW
    )
    assert re_setup.settings.csv_file_id == connected.settings.csv_file_id
    assert re_setup.csv_verified is True
    assert parse_cards(fresh.read_csv(), strict_quoting=True) == (
        card1.current_version.payload,
    )


def test_p0_2_concurrent_setup_and_restore_never_creates_duplicate_csv() -> None:
    transport = FakeGoogleTransport()
    b_restore = GoogleDriveSheetsBackend(transport)
    setup = b_restore.setup_workspace(owner=_OWNER, now=_NOW)
    card1 = _make_rich_card()
    b_restore.commit_state(replace(b_restore.load_state(), cards=(card1,)))
    b_restore.rebuild_csv()

    old_csv_id = setup.settings.csv_file_id
    transport.files.pop(old_csv_id)

    # True 2-thread race: Thread 1 (setup_workspace) reads stale folder + old_csv_id,
    # pauses right at sheets_ensure_tabs (GET /v4/spreadsheets/{db_id}) BEFORE
    # _init_or_reuse_remote_state; Thread 2 completes restore_deleted_csv committing
    # csv_new; Thread 1 resumes and MUST NOT revert csv_new to old_csv_id!
    setup_at_tabs = threading.Event()
    restore_finished = threading.Event()
    setup_results: list[tuple[str, bool]] = []
    errors: list[Exception] = []

    def _pause_setup_before_init(request: HttpRequest, _resp: HttpResponse) -> None:
        if (
            not setup_at_tabs.is_set()
            and request.method == "GET"
            and "sheets.properties" in urllib.parse.unquote(request.url)
        ):
            setup_at_tabs.set()
            assert restore_finished.wait(timeout=5)

    transport.after_request_hook = _pause_setup_before_init

    def _run_setup() -> None:
        try:
            res = GoogleDriveSheetsBackend(transport).setup_workspace(
                owner=_OWNER, now=_NOW
            )
            setup_results.append((res.settings.csv_file_id, res.csv_verified))
        except Exception as exc:  # ruff: ignore[catch-exception-or-base-exception]
            errors.append(exc)

    setup_thread = threading.Thread(target=_run_setup)
    setup_thread.start()
    assert setup_at_tabs.wait(timeout=5)
    try:
        new_link, changed = b_restore.restore_deleted_csv(confirmed=True)
        assert changed is True
    finally:
        restore_finished.set()
        setup_thread.join(timeout=10)
        transport.after_request_hook = None

    assert not errors
    restored_id = b_restore.load_state().settings.csv_file_id
    assert restored_id != old_csv_id
    assert setup_results == [(restored_id, True)]
    assert [
        f.file_id
        for f in transport.files.values()
        if not f.trashed
        and f.mime_type == _CSV_MIME
        and setup.settings.folder_id in f.parents
    ] == [restored_id]
    assert transport.files[restored_id].name == "ReWord.csv"

    # Follow-up status and setup MUST succeed cleanly with the restored link!
    fresh = GoogleDriveSheetsBackend(transport)
    assert fresh.connect_existing(owner=_OWNER) is not None
    assert (
        ReWordAssistant(fresh, chat_id="s2", owner=_OWNER).status(now=_NOW)[1].csv_link
        == new_link
    )
    re_setup = GoogleDriveSheetsBackend(transport).setup_workspace(
        owner=_OWNER, now=_NOW
    )
    assert re_setup.csv_verified is True
    assert re_setup.settings.csv_link == new_link
    assert parse_cards(b_restore.read_csv(), strict_quoting=True) == (
        card1.current_version.payload,
    )


def test_p1_deleted_csv_with_empty_queue_never_reports_verified_link() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)
    assert backend.load_state().cards == ()

    # Permanently delete ReWord.csv while queue is empty!
    transport.files.pop(setup.settings.csv_file_id)

    fresh_backend = GoogleDriveSheetsBackend(transport)
    asst = ReWordAssistant(fresh_backend, chat_id="empty-del", owner=_OWNER)
    res, resp = asst.setup(now=_NOW)
    assert res.csv_verified is False
    assert resp.csv_link is None
    assert resp.csv_stale is True
    assert fresh_backend.get_verified_csv_link() is None


def test_p1_legacy_7efb974_skipped_expressions_preserved_after_upgrade() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)

    chat_id = "upgrade-skip-chat"
    chat = ReWordAssistant(backend, chat_id=chat_id, owner=_OWNER)
    chat.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-upg-1",
        now=_NOW,
    )
    chat.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-upg-2",
        now=_NOW + timedelta(minutes=1),
    )
    exp1_id, exp2_id = (exp.export_id for exp in backend.load_state().exports[:2])

    # Inject a genuine 7efb974-format Settings!L:N entry using "skipped_expressions".
    scope = hashlib.sha256(chat_id.encode("utf-8")).hexdigest()[:16]
    legacy_obj: dict[str, list[str]] = {
        "export_ids": [exp1_id, exp2_id],
        "skipped_expressions": ["to wrap up"],
    }
    legacy_payload = json_dumps(legacy_obj, ensure_ascii=False, separators=(",", ":"))
    db_file = transport.files[setup.settings.database_id]
    row = [""] * _SETTINGS_PENDING_END_COL
    row[_SETTINGS_PENDING_START_COL] = scope
    row[_SETTINGS_PENDING_START_COL + 1] = legacy_payload
    row[_SETTINGS_PENDING_START_COL + 2] = "pend-legacy7efb"
    db_file.sheets["Settings"].append(row)

    # Fresh assistant on new version replies "Последнюю" -> "to wrap up" MUST remain!
    upgraded_backend = GoogleDriveSheetsBackend(transport)
    assert upgraded_backend.connect_existing(owner=_OWNER) is not None
    upgraded_chat = ReWordAssistant(upgraded_backend, chat_id=chat_id, owner=_OWNER)
    confirm = upgraded_chat.handle_message(
        "Последнюю", operation_id="op-upg-conf", now=_NOW + timedelta(minutes=2)
    )
    assert confirm.wrote_state is True
    assert confirm.queue_size == 1
    assert [
        c.current_version.payload.study_form for c in upgraded_chat.get_queue()
    ] == ["to wrap up"]
    assert [
        c.study_form
        for c in parse_cards(upgraded_backend.read_csv(), strict_quoting=True)
    ] == ["to wrap up"]


def test_p1_moved_staged_csv_never_renamed_by_setup() -> None:
    transport = FakeGoogleTransport()
    backend = GoogleDriveSheetsBackend(transport)
    setup = backend.setup_workspace(owner=_OWNER, now=_NOW)
    card1 = _make_rich_card()
    backend.commit_state(replace(backend.load_state(), cards=(card1,)))
    backend.rebuild_csv()

    transport.files.pop(setup.settings.csv_file_id)

    # Interrupt restore after Settings!E:J append so staged .tmp CSV is committed
    # but NOT yet renamed to ReWord.csv.
    transport.raise_os_error_on_batch_update = True
    with pytest.raises(DriveUnavailableError):
        backend.restore_deleted_csv(confirmed=True)
    transport.raise_os_error_on_batch_update = False

    staged_files = [
        f
        for f in transport.files.values()
        if not f.trashed and f.name.startswith(".ReWord.csv.restore-")
    ]
    assert len(staged_files) == 1
    staged_file = staged_files[0]
    original_staged_name = staged_file.name

    # Move staged CSV outside ReWord/ folder!
    staged_file.parents = ["external-folder"]
    req_before = len(transport.requests)

    with pytest.raises(ResourceIntegrityError):
        GoogleDriveSheetsBackend(transport).setup_workspace(owner=_OWNER, now=_NOW)

    # MUST NOT rename or issue any mutating request on the moved file!
    assert staged_file.name == original_staged_name
    write_reqs = [
        req
        for req in transport.requests[req_before:]
        if req.method in {"POST", "PATCH", "PUT", "DELETE"}
    ]
    assert not write_reqs


def test_p1_setup_never_returns_verified_link_for_stale_csv_after_concurrent_add() -> (
    None
):
    transport = FakeGoogleTransport()
    chat1_backend = GoogleDriveSheetsBackend(transport)
    chat1 = ReWordAssistant(chat1_backend, chat_id="setup-c1", owner=_OWNER)
    chat1.setup(now=_NOW)
    chat1.add_expression(
        CardDraftRequest(raw_expression="to follow up on"),
        operation_id="op-sc1",
        now=_NOW,
    )
    chat1.add_expression(
        CardDraftRequest(raw_expression="to wrap up"),
        operation_id="op-sc2",
        now=_NOW + timedelta(minutes=1),
    )

    chat2_backend = GoogleDriveSheetsBackend(transport)
    assert chat2_backend.connect_existing(owner=_OWNER) is not None
    chat2 = ReWordAssistant(chat2_backend, chat_id="setup-c2", owner=_OWNER)
    csv_id = chat1_backend.load_state().settings.csv_file_id
    setup_backend = GoogleDriveSheetsBackend(transport)

    # During setup's CSV download check, Chat 2 adds a 3rd card and CSV write fails!
    added_third = False

    def _add_third_during_setup(request: HttpRequest, _resp: HttpResponse) -> None:
        nonlocal added_third
        if (
            not added_third
            and request.method == "GET"
            and f"/drive/v3/files/{csv_id}" in request.url
            and "alt=media" in request.url
        ):
            added_third = True
            chat2_backend.faults.fail_csv_write = True
            chat2.add_expression(
                CardDraftRequest(raw_expression="to double-check"),
                operation_id="op-sc3",
                now=_NOW + timedelta(minutes=2),
            )
            setup_backend.faults.fail_csv_write = True

    transport.after_request_hook = _add_third_during_setup
    try:
        setup_res, setup_resp = ReWordAssistant(
            setup_backend, chat_id="setup-runner", owner=_OWNER
        ).setup(now=_NOW + timedelta(minutes=3))
    finally:
        transport.after_request_hook = None
        setup_backend.faults.fail_csv_write = False

    assert added_third is True
    assert setup_resp.queue_size == _EXPECTED_VERSION_HISTORY_COUNT
    assert setup_res.csv_verified is False
    assert setup_resp.csv_link is None
    assert setup_resp.csv_stale is True
    assert len(parse_cards(transport.files[csv_id].content.decode("utf-8"))) == (
        _EXPECTED_CONCURRENT_CARDS
    )


def test_p1_rebuild_csv_race_right_before_batch_update_never_returns_deleted_link() -> (
    None
):
    transport = FakeGoogleTransport()
    b_restore = GoogleDriveSheetsBackend(transport)
    setup = b_restore.setup_workspace(owner=_OWNER, now=_NOW)
    card1 = _make_rich_card()
    b_restore.commit_state(replace(b_restore.load_state(), cards=(card1,)))
    old_link = b_restore.rebuild_csv()

    b_rebuild = GoogleDriveSheetsBackend(transport, settings=setup.settings)
    old_csv_id = setup.settings.csv_file_id
    raced = False

    # Restore completes in the exact window right BEFORE b_rebuild's values:batchUpdate!
    def _restore_before_batch_update(_request: HttpRequest) -> None:
        nonlocal raced
        if not raced:
            raced = True
            transport.before_batch_update_hook = None
            transport.files.pop(old_csv_id)
            b_restore.restore_deleted_csv(confirmed=True)

    transport.before_batch_update_hook = _restore_before_batch_update
    try:
        with pytest.raises(CsvWriteError):
            b_rebuild.rebuild_csv()
    finally:
        transport.before_batch_update_hook = None

    assert raced is True
    fresh = GoogleDriveSheetsBackend(transport)
    connected = fresh.connect_existing(owner=_OWNER)
    assert connected is not None
    assert connected.settings.csv_file_id != old_csv_id
    assert connected.settings.csv_link != old_link
    assert fresh.get_verified_csv_link() == connected.settings.csv_link
