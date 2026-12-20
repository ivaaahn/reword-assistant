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
_EXPECTED_CSV_FIELD_COUNT = 7
_MIN_SETTINGS_ROW_COLS = 2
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


class FakeGoogleTransport:
    """Thread-safe in-process fake Google Drive v3 + Sheets v4 HTTP server."""

    def __init__(self, *, owner: str = _OWNER) -> None:
        self.owner = owner
        self._lock = threading.RLock()
        self.files: dict[str, _FakeDriveFile] = {}
        self.requests: list[HttpRequest] = []
        self.raise_os_error = False
        self.raise_os_error_on_batch_update = False
        self.force_status_code: int | None = None
        self.corrupt_next_csv_download = False
        self.before_batch_update_hook: Callable[[HttpRequest], None] | None = None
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

    def send(self, request: HttpRequest) -> HttpResponse:
        with self._lock:
            self.requests.append(request)
            if self.raise_os_error:
                msg = "Simulated network outage"
                raise OSError(msg)
            if self.force_status_code is not None:
                return _json_resp(
                    self.force_status_code, {"error": {"code": self.force_status_code}}
                )

            parsed = urllib.parse.urlsplit(request.url)
            query = urllib.parse.parse_qs(parsed.query)
            if parsed.netloc == "www.googleapis.com":
                return self._route_drive(request, parsed.path, query)
            if parsed.netloc == "sheets.googleapis.com":
                return self._route_sheets(request, parsed.path)
            return _json_resp(HTTPStatus.NOT_FOUND, {"error": "unknown host"})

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
        if sub.startswith("values/") and request.method == "GET":
            range_str = urllib.parse.unquote(sub.removeprefix("values/"))
            sheet_name = range_str.split("!", 1)[0]
            return _json_resp(
                HTTPStatus.OK,
                {"range": range_str, "values": rec.sheets.get(sheet_name, [])},
            )
        return _json_resp(HTTPStatus.NOT_FOUND, {"error": "unknown values path"})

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

    def _check_expected_revision_header(
        self, request: HttpRequest, rec: _FakeDriveFile
    ) -> HttpResponse | None:
        expected_header = next(
            (
                val
                for key, val in request.headers.items()
                if key.lower() == "x-expected-revision"
            ),
            None,
        )
        if expected_header is None:
            return None
        try:
            expected_rev = int(expected_header)
        except ValueError:
            return _json_resp(
                HTTPStatus.BAD_REQUEST, {"error": "invalid X-Expected-Revision"}
            )
        current_rev = self._read_current_revision(rec)
        if current_rev is not None and current_rev != expected_rev:
            return _json_resp(
                HTTPStatus.PRECONDITION_FAILED,
                {
                    "error": {
                        "code": int(HTTPStatus.PRECONDITION_FAILED),
                        "actual_revision": current_rev,
                    }
                },
            )
        return None

    def _handle_values_batch_update(
        self, request: HttpRequest, rec: _FakeDriveFile
    ) -> HttpResponse:
        if self.before_batch_update_hook is not None:
            self.before_batch_update_hook(request)
        if self.raise_os_error_on_batch_update:
            msg = "Simulated network failure during values:batchUpdate"
            raise OSError(msg)

        conflict_resp = self._check_expected_revision_header(request, rec)
        if conflict_resp is not None:
            return conflict_resp

        payload = expect_object(
            parse_json(request.body.decode("utf-8")), context="batchUpdate"
        )
        pending_updates: list[tuple[str, list[list[str]]]] = []
        for item in expect_array(payload.get("data", []), context="data"):
            item_obj = expect_object(item, context="value_range")
            sheet_name = expect_str(item_obj["range"], context="range").split("!", 1)[0]
            rows = [
                [expect_str(cell, context="cell") for cell in expect_array(r)]
                for r in expect_array(item_obj["values"], context="values")
            ]
            pending_updates.append((sheet_name, rows))
        for sheet_name, rows in pending_updates:
            existing_rows = rec.sheets.get(sheet_name, [])
            updated_rows = list(rows)
            if len(existing_rows) > len(updated_rows):
                updated_rows.extend(existing_rows[len(updated_rows) :])
            rec.sheets[sheet_name] = updated_rows
        return _json_resp(HTTPStatus.OK, {"spreadsheetId": rec.file_id})

    @staticmethod
    def _read_current_revision(rec: _FakeDriveFile) -> int | None:
        for row in rec.sheets.get("Settings", []):
            if len(row) >= _MIN_SETTINGS_ROW_COLS and row[0] == "state_revision":
                try:
                    return int(row[1])
                except ValueError:
                    return None
        return None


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
    assert not reloaded.history[0].chat_id
    assert reloaded.history[1].chat_id == "chatgpt-ios"
    assert not reloaded.speech_observations[0].source_chat_id
    assert reloaded.cards[0].current_version.metadata.context is not None
    assert not reloaded.cards[0].current_version.metadata.context.chat_id
    assert not reloaded.cards[0].extra_contexts[0].chat_id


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

    transport.raise_os_error_on_batch_update = True
    with pytest.raises(DriveUnavailableError):
        backend.commit_state(replace(committed, cards=(), vocabulary=()))
    transport.raise_os_error_on_batch_update = False

    assert db_file.sheets == snapshot_before_failure
    assert all("/values:batchClear" not in req.url for req in transport.requests)

    # Shrinking overwrites trailing rows with empty cells in one batchUpdate.
    shrunk = backend.commit_state(replace(committed, cards=()))
    assert shrunk.revision == _EXPECTED_CONCURRENT_REVISION
    assert len(db_file.sheets["Cards"]) >= _EXPECTED_CONCURRENT_CARDS
    assert db_file.sheets["Cards"][1] == [""] * len(db_file.sheets["Cards"][0])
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


def test_optimistic_lock_conflict_and_http_412_from_expected_revision_header() -> None:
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

    # Simulate a race between sheets_read_settings and values:batchUpdate -> HTTP 412.
    state_b_fresh = client_b.load_state()
    raced = False

    def _race_commit(request: HttpRequest) -> None:
        nonlocal raced
        if raced:
            return
        raced = True
        assert request.headers.get("X-Expected-Revision") == "1"
        client_a.commit_state(replace(committed_a, ignored=()))

    transport.before_batch_update_hook = _race_commit
    try:
        with pytest.raises(OptimisticLockError) as exc_412:
            client_b.commit_state(replace(state_b_fresh, cards=()))
    finally:
        transport.before_batch_update_hook = None
    assert exc_412.value.expected_revision == 1
    assert exc_412.value.actual_revision == _EXPECTED_CONCURRENT_REVISION
    reloaded_cards = client_a.load_state().cards
    assert len(reloaded_cards) == 1
    assert reloaded_cards[0].card_id == card_a.card_id
    assert reloaded_cards[0].current_version.payload == card_a.current_version.payload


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
    cards_sheet_forms = {row[1] for row in db_sheets["Cards"][1:] if len(row) > 1}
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
