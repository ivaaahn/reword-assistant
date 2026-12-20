import urllib.parse
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from http import HTTPStatus
from json import dumps as json_dumps

import pytest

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
    OptimisticLockError,
    ResourceIntegrityError,
    WorkspaceError,
    WorkspaceState,
)

_NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
_OWNER = "user@example.com"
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
    """Deterministic in-process fake Google Drive v3 + Sheets v4 HTTP server."""

    def __init__(self, *, owner: str = _OWNER) -> None:
        self.owner = owner
        self.files: dict[str, _FakeDriveFile] = {}
        self.requests: list[HttpRequest] = []
        self.raise_os_error = False
        self.force_status_code: int | None = None
        self.corrupt_next_csv_download = False
        self._seq = 0

    def next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq}"

    def add_folder(
        self, name: str, *, parents: list[str] | None = None, owner: str | None = None
    ) -> _FakeDriveFile:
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
            payload = expect_object(
                parse_json(request.body.decode("utf-8")), context="batchClear"
            )
            for rng in expect_array(payload.get("ranges", []), context="ranges"):
                sheet_name = expect_str(rng, context="range").split("!", 1)[0]
                rec.sheets[sheet_name] = []
            return _json_resp(HTTPStatus.OK, {"spreadsheetId": rec.file_id})
        if sub == "values:batchUpdate" and request.method == "POST":
            payload = expect_object(
                parse_json(request.body.decode("utf-8")), context="batchUpdate"
            )
            for item in expect_array(payload.get("data", []), context="data"):
                item_obj = expect_object(item, context="value_range")
                sheet_name = expect_str(item_obj["range"], context="range").split(
                    "!", 1
                )[0]
                rows = [
                    [expect_str(cell, context="cell") for cell in expect_array(r)]
                    for r in expect_array(item_obj["values"], context="values")
                ]
                rec.sheets[sheet_name] = rows
            return _json_resp(HTTPStatus.OK, {"spreadsheetId": rec.file_id})
        if sub.startswith("values/") and request.method == "GET":
            range_str = urllib.parse.unquote(sub.removeprefix("values/"))
            sheet_name = range_str.split("!", 1)[0]
            return _json_resp(
                HTTPStatus.OK,
                {"range": range_str, "values": rec.sheets.get(sheet_name, [])},
            )
        return _json_resp(HTTPStatus.NOT_FOUND, {"error": "unknown values path"})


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
        chat_id="chat-1",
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
        source_chat_id="chat-1",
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
    assert reloaded == committed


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


def test_optimistic_lock_conflict_on_stale_remote_revision() -> None:
    transport = FakeGoogleTransport()
    client_a = GoogleDriveSheetsBackend(transport)
    setup = client_a.setup_workspace(owner=_OWNER, now=_NOW)
    client_b = GoogleDriveSheetsBackend(transport, settings=setup.settings)

    state_a = client_a.load_state()
    state_b = client_b.load_state()
    assert state_a.revision == 0
    assert state_b.revision == 0

    card = _make_rich_card()
    committed_a = client_a.commit_state(replace(state_a, cards=(card,)))
    assert committed_a.revision == 1

    with pytest.raises(OptimisticLockError) as exc_info:
        client_b.commit_state(replace(state_b, cards=()))
    assert exc_info.value.expected_revision == 0
    assert exc_info.value.actual_revision == 1
    assert client_a.load_state().cards == (card,)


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
