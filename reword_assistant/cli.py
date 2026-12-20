from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from reword_assistant.assistant import AssistantResponse, ReWordAssistant
from reword_assistant.google_drive import GoogleDriveSheetsBackend, UrllibHttpTransport
from reword_assistant.storage import (
    DriveBackend,
    DriveUnavailableError,
    InMemoryDriveBackend,
    WorkspaceError,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from reword_assistant.google_drive import HttpTransport


class _CliArgs(argparse.Namespace):
    in_memory: bool = False
    owner: str = "user@example.com"
    chat_id: str = "cli"
    folder_id: str | None = None
    json_output: bool = False
    subcommand: str = ""
    text_parts: list[str]
    operation_id: str | None = None
    other_services_present: bool = False
    db_path: Path | None = None
    snapshot_id: str | None = None
    chronology_choice: str | None = None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reword-assistant", description="CLI runtime bridge for ReWord Assistant."
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Use an ephemeral InMemoryDriveBackend instead of Google Drive.",
    )
    parser.add_argument(
        "--owner",
        default="user@example.com",
        help="Workspace owner email for Google Drive resource guards.",
    )
    parser.add_argument(
        "--chat-id", default="cli", help="Client/chat identifier recorded in History."
    )
    parser.add_argument(
        "--folder-id", default=None, help="Preferred Google Drive 'ReWord' folder ID."
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit structured JSON output instead of plain text.",
    )

    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    setup_parser = subparsers.add_parser(
        "setup", help="Initialize or verify the ReWord workspace on Drive."
    )
    setup_parser.add_argument(
        "--folder-id",
        dest="folder_id",
        default=argparse.SUPPRESS,
        help="Preferred Google Drive 'ReWord' folder ID.",
    )

    subparsers.add_parser("status", help="Inspect workspace, snapshot, and CSV status.")

    cmd_parser = subparsers.add_parser(
        "command", help="Execute a natural-language assistant command."
    )
    cmd_parser.add_argument(
        "text_parts",
        nargs="+",
        metavar="TEXT",
        help="Command text to dispatch to ReWordAssistant.handle_message.",
    )
    cmd_parser.add_argument(
        "--operation-id",
        default=None,
        help="Optional idempotency key for mutating commands.",
    )
    cmd_parser.add_argument(
        "--other-services-present",
        action="store_true",
        help="Simulate a chat where other services are also connected.",
    )

    subparsers.add_parser(
        "rebuild-csv", help="Rebuild ReWord.csv from the current queue state."
    )

    snap_parser = subparsers.add_parser(
        "upload-snapshot", help="Validate and index a ReWord SQLite backup snapshot."
    )
    snap_parser.add_argument("db_path", type=Path, help="Path to SQLite snapshot.")
    snap_parser.add_argument(
        "--snapshot-id",
        default=None,
        help="Explicit snapshot identifier (defaults to file stem).",
    )
    snap_parser.add_argument(
        "--chronology-choice",
        choices=("use_new", "keep_current"),
        default=None,
        help="Resolve unclear snapshot chronology.",
    )
    return parser


def _response_to_dict(response: AssistantResponse) -> dict[str, object]:
    payload: dict[str, object] = {
        "message": response.message,
        "wrote_state": response.wrote_state,
        "needs_clarification": response.needs_clarification,
        "needs_confirmation": response.needs_confirmation,
        "queue_size": response.queue_size,
        "csv_link": response.csv_link,
        "csv_stale": response.csv_stale,
        "warnings": list(response.warnings),
        "snapshot_age_days": response.snapshot_age_days,
        "snapshot_refresh_reminder": response.snapshot_refresh_reminder,
    }
    if response.emergency_csv is not None:
        payload["emergency_csv"] = response.emergency_csv
    if response.review_page is not None:
        payload["review_page"] = {
            "total_matching": response.review_page.total_matching,
            "offset": response.review_page.offset,
            "page_size": response.review_page.page_size,
            "remaining": response.review_page.remaining,
            "items": [
                {
                    "finding_id": item.finding_id,
                    "card_ref": item.card_ref,
                    "card_version_ref": item.card_version_ref,
                    "field_name": item.field_name,
                    "original_text": item.original_text,
                    "suggested_text": item.suggested_text,
                    "reason": item.reason,
                    "severity": item.severity.value,
                    "confidence": item.confidence.value,
                    "study_priority": item.study_priority.value,
                    "decision": item.decision.value,
                }
                for item in response.review_page.items
            ],
        }
    if response.routed_to_review:
        payload["routed_to_review"] = [
            {
                "finding_id": item.finding_id,
                "field_name": item.field_name,
                "manual_edit_text": item.manual_edit_text,
            }
            for item in response.routed_to_review
        ]
    return payload


def _emit_response(
    response: AssistantResponse, *, json_output: bool, out: TextIO
) -> None:
    if json_output:
        out.write(
            json.dumps(_response_to_dict(response), ensure_ascii=False, indent=2) + "\n"
        )
        return
    out.write(response.message + "\n")
    if response.emergency_csv is not None:
        out.write("Emergency CSV:\n")
        out.write(response.emergency_csv)
        if not response.emergency_csv.endswith("\n"):
            out.write("\n")


def _dispatch_cli_subcommand(
    assistant: ReWordAssistant, args: _CliArgs
) -> AssistantResponse:
    if args.subcommand == "setup":
        _, response = assistant.setup(preferred_folder_id=args.folder_id)
        return response
    if args.subcommand == "status":
        _, response = assistant.status()
        return response
    if args.subcommand == "command":
        text = " ".join(args.text_parts).strip()
        return assistant.handle_message(
            text,
            other_services_present=args.other_services_present,
            operation_id=args.operation_id,
        )
    if args.subcommand == "rebuild-csv":
        return assistant.rebuild_csv()
    if args.subcommand == "upload-snapshot":
        if args.db_path is None:
            msg = "Missing snapshot database path"
            raise ValueError(msg)
        snap_id = args.snapshot_id or args.db_path.stem
        upload = assistant.upload_snapshot(
            args.db_path, snapshot_id=snap_id, chronology_choice=args.chronology_choice
        )
        return upload.response
    msg = f"Unsupported subcommand: {args.subcommand}"
    raise ValueError(msg)


def _execute_cli(
    args: _CliArgs, *, backend: DriveBackend | None, transport: HttpTransport | None
) -> AssistantResponse:
    active_backend: DriveBackend
    if backend is not None:
        active_backend = backend
    elif args.in_memory:
        active_backend = InMemoryDriveBackend()
    else:
        active_transport = transport if transport is not None else UrllibHttpTransport()
        active_backend = GoogleDriveSheetsBackend(active_transport)

    assistant = ReWordAssistant(active_backend, chat_id=args.chat_id, owner=args.owner)
    if args.subcommand != "setup":
        if backend is None and args.in_memory:
            active_backend.setup_workspace(
                owner=args.owner,
                now=datetime.now(tz=UTC),
                preferred_folder_id=args.folder_id,
            )
        elif isinstance(active_backend, GoogleDriveSheetsBackend):
            try:
                active_backend.connect_existing(
                    owner=args.owner, preferred_folder_id=args.folder_id
                )
            except DriveUnavailableError:
                if args.subcommand != "command":
                    raise
                active_backend.faults.drive_unavailable = True

    return _dispatch_cli_subcommand(assistant, args)


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    backend: DriveBackend | None = None,
    transport: HttpTransport | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Execute the ReWord Assistant CLI with pluggable backend or transport.

    Returns:
        Exit code 0 on success, 1 on workspace or argument errors.

    """
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = _build_parser()
    empty_parts: list[str] = []
    args = _CliArgs(text_parts=empty_parts)
    parser.parse_args(list(argv) if argv is not None else None, namespace=args)

    try:
        response = _execute_cli(args, backend=backend, transport=transport)
    except (WorkspaceError, OSError, ValueError) as exc:
        if args.json_output:
            error_payload: dict[str, str] = {"error": str(exc)}
            err.write(json.dumps(error_payload, ensure_ascii=False) + "\n")
        else:
            err.write(f"Error: {exc}\n")
        return 1

    _emit_response(response, json_output=args.json_output, out=out)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ReWord Assistant.

    Returns:
        Exit code 0 on success, 1 on error.

    """
    return run_cli(argv)


__all__ = ["main", "run_cli"]

if __name__ == "__main__":
    raise SystemExit(main())
