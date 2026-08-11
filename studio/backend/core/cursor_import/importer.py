# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Bring a Cursor project into Unsloth Studio: config, rules and history.

Where each piece lands, and why:

* ``.cursor/mcp.json`` -> the ``mcp_servers`` table, through the same parser and
  the same address gate the HTTP import route uses, so a stdio server that this
  host refuses is refused identically here.
* ``AGENTS.md`` and always-applied rules -> the project's ``instructions``, the
  one field Studio already applies to every turn.
* Conditional rules -> prompt library entries plus a list named for the project,
  because Studio has no glob-triggered prompt to map them onto.
* Agent transcripts -> chat threads under that project.

Everything is keyed on ids derived from the project path and the Cursor session
ids, so importing the same project twice updates the same rows instead of
duplicating them. Writes go through the storage layer rather than the HTTP API:
the point of the feature is that it works on a laptop with no server running.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from core.inference.mcp_client import is_stdio, parse_server_headers, stdio_mcp_enabled
from core.inference.mcp_config_import import (
    McpAddressError,
    normalize_headers,
    parse_mcp_config,
    validate_address,
)
from core.cursor_import.discovery import CursorSources, discover_cursor_sources
from core.cursor_import.rules import (
    CursorRule,
    build_project_instructions,
    build_prompt_text,
    read_instruction_files,
    read_rules,
)
from core.cursor_import.transcripts import CursorTranscript, read_transcript
from storage import mcp_servers_db, studio_db

# Imported threads have no model of their own: the user picks one when they
# continue the conversation, which is what an empty base model id means to the UI.
_IMPORTED_MODEL_TYPE = "base"
_IMPORTED_MODEL_ID = ""


class CursorImportError(RuntimeError):
    """Raised when the path given is not a directory we can import from."""


@dataclass
class CursorImportResult:
    """What an import did, or would do when ``dry_run`` is set."""

    project_path: str
    project_id: str
    project_name: str
    dry_run: bool = False
    instructions_chars: int = 0
    instruction_files: list[str] = field(default_factory = list)
    always_applied_rules: list[str] = field(default_factory = list)
    prompt_entries: list[str] = field(default_factory = list)
    mcp_created: list[str] = field(default_factory = list)
    mcp_skipped: list[str] = field(default_factory = list)
    threads: list[tuple[str, str]] = field(default_factory = list)
    message_count: int = 0
    tool_call_count: int = 0
    transcripts_found: int = 0
    subagent_transcripts: int = 0
    warnings: list[str] = field(default_factory = list)

    @property
    def imported_anything(self) -> bool:
        return bool(
            self.instructions_chars or self.prompt_entries or self.mcp_created or self.threads
        )


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha1("\x00".join(parts).encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:12]}"


def project_id_for(project_path: Path) -> str:
    """Deterministic project id, so a re-import updates the same project."""
    return _stable_id("cursor", str(project_path))


def _load_mcp_config(path: Path) -> tuple[object, Optional[str]]:
    try:
        return json.loads(path.read_text(encoding = "utf-8")), None
    except OSError as exc:
        return None, f"{path}: could not be read ({exc.strerror or exc})."
    except json.JSONDecodeError as exc:
        return None, f"{path}: is not valid JSON ({exc.msg} at line {exc.lineno})."


def _server_identity(address: str, headers: Optional[dict]) -> tuple:
    """What makes two MCP server rows the same server, for dedup on re-import.

    The address alone is not enough for a Cursor config: two stdio entries
    routinely share one command and differ only in their environment (two GitLab
    servers pointing at different hosts, say), and collapsing those would drop a
    server the user had.
    """
    normalized = normalize_headers(headers) or {}
    return address, tuple(sorted(normalized.items()))


def _import_mcp_servers(
    configs: list[Path], result: CursorImportResult, *, dry_run: bool, allow_stdio: Optional[bool]
) -> None:
    """Register each configured server, skipping ones already present.

    Follows ``POST /api/mcp/servers/import`` otherwise: the same address gate, one
    bad entry reported rather than raised, and OAuth forced off for stdio.
    """
    gate = stdio_mcp_enabled() if allow_stdio is None else allow_stdio
    seen = {
        _server_identity(row["url"], parse_server_headers(row))
        for row in mcp_servers_db.list_servers()
    }

    for path in configs:
        config, error = _load_mcp_config(path)
        if error:
            result.warnings.append(error)
            continue
        entries, errors = parse_mcp_config(config)
        result.warnings.extend(f"{path.name}: {message}" for message in errors)
        for entry in entries:
            try:
                address = validate_address(entry.url, allow_stdio = gate)
            except McpAddressError as exc:
                result.warnings.append(f"{entry.display_name}: {exc}")
                continue
            identity = _server_identity(address, entry.headers)
            if identity in seen:
                result.mcp_skipped.append(entry.display_name)
                continue
            seen.add(identity)
            result.mcp_created.append(entry.display_name)
            if dry_run:
                continue
            headers = normalize_headers(entry.headers)
            mcp_servers_db.create_server(
                id = uuid.uuid4().hex[:16],
                display_name = entry.display_name,
                url = address,
                headers_json = json.dumps(headers) if headers else None,
                is_enabled = entry.is_enabled,
                use_oauth = entry.use_oauth and not is_stdio(address),
            )


def _import_rules_as_prompts(
    rules: list[CursorRule],
    result: CursorImportResult,
    *,
    project_path: Path,
    project_name: str,
    now_ms: int,
    dry_run: bool,
) -> None:
    conditional = [rule for rule in rules if not rule.always_apply]
    if not conditional:
        return

    entries = [
        {
            "id": _stable_id("cursor", str(project_path), rule.source),
            "name": rule.name,
            "text": build_prompt_text(rule),
            "createdAt": now_ms,
            "updatedAt": now_ms,
        }
        for rule in conditional
    ]
    result.prompt_entries = [entry["name"] for entry in entries]
    if dry_run:
        return

    studio_db.bulk_upsert_prompt_entries(entries)
    studio_db.upsert_prompt_list(
        {
            "id": _stable_id("cursor-list", str(project_path)),
            "name": f"Cursor rules · {project_name}",
            "items": [entry["id"] for entry in entries],
            "createdAt": now_ms,
            "updatedAt": now_ms,
        }
    )


def _import_transcript(
    path: Path, result: CursorImportResult, *, project_id: str, dry_run: bool
) -> Optional[CursorTranscript]:
    session_id = path.stem
    thread_id = _stable_id("cursor-thread", session_id)
    try:
        transcript = read_transcript(path, thread_id, session_id = session_id)
    except OSError as exc:
        result.warnings.append(f"{path.name}: could not be read ({exc.strerror or exc}).")
        return None

    if transcript.is_empty:
        return None
    if dry_run:
        return transcript

    # A title, a rename and an archive are the user's to keep: the transcript's
    # first prompt never changes, so a re-import has nothing better to say than
    # whatever the chat is already called in Studio.
    existing = studio_db.get_chat_thread(thread_id) or {}
    thread = {
        "id": thread_id,
        "title": existing.get("title") or transcript.title,
        "modelType": existing.get("modelType") or _IMPORTED_MODEL_TYPE,
        "modelId": existing.get("modelId") or _IMPORTED_MODEL_ID,
        "projectId": project_id,
        "archived": bool(existing.get("archived")),
        "createdAt": transcript.created_at_ms,
        "updatedAt": transcript.updated_at_ms,
    }
    try:
        studio_db.upsert_chat_thread(thread)
    except studio_db.ChatThreadDeletedError:
        # The user deleted this conversation in Studio after a previous import.
        # Recreating it would undo a deliberate deletion.
        result.warnings.append(
            f"{transcript.title}: deleted in Studio after an earlier import; left alone."
        )
        return None

    studio_db.sync_chat_messages(thread_id, transcript.messages, prune_missing = False)
    return transcript


def import_cursor_project(
    project_path: Path,
    *,
    home: Optional[Path] = None,
    include_config: bool = True,
    include_mcp: bool = True,
    include_global_mcp: bool = False,
    include_history: bool = True,
    limit: Optional[int] = None,
    dry_run: bool = False,
    allow_stdio: Optional[bool] = None,
) -> CursorImportResult:
    """Import one Cursor project. Returns what happened; raises only on a bad path."""
    resolved = Path(project_path).expanduser()
    if not resolved.is_dir():
        raise CursorImportError(f"{project_path} is not a directory.")
    resolved = resolved.resolve()

    sources = discover_cursor_sources(
        resolved,
        home = home,
        include_global_mcp = include_global_mcp and include_mcp,
    )
    result = CursorImportResult(
        project_path = str(sources.project_path),
        project_id = project_id_for(sources.project_path),
        project_name = sources.project_name,
        dry_run = dry_run,
        subagent_transcripts = sources.subagent_transcripts if include_history else 0,
    )
    now_ms = int(time.time() * 1000)

    rules: list[CursorRule] = []
    instructions = ""
    if include_config:
        rules, rule_errors = read_rules(sources.rule_files, sources.project_path)
        documents, document_errors = read_instruction_files(
            sources.instruction_files, sources.project_path
        )
        result.warnings.extend(rule_errors)
        result.warnings.extend(document_errors)
        result.instruction_files = [relative for relative, _ in documents]
        result.always_applied_rules = [rule.name for rule in rules if rule.always_apply]
        instructions = build_project_instructions(sources.project_path, documents, rules)
        result.instructions_chars = len(instructions)

    # The project row anchors the imported threads, so it is written whenever
    # there is history to hang off it even if the checkout carried no config.
    needs_project = bool(instructions) or (include_history and sources.transcripts)
    if needs_project and not dry_run:
        # An upsert overwrites every column it is given, so anything this run was
        # not asked to produce is carried over from the existing row: a
        # --no-history/--no-config pass must not blank the other half's work, and
        # neither should it un-archive a project the user filed away.
        existing = studio_db.get_chat_project(result.project_id) or {}
        studio_db.upsert_chat_project(
            {
                "id": result.project_id,
                "name": f"Cursor · {sources.project_name}",
                "instructions": instructions or existing.get("instructions") or "",
                "archived": bool(existing.get("archived")),
                "createdAt": existing.get("createdAt") or now_ms,
                "updatedAt": now_ms,
            }
        )

    if include_config:
        _import_rules_as_prompts(
            rules,
            result,
            project_path = sources.project_path,
            project_name = sources.project_name,
            now_ms = now_ms,
            dry_run = dry_run,
        )

    if include_mcp:
        configs = [path for path in (sources.mcp_config, sources.global_mcp_config) if path]
        _import_mcp_servers(configs, result, dry_run = dry_run, allow_stdio = allow_stdio)

    if include_history:
        result.transcripts_found = len(sources.transcripts)
        # Most recent first, so --limit keeps the sessions still worth continuing.
        ordered = sorted(
            sources.transcripts,
            key = lambda path: path.stat().st_mtime if path.exists() else 0,
            reverse = True,
        )
        if limit is not None:
            ordered = ordered[: max(0, limit)]
        for path in ordered:
            transcript = _import_transcript(
                path,
                result,
                project_id = result.project_id,
                dry_run = dry_run,
            )
            if transcript is None:
                continue
            result.threads.append((transcript.session_id, transcript.title))
            result.message_count += len(transcript.messages)
            result.tool_call_count += transcript.tool_calls

    if not sources.has_anything:
        result.warnings.append(
            "No Cursor data found: no .cursor directory, no AGENTS.md, and no "
            "agent transcripts for this path."
        )
    elif include_history and not sources.transcripts and sources.state_dir is None:
        result.warnings.append(
            "No Cursor history for this path. Transcripts are keyed on the folder "
            "opened in Cursor, so pass that folder rather than a subdirectory."
        )
    return result


__all__ = [
    "CursorImportError",
    "CursorImportResult",
    "CursorSources",
    "import_cursor_project",
    "project_id_for",
]
