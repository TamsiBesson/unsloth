# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Import from Cursor: list the user's projects, preview one, bring them in.

The listing is what makes this usable from the app rather than the CLI: Cursor
keeps a state directory per project, so the whole set can be offered with counts
and the user picks some or all of them. Reading a folder path from the client
instead is the fallback for a project whose folder Cursor's naming can no longer
be decoded back to.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException

from auth.authentication import get_current_subject
from core.cursor_import import (
    CursorImportError,
    CursorImportResult,
    CursorWorkspace,
    cursor_home,
    import_all_cursor_workspaces,
    import_cursor_project,
    import_cursor_workspace,
    list_cursor_workspaces,
    project_id_for,
)
from hub.storage.scan_folders import contains_sensitive_path_component, is_denied_system_path
from models.cursor_import import (
    MAX_PREVIEW_CHATS,
    CursorChatInfo,
    CursorImportProjectResult,
    CursorImportRequest,
    CursorImportResponse,
    CursorImportTotals,
    CursorWorkspaceInfo,
    CursorWorkspaceListResponse,
)
from storage import studio_db
from utils.paths.external_media import is_local_filesystem_root
from utils.utils import log_and_http_error

logger = structlog.get_logger(__name__)

router = APIRouter()

# One request should not be able to queue an unbounded amount of parsing. Well
# past any real Cursor install, and "everything" goes through all_workspaces.
MAX_SLUGS_PER_REQUEST = 500


def _validate_project_path(raw: str) -> Path:
    """Vet a client-supplied folder before reading anything under it.

    Enforces the policy the model scan folders and RAG linked folders already
    use, so one path denylist covers every endpoint that takes a directory from
    the UI. The realpath is what gets checked: a symlink is allowed to name the
    project, but not to point the import at something the denylist refuses.
    """
    candidate = (raw or "").strip()
    if not candidate or "\x00" in candidate:
        raise HTTPException(status_code = 400, detail = "A project folder is required.")
    expanded = os.path.abspath(os.path.expanduser(candidate))
    resolved = os.path.realpath(expanded)
    if not os.path.isdir(resolved):
        raise HTTPException(status_code = 400, detail = f"{candidate} is not a directory.")
    if not os.access(resolved, os.R_OK | os.X_OK):
        raise HTTPException(status_code = 400, detail = f"{candidate} is not readable.")
    if is_local_filesystem_root(resolved):
        raise HTTPException(status_code = 400, detail = "The filesystem root is not a Cursor project.")
    if contains_sensitive_path_component(resolved):
        raise HTTPException(
            status_code = 400, detail = "Credential or configuration directories are not allowed."
        )
    if is_denied_system_path(resolved):
        raise HTTPException(status_code = 400, detail = "System directories are not allowed.")
    return Path(resolved)


def _imported_project_ids() -> set[str]:
    """Ids of the Studio projects an earlier import already created."""
    return {
        str(project.get("id")) for project in studio_db.list_chat_projects(include_archived = True)
    }


def _workspace_info(workspace: CursorWorkspace, imported: set[str]) -> CursorWorkspaceInfo:
    project_id = project_id_for(workspace.slug)
    return CursorWorkspaceInfo(
        slug = workspace.slug,
        name = workspace.name,
        path = str(workspace.project_path) if workspace.project_path else None,
        folder_missing = workspace.project_path is None,
        session_count = workspace.session_count,
        has_config = workspace.has_config,
        last_used_ms = workspace.last_used_ms,
        project_id = project_id,
        already_imported = project_id in imported,
    )


def _list_workspaces() -> CursorWorkspaceListResponse:
    imported = _imported_project_ids()
    home = cursor_home()
    return CursorWorkspaceListResponse(
        workspaces = [_workspace_info(workspace, imported) for workspace in list_cursor_workspaces()],
        cursor_home = str(home),
        global_mcp_available = (home / "mcp.json").is_file(),
    )


def _project_result(result: CursorImportResult) -> CursorImportProjectResult:
    return CursorImportProjectResult(
        slug = result.slug,
        name = result.project_name,
        path = None if result.folder_missing else result.project_path,
        project_id = result.project_id,
        project_name = result.project_display_name,
        already_imported = result.already_imported,
        folder_missing = result.folder_missing,
        has_cursor_data = result.has_cursor_data,
        instructions_chars = result.instructions_chars,
        instruction_files = result.instruction_files,
        always_applied_rules = result.always_applied_rules,
        prompt_entries = result.prompt_entries,
        mcp_created = result.mcp_created,
        mcp_skipped = result.mcp_skipped,
        chat_count = len(result.threads),
        chats = [
            CursorChatInfo(session_id = session_id, title = title)
            for session_id, title in result.threads[:MAX_PREVIEW_CHATS]
        ],
        transcripts_found = result.transcripts_found,
        message_count = result.message_count,
        tool_call_count = result.tool_call_count,
        subagent_transcripts = result.subagent_transcripts,
        shared_sessions = result.shared_sessions,
        warnings = result.warnings,
    )


def _totals(projects: list[CursorImportProjectResult]) -> CursorImportTotals:
    return CursorImportTotals(
        projects = len(projects),
        chats = sum(project.chat_count for project in projects),
        messages = sum(project.message_count for project in projects),
        mcp_servers = sum(len(project.mcp_created) for project in projects),
        prompts = sum(len(project.prompt_entries) for project in projects),
        instructions = sum(1 for project in projects if project.instructions_chars),
        warnings = sum(len(project.warnings) for project in projects),
    )


def _selection(payload: CursorImportRequest) -> tuple[bool, list[str], Optional[str]]:
    """Read the one selection the request is allowed to make."""
    slugs = [slug.strip() for slug in payload.slugs if slug.strip()]
    path = (payload.path or "").strip() or None
    chosen = [payload.all_workspaces, bool(slugs), path is not None]
    if sum(1 for value in chosen if value) != 1:
        raise HTTPException(
            status_code = 400,
            detail = "Choose exactly one of all_workspaces, slugs or path.",
        )
    if len(slugs) > MAX_SLUGS_PER_REQUEST:
        raise HTTPException(
            status_code = 400,
            detail = f"At most {MAX_SLUGS_PER_REQUEST} projects can be imported in one request.",
        )
    return payload.all_workspaces, slugs, path


def _run_import(payload: CursorImportRequest, *, dry_run: bool) -> CursorImportResponse:
    all_workspaces, slugs, path = _selection(payload)
    # A name names one project; it would be wrong on every project but the first.
    name = payload.name if (path or len(slugs) == 1) else None

    options = {
        "include_config": payload.include_config,
        "include_mcp": payload.include_mcp,
        "include_global_mcp": payload.include_global_mcp,
        "include_history": payload.include_history,
        "limit": payload.limit,
        "dry_run": dry_run,
    }

    if path is not None:
        results = [import_cursor_project(_validate_project_path(path), name = name, **options)]
    elif len(slugs) == 1:
        results = [import_cursor_workspace(slugs[0], name = name, **options)]
    else:
        results = import_all_cursor_workspaces(
            slugs = None if all_workspaces else slugs,
            **options,
        )

    projects = [_project_result(result) for result in results]
    return CursorImportResponse(
        dry_run = dry_run,
        projects = projects,
        totals = _totals(projects),
    )


@router.get("/cursor/workspaces", response_model = CursorWorkspaceListResponse)
async def list_cursor_projects(current_subject: str = Depends(get_current_subject)):
    """Every project Cursor has state for, most recently used first."""
    try:
        return await asyncio.to_thread(_list_workspaces)
    except OSError as exc:
        raise log_and_http_error(
            exc,
            500,
            "Could not read the Cursor projects directory.",
            event = "cursor_import.list_failed",
            log = logger,
        )


@router.post("/cursor/preview", response_model = CursorImportResponse)
async def preview_cursor_import(
    payload: CursorImportRequest, current_subject: str = Depends(get_current_subject)
):
    """Report what an import would bring in, writing nothing."""
    return await _dispatch(payload, dry_run = True)


@router.post("/cursor", response_model = CursorImportResponse)
async def run_cursor_import(
    payload: CursorImportRequest, current_subject: str = Depends(get_current_subject)
):
    """Import the selected Cursor projects into Studio."""
    return await _dispatch(payload, dry_run = False)


async def _dispatch(payload: CursorImportRequest, *, dry_run: bool) -> CursorImportResponse:
    try:
        return await asyncio.to_thread(_run_import, payload, dry_run = dry_run)
    except HTTPException:
        raise
    except CursorImportError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    except OSError as exc:
        raise log_and_http_error(
            exc,
            500,
            "Reading the Cursor project failed.",
            event = "cursor_import.import_failed",
            log = logger,
        )
