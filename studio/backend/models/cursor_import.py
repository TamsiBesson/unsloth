# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from typing import Optional

from pydantic import BaseModel, Field

# Titles are only there to show the user what is coming across; a full list for
# every project would make an "import everything" preview megabytes of JSON.
MAX_PREVIEW_CHATS = 20


class CursorWorkspaceInfo(BaseModel):
    """One Cursor project offered in the import list."""

    slug: str = Field(..., description = "Cursor's own key for the project, and its identity here")
    name: str = Field(..., description = "Display name, the folder's name when it still exists")
    path: Optional[str] = Field(None, description = "Absolute folder path, null when unresolved")
    folder_missing: bool = Field(
        False, description = "The folder was renamed or deleted; only history can be imported"
    )
    session_count: int = Field(0, description = "Cursor agent sessions recorded for the project")
    has_config: bool = Field(False, description = "The folder carries rules, AGENTS.md or MCP config")
    last_used_ms: int = Field(0, description = "Newest transcript's mtime, epoch milliseconds")
    project_id: str = Field(..., description = "Studio project id this would import into")
    already_imported: bool = Field(False, description = "That Studio project already exists")


class CursorWorkspaceListResponse(BaseModel):
    workspaces: list[CursorWorkspaceInfo] = Field(default_factory = list)
    cursor_home: str = Field(..., description = "Cursor state directory these were read from")
    global_mcp_available: bool = Field(
        False, description = "~/.cursor/mcp.json exists and can be imported alongside a project"
    )


class CursorImportRequest(BaseModel):
    """What to import. Exactly one of *all_workspaces*, *slugs* or *path*."""

    all_workspaces: bool = Field(False, description = "Import every project Cursor has state for")
    slugs: list[str] = Field(default_factory = list, description = "Projects to import, by slug")
    path: Optional[str] = Field(None, description = "A project folder chosen by hand instead")
    name: Optional[str] = Field(
        None, description = "Studio project name; only meaningful for a single project"
    )
    include_config: bool = Field(True, description = "AGENTS.md and .cursor/rules")
    include_mcp: bool = Field(True, description = "Servers from the project's .cursor/mcp.json")
    include_global_mcp: bool = Field(
        False, description = "Also ~/.cursor/mcp.json, which carries the user's stored tokens"
    )
    include_history: bool = Field(True, description = "Cursor agent sessions as Studio chats")
    limit: Optional[int] = Field(
        None, ge = 1, description = "Import only the N most recently used sessions per project"
    )


class CursorChatInfo(BaseModel):
    session_id: str
    title: str


class CursorImportProjectResult(BaseModel):
    """What one project brought in, or would bring in on a preview."""

    slug: str
    name: str
    path: Optional[str] = None
    project_id: str
    project_name: str = Field(..., description = "Name the Studio project carries after this run")
    already_imported: bool = False
    folder_missing: bool = False
    has_cursor_data: bool = False
    instructions_chars: int = 0
    instruction_files: list[str] = Field(default_factory = list)
    always_applied_rules: list[str] = Field(default_factory = list)
    prompt_entries: list[str] = Field(default_factory = list)
    mcp_created: list[str] = Field(default_factory = list)
    mcp_skipped: list[str] = Field(default_factory = list)
    chat_count: int = 0
    chats: list[CursorChatInfo] = Field(
        default_factory = list, description = f"First {MAX_PREVIEW_CHATS} chats, for display"
    )
    transcripts_found: int = 0
    message_count: int = 0
    tool_call_count: int = 0
    subagent_transcripts: int = 0
    shared_sessions: int = Field(
        0, description = "Sessions another project in the same run had already taken"
    )
    warnings: list[str] = Field(default_factory = list)


class CursorImportTotals(BaseModel):
    """The one-line summary the confirm step and the toast are built from."""

    projects: int = 0
    chats: int = 0
    messages: int = 0
    mcp_servers: int = 0
    prompts: int = 0
    instructions: int = Field(0, description = "Projects receiving instructions")
    warnings: int = 0


class CursorImportResponse(BaseModel):
    dry_run: bool = False
    projects: list[CursorImportProjectResult] = Field(default_factory = list)
    totals: CursorImportTotals = Field(default_factory = CursorImportTotals)
