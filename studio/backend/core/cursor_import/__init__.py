# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Import Cursor's configuration and agent history into Studio.

Two ways in. ``list_cursor_workspaces`` enumerates every project Cursor has
state for, which ``import_cursor_workspace`` and ``import_all_cursor_workspaces``
then bring in one at a time or all at once. ``import_cursor_project`` takes a
folder instead, for the case where the user names the checkout themselves.

``discover_cursor_sources`` answers what an import would read without touching
the database. Everything runs against the local files and studio.db, so no
Studio server needs to be up.
"""

from core.cursor_import.discovery import (
    CursorSources,
    CursorWorkspace,
    cursor_home,
    discover_cursor_sources,
    find_workspace,
    list_cursor_workspaces,
    resolve_state_slug,
    workspace_sources,
)
from core.cursor_import.importer import (
    CursorImportError,
    CursorImportResult,
    import_all_cursor_workspaces,
    import_cursor_project,
    import_cursor_workspace,
    project_id_for,
)
from core.cursor_import.rules import CursorRule, parse_rule
from core.cursor_import.transcripts import CursorTranscript, read_transcript

__all__ = [
    "CursorImportError",
    "CursorImportResult",
    "CursorRule",
    "CursorSources",
    "CursorTranscript",
    "CursorWorkspace",
    "cursor_home",
    "discover_cursor_sources",
    "find_workspace",
    "import_all_cursor_workspaces",
    "import_cursor_project",
    "import_cursor_workspace",
    "list_cursor_workspaces",
    "parse_rule",
    "project_id_for",
    "read_transcript",
    "resolve_state_slug",
    "workspace_sources",
]
