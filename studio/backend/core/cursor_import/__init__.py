# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Import a Cursor project's configuration and agent history into Studio.

Entry point is ``import_cursor_project``; ``discover_cursor_sources`` answers
what an import would read without touching the database. Everything runs against
the local files and studio.db, so no Studio server needs to be up.
"""

from core.cursor_import.discovery import (
    CursorSources,
    cursor_home,
    discover_cursor_sources,
)
from core.cursor_import.importer import (
    CursorImportError,
    CursorImportResult,
    import_cursor_project,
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
    "cursor_home",
    "discover_cursor_sources",
    "import_cursor_project",
    "parse_rule",
    "project_id_for",
    "read_transcript",
]
