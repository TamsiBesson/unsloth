# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth import` -- bring a project in from another agent tool.

Cursor is the first source. The work happens in
studio.backend.core.cursor_import against the local files and studio.db, so this
command needs no running server: `unsloth import cursor .` on a laptop with no
network is the whole point of the feature.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from unsloth_cli._studio_deps import studio_backend_imports

import_app = typer.Typer(
    help = "Import a project from another agent tool into Unsloth.",
    no_args_is_help = True,
    context_settings = {"help_option_names": ["-h", "--help"]},
)

_PANEL_SELECT = "What to import"
_PANEL_HISTORY = "History"


def _bullets(
    label: str,
    items: list[str],
    limit: int = 8,
) -> None:
    if not items:
        return
    typer.echo(f"  {label}")
    for item in items[:limit]:
        typer.echo(f"    - {item}")
    remaining = len(items) - limit
    if remaining > 0:
        typer.echo(f"    … and {remaining} more")


@import_app.command("cursor")
def cursor(
    path: Path = typer.Argument(
        Path("."),
        help = "The project folder as opened in Cursor (its transcripts are keyed on that path).",
    ),
    config: bool = typer.Option(
        True,
        "--config/--no-config",
        rich_help_panel = _PANEL_SELECT,
        help = "Import AGENTS.md and .cursor/rules as project instructions and prompts.",
    ),
    mcp: bool = typer.Option(
        True,
        "--mcp/--no-mcp",
        rich_help_panel = _PANEL_SELECT,
        help = "Import MCP servers from .cursor/mcp.json.",
    ),
    global_mcp: bool = typer.Option(
        False,
        "--global-mcp",
        rich_help_panel = _PANEL_SELECT,
        help = "Also import the MCP servers from ~/.cursor/mcp.json, not just the project's.",
    ),
    history: bool = typer.Option(
        True,
        "--history/--no-history",
        rich_help_panel = _PANEL_HISTORY,
        help = "Import Cursor agent sessions as Studio chats.",
    ),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        "-n",
        rich_help_panel = _PANEL_HISTORY,
        help = "Import only the N most recently used sessions.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help = "Report what would be imported and write nothing.",
    ),
):
    """Import a Cursor project's config, rules and agent history into Unsloth.

    Re-importing the same project updates what it created rather than
    duplicating it, so this is safe to run again after more work in Cursor.
    """
    if limit is not None and limit < 1:
        typer.echo("Error: --limit must be 1 or more.", err = True)
        raise typer.Exit(code = 2)

    with studio_backend_imports("unsloth import cursor"):
        from studio.backend.core.cursor_import import (
            CursorImportError,
            import_cursor_project,
        )

    try:
        result = import_cursor_project(
            path,
            include_config = config,
            include_mcp = mcp,
            include_global_mcp = global_mcp,
            include_history = history,
            limit = limit,
            dry_run = dry_run,
        )
    except CursorImportError as exc:
        typer.echo(f"Error: {exc}", err = True)
        raise typer.Exit(code = 2)

    _report(result)

    if not result.imported_anything:
        # Nothing found is a real answer, not a failure: the exit code stays 0
        # so a wrapper script can run this over several folders.
        typer.echo("Nothing to import.")
        return

    if result.dry_run:
        typer.echo("\nDry run: nothing was written. Re-run without --dry-run to import.")
    else:
        typer.echo(f"\nImported into Studio project '{result.project_name}'.")
        typer.echo("Open Unsloth Studio and pick a local model to continue any of these chats.")


def _report(result) -> None:
    verb = "Would import" if result.dry_run else "Imported"
    typer.echo(f"Cursor project: {result.project_path}")

    if result.instructions_chars:
        sources = ", ".join(result.instruction_files) or "rules"
        typer.echo(
            f"\n{verb} project instructions ({result.instructions_chars} chars) from {sources}."
        )
        _bullets("Always-applied rules:", result.always_applied_rules)
    _bullets(f"{verb} prompts from conditional rules:", result.prompt_entries)

    if result.mcp_created or result.mcp_skipped:
        typer.echo("")
        _bullets(f"{verb} MCP servers:", result.mcp_created)
        _bullets("Already configured, skipped:", result.mcp_skipped)

    if result.transcripts_found:
        typer.echo(
            f"\n{verb} {len(result.threads)} of {result.transcripts_found} Cursor "
            f"sessions ({result.message_count} messages, {result.tool_call_count} tool calls)."
        )
        _bullets("Chats:", [title for _, title in result.threads], limit = 10)
        if result.subagent_transcripts:
            typer.echo(
                f"  Skipped {result.subagent_transcripts} subagent transcripts "
                "(already part of their parent session)."
            )

    if result.warnings:
        typer.echo("")
        _bullets("Warnings:", result.warnings, limit = 10)
