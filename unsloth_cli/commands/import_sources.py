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

_PANEL_WHICH = "Which projects"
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
    path: Optional[Path] = typer.Argument(
        None,
        help = "The project folder as opened in Cursor. Defaults to the current directory.",
    ),
    list_projects: bool = typer.Option(
        False,
        "--list",
        "-l",
        rich_help_panel = _PANEL_WHICH,
        help = "List the projects Cursor has on this machine and exit.",
    ),
    every: bool = typer.Option(
        False,
        "--all",
        "-a",
        rich_help_panel = _PANEL_WHICH,
        help = "Import every project Cursor has, not just one folder.",
    ),
    slugs: Optional[list[str]] = typer.Option(
        None,
        "--slug",
        "-s",
        rich_help_panel = _PANEL_WHICH,
        help = "Import the project Cursor records under this name (repeatable). See --list.",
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
        help = "Import only the N most recently used sessions per project.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help = "Report what would be imported and write nothing.",
    ),
):
    """Import Cursor projects -- config, rules and agent history -- into Unsloth.

    Re-importing the same project updates what it created rather than
    duplicating it, so this is safe to run again after more work in Cursor.
    """
    if limit is not None and limit < 1:
        typer.echo("Error: --limit must be 1 or more.", err = True)
        raise typer.Exit(code = 2)
    chosen = [every, bool(slugs), path is not None]
    if sum(1 for value in chosen if value) > 1:
        typer.echo("Error: choose one of a folder, --slug or --all.", err = True)
        raise typer.Exit(code = 2)

    with studio_backend_imports("unsloth import cursor"):
        from studio.backend.core.cursor_import import (
            CursorImportError,
            import_all_cursor_workspaces,
            import_cursor_project,
            list_cursor_workspaces,
        )

    if list_projects:
        _list(list_cursor_workspaces())
        return

    selection = {
        "include_config": config,
        "include_mcp": mcp,
        "include_global_mcp": global_mcp,
        "include_history": history,
        "limit": limit,
        "dry_run": dry_run,
    }
    try:
        if every or slugs:
            results = import_all_cursor_workspaces(slugs = slugs or None, **selection)
        else:
            results = [import_cursor_project(path or Path("."), **selection)]
    except CursorImportError as exc:
        typer.echo(f"Error: {exc}", err = True)
        raise typer.Exit(code = 2)

    _report_all(results)


def _list(workspaces: list) -> None:
    if not workspaces:
        typer.echo("Cursor has no projects recorded on this machine.")
        return
    typer.echo(f"{len(workspaces)} Cursor project(s), most recently used first:\n")
    for workspace in workspaces:
        location = workspace.path_display
        if workspace.project_path is None:
            location += "  (folder no longer exists; history only)"
        typer.echo(f"  {workspace.name}  --  {workspace.session_count} session(s)")
        typer.echo(f"    {location}")
    typer.echo("\nImport one with --slug, or all of them with --all.")


def _report_all(results: list) -> None:
    for index, result in enumerate(results):
        if index:
            typer.echo("\n" + "─" * 60)
        _report(result)

    if not any(result.imported_anything for result in results):
        # Nothing found is a real answer, not a failure: the exit code stays 0
        # so a wrapper script can run this over several folders.
        typer.echo("\nNothing to import.")
        return

    if len(results) > 1:
        chats = sum(len(result.threads) for result in results)
        messages = sum(result.message_count for result in results)
        verb = "Would import" if results[0].dry_run else "Imported"
        typer.echo(
            f"\n{verb} {len(results)} projects, {chats} chats, {messages} messages in total."
        )

    if results[0].dry_run:
        typer.echo("\nDry run: nothing was written. Re-run without --dry-run to import.")
    elif len(results) == 1:
        typer.echo(f"\nImported into Studio project '{results[0].project_display_name}'.")
        typer.echo("Open Unsloth Studio and pick a local model to continue any of these chats.")
    else:
        typer.echo("\nOpen Unsloth Studio and pick a local model to continue any of these chats.")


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
