# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth import cursor`: flag plumbing, exit codes, and what it prints.

The import itself is covered by studio/backend/tests/test_cursor_import.py, so
the backend is stubbed here: these tests are about the command surface, and
stubbing keeps them runnable without the Studio dependencies installed.
"""

from __future__ import annotations

import sys
import types

import pytest
from typer.testing import CliRunner

from unsloth_cli import app


class _FakeImportError(RuntimeError):
    pass


def _workspace(name, slug, sessions, path):
    """A CursorWorkspace-shaped stand-in for the listing."""
    return types.SimpleNamespace(
        name = name,
        slug = slug,
        session_count = sessions,
        project_path = path,
        path_display = str(path) if path else slug,
    )


def _result(**overrides):
    """A CursorImportResult-shaped stand-in, with everything empty by default."""
    fields = {
        "slug": "work-my-app",
        "project_path": "/work/my-app",
        "project_id": "cursor-abc123",
        "project_name": "my-app",
        "project_display_name": "Cursor · my-app",
        "already_imported": False,
        "has_cursor_data": True,
        "folder_missing": False,
        "dry_run": False,
        "instructions_chars": 0,
        "instruction_files": [],
        "always_applied_rules": [],
        "prompt_entries": [],
        "mcp_created": [],
        "mcp_skipped": [],
        "threads": [],
        "message_count": 0,
        "tool_call_count": 0,
        "transcripts_found": 0,
        "subagent_transcripts": 0,
        "warnings": [],
    }
    fields.update(overrides)
    result = types.SimpleNamespace(**fields)
    result.imported_anything = bool(
        result.instructions_chars or result.prompt_entries or result.mcp_created or result.threads
    )
    return result


@pytest.fixture
def fake_backend(monkeypatch):
    """Stub studio.backend.core.cursor_import and record how it was called.

    The parent packages go in too, so the real studio.backend.core -- which puts
    the backend directory on sys.path as a side effect of importing -- is never
    reached.
    """
    calls: list[dict] = []
    state = {
        "result": _result(),
        "results": None,
        "raise": None,
        "workspaces": [
            _workspace("my-app", "work-my-app", 3, "/work/my-app"),
            _workspace("gone", "Users-me-gone", 7, None),
        ],
    }

    module = types.ModuleType("studio.backend.core.cursor_import")

    def import_cursor_project(path, **kwargs):
        calls.append({"path": path, **kwargs})
        if state["raise"] is not None:
            raise state["raise"]
        return state["result"]

    def import_all_cursor_workspaces(**kwargs):
        calls.append({"all": True, **kwargs})
        if state["raise"] is not None:
            raise state["raise"]
        return state["results"] or [state["result"]]

    def list_cursor_workspaces(home = None):
        calls.append({"list": True, "home": home})
        return state["workspaces"]

    module.import_cursor_project = import_cursor_project
    module.import_all_cursor_workspaces = import_all_cursor_workspaces
    module.list_cursor_workspaces = list_cursor_workspaces
    module.CursorImportError = _FakeImportError

    names = {
        "studio": types.ModuleType("studio"),
        "studio.backend": types.ModuleType("studio.backend"),
        "studio.backend.core": types.ModuleType("studio.backend.core"),
        "studio.backend.core.cursor_import": module,
    }
    for name, stub in names.items():
        monkeypatch.setitem(sys.modules, name, stub)

    return types.SimpleNamespace(calls = calls, state = state)


def _invoke(args):
    """Invoke the way a user types it, through the top-level app."""
    return CliRunner().invoke(app, ["import", "cursor", *args])


def test_defaults_import_everything_except_the_global_mcp_config(fake_backend):
    result = _invoke(["/work/my-app"])

    assert result.exit_code == 0, result.output
    call = fake_backend.calls[0]
    assert call["include_config"] is True
    assert call["include_mcp"] is True
    assert call["include_history"] is True
    # The user's global servers are shared across every project, so opting in is
    # deliberate rather than implied by importing one project.
    assert call["include_global_mcp"] is False
    assert call["dry_run"] is False
    assert call["limit"] is None


def test_flags_reach_the_importer(fake_backend):
    result = _invoke(
        ["/work/my-app", "--no-config", "--no-mcp", "--no-history", "--global-mcp", "-n", "5"]
    )

    assert result.exit_code == 0, result.output
    call = fake_backend.calls[0]
    assert call["include_config"] is False
    assert call["include_mcp"] is False
    assert call["include_history"] is False
    assert call["include_global_mcp"] is True
    assert call["limit"] == 5


def test_dry_run_says_nothing_was_written(fake_backend):
    fake_backend.state["result"] = _result(dry_run = True, mcp_created = ["docs"])

    result = _invoke(["/work/my-app", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert fake_backend.calls[0]["dry_run"] is True
    assert "Would import" in result.output
    assert "nothing was written" in result.output


def test_report_lists_what_was_imported(fake_backend):
    fake_backend.state["result"] = _result(
        instructions_chars = 420,
        instruction_files = ["AGENTS.md"],
        always_applied_rules = ["House style"],
        prompt_entries = ["SCSS conventions"],
        mcp_created = ["docs"],
        mcp_skipped = ["already-there"],
        threads = [("session-1", "Fix the header spacing")],
        message_count = 12,
        tool_call_count = 3,
        transcripts_found = 2,
        subagent_transcripts = 1,
    )

    result = _invoke(["/work/my-app"])

    assert result.exit_code == 0, result.output
    assert "AGENTS.md" in result.output
    assert "House style" in result.output
    assert "SCSS conventions" in result.output
    assert "docs" in result.output
    assert "already-there" in result.output
    assert "Imported 1 of 2 Cursor sessions (12 messages, 3 tool calls)." in result.output
    assert "Fix the header spacing" in result.output
    assert "Skipped 1 subagent transcripts" in result.output


def test_long_lists_are_summarised_rather_than_dumped(fake_backend):
    fake_backend.state["result"] = _result(
        threads = [(f"s{n}", f"Session {n}") for n in range(14)],
        transcripts_found = 14,
        message_count = 14,
    )

    result = _invoke(["/work/my-app"])

    assert "… and 4 more" in result.output


def test_nothing_found_is_reported_without_failing(fake_backend):
    fake_backend.state["result"] = _result(
        warnings = ["No Cursor data found: no .cursor directory, no AGENTS.md, and no transcripts."]
    )

    result = _invoke(["/work/my-app"])

    # Exit 0 so this can be run across a batch of folders without stopping.
    assert result.exit_code == 0, result.output
    assert "Nothing to import." in result.output
    assert "No Cursor data found" in result.output


def test_a_bad_path_exits_two(fake_backend):
    fake_backend.state["raise"] = _FakeImportError("/nope is not a directory.")

    result = _invoke(["/nope"])

    assert result.exit_code == 2
    assert "is not a directory" in result.output


@pytest.mark.parametrize("limit", ["0", "-3"])
def test_a_limit_below_one_is_rejected(fake_backend, limit):
    result = _invoke(["/work/my-app", "--limit", limit])

    assert result.exit_code == 2
    assert "must be 1 or more" in result.output
    assert fake_backend.calls == []


def test_path_defaults_to_the_current_directory(fake_backend):
    result = _invoke([])

    assert result.exit_code == 0, result.output
    assert str(fake_backend.calls[0]["path"]) == "."


def test_list_shows_what_cursor_has_and_imports_nothing(fake_backend):
    result = _invoke(["--list"])

    assert result.exit_code == 0, result.output
    assert "2 Cursor project(s)" in result.output
    assert "my-app" in result.output
    assert "/work/my-app" in result.output
    # A project whose folder is gone says so rather than showing a stale path.
    assert "folder no longer exists" in result.output
    assert all("path" not in call for call in fake_backend.calls)


def test_all_imports_every_project(fake_backend):
    fake_backend.state["results"] = [
        _result(threads = [("s1", "One")], transcripts_found = 1, message_count = 4),
        _result(
            project_name = "second", threads = [("s2", "Two")], transcripts_found = 1, message_count = 6
        ),
    ]

    result = _invoke(["--all"])

    assert result.exit_code == 0, result.output
    call = fake_backend.calls[0]
    assert call["all"] is True
    assert call["slugs"] is None
    assert "Imported 2 projects, 2 chats, 10 messages in total." in result.output


def test_slug_imports_just_that_project(fake_backend):
    result = _invoke(["--slug", "Users-me-gone"])

    assert result.exit_code == 0, result.output
    assert fake_backend.calls[0]["slugs"] == ["Users-me-gone"]


def test_a_folder_and_all_together_is_rejected(fake_backend):
    result = _invoke(["/work/my-app", "--all"])

    assert result.exit_code == 2
    assert "choose one of" in result.output
    assert fake_backend.calls == []
