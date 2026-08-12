# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Importing a Cursor project into Studio: discovery, parsers, and the writes.

The fixtures build a Cursor layout on disk rather than mocking the readers, since
the mapping being tested is precisely "what Cursor leaves on disk" -> "what
Studio stores".
"""

import json
import os
from pathlib import Path

import pytest

from core.cursor_import import discovery, rules, transcripts
from core.cursor_import.importer import (
    CursorImportError,
    import_all_cursor_workspaces,
    import_cursor_project,
    import_cursor_workspace,
    project_id_for,
)
from storage import mcp_servers_db, studio_db


def _reset_db(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", False)
    monkeypatch.setattr(mcp_servers_db, "_schema_ready", False)


def _slug(project) -> str:
    return discovery.state_slug_candidates(project.resolve())[0]


def _stored_project(project):
    """The Studio project a checkout imports into, keyed the way the code keys it."""
    return studio_db.get_chat_project(project_id_for(_slug(project)))


def _transcript(lines: list[dict]) -> str:
    return "\n".join(json.dumps(line) for line in lines) + "\n"


def _turn(role: str, content: list[dict]) -> dict:
    return {"role": role, "message": {"content": content}}


@pytest.fixture
def cursor_project(tmp_path):
    """A Cursor checkout plus the ~/.cursor state directory that pairs with it."""
    project = tmp_path / "workspace" / "my-app"
    (project / ".cursor" / "rules").mkdir(parents = True)

    (project / "AGENTS.md").write_text("Run the tests before pushing.", encoding = "utf-8")
    (project / ".cursor" / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "docs": {"url": "https://example.com/mcp"},
                    "local-fs": {
                        "command": "npx",
                        "args": ["-y", "server-filesystem", "/tmp"],
                        "env": {"TOKEN": "secret"},
                    },
                }
            }
        ),
        encoding = "utf-8",
    )
    (project / ".cursor" / "rules" / "always.mdc").write_text(
        "---\ndescription: House style\nglobs:\nalwaysApply: true\n---\n\nUse tabs.",
        encoding = "utf-8",
    )
    (project / ".cursor" / "rules" / "styles.mdc").write_text(
        "---\ndescription: SCSS conventions\nglobs: **/*.scss, **/*.css\nalwaysApply: false\n---\n"
        "\nNest no deeper than three levels.",
        encoding = "utf-8",
    )

    home = tmp_path / "cursor-home"
    slug = discovery.state_slug_candidates(project.resolve())[0]
    session = home / "projects" / slug / "agent-transcripts" / "session-1"
    session.mkdir(parents = True)
    (session / "session-1.jsonl").write_text(
        _transcript(
            [
                _turn(
                    "user",
                    [
                        {
                            "type": "text",
                            "text": "<image_files>\nignored\n</image_files>\n"
                            "<user_query>\nFix the header spacing\n</user_query>",
                        }
                    ],
                ),
                _turn(
                    "assistant",
                    [
                        {"type": "text", "text": "Looking at the styles.\n\n[REDACTED]"},
                        {"type": "tool_use", "name": "Read", "input": {"path": "a.scss"}},
                    ],
                ),
                {"type": "turn_ended", "status": "success"},
            ]
        ),
        encoding = "utf-8",
    )
    (session / "subagents").mkdir()
    (session / "subagents" / "sub-1.jsonl").write_text(
        _transcript([_turn("assistant", [{"type": "text", "text": "delegated"}])]),
        encoding = "utf-8",
    )
    return project, home


# ── discovery ───────────────────────────────────────────────────────


def test_state_slug_is_the_dashed_absolute_path():
    from pathlib import PurePosixPath
    assert discovery.state_slug_candidates(PurePosixPath("/Users/me/app")) == ["Users-me-app"]


def test_state_slug_offers_a_colon_free_spelling_for_windows_drives():
    from pathlib import PureWindowsPath
    candidates = discovery.state_slug_candidates(PureWindowsPath(r"C:\Users\me\app"))
    assert candidates == ["C:-Users-me-app", "C-Users-me-app"]


def test_discovery_finds_config_and_transcripts(cursor_project):
    project, home = cursor_project
    sources = discovery.discover_cursor_sources(project, home = home)

    assert sources.mcp_config is not None
    assert sources.global_mcp_config is None  # not requested
    assert [path.name for path in sources.rule_files] == ["always.mdc", "styles.mdc"]
    assert [path.name for path in sources.instruction_files] == ["AGENTS.md"]
    assert [path.name for path in sources.transcripts] == ["session-1.jsonl"]
    # Subagent runs are counted, not imported: they are turns inside session-1.
    assert sources.subagent_transcripts == 1


def test_discovery_reports_nothing_for_an_unopened_folder(tmp_path):
    folder = tmp_path / "never-opened"
    folder.mkdir()
    sources = discovery.discover_cursor_sources(folder, home = tmp_path / "cursor-home")
    assert sources.state_dir is None
    assert not sources.has_anything


def test_global_mcp_config_is_opt_in(cursor_project):
    project, home = cursor_project
    (home / "mcp.json").write_text(json.dumps({"mcpServers": {}}), encoding = "utf-8")

    assert discovery.discover_cursor_sources(project, home = home).global_mcp_config is None
    opted_in = discovery.discover_cursor_sources(project, home = home, include_global_mcp = True)
    assert opted_in.global_mcp_config is not None


# ── the project list ────────────────────────────────────────────────


def test_a_slug_resolves_back_to_the_folder_it_names(cursor_project):
    project, _ = cursor_project
    assert discovery.resolve_state_slug(_slug(project)) == project.resolve()


def test_a_slug_whose_folder_is_gone_resolves_to_nothing(tmp_path):
    folder = tmp_path / "deleted-later"
    folder.mkdir()
    slug = discovery.state_slug_candidates(folder.resolve())[0]
    folder.rmdir()
    assert discovery.resolve_state_slug(slug) is None


def test_an_ambiguous_slug_resolves_to_nothing_rather_than_a_guess(tmp_path):
    # `<tmp>/a/b-c` and `<tmp>/a/b/c` dash to the same slug, so the name alone
    # cannot say which was meant and neither may be assumed.
    (tmp_path / "a" / "b-c").mkdir(parents = True)
    (tmp_path / "a" / "b" / "c").mkdir(parents = True)
    slug = discovery.state_slug_candidates((tmp_path / "a" / "b-c").resolve())[0]
    assert discovery.resolve_state_slug(slug) is None


def test_the_project_list_reports_counts_and_the_resolved_folder(cursor_project):
    project, home = cursor_project
    listed = discovery.list_cursor_workspaces(home)

    assert [workspace.slug for workspace in listed] == [_slug(project)]
    workspace = listed[0]
    assert workspace.name == "my-app"
    assert workspace.project_path == project.resolve()
    assert workspace.session_count == 1
    assert workspace.has_config is True
    assert workspace.last_used_ms > 0


def test_the_project_list_keeps_a_project_whose_folder_is_gone(cursor_project, tmp_path):
    project, home = cursor_project
    orphan = home / "projects" / "Users-someone-a-project-deleted-long-ago"
    (orphan / "agent-transcripts" / "session-9").mkdir(parents = True)
    (orphan / "agent-transcripts" / "session-9" / "session-9.jsonl").write_text(
        _transcript([_turn("user", [{"type": "text", "text": "hi"}])]), encoding = "utf-8"
    )

    listed = {workspace.slug: workspace for workspace in discovery.list_cursor_workspaces(home)}

    gone = listed[orphan.name]
    assert gone.project_path is None
    assert gone.session_count == 1
    # No folder to read a name from, and this slug is not under this machine's
    # home directory, so there is nothing to drop from it either.
    assert gone.name == orphan.name


def test_the_project_list_skips_state_directories_with_nothing_in_them(cursor_project):
    _, home = cursor_project
    (home / "projects" / "Users-someone-empty" / "agent-transcripts").mkdir(parents = True)
    (home / "projects" / ".agent-data-cleanup-2026-01-01").mkdir(parents = True)

    slugs = [workspace.slug for workspace in discovery.list_cursor_workspaces(home)]

    assert "Users-someone-empty" not in slugs
    assert ".agent-data-cleanup-2026-01-01" not in slugs


def test_the_project_list_puts_the_most_recently_used_first(cursor_project):
    project, home = cursor_project
    older = home / "projects" / "Users-someone-older" / "agent-transcripts" / "session-8"
    older.mkdir(parents = True)
    transcript = older / "session-8.jsonl"
    transcript.write_text(
        _transcript([_turn("user", [{"type": "text", "text": "old"}])]), encoding = "utf-8"
    )
    os.utime(transcript, (1_000_000, 1_000_000))

    listed = discovery.list_cursor_workspaces(home)

    assert [workspace.slug for workspace in listed] == [_slug(project), "Users-someone-older"]


# ── rules ───────────────────────────────────────────────────────────


def test_parse_rule_reads_the_header_and_body():
    rule = rules.parse_rule(
        "---\ndescription: SCSS conventions\nglobs: **/*.scss, **/*.css\n"
        "alwaysApply: false\n---\n\nNest shallowly.",
        "rules/styles.mdc",
    )
    assert rule.name == "SCSS conventions"
    assert rule.globs == ("**/*.scss", "**/*.css")
    assert rule.always_apply is False
    assert rule.body == "Nest shallowly."
    assert rule.trigger == "applied to **/*.scss, **/*.css"


def test_parse_rule_reads_a_list_style_globs_block():
    rule = rules.parse_rule(
        "---\ndescription: TS\nglobs:\n  - src/**/*.ts\n  - src/**/*.tsx\n"
        "alwaysApply: false\n---\nbody",
        "rules/ts.mdc",
    )
    assert rule.globs == ("src/**/*.ts", "src/**/*.tsx")


def test_parse_rule_without_a_header_keeps_the_whole_body():
    rule = rules.parse_rule("Just prose.", "rules/plain.mdc")
    assert rule.body == "Just prose."
    assert rule.always_apply is False
    # No description leaves the filename as the only available label.
    assert rule.name == "plain"


def test_parse_rule_with_an_unterminated_header_keeps_the_text():
    rule = rules.parse_rule("---\ndescription: Broken\nstill going", "rules/broken.mdc")
    assert "still going" in rule.body


def test_instructions_carry_agents_md_and_always_applied_rules(tmp_path):
    parsed = [
        rules.parse_rule("---\ndescription: A\nalwaysApply: true\n---\nalways text", "a.mdc"),
        rules.parse_rule("---\ndescription: B\nalwaysApply: false\n---\nconditional text", "b.mdc"),
    ]
    text = rules.build_project_instructions(str(tmp_path), [("AGENTS.md", "agents text")], parsed)
    assert "agents text" in text
    assert "always text" in text
    # A conditional rule is not always-on, so it must not land in instructions.
    assert "conditional text" not in text


def test_prompt_text_records_the_trigger_a_rule_lost():
    rule = rules.parse_rule(
        "---\ndescription: SCSS\nglobs: **/*.scss\nalwaysApply: false\n---\nbody", "b.mdc"
    )
    assert "applied to **/*.scss" in rules.build_prompt_text(rule)


# ── transcripts ─────────────────────────────────────────────────────


def test_transcript_maps_turns_to_studio_messages(cursor_project):
    project, home = cursor_project
    sources = discovery.discover_cursor_sources(project, home = home)
    parsed = transcripts.read_transcript(sources.transcripts[0], "thread-1")

    assert [message["role"] for message in parsed.messages] == ["user", "assistant"]
    user, assistant = parsed.messages
    # Cursor's injected context is dropped in favour of the actual prompt.
    assert user["content"] == [{"type": "text", "text": "Fix the header spacing"}]
    assert assistant["content"][0] == {"type": "text", "text": "Looking at the styles."}
    call = assistant["content"][1]
    assert call["type"] == "tool-call"
    assert call["toolName"] == "Read"
    assert call["args"] == {"path": "a.scss"}
    # No result is recorded because Cursor does not keep one in the transcript.
    assert "result" not in call

    assert parsed.tool_calls == 1
    assert parsed.title == "Fix the header spacing"
    assert user["parentId"] is None
    assert assistant["parentId"] == user["id"]
    assert assistant["createdAt"] > user["createdAt"]
    assert parsed.skipped_records == 1  # the turn_ended event


def test_transcript_ids_are_stable_across_reads(cursor_project):
    project, home = cursor_project
    path = discovery.discover_cursor_sources(project, home = home).transcripts[0]
    first = transcripts.read_transcript(path, "thread-1")
    again = transcripts.read_transcript(path, "thread-1")
    assert [m["id"] for m in first.messages] == [m["id"] for m in again.messages]


def test_transcript_tolerates_a_half_written_line(tmp_path):
    path = tmp_path / "session-2.jsonl"
    path.write_text(
        _transcript([_turn("user", [{"type": "text", "text": "hi"}])]) + '{"role": "assi',
        encoding = "utf-8",
    )
    parsed = transcripts.read_transcript(path, "thread-2")
    assert len(parsed.messages) == 1
    assert parsed.skipped_records == 1


def test_transcript_title_falls_back_when_there_is_no_prompt(tmp_path):
    path = tmp_path / "session-3.jsonl"
    path.write_text(
        _transcript([_turn("assistant", [{"type": "text", "text": "no prompt here"}])]),
        encoding = "utf-8",
    )
    assert transcripts.read_transcript(path, "thread-3").title == "Cursor session"


# ── the import itself ───────────────────────────────────────────────


def test_import_writes_project_rules_mcp_and_history(cursor_project, tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project

    # allow_stdio is passed rather than set through the env var so the test does
    # not depend on this host's tool policy, which can veto the var.
    result = import_cursor_project(project, home = home, allow_stdio = True)

    stored = _stored_project(project)
    assert stored is not None
    assert stored["name"] == "Cursor · my-app"
    assert "Run the tests before pushing." in stored["instructions"]
    assert "Use tabs." in stored["instructions"]

    # A conditional rule becomes a prompt entry instead of always-on context.
    assert result.prompt_entries == ["SCSS conventions"]
    entries = studio_db.list_prompt_entries()
    assert [entry["name"] for entry in entries] == ["SCSS conventions"]

    assert sorted(result.mcp_created) == ["docs", "local-fs"]
    servers = {row["display_name"]: row for row in mcp_servers_db.list_servers()}
    assert servers["local-fs"]["url"] == "npx -y server-filesystem /tmp"
    assert json.loads(servers["local-fs"]["headers_json"]) == {"TOKEN": "secret"}

    threads = studio_db.list_chat_threads(project_id = stored["id"])
    assert [thread["title"] for thread in threads] == ["Fix the header spacing"]
    messages = studio_db.list_chat_messages(threads[0]["id"])
    assert len(messages) == 2
    assert messages[0]["metadata"]["importedFrom"] == "cursor"
    assert result.subagent_transcripts == 1


def test_import_is_idempotent(cursor_project, tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project

    first = import_cursor_project(project, home = home, allow_stdio = True)
    second = import_cursor_project(project, home = home, allow_stdio = True)

    assert len(studio_db.list_chat_projects()) == 1
    assert len(studio_db.list_chat_threads()) == 1
    assert len(studio_db.list_prompt_entries()) == 1
    assert len(mcp_servers_db.list_servers()) == 2
    thread_id = studio_db.list_chat_threads()[0]["id"]
    assert len(studio_db.list_chat_messages(thread_id)) == 2
    # The second pass recognises the servers it wrote the first time.
    assert first.mcp_created and not second.mcp_created
    assert sorted(second.mcp_skipped) == ["docs", "local-fs"]


def test_dry_run_writes_nothing(cursor_project, tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project

    result = import_cursor_project(project, home = home, dry_run = True)

    assert result.dry_run
    assert result.imported_anything
    assert studio_db.list_chat_projects() == []
    assert studio_db.list_chat_threads() == []
    assert studio_db.list_prompt_entries() == []
    assert mcp_servers_db.list_servers() == []


def test_stdio_servers_are_gated_like_the_http_route(cursor_project, tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    monkeypatch.delenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", raising = False)
    project, home = cursor_project

    result = import_cursor_project(project, home = home, allow_stdio = False)

    assert result.mcp_created == ["docs"]
    assert any("local-fs" in warning for warning in result.warnings)


def test_history_can_be_skipped(cursor_project, tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project

    result = import_cursor_project(project, home = home, include_history = False)

    assert result.threads == []
    assert studio_db.list_chat_threads() == []
    # Config still landed, so the project row exists to hold it.
    assert _stored_project(project) is not None


def test_limit_keeps_the_most_recent_sessions(cursor_project, tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project

    transcripts_root = discovery.discover_cursor_sources(project, home = home).transcripts[0]
    older = transcripts_root.parent.parent / "session-0"
    older.mkdir()
    older_file = older / "session-0.jsonl"
    older_file.write_text(
        _transcript([_turn("user", [{"type": "text", "text": "older question"}])]),
        encoding = "utf-8",
    )
    os.utime(older_file, (1_000_000, 1_000_000))

    result = import_cursor_project(project, home = home, limit = 1)

    assert [title for _, title in result.threads] == ["Fix the header spacing"]
    assert result.transcripts_found == 2


def test_a_thread_deleted_after_an_earlier_import_stays_deleted(
    cursor_project, tmp_path, monkeypatch
):
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project

    import_cursor_project(project, home = home)
    thread_id = studio_db.list_chat_threads()[0]["id"]
    studio_db.delete_chat_threads([thread_id])

    result = import_cursor_project(project, home = home)

    assert studio_db.list_chat_threads() == []
    assert any("left alone" in warning for warning in result.warnings)


def test_a_no_config_pass_keeps_the_instructions_an_earlier_import_wrote(
    cursor_project, tmp_path, monkeypatch
):
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project

    import_cursor_project(project, home = home)
    import_cursor_project(project, home = home, include_config = False)

    assert "Run the tests before pushing." in _stored_project(project)["instructions"]


def test_a_renamed_or_archived_chat_survives_a_re_import(cursor_project, tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project

    import_cursor_project(project, home = home)
    thread_id = studio_db.list_chat_threads()[0]["id"]
    studio_db.update_chat_thread(thread_id, {"title": "My own name", "archived": True})

    import_cursor_project(project, home = home)

    thread = studio_db.get_chat_thread(thread_id)
    assert thread["title"] == "My own name"
    assert thread["archived"] is True


def test_import_rejects_a_path_that_is_not_a_directory(tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    missing = tmp_path / "nope"
    with pytest.raises(CursorImportError):
        import_cursor_project(missing)


def test_importing_by_slug_lands_in_the_same_project_as_importing_by_folder(
    cursor_project, tmp_path, monkeypatch
):
    # The two entry points are one project: the checkout path and the list entry
    # describe the same thing, and a user who uses both must not get a duplicate.
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project

    by_folder = import_cursor_project(project, home = home)
    by_slug = import_cursor_workspace(_slug(project), home = home)

    assert by_slug.project_id == by_folder.project_id
    assert len(studio_db.list_chat_projects()) == 1
    assert len(studio_db.list_chat_threads()) == 1
    assert by_slug.already_imported is True


def test_importing_a_workspace_the_user_named_keeps_that_name(
    cursor_project, tmp_path, monkeypatch
):
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project

    import_cursor_workspace(_slug(project), home = home, name = "Header work")
    assert _stored_project(project)["name"] == "Header work"

    # A later pass has nothing better to say than the name already on the row.
    import_cursor_workspace(_slug(project), home = home)
    assert _stored_project(project)["name"] == "Header work"


def test_importing_everything_covers_each_project_once(cursor_project, tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project
    second = home / "projects" / "Users-someone-second-app" / "agent-transcripts" / "session-7"
    second.mkdir(parents = True)
    (second / "session-7.jsonl").write_text(
        _transcript([_turn("user", [{"type": "text", "text": "second project question"}])]),
        encoding = "utf-8",
    )

    results = import_all_cursor_workspaces(home = home, allow_stdio = True)

    assert {result.slug for result in results} == {_slug(project), "Users-someone-second-app"}
    assert len(studio_db.list_chat_projects()) == 2
    assert len(studio_db.list_chat_threads()) == 2
    # The MCP config is only reachable through the checkout, so the project whose
    # folder is gone contributes history alone.
    orphan = next(result for result in results if result.folder_missing)
    assert orphan.mcp_created == []
    assert orphan.threads
    assert any("no longer exists" in warning for warning in orphan.warnings)


def test_importing_everything_writes_a_shared_mcp_server_once(
    cursor_project, tmp_path, monkeypatch
):
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project
    twin = tmp_path / "workspace" / "my-twin"
    (twin / ".cursor").mkdir(parents = True)
    (twin / ".cursor" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"docs": {"url": "https://example.com/mcp"}}}),
        encoding = "utf-8",
    )
    twin_state = home / "projects" / discovery.state_slug_candidates(twin.resolve())[0]
    (twin_state / "agent-transcripts" / "session-6").mkdir(parents = True)
    (twin_state / "agent-transcripts" / "session-6" / "session-6.jsonl").write_text(
        _transcript([_turn("user", [{"type": "text", "text": "twin question"}])]),
        encoding = "utf-8",
    )

    results = import_all_cursor_workspaces(home = home, allow_stdio = True)

    servers = [row["display_name"] for row in mcp_servers_db.list_servers()]
    assert sorted(servers) == ["docs", "local-fs"]
    assert sum(len(result.mcp_created) for result in results) == 2
    assert any(result.mcp_skipped == ["docs"] for result in results)


def test_a_session_filed_under_two_projects_is_imported_once(cursor_project, tmp_path, monkeypatch):
    # Cursor records a session that began before a folder was opened under both
    # that folder and the no-folder window. It is one conversation either way.
    _reset_db(tmp_path, monkeypatch)
    project, home = cursor_project
    shared = home / "projects" / discovery.NO_FOLDER_SLUG / "agent-transcripts" / "session-1"
    shared.mkdir(parents = True)
    (shared / "session-1.jsonl").write_text(
        _transcript([_turn("user", [{"type": "text", "text": "Fix the header spacing"}])]),
        encoding = "utf-8",
    )

    results = import_all_cursor_workspaces(home = home)

    assert len(studio_db.list_chat_threads()) == 1
    # The folder owns it, so the no-folder window is the one that gives it up.
    no_folder = next(result for result in results if result.slug == discovery.NO_FOLDER_SLUG)
    real = next(result for result in results if result.slug == _slug(project))
    assert real.threads and no_folder.threads == []
    assert no_folder.shared_sessions == 1
    thread = studio_db.list_chat_threads()[0]
    assert thread["projectId"] == real.project_id


def test_a_project_with_no_folder_is_named_after_its_slug_not_its_last_token(cursor_project):
    _, home = cursor_project
    slug_root = discovery.state_slug_candidates(Path.home().resolve())[0]
    orphan = home / "projects" / f"{slug_root}-work-www.example.com-fr"
    (orphan / "agent-transcripts" / "session-5").mkdir(parents = True)
    (orphan / "agent-transcripts" / "session-5" / "session-5.jsonl").write_text(
        _transcript([_turn("user", [{"type": "text", "text": "hi"}])]), encoding = "utf-8"
    )

    listed = {item.slug: item for item in discovery.list_cursor_workspaces(home)}

    # "fr" would be the last token and would name nothing recognisable.
    assert listed[orphan.name].name == "work-www.example.com-fr"


def test_importing_a_slug_cursor_never_recorded_is_an_error(tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    with pytest.raises(CursorImportError):
        import_cursor_workspace("Users-nobody-nothing", home = tmp_path / "cursor-home")


def test_a_slug_shaped_like_a_path_is_refused_rather_than_joined(tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    with pytest.raises(CursorImportError):
        import_cursor_workspace("../../etc", home = tmp_path / "cursor-home")


def test_import_of_an_empty_folder_says_so(tmp_path, monkeypatch):
    _reset_db(tmp_path, monkeypatch)
    folder = tmp_path / "empty"
    folder.mkdir()

    result = import_cursor_project(folder, home = tmp_path / "cursor-home")

    assert not result.imported_anything
    assert any("No Cursor data found" in warning for warning in result.warnings)
