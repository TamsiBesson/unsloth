# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The HTTP surface the app's "Import from Cursor" screen is built on.

Covers what the routes add over the importer the other suite exercises: the
project listing, the preview/import split, and the guards on what a client is
allowed to select.
"""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.cursor_import import discovery
from routes import cursor_import as cursor_import_routes
from storage import mcp_servers_db, studio_db


@pytest.fixture
def cursor_home(tmp_path, monkeypatch):
    """A Cursor install with one project, wired as the app would see it."""
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", False)
    monkeypatch.setattr(mcp_servers_db, "_schema_ready", False)
    # tmp_path lives under /private/var on macOS, which the shared path denylist
    # refuses; the policy itself is tested where it is defined.
    monkeypatch.setattr(cursor_import_routes, "is_denied_system_path", lambda _path: False)

    home = tmp_path / "cursor-home"
    project = tmp_path / "workspace" / "my-app"
    (project / ".cursor" / "rules").mkdir(parents = True)
    (project / "AGENTS.md").write_text("Run the tests.", encoding = "utf-8")
    (project / ".cursor" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"docs": {"url": "https://example.com/mcp"}}}),
        encoding = "utf-8",
    )

    slug = discovery.state_slug_candidates(project.resolve())[0]
    session = home / "projects" / slug / "agent-transcripts" / "session-1"
    session.mkdir(parents = True)
    (session / "session-1.jsonl").write_text(
        json.dumps(
            {
                "role": "user",
                "message": {"content": [{"type": "text", "text": "Fix the header"}]},
            }
        )
        + "\n",
        encoding = "utf-8",
    )
    monkeypatch.setenv(discovery.CURSOR_HOME_ENV, str(home))
    return {"home": home, "project": project, "slug": slug}


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(cursor_import_routes.router, prefix = "/api/import")
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    return TestClient(app)


def test_the_project_list_offers_what_cursor_has(client, cursor_home):
    response = client.get("/api/import/cursor/workspaces")

    assert response.status_code == 200
    body = response.json()
    assert body["cursor_home"] == str(cursor_home["home"])
    assert len(body["workspaces"]) == 1
    workspace = body["workspaces"][0]
    assert workspace["slug"] == cursor_home["slug"]
    assert workspace["name"] == "my-app"
    assert workspace["path"] == str(cursor_home["project"].resolve())
    assert workspace["session_count"] == 1
    assert workspace["folder_missing"] is False
    assert workspace["already_imported"] is False


def test_the_list_marks_a_project_an_earlier_import_already_created(client, cursor_home):
    imported = client.post("/api/import/cursor", json = {"slugs": [cursor_home["slug"]]})
    assert imported.status_code == 200

    workspace = client.get("/api/import/cursor/workspaces").json()["workspaces"][0]
    assert workspace["already_imported"] is True
    assert workspace["project_id"] == imported.json()["projects"][0]["project_id"]


def test_a_preview_reports_the_totals_and_writes_nothing(client, cursor_home):
    response = client.post("/api/import/cursor/preview", json = {"slugs": [cursor_home["slug"]]})

    assert response.status_code == 200
    body = response.json()
    assert body["dry_run"] is True
    assert body["totals"] == {
        "projects": 1,
        "chats": 1,
        "messages": 1,
        "mcp_servers": 1,
        "prompts": 0,
        "instructions": 1,
        "warnings": 0,
    }
    project = body["projects"][0]
    assert project["chats"] == [{"session_id": "session-1", "title": "Fix the header"}]
    assert project["project_name"] == "Cursor · my-app"
    assert studio_db.list_chat_projects() == []


def test_importing_a_selected_project_writes_it(client, cursor_home):
    response = client.post(
        "/api/import/cursor",
        json = {"slugs": [cursor_home["slug"]], "name": "Header work"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["dry_run"] is False
    assert body["totals"]["chats"] == 1
    stored = studio_db.get_chat_project(body["projects"][0]["project_id"])
    assert stored["name"] == "Header work"
    assert "Run the tests." in stored["instructions"]
    assert len(studio_db.list_chat_threads()) == 1


def test_importing_everything_needs_no_slugs(client, cursor_home):
    response = client.post("/api/import/cursor", json = {"all_workspaces": True})

    assert response.status_code == 200
    assert response.json()["totals"]["projects"] == 1
    assert len(studio_db.list_chat_projects()) == 1


def test_importing_a_folder_by_path_works_for_a_project_cursor_cannot_be_asked_about(
    client, cursor_home
):
    response = client.post("/api/import/cursor", json = {"path": str(cursor_home["project"])})

    assert response.status_code == 200
    assert response.json()["projects"][0]["slug"] == cursor_home["slug"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"all_workspaces": True, "slugs": ["a"]},
        {"all_workspaces": True, "path": "/tmp"},
        {"slugs": ["a"], "path": "/tmp"},
    ],
)
def test_exactly_one_selection_is_required(client, cursor_home, payload):
    response = client.post("/api/import/cursor", json = payload)
    assert response.status_code == 400
    assert "exactly one" in response.json()["detail"]


def test_a_path_that_is_not_a_directory_is_refused(client, cursor_home, tmp_path):
    file_path = tmp_path / "not-a-folder.txt"
    file_path.write_text("x", encoding = "utf-8")

    response = client.post("/api/import/cursor", json = {"path": str(file_path)})

    assert response.status_code == 400
    assert "not a directory" in response.json()["detail"]


def test_a_system_directory_is_refused(client, cursor_home, monkeypatch):
    monkeypatch.setattr(cursor_import_routes, "is_denied_system_path", lambda _path: True)

    response = client.post("/api/import/cursor", json = {"path": str(cursor_home["project"])})

    assert response.status_code == 400
    assert "System directories" in response.json()["detail"]


def test_a_slug_cursor_does_not_have_is_a_client_error(client, cursor_home):
    response = client.post("/api/import/cursor", json = {"slugs": ["Users-nobody-nothing"]})

    assert response.status_code == 400
    assert "no project recorded" in response.json()["detail"]
