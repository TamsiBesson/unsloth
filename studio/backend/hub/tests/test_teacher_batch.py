# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from hub.schemas.datasets import (
    TeacherAnswerRequest,
    TeacherLoginRequest,
    TeacherPair,
    TeacherPromptsRequest,
    TeacherSaveRequest,
)
from hub.services.datasets import teacher_batch

Completed = teacher_batch.subprocess.CompletedProcess


class FakeLogin:
    def __init__(self, code = None):
        self.code = code
        self.stdin = None
        self.terminated = False

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated = True
        self.code = -15

    def wait(self, timeout = None):
        return self.code

    def kill(self):
        self.code = -9


def test_conversation_requests_use_the_opening_turn_once():
    def chat(first, later):
        return json.dumps(
            {
                "messages": [
                    {"role": "user", "content": first},
                    {"role": "assistant", "content": "old answer"},
                    {"role": "user", "content": later},
                    {"role": "assistant", "content": "stored reply"},
                ],
            },
        )

    lines = [
        chat("Refactor this parser into small functions", "ok"),
        chat("Refactor this parser into small functions", "thanks"),
        chat("ok", "Write the tests now please"),
        "not json",
    ]
    prompts = teacher_batch.prompts_from_personal_lines(lines, limit = 10)
    assert prompts == ["Refactor this parser into small functions"]


def test_dataset_rows_give_one_request_and_long_ones_are_skipped():
    rows = [
        {"instruction": "Sort the list in place", "input": "[3, 1, 2]", "output": "x"},
        {"conversations": [{"from": "human", "value": "Explain Python decorators"}]},
        {"problem": "Prove that the sum of two even numbers is even."},
        {"instruction": "y" * (teacher_batch.PROMPT_CHARS + 1)},
        {"text": "a story without a request"},
    ]
    requests = [teacher_batch.request_from_row(row) for row in rows]
    assert requests[0] == "Sort the list in place\n\n[3, 1, 2]"
    assert requests[1] == "Explain Python decorators"
    assert requests[4] == ""
    kept = teacher_batch._collect(requests, limit = 10)
    assert kept == requests[:3]


def test_unknown_dataset_is_rejected():
    request = TeacherPromptsRequest(source = "huggingface", dataset_id = "someone/private")
    with pytest.raises(HTTPException) as caught:
        teacher_batch.teacher_prompts_response(request, None)
    assert caught.value.status_code == 400


def test_code_datasets_are_offered():
    listed = teacher_batch.teacher_sources_response(include_tools = False).datasets
    assert "bigcode/self-oss-instruct-sc2-exec-filter-50k" in listed
    assert "unsloth/alpaca-cleaned" in listed


def test_the_hub_stream_is_closed_after_reading(monkeypatch):
    closed = []
    held = []

    def rows():
        try:
            for index in range(100):
                yield {"instruction": f"Write helper number {index} for the parser"}
        finally:
            closed.append(True)

    def open_stream(dataset_id, token):
        stream = rows()
        # datasets keeps its reader referenced, so it is not closed when the caller returns.
        held.append(stream)
        return stream

    monkeypatch.setattr(teacher_batch, "_open_stream", open_stream)
    prompts = teacher_batch.prompts_from_dataset(
        "bigcode/self-oss-instruct-sc2-exec-filter-50k", 3, None
    )
    assert len(prompts) == 3
    assert closed == [True]


def test_commands_stay_read_only_and_pass_the_chosen_model():
    prompt = "Write a function"
    cursor = teacher_batch.teacher_command(
        "cursor", teacher_batch.Path("/bin/agent"), prompt, "/tmp/work"
    )
    claude = teacher_batch.teacher_command(
        "claude", teacher_batch.Path("/bin/claude"), prompt, "/tmp/work"
    )
    opus = teacher_batch.teacher_command(
        "claude",
        teacher_batch.Path("/bin/claude"),
        prompt,
        "/tmp/work",
        "opus",
    )
    codex = teacher_batch.teacher_command(
        "codex",
        teacher_batch.Path("/bin/codex"),
        prompt,
        "/tmp/work",
        "gpt-5-codex",
    )
    assert cursor[1:9] == [
        "--print",
        "--mode",
        "ask",
        "--output-format",
        "text",
        "--sandbox",
        "enabled",
        "--trust",
    ]
    assert cursor[-3:] == ["--model", "auto", prompt]
    assert claude[1:6] == ["-p", "--tools", "", "--permission-prompts", "none"]
    assert "--model" not in claude
    assert "--permission-mode" not in claude
    assert opus[-3:] == ["--model", "opus", prompt]
    assert codex[1:5] == ["exec", "--skip-git-repo-check", "-s", "read-only"]
    assert codex[-3:] == ["-m", "gpt-5-codex", prompt]


def test_a_model_id_cannot_be_read_as_a_flag():
    with pytest.raises(ValidationError):
        TeacherAnswerRequest(teacher = "cursor", model = "--workspace", prompt = "Hi")
    accepted = TeacherAnswerRequest(
        teacher = "cursor",
        model = "claude-opus-4-8[context=1m,effort=high]",
        prompt = "Hi",
    )
    assert accepted.model.startswith("claude-opus")


def test_cursor_model_list_is_parsed_without_colors():
    output = (
        "\x1b[2mAvailable models\x1b[22m\n\n"
        "\x1b[36mauto\x1b[39m \x1b[2m- Auto\x1b[22m\n"
        "\x1b[32mclaude-opus-4-8\x1b[39m \x1b[2m- Claude Opus\x1b[22m\x1b[2m (current, default)\x1b[22m\n"
        "gpt-5.5 - GPT-5.5\n\n"
        "\x1b[2mTip: use --model <id> to switch.\x1b[22m\n"
    )
    assert teacher_batch.parse_cursor_models(output) == ["auto", "claude-opus-4-8", "gpt-5.5"]
    assert teacher_batch.parse_cursor_models("Error: Authentication required.") is None


def test_status_reports_sign_in_and_billing(monkeypatch, tmp_path):
    monkeypatch.setattr(teacher_batch, "find_teacher", lambda teacher: tmp_path / teacher)

    def signed_out(argv):
        return Completed(argv, 1, stdout = "", stderr = "Error: Authentication required.")

    cursor = teacher_batch.teacher_status("cursor", signed_out)
    assert cursor.installed and not cursor.signed_in
    assert cursor.models == ["auto"]

    def listed(argv):
        return Completed(
            argv, 0, stdout = "Available models\n\ngpt-5.5 - GPT\nauto - Auto\n", stderr = ""
        )

    cursor = teacher_batch.teacher_status("cursor", listed)
    assert cursor.signed_in
    assert cursor.models == ["auto", "gpt-5.5"]

    def console_key(argv):
        assert argv[1:] == ["auth", "status", "--json"]
        payload = {"loggedIn": True, "authMethod": "api_key"}
        return Completed(argv, 0, stdout = json.dumps(payload), stderr = "")

    claude = teacher_batch.teacher_status("claude", console_key)
    assert claude.signed_in and claude.uses_api_key
    assert claude.models[0] == "auto"

    def chatgpt(argv):
        return Completed(argv, 0, stdout = "Logged in using ChatGPT\n", stderr = "")

    codex = teacher_batch.teacher_status("codex", chatgpt)
    assert codex.signed_in and not codex.uses_api_key


def test_tools_are_hidden_from_other_accounts():
    def probe(_argv):
        raise AssertionError("no tool should run for another account")

    response = teacher_batch.teacher_sources_response(include_tools = False, probe = probe)
    assert [teacher.installed for teacher in response.teachers] == [False, False, False]


def test_login_returns_the_sign_in_link_and_replaces_a_pending_one(monkeypatch, tmp_path):
    monkeypatch.setattr(teacher_batch, "find_teacher", lambda _teacher: tmp_path / "agent")
    monkeypatch.setattr(teacher_batch, "_logins", {})
    started = []

    def spawn(argv, log_path):
        assert argv[1:] == ["login"]
        log_path.write_text(
            "Waiting for browser authentication...\n"
            "Open a browser and navigate to this link: https://cursor.com/loginDeepControl?challenge=abc\n",
        )
        started.append(FakeLogin())
        return started[-1]

    first = teacher_batch.teacher_login_response(TeacherLoginRequest(teacher = "cursor"), spawn = spawn)
    second = teacher_batch.teacher_login_response(
        TeacherLoginRequest(teacher = "cursor"), spawn = spawn
    )
    assert first.url == "https://cursor.com/loginDeepControl?challenge=abc"
    assert first.running and second.running
    assert started[0].terminated and not started[1].terminated


def test_the_sign_in_tool_does_not_open_a_browser_itself(monkeypatch, tmp_path):
    seen = {}

    def popen(argv, **kwargs):
        seen.update(kwargs["env"])
        return FakeLogin()

    monkeypatch.setattr(teacher_batch.subprocess, "Popen", popen)
    teacher_batch._spawn_login(["/bin/agent", "login"], tmp_path / "login.log")
    assert seen["NO_OPEN_BROWSER"] == "1"


def test_a_sign_in_stays_pending_until_it_ends_or_is_abandoned(monkeypatch):
    waiting = FakeLogin()
    abandoned = FakeLogin()
    finished = FakeLogin(code = 0)
    monkeypatch.setattr(
        teacher_batch,
        "_logins",
        {"cursor": (waiting, 100.0), "claude": (abandoned, 0.0), "codex": (finished, 100.0)},
    )
    assert teacher_batch._pending_logins(now = 650.0) == {"cursor"}
    assert abandoned.terminated and not waiting.terminated


def test_login_that_exits_with_an_error_reports_it(monkeypatch, tmp_path):
    monkeypatch.setattr(teacher_batch, "find_teacher", lambda _teacher: tmp_path / "claude")
    monkeypatch.setattr(teacher_batch, "_logins", {})

    def spawn(argv, log_path):
        assert argv[1:] == ["auth", "login", "--claudeai"]
        log_path.write_text("Starting...\nLogin failed: network unreachable\n")
        return FakeLogin(code = 1)

    with pytest.raises(HTTPException) as caught:
        teacher_batch.teacher_login_response(
            TeacherLoginRequest(teacher = "claude"),
            spawn = spawn,
            wait_seconds = 0,
        )
    assert caught.value.status_code == 502
    assert caught.value.detail == "Login failed: network unreachable"


def test_answer_uses_the_tool_stdout(monkeypatch, tmp_path):
    monkeypatch.setattr(teacher_batch, "find_teacher", lambda _teacher: tmp_path / "agent")

    def run(argv, cwd, timeout):
        assert argv[0].endswith("agent")
        assert "fenced code blocks" in argv[-1]
        assert "What is 2 + 2?" in argv[-1]
        return Completed(argv, 0, stdout = "4\n", stderr = "")

    response = teacher_batch.teacher_answer_response(
        TeacherAnswerRequest(teacher = "cursor", prompt = "What is 2 + 2?"),
        run = run,
    )
    assert response.answer == "4"
    assert response.error is None


def test_account_errors_on_stdout_reach_the_user(monkeypatch, tmp_path):
    monkeypatch.setattr(teacher_batch, "find_teacher", lambda _teacher: tmp_path / "claude")

    def run(argv, cwd, timeout):
        return Completed(argv, 1, stdout = "Credit balance is too low\n", stderr = "")

    response = teacher_batch.teacher_answer_response(
        TeacherAnswerRequest(teacher = "claude", prompt = "Hello there"),
        run = run,
    )
    assert response.answer == ""
    assert response.error == "Credit balance is too low"


def test_an_answer_too_long_to_keep_is_skipped_not_cut(monkeypatch, tmp_path):
    monkeypatch.setattr(teacher_batch, "find_teacher", lambda _teacher: tmp_path / "agent")

    def run(argv, cwd, timeout):
        return Completed(argv, 0, stdout = "z" * (teacher_batch.ANSWER_CHARS + 1), stderr = "")

    response = teacher_batch.teacher_answer_response(
        TeacherAnswerRequest(teacher = "cursor", prompt = "Write a long essay"),
        run = run,
    )
    assert response.answer == ""
    assert response.error == "The answer was too long to keep."


def test_save_writes_user_and_assistant_only(monkeypatch, tmp_path):
    destination = tmp_path / "teacher-answers.jsonl"

    def upload(_name):
        return "teacher-answers.jsonl", destination, 1_000_000, "1 MB"

    monkeypatch.setattr(teacher_batch.dataset_local, "_upload_destination", upload)
    saved = teacher_batch.teacher_save_response(
        TeacherSaveRequest(
            pairs = [TeacherPair(prompt = "Question", answer = "From Cursor")],
        ),
    )
    row = json.loads(destination.read_text())
    assert saved.rows == 1
    assert row["messages"][1] == {"role": "assistant", "content": "From Cursor"}
