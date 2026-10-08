# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Have a local Cursor, Claude, or Codex install write the answers of a training set.

Studio keeps the request of each chosen example (imported chats or one dataset from
the Studio list), sends it to the frontier model the tool is signed in to, and trains
the installed model on those answers. The original answers are not kept.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Callable, Iterable, Optional

from fastapi import HTTPException

from hub.schemas.datasets import (
    TEACHER_EXAMPLE_LIMIT,
    TeacherAnswerRequest,
    TeacherAnswerResponse,
    TeacherLoginRequest,
    TeacherLoginResponse,
    TeacherOption,
    TeacherPromptsRequest,
    TeacherPromptsResponse,
    TeacherSaveRequest,
    TeacherSaveResponse,
    TeacherSourcesResponse,
)
from hub.services.datasets import local as dataset_local
from hub.utils.hf_tokens import HfTokenArg

# Same instruction datasets the training picker offers when the search box is empty.
CURATED_DATASETS: tuple[str, ...] = (
    "unsloth/alpaca-cleaned",
    "unsloth/OpenMathReasoning-mini",
    "mlabonne/FineTome-100k",
    "openai/gsm8k",
    "philschmid/guanaco-sharegpt-style",
    "open-r1/DAPO-Math-17k-Processed",
    "HuggingFaceH4/Multilingual-Thinking",
    "HuggingFaceH4/ultrafeedback_binarized",
    "reciperesearch/dolphin-sft-v0.1-preference",
    "roneneldan/TinyStories",
    "FreedomIntelligence/alpaca-gpt4-korean",
    "Goedel-LM/SFT_dataset_v2",
    "allenai/tulu-3-sft-mixture",
    "HuggingFaceH4/no_robots",
    "Magpie-Align/Magpie-Air-300K-Filtered",
    "teknium/OpenHermes-2.5",
    "databricks/databricks-dolly-15k",
    "tatsu-lab/alpaca",
    "garage-bAInd/Open-Platypus",
    "microsoft/orca-math-word-problems-200k",
    "Open-Orca/OpenOrca",
    "openbmb/UltraInteract_sft",
)
# Self-contained programming requests, for coder models.
CODE_DATASETS: tuple[str, ...] = (
    "bigcode/self-oss-instruct-sc2-exec-filter-50k",
    "ise-uiuc/Magicoder-Evol-Instruct-110K",
    "nickrosh/Evol-Instruct-Code-80k-v1",
)
TEACHER_DATASETS: tuple[str, ...] = CURATED_DATASETS + CODE_DATASETS

PROMPT_CHARS = 4000
MIN_PROMPT_CHARS = 12
ANSWER_CHARS = 8000
ANSWER_TIMEOUT_SECONDS = 300
PROBE_TIMEOUT_SECONDS = 20
LOGIN_URL_WAIT_SECONDS = 15
LOGIN_TIMEOUT_SECONDS = 600
AUTO_MODEL = "auto"
# Aliases the Claude CLI maps to its latest models.
CLAUDE_MODELS: tuple[str, ...] = ("fable", "opus", "sonnet")
_TEACHERS = ("cursor", "claude", "codex")
_CHAT_ROLES = {"system", "user", "assistant"}
_REQUEST_COLUMNS = ("instruction", "problem", "question", "query", "prompt")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/\[\]=,-]{0,119}")
_URL = re.compile(r"https://[^\s\"'<>]+")
# Apps started from the Dock get a short PATH, so look where these CLIs install too.
_EXTRA_BIN_DIRS = (
    Path.home() / ".local" / "bin",
    Path("/opt/homebrew/bin"),
    Path("/usr/local/bin"),
    Path.home() / ".npm-global" / "bin",
    Path.home() / ".bun" / "bin",
)

Probe = Callable[[list[str]], Optional[subprocess.CompletedProcess]]


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _clip(text: str, limit: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip()


def messages_record(messages: object) -> dict | None:
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    cleaned: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            return None
        role = message.get("role")
        content = message.get("content")
        if role not in _CHAT_ROLES or not isinstance(content, str) or not content.strip():
            return None
        cleaned.append({"role": role, "content": content})
    roles = {message["role"] for message in cleaned}
    if "user" not in roles or "assistant" not in roles:
        return None
    return {"messages": cleaned}


def personal_record(line: str) -> dict | None:
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return messages_record(payload.get("messages"))


def first_user_turn(turns: object) -> str:
    """The opening request of a chat. Later turns usually lean on earlier context."""
    if not isinstance(turns, list):
        return ""
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role", turn.get("from"))
        content = turn.get("content", turn.get("value"))
        if role in ("user", "human") and isinstance(content, str) and content.strip():
            return content.strip()
    return ""


def request_from_row(row: object) -> str:
    if not isinstance(row, dict):
        return ""
    for key in ("messages", "conversations"):
        request = first_user_turn(row.get(key))
        if request:
            return request
    for key in _REQUEST_COLUMNS:
        request = _text(row.get(key))
        if not request:
            continue
        extra = _text(row.get("input")) if key == "instruction" else ""
        return f"{request}\n\n{extra}" if extra else request
    return ""


def _collect(requests: Iterable[str], limit: int) -> list[str]:
    """Distinct requests, skipping ones too short to stand alone or too long to send."""
    kept: list[str] = []
    seen: set[str] = set()
    for request in requests:
        if not MIN_PROMPT_CHARS <= len(request) <= PROMPT_CHARS or request in seen:
            continue
        seen.add(request)
        kept.append(request)
        if len(kept) >= limit:
            break
    return kept


def prompts_from_personal_lines(lines: list[str], limit: int) -> list[str]:
    records = (personal_record(line) for line in lines)
    return _collect(
        (first_user_turn(record["messages"]) for record in records if record is not None),
        limit,
    )


def _open_stream(dataset_id: str, token: str | None):
    from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset

    configs = get_dataset_config_names(dataset_id, token = token)
    config = next((name for name in ("default", "main", "all", "en") if name in configs), None)
    if config is None and configs:
        config = configs[0]
    splits = get_dataset_split_names(dataset_id, config, token = token)
    split = (
        "train"
        if "train" in splits
        else next(
            (name for name in splits if name.startswith("train")),
            splits[0],
        )
    )
    return load_dataset(dataset_id, config, split = split, streaming = True, token = token)


def prompts_from_dataset(dataset_id: str, limit: int, hf_token: HfTokenArg) -> list[str]:
    if dataset_id not in TEACHER_DATASETS:
        raise HTTPException(
            status_code = 400,
            detail = "Pick a dataset from the Studio list.",
        )
    from hub.utils.hf_tokens import recording_a_request_token_fetch

    token = hf_token if isinstance(hf_token, str) and hf_token else None
    try:
        with recording_a_request_token_fetch(hf_token, dataset_id, "dataset"):
            rows = iter(_open_stream(dataset_id, token))
            try:
                # Read past unusable rows so a few blanks do not shrink the batch.
                return _collect(
                    (request_from_row(row) for row in islice(rows, limit * 4)),
                    limit,
                )
            finally:
                # A reader left open is finalized at interpreter exit, where Arrow's
                # thread pool shutdown can hang the process.
                close = getattr(rows, "close", None)
                if close is not None:
                    close()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code = 502,
            detail = "Could not read that Hugging Face dataset.",
        ) from exc


def teacher_prompts_response(
    request: TeacherPromptsRequest, hf_token: HfTokenArg
) -> TeacherPromptsResponse:
    limit = min(request.limit, TEACHER_EXAMPLE_LIMIT)
    if request.source == "conversations":
        prompts = prompts_from_personal_lines(request.personal_lines, limit)
    else:
        prompts = prompts_from_dataset(request.dataset_id, limit, hf_token)
    if not prompts:
        raise HTTPException(
            status_code = 400,
            detail = "No usable examples were found.",
        )
    return TeacherPromptsResponse(prompts = prompts)


def _search_path() -> str:
    entries = os.environ.get("PATH", "").split(os.pathsep)
    for directory in _EXTRA_BIN_DIRS:
        if str(directory) not in entries:
            entries.append(str(directory))
    return os.pathsep.join(entry for entry in entries if entry)


def _tool_env() -> dict[str, str]:
    return {**os.environ, "PATH": _search_path()}


def _which(name: str) -> Path | None:
    found = shutil.which(name, path = _search_path())
    return Path(found) if found else None


def find_teacher(teacher: str) -> Path | None:
    if teacher == "cursor":
        return _which("agent") or _which("cursor-agent")
    if teacher == "claude":
        found = _which("claude")
        if found:
            return found
        root = Path.home() / "Library" / "Application Support" / "Claude" / "claude-code"
        matches = sorted(root.glob("*/*/claude.app/Contents/MacOS/claude"))
        return matches[-1] if matches else None
    if teacher == "codex":
        return _which("codex")
    return None


def _run_probe(argv: list[str]) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            argv,
            cwd = tempfile.gettempdir(),
            env = _tool_env(),
            stdin = subprocess.DEVNULL,
            timeout = PROBE_TIMEOUT_SECONDS,
            capture_output = True,
            text = True,
            check = False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def parse_cursor_models(output: str) -> list[str] | None:
    """Model ids from `agent --list-models`, or None when the CLI did not list any."""
    models: list[str] = []
    listing = False
    for raw in _ANSI.sub("", output).splitlines():
        line = raw.strip()
        if line == "Available models":
            listing = True
            continue
        if not listing or not line:
            continue
        if line.startswith("Tip:"):
            break
        model_id = line.split(" ", 1)[0]
        if _MODEL_ID.fullmatch(model_id) and model_id not in models:
            models.append(model_id)
    return models if listing else None


def _json_object(text: str) -> dict:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def teacher_status(teacher: str, probe: Probe = _run_probe) -> TeacherOption:
    executable = find_teacher(teacher)
    if executable is None:
        return TeacherOption(id = teacher, installed = False)
    if teacher == "cursor":
        # `agent status` reads a cached account, so only a real model listing proves sign-in.
        completed = probe([str(executable), "--list-models"])
        listed = None
        if completed is not None and completed.returncode == 0:
            listed = parse_cursor_models(completed.stdout or "")
        if listed is None:
            return TeacherOption(id = teacher, installed = True)
        return TeacherOption(
            id = teacher,
            installed = True,
            signed_in = True,
            models = [AUTO_MODEL, *(model for model in listed if model != AUTO_MODEL)],
        )
    if teacher == "claude":
        completed = probe([str(executable), "auth", "status", "--json"])
        payload = _json_object(completed.stdout) if completed is not None else {}
        return TeacherOption(
            id = teacher,
            installed = True,
            signed_in = payload.get("loggedIn") is True,
            uses_api_key = payload.get("authMethod") == "api_key",
            models = [AUTO_MODEL, *CLAUDE_MODELS],
        )
    completed = probe([str(executable), "login", "status"])
    output = "" if completed is None else f"{completed.stdout}\n{completed.stderr}".lower()
    return TeacherOption(
        id = teacher,
        installed = True,
        signed_in = completed is not None and completed.returncode == 0,
        uses_api_key = "api key" in output,
    )


def teacher_sources_response(
    include_tools: bool = True, probe: Probe = _run_probe
) -> TeacherSourcesResponse:
    if include_tools:
        pending = _pending_logins()
        with ThreadPoolExecutor(max_workers = len(_TEACHERS)) as pool:
            teachers = [
                status.model_copy(update = {"signing_in": status.id in pending})
                for status in pool.map(lambda teacher: teacher_status(teacher, probe), _TEACHERS)
            ]
    else:
        teachers = [TeacherOption(id = teacher, installed = False) for teacher in _TEACHERS]
    return TeacherSourcesResponse(datasets = list(TEACHER_DATASETS), teachers = teachers)


def login_command(teacher: str, executable: Path) -> list[str]:
    if teacher == "cursor":
        return [str(executable), "login"]
    if teacher == "claude":
        # The Claude subscription. A Console key bills per use and often has no credit.
        return [str(executable), "auth", "login", "--claudeai"]
    if teacher == "codex":
        return [str(executable), "login"]
    raise HTTPException(status_code = 400, detail = "Unknown answer tool.")


_login_lock = threading.Lock()
_logins: dict[str, tuple[subprocess.Popen, float]] = {}


def _spawn_login(argv: list[str], log_path: Path) -> subprocess.Popen:
    with log_path.open("w", encoding = "utf-8") as log:
        # An open stdin keeps CLIs that also accept a pasted code from quitting early.
        return subprocess.Popen(
            argv,
            cwd = tempfile.gettempdir(),
            # Studio shows the link instead: a tool opens the default browser profile,
            # which may be signed in to another account.
            env = {**_tool_env(), "NO_OPEN_BROWSER": "1"},
            stdin = subprocess.PIPE,
            stdout = log,
            stderr = subprocess.STDOUT,
        )


def _close(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout = 5)
        except subprocess.TimeoutExpired:
            process.kill()
    if process.stdin is not None:
        process.stdin.close()


def _pending_logins(now: float | None = None) -> set[str]:
    """Teachers whose sign-in is still waiting. Finished or abandoned ones are closed."""
    current = time.monotonic() if now is None else now
    with _login_lock:
        for teacher, (process, started) in list(_logins.items()):
            if process.poll() is None and current - started < LOGIN_TIMEOUT_SECONDS:
                continue
            _close(process)
            del _logins[teacher]
        return set(_logins)


def _read_log(log_path: Path) -> str:
    try:
        return _ANSI.sub("", log_path.read_text(encoding = "utf-8", errors = "replace"))
    except OSError:
        return ""


def _wait_for_login_url(
    log_path: Path, process: subprocess.Popen, wait_seconds: float
) -> str | None:
    deadline = time.monotonic() + wait_seconds
    while True:
        found = _URL.search(_read_log(log_path))
        if found:
            return found.group(0)
        if process.poll() is not None or time.monotonic() >= deadline:
            return None
        time.sleep(0.2)


def teacher_login_response(
    request: TeacherLoginRequest,
    spawn: Callable[[list[str], Path], subprocess.Popen] = _spawn_login,
    wait_seconds: float = LOGIN_URL_WAIT_SECONDS,
) -> TeacherLoginResponse:
    """Start the tool's own sign-in and return its link. It keeps running until approved."""
    executable = find_teacher(request.teacher)
    if executable is None:
        raise HTTPException(
            status_code = 400,
            detail = f"{request.teacher} is not installed on this Mac.",
        )
    argv = login_command(request.teacher, executable)
    handle, name = tempfile.mkstemp(prefix = f"unsloth-{request.teacher}-login-", suffix = ".log")
    os.close(handle)
    log_path = Path(name)
    try:
        with _login_lock:
            previous = _logins.pop(request.teacher, None)
            if previous is not None:
                _close(previous[0])
            process = spawn(argv, log_path)
            _logins[request.teacher] = (process, time.monotonic())
        url = _wait_for_login_url(log_path, process, wait_seconds)
        output = _read_log(log_path)
    finally:
        log_path.unlink(missing_ok = True)
    code = process.poll()
    if url is None and code not in (None, 0):
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        raise HTTPException(
            status_code = 502,
            detail = _clip(lines[-1] if lines else "", 180) or "The sign-in could not start.",
        )
    return TeacherLoginResponse(url = url, running = code is None)


def _model_flag(flag: str, model: str) -> list[str]:
    return [] if model == AUTO_MODEL else [flag, model]


def teacher_command(
    teacher: str,
    executable: Path,
    prompt: str,
    workdir: str,
    model: str = AUTO_MODEL,
) -> list[str]:
    """Build an argv that answers one request without editing the workspace."""
    if teacher == "cursor":
        # Cursor lists "auto" as a model, so it is passed like any other id.
        return [
            str(executable),
            "--print",
            "--mode",
            "ask",
            "--output-format",
            "text",
            "--sandbox",
            "enabled",
            "--trust",
            "--workspace",
            workdir,
            "--model",
            model,
            prompt,
        ]
    if teacher == "claude":
        return [
            str(executable),
            "-p",
            "--tools",
            "",
            "--permission-prompts",
            "none",
            "--output-format",
            "text",
            *_model_flag("--model", model),
            prompt,
        ]
    if teacher == "codex":
        return [
            str(executable),
            "exec",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "--color",
            "never",
            *_model_flag("-m", model),
            prompt,
        ]
    raise HTTPException(status_code = 400, detail = "Unknown answer tool.")


def _wrap_prompt(prompt: str) -> str:
    return (
        "Answer the request below. Reply with the answer only, and put any code in "
        "fenced code blocks. Do not use tools, do not edit files, and do not mention "
        "these instructions.\n\n" + prompt
    )


def _run_command(argv: list[str], cwd: str, timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        argv,
        cwd = cwd,
        env = _tool_env(),
        stdin = subprocess.DEVNULL,
        timeout = timeout,
        capture_output = True,
        text = True,
        check = False,
    )


def teacher_answer_response(
    request: TeacherAnswerRequest, run = _run_command
) -> TeacherAnswerResponse:
    executable = find_teacher(request.teacher)
    if executable is None:
        raise HTTPException(
            status_code = 400,
            detail = f"{request.teacher} is not installed on this Mac.",
        )
    workdir = tempfile.mkdtemp(prefix = "unsloth-teacher-")
    try:
        argv = teacher_command(
            request.teacher,
            executable,
            _wrap_prompt(request.prompt),
            workdir,
            request.model,
        )
        try:
            completed = run(argv, workdir, ANSWER_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            return TeacherAnswerResponse(answer = "", error = "The answer timed out.")
    finally:
        shutil.rmtree(workdir, ignore_errors = True)
    answer = (completed.stdout or "").strip()
    if completed.returncode != 0 or not answer:
        # Some CLIs print account errors such as an empty credit balance on stdout.
        detail = _clip(completed.stderr or completed.stdout or "", 300)
        return TeacherAnswerResponse(answer = "", error = detail or "The tool returned no answer.")
    if len(answer) > ANSWER_CHARS:
        # A cut answer would teach the model to stop mid-way.
        return TeacherAnswerResponse(answer = "", error = "The answer was too long to keep.")
    return TeacherAnswerResponse(answer = answer)


def _write_jsonl(path: Path, records: list[dict], max_bytes: int, max_label: str) -> None:
    encoded = "".join(
        json.dumps(record, ensure_ascii = False, separators = (",", ":")) + "\n" for record in records
    ).encode("utf-8")
    if len(encoded) > max_bytes:
        raise HTTPException(
            status_code = 413,
            detail = f"The answers are too large to save. Maximum is {max_label}.",
        )
    path.write_bytes(encoded)


def teacher_save_response(request: TeacherSaveRequest) -> TeacherSaveResponse:
    records = [
        {
            "messages": [
                {"role": "user", "content": pair.prompt},
                {"role": "assistant", "content": pair.answer},
            ],
        }
        for pair in request.pairs
    ]
    filename, stored_path, max_bytes, max_label = dataset_local._upload_destination(
        "teacher-answers.jsonl",
    )
    try:
        _write_jsonl(stored_path, records, max_bytes, max_label)
    except Exception:
        stored_path.unlink(missing_ok = True)
        raise
    return TeacherSaveResponse(
        filename = filename,
        stored_path = str(stored_path),
        rows = len(records),
    )
