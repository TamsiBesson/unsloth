# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Locate what Cursor keeps on disk, for one project or for all of them.

Cursor splits a project in two. The checkout holds the configuration a team
commits -- ``.cursor/mcp.json``, ``.cursor/rules/*.mdc``, ``AGENTS.md`` -- while
the agent transcripts sit outside it, under ``~/.cursor/projects/<slug>``, where
the slug is the absolute project path with its separators turned into dashes.

That encoding is one-way. Going from a checkout to its slug is exact, which is
what an import of one folder uses. Going the other way is lossy -- ``/a/b-c`` and
``/a/b/c`` both dash to ``a-b-c`` -- so listing every project the user has means
asking the filesystem which reading exists (:func:`resolve_state_slug`) and
accepting that some slugs name a folder that has since been deleted. Those still
list: their transcripts are intact, and the history is the half worth keeping.

Nothing here reads file contents: discovery answers "which files would an import
look at", which is what the preview reports and what the parsers consume.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Same override the rest of Studio uses for a relocated home, so tests and
# non-default Cursor installs point both at one place.
CURSOR_HOME_ENV = "UNSLOTH_CURSOR_HOME"

_STATE_DIR = "projects"
_TRANSCRIPTS_DIR = "agent-transcripts"
_SUBAGENTS_DIR = "subagents"
_PROJECT_CONFIG_DIR = ".cursor"
_RULES_DIR = "rules"
_RULE_SUFFIX = ".mdc"
_MCP_CONFIG = "mcp.json"
# AGENTS.md is the current file; .cursorrules is the pre-rules-directory format
# and still present in older checkouts.
_PLAIN_INSTRUCTION_FILES = ("AGENTS.md", ".cursorrules")

# The window Cursor opens with no folder. It is not a project, but its agent
# sessions are real work, so it lists under a name that says what it is.
NO_FOLDER_SLUG = "empty-window"
_NO_FOLDER_NAME = "No folder open"

# Cursor's own bookkeeping directories, which hold no session worth importing.
_INTERNAL_SLUG_PREFIXES = (".",)

# Ceiling on the directory probes one slug may cost. A slug of N tokens has
# 2**(N-1) readings; the filesystem prunes almost all of them immediately, and
# this stops a pathological name from walking the disk.
_RESOLVE_BUDGET = 4096


def cursor_home(override: Optional[Path] = None) -> Path:
    """Root of the Cursor state directory, ``~/.cursor`` unless overridden."""
    if override is not None:
        return Path(override).expanduser()
    from_env = (os.environ.get(CURSOR_HOME_ENV) or "").strip()
    if from_env:
        return Path(from_env).expanduser()
    return Path.home() / _PROJECT_CONFIG_DIR


def state_slug_candidates(project_path: Path) -> list[str]:
    """Directory names ``~/.cursor/projects`` may be using for this project.

    The observed encoding is the absolute path with separators replaced by
    dashes and the leading one dropped (``/Users/me/app`` ->
    ``Users-me-app``). A Windows drive letter leaves a colon that some
    filesystems cannot store, so a colon-free spelling is offered as a fallback
    rather than assumed.
    """
    dashed = re.sub(r"[\\/]+", "-", str(project_path)).strip("-")
    candidates = [dashed]
    without_colon = dashed.replace(":", "")
    if without_colon and without_colon != dashed:
        candidates.append(without_colon)
    return candidates


def _resolve_roots(first_token: str) -> list[Path]:
    """Where a slug's first token starts from on this platform."""
    if os.name != "nt":
        return [Path("/")]
    # A Windows slug begins with the drive ("C:" or, once the colon is dropped,
    # "C"). Anything else is unresolvable rather than guessed at.
    if re.fullmatch(r"[A-Za-z]:?", first_token):
        return [Path(f"{first_token[0]}:{os.sep}")]
    return []


def resolve_state_slug(slug: str, *, budget: int = _RESOLVE_BUDGET) -> Optional[Path]:
    """The checkout a state directory name denotes, when the disk says so plainly.

    Every grouping of the dash-separated tokens is a possible path; the ones
    that exist are the candidates. A single candidate is the answer. None means
    the folder was deleted or renamed after Cursor recorded it, and several
    means the name is genuinely ambiguous -- in both cases the caller gets no
    path rather than a guess, because importing the wrong directory's rules
    would be worse than importing none.
    """
    tokens = [token for token in slug.split("-") if token]
    if not tokens:
        return None

    found: list[Path] = []
    spent = 0

    def walk(base: Path, index: int) -> None:
        nonlocal spent
        if index == len(tokens):
            found.append(base)
            return
        # Longest token group first: a folder whose own name contains a dash is
        # the likelier reading, so the common case settles in one descent.
        for end in range(len(tokens), index, -1):
            if spent >= budget or len(found) > 1:
                return
            spent += 1
            child = base / "-".join(tokens[index:end])
            if child.is_dir():
                walk(child, end)

    for root in _resolve_roots(tokens[0]):
        walk(root, 0)
    return found[0] if len(found) == 1 else None


def find_state_dir(project_path: Path, home: Path) -> Optional[Path]:
    """The project's Cursor state directory, or None when it has none.

    Absent means Cursor never opened this exact folder: transcripts are keyed on
    the workspace root, so a subdirectory of a project legitimately has none.
    """
    projects_root = home / _STATE_DIR
    for slug in state_slug_candidates(project_path):
        candidate = projects_root / slug
        if candidate.is_dir():
            return candidate
    return None


def find_transcripts(state_dir: Optional[Path]) -> tuple[list[Path], int]:
    """Session transcripts, plus how many subagent transcripts were passed over.

    A session is a directory named for its id holding ``<id>.jsonl``; delegated
    runs live in a ``subagents/`` directory beside it. Those are counted and
    left alone -- they are turns inside a session that already imports, so
    replaying them as their own conversations would double the history.
    """
    if state_dir is None:
        return [], 0
    root = state_dir / _TRANSCRIPTS_DIR
    if not root.is_dir():
        return [], 0

    transcripts: list[Path] = []
    subagents = 0
    for entry in sorted(root.iterdir()):
        if entry.is_file() and entry.suffix == ".jsonl":
            # Flat layout: tolerated so an older state directory still imports.
            transcripts.append(entry)
            continue
        if not entry.is_dir():
            continue
        session = entry / f"{entry.name}.jsonl"
        if session.is_file():
            transcripts.append(session)
        subagent_dir = entry / _SUBAGENTS_DIR
        if subagent_dir.is_dir():
            subagents += sum(1 for path in subagent_dir.glob("*.jsonl"))
    return transcripts, subagents


def _last_used_ms(transcripts: list[Path], state_dir: Path) -> int:
    """When this project was last worked in, from its newest transcript."""
    stamps = []
    for path in transcripts:
        try:
            stamps.append(path.stat().st_mtime)
        except OSError:
            continue
    if not stamps:
        try:
            stamps.append(state_dir.stat().st_mtime)
        except OSError:
            return 0
    return int(max(stamps) * 1000)


@dataclass
class CursorWorkspace:
    """One project Cursor has state for, as the import list presents it."""

    slug: str
    name: str
    state_dir: Path
    project_path: Optional[Path] = None
    session_count: int = 0
    subagent_transcripts: int = 0
    has_config: bool = False
    last_used_ms: int = 0

    @property
    def path_display(self) -> str:
        """The project's location, or the slug when the folder is gone."""
        return str(self.project_path) if self.project_path else self.slug


def _workspace_config_files(project_path: Optional[Path]) -> bool:
    if project_path is None:
        return False
    config_dir = project_path / _PROJECT_CONFIG_DIR
    if (config_dir / _MCP_CONFIG).is_file() or (config_dir / _RULES_DIR).is_dir():
        return True
    return any((project_path / name).is_file() for name in _PLAIN_INSTRUCTION_FILES)


def _workspace_name(slug: str, project_path: Optional[Path]) -> str:
    if slug == NO_FOLDER_SLUG:
        return _NO_FOLDER_NAME
    if project_path is not None and project_path.name:
        return project_path.name
    # No folder to read a name from. The last token is not it either: nothing in
    # the slug says which tokens were one folder's name, and taking one leaves
    # projects called "fr" or "web". What can be dropped honestly is the home
    # directory the path started with, leaving the part that identifies it.
    try:
        home_prefix = f"{state_slug_candidates(Path.home().resolve())[0]}-"
    except (OSError, RuntimeError):
        home_prefix = ""
    if home_prefix and slug.startswith(home_prefix):
        return slug[len(home_prefix) :] or slug
    return slug


def read_workspace(state_dir: Path) -> Optional[CursorWorkspace]:
    """Inventory one state directory, or None when it holds nothing to import."""
    slug = state_dir.name
    if slug.startswith(_INTERNAL_SLUG_PREFIXES):
        return None
    transcripts, subagents = find_transcripts(state_dir)
    project_path = resolve_state_slug(slug) if slug != NO_FOLDER_SLUG else None
    has_config = _workspace_config_files(project_path)
    if not transcripts and not has_config:
        return None
    return CursorWorkspace(
        slug = slug,
        name = _workspace_name(slug, project_path),
        state_dir = state_dir,
        project_path = project_path,
        session_count = len(transcripts),
        subagent_transcripts = subagents,
        has_config = has_config,
        last_used_ms = _last_used_ms(transcripts, state_dir),
    )


def list_cursor_workspaces(home: Optional[Path] = None) -> list[CursorWorkspace]:
    """Every Cursor project on this machine, most recently used first."""
    projects_root = cursor_home(home) / _STATE_DIR
    if not projects_root.is_dir():
        return []
    workspaces = []
    for entry in sorted(projects_root.iterdir()):
        if not entry.is_dir():
            continue
        workspace = read_workspace(entry)
        if workspace is not None:
            workspaces.append(workspace)
    workspaces.sort(key = lambda item: (-item.last_used_ms, item.name.lower()))
    return workspaces


def find_workspace(slug: str, home: Optional[Path] = None) -> Optional[CursorWorkspace]:
    """One workspace by slug, as :func:`list_cursor_workspaces` would report it."""
    if not slug or "/" in slug or "\\" in slug or slug in {".", ".."}:
        # The slug indexes a directory name, so anything path-shaped is refused
        # rather than joined.
        return None
    state_dir = cursor_home(home) / _STATE_DIR / slug
    if not state_dir.is_dir():
        return None
    return read_workspace(state_dir)


@dataclass
class CursorSources:
    """Everything an import of one Cursor project would read."""

    slug: str
    project_name: str
    project_path: Optional[Path] = None
    state_dir: Optional[Path] = None
    mcp_config: Optional[Path] = None
    global_mcp_config: Optional[Path] = None
    rule_files: list[Path] = field(default_factory = list)
    instruction_files: list[Path] = field(default_factory = list)
    transcripts: list[Path] = field(default_factory = list)
    subagent_transcripts: int = 0

    @property
    def has_anything(self) -> bool:
        return bool(
            self.mcp_config
            or self.global_mcp_config
            or self.rule_files
            or self.instruction_files
            or self.transcripts
        )

    @property
    def path_display(self) -> str:
        return str(self.project_path) if self.project_path else self.slug


def _config_sources(project_path: Optional[Path]) -> tuple[Optional[Path], list[Path], list[Path]]:
    """The committed half of a project: MCP config, rule files, instruction files."""
    if project_path is None:
        return None, [], []
    config_dir = project_path / _PROJECT_CONFIG_DIR
    mcp_config = config_dir / _MCP_CONFIG
    rules_root = config_dir / _RULES_DIR
    # Rules nest freely inside .cursor/rules, so the walk is recursive.
    rule_files = sorted(rules_root.rglob(f"*{_RULE_SUFFIX}")) if rules_root.is_dir() else []
    instruction_files = [
        project_path / name for name in _PLAIN_INSTRUCTION_FILES if (project_path / name).is_file()
    ]
    return (mcp_config if mcp_config.is_file() else None), rule_files, instruction_files


def discover_cursor_sources(
    project_path: Path,
    *,
    home: Optional[Path] = None,
    include_global_mcp: bool = False,
) -> CursorSources:
    """Inventory one Cursor project from its checkout. Missing pieces are absent."""
    resolved = Path(project_path).expanduser().resolve()
    home_dir = cursor_home(home)
    state_dir = find_state_dir(resolved, home_dir)
    transcripts, subagents = find_transcripts(state_dir)
    mcp_config, rule_files, instruction_files = _config_sources(resolved)
    global_mcp = home_dir / _MCP_CONFIG

    return CursorSources(
        slug = state_dir.name if state_dir else state_slug_candidates(resolved)[0],
        project_name = resolved.name or str(resolved),
        project_path = resolved,
        state_dir = state_dir,
        mcp_config = mcp_config,
        global_mcp_config = (global_mcp if include_global_mcp and global_mcp.is_file() else None),
        rule_files = rule_files,
        instruction_files = instruction_files,
        transcripts = transcripts,
        subagent_transcripts = subagents,
    )


def workspace_sources(
    workspace: CursorWorkspace,
    *,
    home: Optional[Path] = None,
    include_global_mcp: bool = False,
) -> CursorSources:
    """Inventory a listed workspace, whose checkout may no longer exist."""
    transcripts, subagents = find_transcripts(workspace.state_dir)
    mcp_config, rule_files, instruction_files = _config_sources(workspace.project_path)
    global_mcp = cursor_home(home) / _MCP_CONFIG

    return CursorSources(
        slug = workspace.slug,
        project_name = workspace.name,
        project_path = workspace.project_path,
        state_dir = workspace.state_dir,
        mcp_config = mcp_config,
        global_mcp_config = (global_mcp if include_global_mcp and global_mcp.is_file() else None),
        rule_files = rule_files,
        instruction_files = instruction_files,
        transcripts = transcripts,
        subagent_transcripts = subagents,
    )
