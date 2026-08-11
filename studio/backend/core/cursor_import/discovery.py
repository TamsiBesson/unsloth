# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Locate what a Cursor project keeps on disk.

Cursor splits a project in two. The checkout holds the configuration a team
commits -- ``.cursor/mcp.json``, ``.cursor/rules/*.mdc``, ``AGENTS.md`` -- while
the agent transcripts sit outside it, under ``~/.cursor/projects/<slug>``. The
slug is the absolute project path with its separators turned into dashes, so
both halves can be found from the checkout path alone.

Nothing here reads file contents: discovery answers "which files would an import
look at", which is what the dry run reports and what the parsers consume.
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


@dataclass
class CursorSources:
    """Everything an import of one Cursor project would read."""

    project_path: Path
    project_name: str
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


def discover_cursor_sources(
    project_path: Path,
    *,
    home: Optional[Path] = None,
    include_global_mcp: bool = False,
) -> CursorSources:
    """Inventory one Cursor project. Missing pieces are simply absent."""
    resolved = Path(project_path).expanduser().resolve()
    home_dir = cursor_home(home)
    config_dir = resolved / _PROJECT_CONFIG_DIR

    mcp_config = config_dir / _MCP_CONFIG
    global_mcp = home_dir / _MCP_CONFIG
    rules_root = config_dir / _RULES_DIR
    # Rules nest freely inside .cursor/rules, so the walk is recursive.
    rule_files = sorted(rules_root.rglob(f"*{_RULE_SUFFIX}")) if rules_root.is_dir() else []
    instruction_files = [
        resolved / name for name in _PLAIN_INSTRUCTION_FILES if (resolved / name).is_file()
    ]

    state_dir = find_state_dir(resolved, home_dir)
    transcripts, subagents = find_transcripts(state_dir)

    return CursorSources(
        project_path = resolved,
        project_name = resolved.name or str(resolved),
        state_dir = state_dir,
        mcp_config = mcp_config if mcp_config.is_file() else None,
        global_mcp_config = (global_mcp if include_global_mcp and global_mcp.is_file() else None),
        rule_files = rule_files,
        instruction_files = instruction_files,
        transcripts = transcripts,
        subagent_transcripts = subagents,
    )
