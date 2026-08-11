# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read Cursor rule files and turn them into Studio-shaped instructions.

A ``.mdc`` rule is a markdown body behind a small ``---`` header carrying
``description``, ``globs`` and ``alwaysApply``. Only those three keys are read,
so the header is parsed directly rather than through a YAML dependency the
backend would otherwise not need for four lines of scalars.

The header decides where a rule lands in Studio. ``alwaysApply`` rules are on for
every turn, which is what a project's instructions field already means, so they
are concatenated into it. A rule that applies conditionally has no equivalent --
Studio has no glob-triggered prompt -- so it becomes a prompt library entry the
user can drop into a chat deliberately, and the trigger it lost is written into
the entry so the reader knows why it is not automatic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# The prompt API caps entry text; instructions get the same ceiling so one
# runaway rule file cannot write an unbounded row.
MAX_TEXT_CHARS = 100_000

_FENCE = "---"
_TRUTHY = ("true", "yes", "1")


@dataclass(frozen = True)
class CursorRule:
    """One ``.mdc`` rule, as read from disk."""

    source: str  # path relative to the project root, for provenance
    name: str
    description: str
    globs: tuple[str, ...]
    always_apply: bool
    body: str

    @property
    def trigger(self) -> str:
        """How Cursor decided to apply this rule, in one human sentence."""
        if self.always_apply:
            return "always applied"
        if self.globs:
            return f"applied to {', '.join(self.globs)}"
        if self.description:
            return "applied when the agent judges the description relevant"
        return "applied manually"


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def _split_list(value: str) -> tuple[str, ...]:
    """Split a scalar globs value, which is written inline and comma separated."""
    cleaned = value.strip().strip("[]")
    items = [_unquote(part.strip()) for part in cleaned.split(",")]
    return tuple(item for item in items if item)


def _parse_header(lines: list[str]) -> dict[str, object]:
    """Read ``key: value`` scalars and ``- item`` blocks from a rule header."""
    fields: dict[str, object] = {}
    list_key: Optional[str] = None
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- "):
            if list_key is not None:
                items = fields.setdefault(list_key, [])
                if isinstance(items, list):
                    items.append(_unquote(line[2:].strip()))
            continue
        key, separator, value = line.partition(":")
        if not separator:
            continue
        key = key.strip()
        value = value.strip()
        if value:
            fields[key] = _unquote(value)
            list_key = None
        else:
            # An empty value is either a blank key or the head of a list block;
            # the next lines decide, so start it as a list either way.
            fields[key] = []
            list_key = key
    return fields


def split_frontmatter(text: str) -> tuple[dict[str, object], str]:
    """Return ``(header fields, body)``, treating a header-only file as body."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != _FENCE:
        return {}, text
    for index in range(1, len(lines)):
        if lines[index].strip() == _FENCE:
            body = "\n".join(lines[index + 1 :]).strip("\n")
            return _parse_header(lines[1:index]), body
    # An unterminated fence is not half a header: a rule that opens one and never
    # closes it still has a body worth importing.
    return {}, text


def _title_from_stem(stem: str) -> str:
    return stem.replace("-", " ").replace("_", " ").strip() or "Untitled rule"


def parse_rule(text: str, source: str) -> CursorRule:
    """Parse one ``.mdc`` rule. A malformed header degrades to no header."""
    fields, body = split_frontmatter(text)

    description = str(fields.get("description") or "").strip()
    raw_globs = fields.get("globs")
    if isinstance(raw_globs, list):
        globs = tuple(str(item).strip() for item in raw_globs if str(item).strip())
    else:
        globs = _split_list(str(raw_globs or ""))
    always_apply = str(fields.get("alwaysApply") or "").strip().lower() in _TRUTHY

    stem = Path(source).stem
    return CursorRule(
        source = source,
        # The description is the human label Cursor shows; the filename is the
        # only other thing a rule is guaranteed to have.
        name = description or _title_from_stem(stem),
        description = description,
        globs = globs,
        always_apply = always_apply,
        body = body.strip(),
    )


def read_rules(paths: list[Path], project_path: Path) -> tuple[list[CursorRule], list[str]]:
    """Parse every rule file. An unreadable file is reported, never fatal."""
    rules: list[CursorRule] = []
    errors: list[str] = []
    for path in paths:
        try:
            relative = str(path.relative_to(project_path))
        except ValueError:
            relative = str(path)
        try:
            text = path.read_text(encoding = "utf-8", errors = "replace")
        except OSError as exc:
            errors.append(f"{relative}: could not be read ({exc.strerror or exc}).")
            continue
        rule = parse_rule(text, relative)
        if not rule.body:
            errors.append(f"{relative}: rule has no body; skipped.")
            continue
        rules.append(rule)
    return rules, errors


def read_instruction_files(
    paths: list[Path], project_path: Path
) -> tuple[list[tuple[str, str]], list[str]]:
    """Read ``AGENTS.md`` / ``.cursorrules`` as ``(relative path, text)``."""
    documents: list[tuple[str, str]] = []
    errors: list[str] = []
    for path in paths:
        try:
            relative = str(path.relative_to(project_path))
        except ValueError:
            relative = str(path)
        try:
            text = path.read_text(encoding = "utf-8", errors = "replace").strip()
        except OSError as exc:
            errors.append(f"{relative}: could not be read ({exc.strerror or exc}).")
            continue
        if text:
            documents.append((relative, text))
    return documents, errors


def _truncate(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    if len(text) <= limit:
        return text
    marker = "\n\n[truncated on import]"
    return text[: max(0, limit - len(marker))] + marker


def build_project_instructions(
    project_path: Path, documents: list[tuple[str, str]], rules: list[CursorRule]
) -> str:
    """Compose the always-on context: ``AGENTS.md`` plus always-applied rules.

    Written as one document with the source of every section named, because it
    lands in a field the user edits by hand afterwards and needs to be able to
    tell apart from anything they wrote themselves.
    """
    always = [rule for rule in rules if rule.always_apply]
    if not documents and not always:
        return ""

    sections = [f"# Imported from Cursor\n\nSource project: {project_path}"]
    for relative, text in documents:
        sections.append(f"## {relative}\n\n{text}")
    for rule in always:
        sections.append(f"## {rule.name}\n\nFrom {rule.source} (always applied).\n\n{rule.body}")
    return _truncate("\n\n".join(sections))


def build_prompt_text(rule: CursorRule) -> str:
    """A conditional rule as prompt library text, keeping its lost trigger."""
    header = f"From {rule.source} in Cursor ({rule.trigger})."
    return _truncate(f"{header}\n\n{rule.body}")
