# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Parse a standard ``mcpServers`` JSON config (Claude Desktop / Cursor / Cline
/ VS Code) into entries the existing MCP storage understands. See issue #5936.

A stdio entry (``command`` + ``args`` + ``env``) is joined into the single
command string the ``url`` field already stores; a remote entry (``url`` +
``headers``) maps straight through. Parsing never raises on a single bad entry:
it returns ``(entries, errors)`` so one malformed server can't sink the import.

``validate_address`` and ``normalize_headers`` are the storage-shape checks the
HTTP route applies before writing a row. They live here rather than in the route
so the offline importers (see core/cursor_import) apply the same stdio gate and
the same rejection messages without depending on the FastAPI layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

from core.inference.mcp_client import (
    is_stdio,
    join_stdio_command,
    parse_stdio_command,
    stdio_mcp_enabled,
)

_SCALAR = (str, int, float, bool)
_UNSUPPORTED_STDIO_FIELDS = ("cwd", "envFile")
_UNSUPPORTED_TIMEOUT_FIELDS = ("timeout", "timeoutMs", "timeoutSeconds")
_HTTP_REMOTE_TYPES = ("http", "streamableHttp")


class McpAddressError(ValueError):
    """An address that is neither a usable http(s) URL nor a runnable command.

    The message is already user-facing, so the HTTP route can hand it straight
    to a 400. ``cause`` is set only when a quoting error is what made a command
    unparseable: that one carries a curated message and the route logs the
    original server-side rather than echoing it back.
    """

    def __init__(
        self,
        message: str,
        *,
        cause: Optional[Exception] = None,
    ):
        super().__init__(message)
        self.cause = cause


@dataclass
class ParsedMcpEntry:
    display_name: str
    url: str  # joined command (stdio) or http(s) url (remote)
    headers: Optional[dict[str, str]]  # env vars (stdio) or http headers (remote)
    is_stdio: bool
    is_enabled: bool = True
    use_oauth: bool = False


def _looks_like_command(value: str) -> bool:
    """Whitespace is a one-way signal: a URL can't hold an unencoded space, so
    a value with whitespace is definitely a command. No whitespace proves
    nothing (a lone token may be a single-arg command or a scheme-less URL)."""
    return any(ch.isspace() for ch in value)


def validate_address(address: str, *, allow_stdio: Optional[bool] = None) -> str:
    """Return the trimmed address, or raise ``McpAddressError``.

    Mirrors what the storage layer can hold: one ``url`` column doubling as a
    stdio command line, so a non-HTTP value is only accepted while stdio is
    enabled on this host. ``allow_stdio`` defaults to the host policy; callers
    pass it explicitly when the gate they answer to is their own.
    """
    if allow_stdio is None:
        allow_stdio = stdio_mcp_enabled()
    trimmed = (address or "").strip()
    if not trimmed:
        raise McpAddressError("url must not be empty")
    # When stdio is enabled, a non-HTTP value is a local command (reuses this
    # field so stdio servers ride existing CRUD/storage).
    if allow_stdio and is_stdio(trimmed):
        try:
            parts = parse_stdio_command(trimmed)
        except ValueError as exc:
            raise McpAddressError(
                "Invalid command. Check quoting and try again.",
                cause = exc,
            )
        if not parts or not parts[0].strip():
            raise McpAddressError("command must not be empty")
        if "://" in parts[0]:
            # A URL-scheme first token is a mistyped URL, not a command. Reject
            # cleanly instead of exec-ing it (mirrors the frontend check).
            raise McpAddressError(
                "Enter an http(s):// URL, or a local command whose "
                "first token is an executable (not a URL)."
            )
        return trimmed
    parsed = urlparse(trimmed)
    if parsed.scheme not in ("http", "https"):
        if _looks_like_command(trimmed):
            detail = (
                "Local commands aren't enabled on this server. To allow them, "
                "set UNSLOTH_STUDIO_ALLOW_STDIO_MCP=1 and restart Unsloth, or use "
                "an http:// or https:// URL instead."
            )
        else:
            detail = (
                "MCP server address must start with http:// or https:// "
                "(for example https://example.com/mcp)."
            )
        raise McpAddressError(detail)
    if not parsed.netloc:
        raise McpAddressError("url is missing a host")
    return trimmed


def normalize_headers(headers: Optional[dict[str, str]]) -> Optional[dict[str, str]]:
    """Trim header names, drop empties, coerce values to str; None if empty."""
    if not headers:
        return None
    out: dict[str, str] = {}
    for raw_key, value in headers.items():
        key = str(raw_key).strip()
        if key:
            out[key] = str(value)
    return out or None


def _coerce_str_dict(value: dict) -> dict[str, str]:
    return {str(k): str(v) for k, v in value.items()}


def _has_variable_reference(value: object) -> bool:
    if isinstance(value, str):
        return "${" in value
    if isinstance(value, list):
        return any(_has_variable_reference(item) for item in value)
    if isinstance(value, dict):
        return any(_has_variable_reference(item) for item in value.values())
    return False


def _has_null_value(value: object) -> bool:
    return isinstance(value, dict) and any(item is None for item in value.values())


def _enabled_from_spec(label: str, spec: dict) -> tuple[Optional[bool], Optional[str]]:
    disabled = spec.get("disabled")
    if disabled is None:
        return True, None
    if not isinstance(disabled, bool):
        return None, f"{label}: 'disabled' must be true or false."
    return not disabled, None


def _parse_entry(name: str, spec: object) -> tuple[Optional[ParsedMcpEntry], Optional[str]]:
    label = str(name).strip()
    if not label:
        return None, "Server entry has an empty name."
    if not isinstance(spec, dict):
        return None, f"{label}: entry must be an object."
    if _has_variable_reference(spec):
        return None, f"{label}: VS Code variable references are not supported by import."

    is_enabled, error = _enabled_from_spec(label, spec)
    if error:
        return None, error

    has_command = bool(spec.get("command"))
    has_url = bool(spec.get("url"))
    if has_command and has_url:
        return None, f"{label}: entry has both 'command' and 'url'; use one."
    if not has_command and not has_url:
        return None, f"{label}: entry needs a 'command' (stdio) or 'url' (remote)."

    if has_command:
        command = spec["command"]
        if not isinstance(command, str):
            return None, f"{label}: 'command' must be a string."
        entry_type = spec.get("type")
        if entry_type is not None and entry_type != "stdio":
            return None, f"{label}: stdio entry has unsupported type {entry_type!r}."
        sandbox_enabled = spec.get("sandboxEnabled")
        if sandbox_enabled is not None and not isinstance(sandbox_enabled, bool):
            return None, f"{label}: 'sandboxEnabled' must be true or false."
        if sandbox_enabled:
            return None, f"{label}: sandboxed stdio servers cannot be preserved by import."
        unsupported = [field for field in _UNSUPPORTED_STDIO_FIELDS if spec.get(field) is not None]
        if unsupported:
            return None, f"{label}: import cannot preserve {', '.join(unsupported)}."
        if spec.get("oauth") is not None:
            return None, f"{label}: 'oauth' is only supported for remote servers."
        args = spec.get("args") or []
        if not isinstance(args, list) or not all(isinstance(a, _SCALAR) for a in args):
            return None, f"{label}: 'args' must be a list of strings."
        env = spec.get("env")
        if env is not None and not isinstance(env, dict):
            return None, f"{label}: 'env' must be an object."
        if _has_null_value(env):
            return None, f"{label}: null environment values are not supported by import."
        url = join_stdio_command([command, *(str(a) for a in args)])
        headers = _coerce_str_dict(env) if env else None
        return ParsedMcpEntry(label, url, headers, True, is_enabled = is_enabled), None

    url = spec["url"]
    if not isinstance(url, str):
        return None, f"{label}: 'url' must be a string."
    url = url.strip()
    entry_type = spec.get("type")
    if entry_type is not None and entry_type not in (*_HTTP_REMOTE_TYPES, "sse"):
        return None, f"{label}: remote entry has unsupported type {entry_type!r}."
    unsupported_timeout = [
        field for field in _UNSUPPORTED_TIMEOUT_FIELDS if spec.get(field) is not None
    ]
    if unsupported_timeout:
        return None, f"{label}: import cannot preserve {', '.join(unsupported_timeout)}."
    url_infers_sse = url.rstrip("/").endswith("/sse")
    if entry_type == "sse" and not url_infers_sse:
        return None, f"{label}: explicit SSE transport cannot be preserved for this URL."
    if entry_type in _HTTP_REMOTE_TYPES and url_infers_sse:
        return None, f"{label}: explicit HTTP transport cannot be preserved for this URL."
    oauth_raw = spec.get("oauth")
    if oauth_raw is not None and not isinstance(oauth_raw, dict):
        return None, f"{label}: 'oauth' must be an object."
    headers_raw = spec.get("headers")
    if headers_raw is not None and not isinstance(headers_raw, dict):
        return None, f"{label}: 'headers' must be an object."
    if _has_null_value(headers_raw):
        return None, f"{label}: null header values are not supported by import."
    headers = _coerce_str_dict(headers_raw) if headers_raw else None
    return ParsedMcpEntry(
        label,
        url,
        headers,
        False,
        is_enabled = is_enabled,
        use_oauth = oauth_raw is not None,
    ), None


def parse_mcp_config(config: object) -> tuple[list[ParsedMcpEntry], list[str]]:
    """Parse a Claude-Desktop/Cursor/Cline/VS Code config. Accepts the
    ``mcpServers`` key (primary) or ``servers`` (VS Code alias). Returns
    ``(entries, errors)``; a bad entry adds an error rather than raising."""
    if not isinstance(config, dict):
        return [], ["Config must be a JSON object."]
    servers_key = "mcpServers" if "mcpServers" in config else "servers"
    servers = config.get(servers_key)
    if servers is None:
        return [], ["Config has no 'mcpServers' (or 'servers') object."]
    if not isinstance(servers, dict):
        return [], [f"'{servers_key}' must be an object mapping name -> server."]

    entries: list[ParsedMcpEntry] = []
    errors: list[str] = []
    for name, spec in servers.items():
        entry, error = _parse_entry(name, spec)
        if error:
            errors.append(error)
        elif entry:
            entries.append(entry)
    return entries, errors
