// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { formatFastApiDetail } from "@/lib/format-fastapi-error";

/** One Cursor project offered in the import list. */
export interface CursorWorkspace {
  slug: string;
  name: string;
  /** Absolute folder path, or null when Cursor's naming no longer resolves to one. */
  path: string | null;
  folder_missing: boolean;
  session_count: number;
  has_config: boolean;
  last_used_ms: number;
  project_id: string;
  already_imported: boolean;
}

export interface CursorWorkspaceList {
  workspaces: CursorWorkspace[];
  cursor_home: string;
  global_mcp_available: boolean;
}

export interface CursorImportSelection {
  /** Everything Cursor has state for. Mutually exclusive with the other two. */
  all_workspaces?: boolean;
  slugs?: string[];
  path?: string;
  name?: string;
  include_config?: boolean;
  include_mcp?: boolean;
  include_global_mcp?: boolean;
  include_history?: boolean;
  limit?: number;
}

export interface CursorImportChat {
  session_id: string;
  title: string;
}

export interface CursorImportProjectResult {
  slug: string;
  name: string;
  path: string | null;
  project_id: string;
  project_name: string;
  already_imported: boolean;
  folder_missing: boolean;
  has_cursor_data: boolean;
  instructions_chars: number;
  instruction_files: string[];
  always_applied_rules: string[];
  prompt_entries: string[];
  mcp_created: string[];
  mcp_skipped: string[];
  chat_count: number;
  chats: CursorImportChat[];
  transcripts_found: number;
  message_count: number;
  tool_call_count: number;
  subagent_transcripts: number;
  warnings: string[];
}

export interface CursorImportTotals {
  projects: number;
  chats: number;
  messages: number;
  mcp_servers: number;
  prompts: number;
  instructions: number;
  warnings: number;
}

export interface CursorImportResult {
  dry_run: boolean;
  projects: CursorImportProjectResult[];
  totals: CursorImportTotals;
}

function parseErrorText(status: number, body: unknown): string {
  if (body && typeof body === "object") {
    const { detail, message } = body as { detail?: unknown; message?: unknown };
    const formatted = formatFastApiDetail(detail);
    if (formatted) return formatted;
    if (typeof message === "string" && message) return message;
  }
  return `Request failed (${status})`;
}

async function importRequest<T>(
  path: string,
  init?: { method?: string; body?: object; signal?: AbortSignal },
): Promise<T> {
  const response = await authFetch(`/api/import${path}`, {
    method: init?.method,
    headers: init?.body ? { "Content-Type": "application/json" } : undefined,
    body: init?.body ? JSON.stringify(init.body) : undefined,
    signal: init?.signal,
  });
  const json = await response.json().catch(() => null);
  if (!response.ok) throw new Error(parseErrorText(response.status, json));
  return json as T;
}

export function listCursorWorkspaces(
  signal?: AbortSignal,
): Promise<CursorWorkspaceList> {
  return importRequest("/cursor/workspaces", { signal });
}

/** Report what an import would bring in. Writes nothing. */
export function previewCursorImport(
  selection: CursorImportSelection,
  signal?: AbortSignal,
): Promise<CursorImportResult> {
  return importRequest("/cursor/preview", {
    method: "POST",
    body: selection,
    signal,
  });
}

export function runCursorImport(
  selection: CursorImportSelection,
): Promise<CursorImportResult> {
  return importRequest("/cursor", { method: "POST", body: selection });
}
