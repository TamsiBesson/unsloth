// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { DialogFooter } from "@/components/ui/dialog";
import { Skeleton } from "@/components/ui/skeleton";
import { Spinner } from "@/components/ui/spinner";
import { FolderBrowser } from "@/features/model-picker";
import { type Locale, formatRelativeTime, useLocale } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { Folder02Icon, Search01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import {
  type CursorImportResult,
  type CursorImportSelection,
  type CursorWorkspace,
  type CursorWorkspaceList,
  listCursorWorkspaces,
  runCursorImport,
} from "../api/cursor-import-api";

// What to bring across. All three default on: the point of the screen is to
// arrive in Studio with the project as Cursor had it.
interface ImportParts {
  config: boolean;
  mcp: boolean;
  history: boolean;
  globalMcp: boolean;
}

const DEFAULT_PARTS: ImportParts = {
  config: true,
  mcp: true,
  history: true,
  globalMcp: false,
};

function lastUsedLabel(ms: number, locale: Locale): string {
  if (!ms) return "";
  const minutes = Math.floor((Date.now() - ms) / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return formatRelativeTime(locale, -minutes, "minute");
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return formatRelativeTime(locale, -hours, "hour");
  const days = Math.floor(hours / 24);
  if (days < 30) return formatRelativeTime(locale, -days, "day");
  return formatRelativeTime(locale, -Math.floor(days / 30), "month");
}

function plural(count: number, noun: string): string {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

/** The one-line summary a finished import is reported with. */
function summarize(result: CursorImportResult): string {
  const { projects, chats, mcp_servers } = result.totals;
  const parts = [plural(projects, "project")];
  if (chats) parts.push(plural(chats, "chat"));
  if (mcp_servers) parts.push(plural(mcp_servers, "MCP server"));
  return `Imported ${parts.join(" · ")}`;
}

function matchesFilter(workspace: CursorWorkspace, needle: string): boolean {
  if (!needle) return true;
  const lowered = needle.toLowerCase();
  return (
    workspace.name.toLowerCase().includes(lowered) ||
    (workspace.path ?? workspace.slug).toLowerCase().includes(lowered)
  );
}

function PartToggle({
  id,
  label,
  checked,
  disabled,
  onChange,
}: {
  id: string;
  label: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (next: boolean) => void;
}) {
  return (
    <label
      htmlFor={id}
      className="flex cursor-pointer items-center gap-2 text-ui-12 text-muted-foreground has-[button:disabled]:cursor-not-allowed has-[button:disabled]:opacity-50"
    >
      <Checkbox
        id={id}
        checked={checked}
        disabled={disabled}
        onCheckedChange={(next) => onChange(next === true)}
      />
      {label}
    </label>
  );
}

function WorkspaceRow({
  workspace,
  selected,
  disabled,
  onToggle,
  locale,
}: {
  workspace: CursorWorkspace;
  selected: boolean;
  disabled: boolean;
  onToggle: (next: boolean) => void;
  locale: Locale;
}) {
  const id = `cursor-workspace-${workspace.slug}`;
  const lastUsed = lastUsedLabel(workspace.last_used_ms, locale);
  return (
    <label
      htmlFor={id}
      className={cn(
        "flex cursor-pointer items-start gap-3 px-4 py-2.5 transition-colors hover:bg-muted/60",
        selected && "bg-muted/40",
      )}
    >
      <Checkbox
        id={id}
        checked={selected}
        disabled={disabled}
        onCheckedChange={(next) => onToggle(next === true)}
        className="mt-0.5 shrink-0"
      />
      <span className="min-w-0 flex-1">
        <span className="flex items-center gap-2">
          <span className="truncate text-ui-13 font-medium">
            {workspace.name}
          </span>
          {workspace.already_imported && (
            <Badge variant="secondary" className="shrink-0">
              Imported
            </Badge>
          )}
        </span>
        <span className="mt-0.5 block truncate font-mono text-ui-10 text-muted-foreground">
          {workspace.path ?? workspace.slug}
        </span>
        {workspace.folder_missing && (
          <span className="mt-0.5 block text-ui-10 text-muted-foreground/80">
            Folder no longer exists — chats only
          </span>
        )}
      </span>
      <span className="shrink-0 text-right text-ui-10 text-muted-foreground">
        <span className="block text-foreground/70">
          {plural(workspace.session_count, "chat")}
        </span>
        {lastUsed && <span className="block">{lastUsed}</span>}
      </span>
    </label>
  );
}

/**
 * Pick Cursor projects to bring into Studio: some of them, or all of them.
 *
 * The list comes from Cursor's own state directory, one entry per project it has
 * opened. A project whose folder has since been renamed or deleted still lists,
 * because its chats are intact even though its rules can no longer be read; the
 * folder picker is the way in for the reverse case, a checkout Cursor's naming
 * cannot be traced back to.
 */
export function CursorImportPanel({
  onBack,
  onImported,
}: {
  onBack: () => void;
  onImported: (result: CursorImportResult) => void;
}) {
  const locale = useLocale();
  const [data, setData] = useState<CursorWorkspaceList | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [filter, setFilter] = useState("");
  const [parts, setParts] = useState<ImportParts>(DEFAULT_PARTS);
  const [importing, setImporting] = useState(false);
  const [folderOpen, setFolderOpen] = useState(false);
  // Bumped to fetch again; `loading` starts true, so the effect itself only ever
  // resolves the request rather than setting state on the way in.
  const [reload, setReload] = useState(0);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    listCursorWorkspaces(controller.signal)
      .then((response) => {
        if (controller.signal.aborted) return;
        setData(response);
        // Nothing is pre-selected: an import writes to the chat list, so it is
        // the user who says what comes across.
        setSelected(new Set());
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [reload]);

  function retry() {
    setLoading(true);
    setError(null);
    setReload((count) => count + 1);
  }

  const workspaces = useMemo(() => data?.workspaces ?? [], [data]);
  const visible = useMemo(
    () => workspaces.filter((workspace) => matchesFilter(workspace, filter)),
    [workspaces, filter],
  );
  const selectedCount = selected.size;
  const allVisibleSelected =
    visible.length > 0 && visible.every((item) => selected.has(item.slug));
  const chatsSelected = workspaces
    .filter((item) => selected.has(item.slug))
    .reduce((total, item) => total + item.session_count, 0);

  const toggle = useCallback((slug: string, next: boolean) => {
    setSelected((current) => {
      const updated = new Set(current);
      if (next) updated.add(slug);
      else updated.delete(slug);
      return updated;
    });
  }, []);

  function toggleAllVisible(next: boolean) {
    setSelected((current) => {
      const updated = new Set(current);
      for (const workspace of visible) {
        if (next) updated.add(workspace.slug);
        else updated.delete(workspace.slug);
      }
      return updated;
    });
  }

  async function commitImport(selection: CursorImportSelection) {
    setImporting(true);
    try {
      const result = await runCursorImport({
        ...selection,
        include_config: parts.config,
        include_mcp: parts.mcp,
        include_global_mcp: parts.mcp && parts.globalMcp,
        include_history: parts.history,
      });
      const warnings = result.projects.flatMap((project) => project.warnings);
      if (warnings.length) {
        toast.warning(summarize(result), {
          description: (
            <div className="whitespace-pre-line">
              {warnings.slice(0, 5).join("\n")}
            </div>
          ),
        });
      } else {
        toast.success(summarize(result));
      }
      if (mounted.current) onImported(result);
    } catch (err) {
      toast.error("Import from Cursor failed", {
        description: err instanceof Error ? err.message : undefined,
      });
    } finally {
      if (mounted.current) setImporting(false);
    }
  }

  const nothingChosen = !parts.config && !parts.mcp && !parts.history;

  return (
    <>
      <div className="flex flex-col gap-3">
        <p className="text-ui-12 text-muted-foreground">
          Each project becomes a Studio project holding its chats, its
          instructions and its MCP servers. Importing again updates what it
          created rather than duplicating it.
        </p>

        {loading && (
          <div className="flex flex-col gap-2 rounded-[16px] border border-border p-4 dark:border-transparent dark:bg-white/[0.04]">
            {[0, 1, 2].map((row) => (
              <div key={row} className="flex items-center gap-3">
                <Skeleton className="size-4 rounded-[4px]" />
                <Skeleton className="h-3.5 flex-1" />
                <Skeleton className="h-3.5 w-16" />
              </div>
            ))}
          </div>
        )}

        {!loading && error && (
          <div className="flex items-center justify-between gap-3 rounded-[16px] border border-destructive/40 bg-destructive/5 px-4 py-3 text-ui-12 text-destructive">
            <span className="min-w-0">{error}</span>
            <Button type="button" variant="ghost" size="sm" onClick={retry}>
              Try again
            </Button>
          </div>
        )}

        {!loading && !error && workspaces.length === 0 && (
          <div className="rounded-[16px] border border-border px-4 py-6 text-center dark:border-transparent dark:bg-white/[0.04]">
            <HugeiconsIcon
              icon={Folder02Icon}
              strokeWidth={1.75}
              className="mx-auto size-6 text-muted-foreground"
            />
            <p className="mt-2 text-ui-13">No Cursor projects found</p>
            <p className="mt-1 text-ui-11 text-muted-foreground">
              Nothing was recorded in{" "}
              <span className="font-mono">{data?.cursor_home}</span>. Point at a
              project folder instead.
            </p>
          </div>
        )}

        {!loading && !error && workspaces.length > 0 && (
          <>
            <div className="flex items-center gap-2">
              <div className="flex min-w-0 flex-1 items-center gap-2 rounded-full border border-border px-3 py-1.5 transition-colors focus-within:border-ring dark:border-transparent dark:bg-white/[0.06]">
                <HugeiconsIcon
                  icon={Search01Icon}
                  strokeWidth={1.75}
                  className="size-4 shrink-0 text-muted-foreground"
                />
                <input
                  value={filter}
                  onChange={(event) => setFilter(event.target.value)}
                  disabled={importing}
                  placeholder="Filter projects"
                  aria-label="Filter Cursor projects"
                  className="min-w-0 flex-1 bg-transparent text-ui-12 outline-none placeholder:text-muted-foreground"
                />
              </div>
              <span className="shrink-0 text-ui-11 text-muted-foreground">
                {plural(workspaces.length, "project")}
              </span>
            </div>

            <div className="overflow-hidden rounded-[16px] border border-border dark:border-transparent dark:bg-white/[0.04]">
              <label
                htmlFor="cursor-workspace-all"
                className="flex cursor-pointer items-center gap-3 border-b border-border/60 px-4 py-2 text-ui-11 text-muted-foreground"
              >
                <Checkbox
                  id="cursor-workspace-all"
                  checked={
                    allVisibleSelected
                      ? true
                      : selectedCount > 0
                        ? "indeterminate"
                        : false
                  }
                  disabled={importing}
                  onCheckedChange={(next) => toggleAllVisible(next === true)}
                />
                {selectedCount > 0
                  ? `${selectedCount} selected · ${plural(chatsSelected, "chat")}`
                  : filter
                    ? "Select these"
                    : "Select everything"}
              </label>
              <div className="max-h-[38vh] overflow-y-auto">
                {visible.length === 0 ? (
                  <p className="px-4 py-6 text-center text-ui-11 text-muted-foreground">
                    No project matches “{filter}”.
                  </p>
                ) : (
                  visible.map((workspace) => (
                    <WorkspaceRow
                      key={workspace.slug}
                      workspace={workspace}
                      selected={selected.has(workspace.slug)}
                      disabled={importing}
                      onToggle={(next) => toggle(workspace.slug, next)}
                      locale={locale}
                    />
                  ))
                )}
              </div>
            </div>
          </>
        )}

        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
            <PartToggle
              id="cursor-part-config"
              label="Instructions & rules"
              checked={parts.config}
              disabled={importing}
              onChange={(next) => setParts({ ...parts, config: next })}
            />
            <PartToggle
              id="cursor-part-mcp"
              label="MCP servers"
              checked={parts.mcp}
              disabled={importing}
              onChange={(next) => setParts({ ...parts, mcp: next })}
            />
            <PartToggle
              id="cursor-part-history"
              label="Chats"
              checked={parts.history}
              disabled={importing}
              onChange={(next) => setParts({ ...parts, history: next })}
            />
          </div>
          {data?.global_mcp_available && (
            <PartToggle
              id="cursor-part-global-mcp"
              label="Also your global MCP servers, tokens included"
              checked={parts.globalMcp}
              disabled={importing || !parts.mcp}
              onChange={(next) => setParts({ ...parts, globalMcp: next })}
            />
          )}
        </div>
      </div>

      <DialogFooter className="flex-wrap gap-2 sm:justify-between">
        <Button
          type="button"
          variant="ghost"
          disabled={importing}
          onClick={() => setFolderOpen(true)}
        >
          <HugeiconsIcon
            icon={Folder02Icon}
            strokeWidth={1.75}
            className="size-4"
          />
          Choose a folder…
        </Button>
        <div className="flex flex-wrap gap-2">
          <Button
            type="button"
            variant="ghost"
            disabled={importing}
            onClick={onBack}
          >
            Back
          </Button>
          <Button
            type="button"
            disabled={importing || selectedCount === 0 || nothingChosen}
            onClick={() => void commitImport({ slugs: Array.from(selected) })}
          >
            {importing && <Spinner className="size-4" />}
            {importing
              ? "Importing…"
              : selectedCount > 1
                ? `Import ${selectedCount} projects`
                : "Import"}
          </Button>
        </div>
      </DialogFooter>

      <FolderBrowser
        open={folderOpen}
        onOpenChange={setFolderOpen}
        onSelect={(path) => void commitImport({ path })}
        title="Choose a Cursor project folder"
        confirmLabel="Import this folder"
        showModelHints={false}
      />
    </>
  );
}
