// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useNavigate } from "@tanstack/react-router";
import { useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  ProjectSourceDropzone,
  type StagedSource,
  uploadStagedSources,
} from "@/features/rag/components/project-source-dropzone";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { ArrowRight01Icon, Folder02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { notifyChatProjectsUpdated } from "../api/chat-api";
import type { CursorImportResult } from "../api/cursor-import-api";
import { createChatProject } from "../hooks/use-chat-projects";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import type { ProjectRecord } from "../types";
import { CursorImportPanel } from "./cursor-import-panel";

function currentRoute(): string {
  if (typeof window === "undefined") return "";
  return window.location.pathname + window.location.search;
}

// Create-project dialog for the composer, sidebar, and projects page. Creating
// opens the new project; `onCreated` overrides that for callers with their own
// follow-up (the sidebar's "move this chat to a new project").
export function NewProjectDialog({
  open,
  onOpenChange,
  title = "Create project",
  submitLabel = "Create project",
  onCreated,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title?: string;
  submitLabel?: string;
  onCreated?: (
    project: ProjectRecord,
    context: { stayedOnRoute: boolean },
  ) => void | Promise<void>;
}) {
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [staged, setStaged] = useState<StagedSource[]>([]);
  const [busy, setBusy] = useState(false);
  // The dialog is either naming a fresh project or picking Cursor projects to
  // bring across; both end in a project, so they share the one entry point.
  const [importingCursor, setImportingCursor] = useState(false);
  // A desktop drop reaches `staged` only once its native registration settles.
  // Creating before then would upload without the files the user just dropped.
  const [stagingDrop, setStagingDrop] = useState(false);
  // Uploads outlive this component, so a slow one must not yank the user to the
  // new project after they have navigated away.
  const mounted = useRef(true);
  useEffect(() => {
    // Set on setup, not just cleared on cleanup: StrictMode replays
    // setup/cleanup/setup, which would otherwise leave this false forever.
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  function reset() {
    setName("");
    setStaged([]);
    setStagingDrop(false);
    setImportingCursor(false);
  }

  // An import writes projects, threads, prompts and MCP servers in one backend
  // call, so the lists that would otherwise refetch on their own are told here.
  function afterCursorImport(result: CursorImportResult) {
    notifyChatProjectsUpdated();
    onOpenChange(false);
    reset();
    const [first] = result.projects;
    const runtime = useChatRuntimeStore.getState();
    runtime.setActiveThreadId(null);
    if (result.projects.length === 1 && first) {
      runtime.setActiveProjectId(first.project_id);
      navigate({ to: "/chat", search: { project: first.project_id } });
      return;
    }
    navigate({ to: "/projects" });
  }

  // Every close path routes through here: callers keep this mounted, so a draft
  // left behind would resurface (and upload) on the next project.
  function close() {
    if (busy) return;
    reset();
    onOpenChange(false);
  }

  async function commitCreate() {
    const trimmed = name.trim();
    if (!trimmed || busy || stagingDrop) return;
    setBusy(true);
    // Sidebar callers keep this mounted across routes, so unmounting alone
    // cannot tell whether the user has moved on during a slow upload.
    const origin = currentRoute();
    try {
      const project = await createChatProject(trimmed);
      // Upload before closing so the Sources panel lists them on first fetch.
      await uploadStagedSources(project.id, staged);
      if (!mounted.current) return;
      const stayedOnRoute = currentRoute() === origin;
      onOpenChange(false);
      reset();
      if (onCreated) {
        await onCreated(project, { stayedOnRoute });
        return;
      }
      if (!stayedOnRoute) return;
      const runtime = useChatRuntimeStore.getState();
      runtime.setActiveThreadId(null);
      runtime.setActiveProjectId(project.id);
      navigate({ to: "/chat", search: { project: project.id } });
    } catch (err) {
      toast.error("Failed to create project", {
        description: err instanceof Error ? err.message : undefined,
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (next) {
          onOpenChange(true);
          return;
        }
        close();
      }}
    >
      <DialogContent
        className={cn(
          "corner-squircle dialog-soft-surface gap-5",
          importingCursor ? "sm:max-w-2xl" : "sm:max-w-lg",
        )}
      >
        <DialogHeader>
          <DialogTitle className="text-ui-21">
            {importingCursor ? "Import from Cursor" : title}
          </DialogTitle>
        </DialogHeader>
        {importingCursor ? (
          <CursorImportPanel
            onBack={() => setImportingCursor(false)}
            onImported={afterCursorImport}
          />
        ) : (
          <>
            {/* Name field: folder glyph in its own cell, divided from the input. */}
            <div className="flex items-stretch overflow-hidden rounded-[16px] border border-border bg-background transition-colors focus-within:border-ring has-[input:disabled]:opacity-50 dark:border-transparent dark:bg-white/[0.06]">
              <span className="flex w-9 shrink-0 items-center justify-center text-muted-foreground">
                <HugeiconsIcon
                  icon={Folder02Icon}
                  strokeWidth={1.75}
                  className="size-5"
                />
              </span>
              <span aria-hidden="true" className="my-3 w-px bg-border" />
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void commitCreate();
                  }
                }}
                autoFocus={true}
                disabled={busy}
                maxLength={120}
                placeholder="Project name"
                aria-label="Project name"
                className="min-w-0 flex-1 bg-transparent py-4 pr-4 pl-2.5 text-base outline-none placeholder:text-muted-foreground disabled:cursor-not-allowed"
              />
            </div>
            <ProjectSourceDropzone
              staged={staged}
              onChange={setStaged}
              disabled={busy}
              onPendingChange={setStagingDrop}
            />
            {/* Offered only when this dialog is creating a project outright: a caller
            with its own follow-up (moving a chat into the new project) has
            nothing to do with a batch of imported ones. */}
            {!onCreated && (
              <button
                type="button"
                disabled={busy}
                onClick={() => setImportingCursor(true)}
                className="flex items-center justify-between gap-3 rounded-[16px] border border-border px-4 py-3 text-left transition-colors hover:border-ring disabled:opacity-50 dark:border-transparent dark:bg-white/[0.04] dark:hover:bg-white/[0.07]"
              >
                <span className="min-w-0">
                  <span className="block text-ui-13">Import from Cursor</span>
                  <span className="block text-ui-11 text-muted-foreground">
                    Bring your projects across with their chats, rules and MCP
                    servers.
                  </span>
                </span>
                <HugeiconsIcon
                  icon={ArrowRight01Icon}
                  strokeWidth={1.75}
                  className="size-5 shrink-0 text-muted-foreground"
                />
              </button>
            )}
            <DialogFooter className="flex-wrap gap-2 sm:justify-end">
              <Button
                type="button"
                variant="ghost"
                disabled={busy}
                onClick={close}
              >
                Cancel
              </Button>
              <Button
                type="button"
                onClick={() => void commitCreate()}
                disabled={!name.trim() || busy || stagingDrop}
              >
                {busy
                  ? "Creating…"
                  : stagingDrop
                    ? "Adding sources…"
                    : submitLabel}
              </Button>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
