// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { usePlatformStore } from "@/config/env";
import { buildFineTuneJsonl, notifyChatProjectsUpdated } from "@/features/chat";
import { getHfToken, useHubInventory } from "@/features/hub";
import {
  startFreshTrainingRun,
  useTrainingConfigStore,
} from "@/features/training";
import { useT } from "@/i18n";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { openExternalLink } from "@/lib/open-link";
import { toast } from "@/lib/toast";
import { useNavigate } from "@tanstack/react-router";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  EXTERNAL_IMPORT_LABELS,
  EXTERNAL_IMPORT_SOURCES,
  type ExternalImportSource,
  type ExternalImportStatus,
  importExternalChats,
} from "../api/external-import";
import {
  TEACHER_AUTO_MODEL,
  TEACHER_DEFAULT_EXAMPLES,
  TEACHER_EXAMPLE_CHOICES,
  type TeacherDatasetKind,
  type TeacherId,
  type TeacherSources,
  teacherAnswer,
  teacherLogin,
  teacherPrompts,
  teacherSave,
  teacherSources,
} from "../api/teacher-batch";
import { listQuickTrainModels } from "../lib/quick-train-models";
import {
  QUICK_TRAIN_CONTEXT_LENGTH,
  QUICK_TRAIN_PASSES,
  applyQuickTrainRecipe,
  personalLinesForQuickTrain,
  preferredQuickTrainModel,
} from "../lib/quick-train-recipe";
import {
  TeacherNotAnsweringError,
  collectTeacherAnswers,
} from "../lib/teacher-answers";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";

const MODEL_DEFAULTS_TIMEOUT_MS = 60_000;
const DATASET_CHECK_TIMEOUT_MS = 60_000;
const SIGN_IN_POLL_MS = 3_000;
// The backend abandons a pending sign-in after LOGIN_TIMEOUT_SECONDS (600).
const SIGN_IN_TIMEOUT_MS = 600_000;
const AUTO_ONLY: readonly string[] = [TEACHER_AUTO_MODEL];

async function waitUntil(
  ready: () => boolean,
  timeoutMs: number,
): Promise<boolean> {
  const started = Date.now();
  while (!ready()) {
    if (Date.now() - started > timeoutMs) return false;
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  return true;
}

export function QuickTrainDialog({
  open,
  onOpenChange,
  initialSources,
  externalStatus,
  onImported,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  initialSources: readonly ExternalImportSource[];
  externalStatus: Partial<Record<ExternalImportSource, ExternalImportStatus>>;
  onImported?: () => void | Promise<void>;
}) {
  const t = useT();
  const navigate = useNavigate();
  const deviceType = usePlatformStore((state) => state.deviceType);
  const { cachedRows, localRows, inventorySettled, refreshInventory } =
    useHubInventory({ kind: "models" });
  const models = useMemo(
    () => listQuickTrainModels(cachedRows, localRows, deviceType),
    [cachedRows, localRows, deviceType],
  );
  const [sources, setSources] = useState<ExternalImportSource[]>([
    ...initialSources,
  ]);
  const [datasetKind, setDatasetKind] =
    useState<TeacherDatasetKind>("conversations");
  const [datasetId, setDatasetId] = useState("unsloth/alpaca-cleaned");
  const [exampleCount, setExampleCount] = useState<number>(
    TEACHER_DEFAULT_EXAMPLES,
  );
  const [teacher, setTeacher] = useState<TeacherId | null>(null);
  const [teacherModel, setTeacherModel] = useState(TEACHER_AUTO_MODEL);
  const [catalog, setCatalog] = useState<TeacherSources | null>(null);
  const [signIn, setSignIn] = useState<{
    teacher: TeacherId;
    url: string | null;
  } | null>(null);
  const [connecting, setConnecting] = useState(false);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [asking, setAsking] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const wasOpen = useRef(false);
  const running = useRef(false);
  const stopRequested = useRef(false);

  const applyCatalog = useCallback((next: TeacherSources) => {
    setCatalog(next);
    setDatasetId((current) =>
      next.datasets.includes(current) ? current : (next.datasets[0] ?? current),
    );
    setTeacher((current) => {
      if (
        current &&
        next.teachers.some((item) => item.id === current && item.installed)
      ) {
        return current;
      }
      return (
        (
          next.teachers.find((item) => item.signedIn) ??
          next.teachers.find((item) => item.installed)
        )?.id ?? null
      );
    });
  }, []);

  useEffect(() => {
    if (!open) {
      wasOpen.current = false;
      return;
    }
    if (wasOpen.current) return;
    wasOpen.current = true;
    setSources([...initialSources]);
    setError(null);
    setStatus(null);
    refreshInventory().catch(() => undefined);
    teacherSources()
      .then(applyCatalog)
      .catch(() => undefined);
  }, [open, initialSources, refreshInventory, applyCatalog]);

  const selected =
    models.find((model) => model.key === selectedKey) ??
    preferredQuickTrainModel(models);
  const teacherOption =
    catalog?.teachers.find((item) => item.id === teacher) ?? null;
  const teacherModels = teacherOption?.models ?? AUTO_ONLY;
  const chosenModel = teacherModels.includes(teacherModel)
    ? teacherModel
    : TEACHER_AUTO_MODEL;

  useEffect(() => {
    if (!signIn) return;
    let stopped = false;
    const startedAt = Date.now();
    const label = EXTERNAL_IMPORT_LABELS[signIn.teacher];
    const poll = async () => {
      while (!stopped) {
        await new Promise((resolve) => setTimeout(resolve, SIGN_IN_POLL_MS));
        if (stopped) return;
        const next = await teacherSources().catch(() => null);
        if (stopped) return;
        const option = next?.teachers.find(
          (item) => item.id === signIn.teacher,
        );
        if (next) applyCatalog(next);
        if (option && !option.signingIn) {
          setSignIn(null);
          if (option.signedIn) {
            toast.success(
              t("settings.data.quickTrainConnected", { teacher: label }),
            );
          } else {
            setError(t("settings.data.quickTrainSignInTimeout"));
          }
          return;
        }
        if (Date.now() - startedAt > SIGN_IN_TIMEOUT_MS) {
          setSignIn(null);
          setError(t("settings.data.quickTrainSignInTimeout"));
          return;
        }
      }
    };
    void poll();
    return () => {
      stopped = true;
    };
  }, [signIn, applyCatalog, t]);

  const waitingForModels = !inventorySettled && models.length === 0;

  const requestClose = (next: boolean) => {
    if (!next && busy) return;
    onOpenChange(next);
  };

  const teacherLabel = (id: TeacherId) => EXTERNAL_IMPORT_LABELS[id];

  const connect = async () => {
    if (!teacher || connecting) return;
    setConnecting(true);
    setError(null);
    try {
      const started = await teacherLogin(teacher);
      if (started.running) {
        setSignIn({ teacher, url: started.url });
      } else {
        applyCatalog(await teacherSources());
      }
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : t("settings.data.quickTrainFailed"),
      );
    } finally {
      setConnecting(false);
    }
  };

  // The tool opens the default browser profile, which may be signed in to another account.
  const copySignInLink = async () => {
    if (!signIn?.url) return;
    if (await copyToClipboard(signIn.url)) {
      toast.success(t("linkMenu.linkCopied"));
    } else {
      toast.error(t("linkMenu.copyFailed"));
    }
  };

  const start = async () => {
    if (!selected || !teacher || !teacherOption?.signedIn || running.current) {
      return;
    }
    if (datasetKind === "conversations" && sources.length === 0) return;
    running.current = true;
    stopRequested.current = false;
    setStopping(false);
    setBusy(true);
    setError(null);
    try {
      let prompts: string[];
      if (datasetKind === "conversations") {
        setStatus(t("settings.data.quickTrainImporting"));
        for (const source of sources) {
          if (!externalStatus[source]?.available) continue;
          await importExternalChats(source);
        }
        notifyChatProjectsUpdated();
        await onImported?.();
        const built = await buildFineTuneJsonl("openai", {
          importedFrom: sources,
        });
        prompts = await teacherPrompts({
          source: "conversations",
          limit: exampleCount,
          personalLines: personalLinesForQuickTrain(built.lines),
        });
      } else {
        prompts = await teacherPrompts({
          source: "huggingface",
          limit: exampleCount,
          datasetId,
          hfToken: getHfToken() || null,
        });
      }
      if (prompts.length === 0) {
        throw new Error(t("settings.data.quickTrainNoExamples"));
      }

      const tool = teacher;
      const model = chosenModel;
      const progress = (finished: number) =>
        setStatus(
          t("settings.data.quickTrainAsking", {
            teacher: teacherLabel(tool),
            current: finished,
            total: prompts.length,
          }),
        );
      progress(0);
      setAsking(true);
      let collected: Awaited<ReturnType<typeof collectTeacherAnswers>>;
      try {
        collected = await collectTeacherAnswers({
          prompts,
          answer: (prompt) => teacherAnswer({ teacher: tool, model, prompt }),
          shouldStop: () => stopRequested.current,
          onProgress: progress,
        });
      } catch (caught) {
        if (caught instanceof TeacherNotAnsweringError) {
          throw new Error(
            t("settings.data.quickTrainTeacherFailing", {
              teacher: teacherLabel(tool),
              error: caught.detail,
            }),
          );
        }
        throw caught;
      } finally {
        setAsking(false);
      }
      const { pairs, skipped, stopped } = collected;
      if (pairs.length === 0) {
        throw new Error(t("settings.data.quickTrainNoAnswers"));
      }
      if (stopped) {
        toast.info(
          t("settings.data.quickTrainStopped", { count: pairs.length }),
        );
      } else if (skipped > 0) {
        toast.info(t("settings.data.quickTrainSkippedAnswers"));
      }
      const saved = await teacherSave(pairs);

      setStatus(t("settings.data.quickTrainApplying"));
      const training = useTrainingConfigStore.getState();
      training.selectTrainingModel(selected.id, "text", {
        knownCached: selected.knownCached,
        localPath: selected.localPath,
        modelFormat: selected.modelFormat,
        isVision: false,
        isAudio: false,
        isEmbedding: false,
      });
      const defaultsReady = await waitUntil(() => {
        const state = useTrainingConfigStore.getState();
        return (
          state.selectedModel === selected.id &&
          !state.isLoadingModelDefaults &&
          (state.modelDefaultsAppliedFor === selected.id ||
            state.modelDefaultsError != null)
        );
      }, MODEL_DEFAULTS_TIMEOUT_MS);
      if (!defaultsReady) {
        throw new Error(t("settings.data.quickTrainDefaultsTimeout"));
      }
      const settled = useTrainingConfigStore.getState();
      if (settled.modelFormat === "adapter" || settled.modelFormat === "gguf") {
        throw new Error(t("settings.data.quickTrainUntrainableModel"));
      }
      applyQuickTrainRecipe(
        {
          trainingMethod: settled.trainingMethod,
          defaultsFailed: settled.modelDefaultsError != null,
          modelLabel: selected.label,
          rows: saved.rows,
        },
        {
          setTrainingMethod: (method) =>
            useTrainingConfigStore.getState().setTrainingMethod(method),
          setContextLength: (value) =>
            useTrainingConfigStore.getState().setContextLength(value),
          setBatchSize: (value) =>
            useTrainingConfigStore.getState().setBatchSize(value),
          setGradientAccumulation: (value) =>
            useTrainingConfigStore.getState().setGradientAccumulation(value),
          setEpochs: (value) =>
            useTrainingConfigStore.getState().setEpochs(value),
          setMaxSteps: (value) =>
            useTrainingConfigStore.getState().setMaxSteps(value),
          setDatasetFormat: (format) =>
            useTrainingConfigStore.getState().setDatasetFormat(format),
          setTrainOnCompletions: (value) =>
            useTrainingConfigStore.getState().setTrainOnCompletions(value),
          setProjectName: (name) =>
            useTrainingConfigStore.getState().setProjectName(name),
        },
      );

      setStatus(t("settings.data.quickTrainChecking"));
      useTrainingConfigStore.getState().selectLocalDataset(saved.storedPath);
      const datasetReady = await waitUntil(() => {
        const state = useTrainingConfigStore.getState();
        return (
          state.datasetSource === "upload" &&
          state.uploadedFile === saved.storedPath &&
          !state.isCheckingDataset
        );
      }, DATASET_CHECK_TIMEOUT_MS);
      if (!datasetReady) {
        throw new Error(t("settings.data.quickTrainDatasetFailed"));
      }
      if (useTrainingConfigStore.getState().datasetCheckFailed) {
        throw new Error(t("settings.data.quickTrainDatasetFailed"));
      }

      const started = await startFreshTrainingRun();
      onOpenChange(false);
      useSettingsDialogStore.getState().closeDialog();
      void navigate({ to: "/studio" });
      if (started) {
        toast.success(t("settings.data.quickTrainStarted"));
      }
    } catch (caught) {
      setStatus(null);
      setError(
        caught instanceof Error
          ? caught.message
          : t("settings.data.quickTrainFailed"),
      );
    } finally {
      running.current = false;
      setBusy(false);
    }
  };

  const teacherStatusText = teacherOption?.installed
    ? teacherOption.signedIn
      ? teacherOption.usesApiKey
        ? t("settings.data.quickTrainTeacherApiKey")
        : t("settings.data.quickTrainTeacherSignedIn")
      : t("settings.data.quickTrainTeacherSignedOut")
    : t("settings.data.quickTrainTeacherMissing");
  const signingIn = signIn !== null && signIn.teacher === teacher;

  return (
    <Dialog open={open} onOpenChange={requestClose}>
      <DialogContent className="max-w-lg" showCloseButton={!busy}>
        <DialogHeader>
          <DialogTitle>{t("settings.data.quickTrainTitle")}</DialogTitle>
          <DialogDescription>
            {t("settings.data.quickTrainBody", {
              context: QUICK_TRAIN_CONTEXT_LENGTH,
              passes: QUICK_TRAIN_PASSES,
            })}
          </DialogDescription>
        </DialogHeader>
        <div className="flex flex-col gap-4">
          <div className="flex flex-col gap-2">
            <span className="text-sm font-medium">
              {t("settings.data.quickTrainModel")}
            </span>
            {waitingForModels ? (
              <Spinner className="size-4" />
            ) : models.length === 0 ? (
              <p className="text-sm text-muted-foreground">
                {t("settings.data.quickTrainNoModel")}
              </p>
            ) : (
              <Select
                value={selected?.key}
                onValueChange={setSelectedKey}
                disabled={busy}
              >
                <SelectTrigger
                  className="w-full"
                  aria-label={t("settings.data.quickTrainModel")}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {models.map((model) => (
                    <SelectItem key={model.key} value={model.key}>
                      {model.title}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
          </div>
          <div className="flex flex-col gap-2">
            <span className="text-sm font-medium">
              {t("settings.data.quickTrainDataset")}
            </span>
            <RadioGroup
              value={datasetKind}
              onValueChange={(value) =>
                setDatasetKind(value as TeacherDatasetKind)
              }
              disabled={busy}
            >
              <div className="flex items-center gap-2">
                <RadioGroupItem
                  id="quick-train-dataset-conversations"
                  value="conversations"
                />
                <label
                  htmlFor="quick-train-dataset-conversations"
                  className="text-sm"
                >
                  {t("settings.data.quickTrainDatasetConversations")}
                </label>
              </div>
              <div className="flex items-center gap-2">
                <RadioGroupItem
                  id="quick-train-dataset-huggingface"
                  value="huggingface"
                />
                <label
                  htmlFor="quick-train-dataset-huggingface"
                  className="text-sm"
                >
                  {t("settings.data.quickTrainDatasetHuggingFace")}
                </label>
              </div>
            </RadioGroup>
            {datasetKind === "conversations" ? (
              EXTERNAL_IMPORT_SOURCES.map((source) => (
                <div key={source} className="flex items-center gap-2 pl-6">
                  <Checkbox
                    id={`quick-train-source-${source}`}
                    checked={sources.includes(source)}
                    disabled={busy}
                    onCheckedChange={(checked) => {
                      setSources((current) => {
                        if (checked === true) {
                          return current.includes(source)
                            ? current
                            : [...current, source];
                        }
                        return current.filter((item) => item !== source);
                      });
                    }}
                  />
                  <label
                    htmlFor={`quick-train-source-${source}`}
                    className="text-sm"
                  >
                    {EXTERNAL_IMPORT_LABELS[source]}
                  </label>
                </div>
              ))
            ) : (
              <Select
                value={datasetId}
                onValueChange={setDatasetId}
                disabled={busy || !catalog}
              >
                <SelectTrigger
                  className="w-full"
                  aria-label={t("settings.data.quickTrainDatasetList")}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(catalog?.datasets ?? [datasetId]).map((id) => (
                    <SelectItem key={id} value={id}>
                      {id}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
          </div>
          <div className="flex flex-col gap-2">
            <span className="text-sm font-medium">
              {t("settings.data.quickTrainExamples")}
            </span>
            <Select
              value={String(exampleCount)}
              onValueChange={(value) => setExampleCount(Number(value))}
              disabled={busy}
            >
              <SelectTrigger
                className="w-full"
                aria-label={t("settings.data.quickTrainExamples")}
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {TEACHER_EXAMPLE_CHOICES.map((count) => (
                  <SelectItem key={count} value={String(count)}>
                    {count}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <p className="text-sm text-muted-foreground">
              {t("settings.data.quickTrainExamplesHint")}
            </p>
          </div>
          <div className="flex flex-col gap-2">
            <span className="text-sm font-medium">
              {t("settings.data.quickTrainTeacher")}
            </span>
            <div className="flex gap-2">
              <Select
                value={teacher ?? undefined}
                onValueChange={(value) => setTeacher(value as TeacherId)}
                disabled={busy}
              >
                <SelectTrigger
                  className="flex-1"
                  aria-label={t("settings.data.quickTrainTeacher")}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(catalog?.teachers ?? []).map((item) => (
                    <SelectItem
                      key={item.id}
                      value={item.id}
                      disabled={!item.installed}
                    >
                      {EXTERNAL_IMPORT_LABELS[item.id]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              {teacherOption?.installed ? (
                <Button
                  type="button"
                  variant="outline"
                  disabled={busy || connecting || signingIn}
                  onClick={() => void connect()}
                >
                  {connecting || signingIn ? (
                    <Spinner className="mr-1.5 size-3.5" />
                  ) : null}
                  {teacherOption.signedIn
                    ? t("settings.data.quickTrainReconnect")
                    : t("settings.data.quickTrainConnect")}
                </Button>
              ) : null}
            </div>
            <p className="text-sm text-muted-foreground">
              {signingIn
                ? t("settings.data.quickTrainFinishSignIn")
                : teacherStatusText}
              {signingIn && signIn?.url ? (
                <>
                  {" "}
                  <button
                    type="button"
                    className="font-medium text-foreground underline decoration-border underline-offset-2 transition-colors hover:decoration-foreground"
                    onClick={() => {
                      if (signIn.url) openExternalLink(signIn.url);
                    }}
                  >
                    {t("settings.data.quickTrainOpenSignIn")}
                  </button>
                  {" · "}
                  <button
                    type="button"
                    className="font-medium text-foreground underline decoration-border underline-offset-2 transition-colors hover:decoration-foreground"
                    onClick={() => void copySignInLink()}
                  >
                    {t("linkMenu.copyLink")}
                  </button>
                </>
              ) : null}
            </p>
          </div>
          {teacherOption?.signedIn ? (
            <div className="flex flex-col gap-2">
              <span className="text-sm font-medium">
                {t("settings.data.quickTrainTeacherModel")}
              </span>
              <Select
                value={chosenModel}
                onValueChange={setTeacherModel}
                disabled={busy}
              >
                <SelectTrigger
                  className="w-full"
                  aria-label={t("settings.data.quickTrainTeacherModel")}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {teacherModels.map((model) => (
                    <SelectItem key={model} value={model}>
                      {model === TEACHER_AUTO_MODEL
                        ? t("settings.data.quickTrainTeacherAuto")
                        : model}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          ) : null}
          {status ? (
            <p className="text-sm text-muted-foreground" aria-live="polite">
              {status}
            </p>
          ) : null}
          {error ? (
            <p className="text-sm text-destructive" role="alert">
              {error}
            </p>
          ) : null}
        </div>
        <DialogFooter>
          {asking ? (
            <Button
              type="button"
              variant="outline"
              disabled={stopping}
              onClick={() => {
                stopRequested.current = true;
                setStopping(true);
              }}
            >
              {t("settings.data.quickTrainStop")}
            </Button>
          ) : (
            <Button
              type="button"
              variant="outline"
              disabled={busy}
              onClick={() => requestClose(false)}
            >
              {t("common.cancel")}
            </Button>
          )}
          <Button
            type="button"
            disabled={
              busy ||
              waitingForModels ||
              !selected ||
              !teacherOption?.signedIn ||
              (datasetKind === "conversations" && sources.length === 0)
            }
            onClick={() => void start()}
          >
            {busy ? <Spinner className="mr-1.5 size-3.5" /> : null}
            {busy
              ? t("settings.data.quickTrainStarting")
              : t("settings.data.quickTrainStart")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
