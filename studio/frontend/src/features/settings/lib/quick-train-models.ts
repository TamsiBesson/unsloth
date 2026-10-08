// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type CachedInventoryRow,
  type LocalInventoryRow,
  type ModelInventoryFormat,
  classifyUnslothSupport,
} from "@/features/hub";
import {
  toCachedTrainModelDeviceItem,
  toLocalTrainModelDeviceItem,
} from "@/features/train-model-picker";
import {
  inferTrainingModelTypeFromFlags,
  isTrainingModelTypeSupportedOnDevice,
  isUntrainableModelFormat,
} from "@/features/training";
import { compareQuickTrainModels } from "./quick-train-recipe";

const HOST_APP_SOURCES = new Set(["lmstudio", "omlx", "ollama"]);

export type QuickTrainModelOption = {
  key: string;
  id: string;
  title: string;
  label: string;
  localPath: string | null;
  knownCached: boolean;
  modelFormat: ModelInventoryFormat | null;
};

function modelLabel(
  id: string,
  title: string,
  localPath: string | null,
  quantMethod: string | null | undefined,
): string {
  return [id, title, localPath, quantMethod].filter(Boolean).join(" ");
}

function isTextTrainingModel(
  flags: Parameters<typeof inferTrainingModelTypeFromFlags>[0],
  deviceType: string | undefined,
): boolean {
  const modelType = inferTrainingModelTypeFromFlags(flags);
  return (
    modelType === "text" &&
    isTrainingModelTypeSupportedOnDevice(modelType, deviceType)
  );
}

function cachedCanTrain(
  row: CachedInventoryRow,
  deviceType: string | undefined,
): boolean {
  if (row.partial || !row.capabilities.canTrain) return false;
  if (isUntrainableModelFormat(row.modelFormat)) return false;
  if (
    classifyUnslothSupport({
      modelId: row.repoId,
      pipelineTag: row.pipelineTag,
      tags: row.tags,
      libraryName: row.libraryName,
      quantMethod: row.quantMethod,
      deviceType,
    }).status === "unsupported"
  ) {
    return false;
  }
  return true;
}

function localCanTrain(
  row: LocalInventoryRow,
  deviceType: string | undefined,
): boolean {
  if (row.partial || !row.capabilities.canTrain) return false;
  if (HOST_APP_SOURCES.has(row.source)) return false;
  if (isUntrainableModelFormat(row.modelFormat)) return false;
  if (
    classifyUnslothSupport({
      modelId: row.repoId ?? row.loadId,
      pipelineTag: row.pipelineTag,
      tags: row.tags,
      libraryName: row.libraryName,
      quantMethod: row.quantMethod,
      deviceType,
    }).status === "unsupported"
  ) {
    return false;
  }
  return true;
}

function optionFromCached(
  row: CachedInventoryRow,
  deviceType: string | undefined,
): QuickTrainModelOption | null {
  const item = toCachedTrainModelDeviceItem(row, "");
  if (!isTextTrainingModel(item.modelTypeFlags, deviceType)) return null;
  return {
    key: `cache:${item.key}`,
    id: item.id,
    title: item.title,
    localPath: item.localPath,
    knownCached: item.knownCached,
    modelFormat: item.modelFormat,
    label: modelLabel(item.id, item.title, item.localPath, row.quantMethod),
  };
}

function optionFromLocal(
  row: LocalInventoryRow,
  deviceType: string | undefined,
): QuickTrainModelOption | null {
  const item = toLocalTrainModelDeviceItem(row, "");
  if (!isTextTrainingModel(item.modelTypeFlags, deviceType)) return null;
  return {
    key: `local:${item.key}`,
    id: item.id,
    title: item.title,
    localPath: item.localPath,
    knownCached: item.knownCached,
    modelFormat: item.modelFormat,
    label: modelLabel(item.id, item.title, item.localPath, row.quantMethod),
  };
}

function dedupe(
  models: readonly QuickTrainModelOption[],
): QuickTrainModelOption[] {
  const byId = new Map<string, QuickTrainModelOption>();
  for (const model of models) {
    const id = model.id.trim().toLowerCase();
    const existing = byId.get(id);
    if (!existing) {
      byId.set(id, model);
      continue;
    }
    const score = (option: QuickTrainModelOption) =>
      Number(Boolean(option.localPath)) + Number(option.knownCached);
    if (score(model) > score(existing)) byId.set(id, model);
  }
  return [...byId.values()];
}

export function listQuickTrainModels(
  cachedRows: readonly CachedInventoryRow[],
  localRows: readonly LocalInventoryRow[],
  deviceType: string | undefined,
): QuickTrainModelOption[] {
  const models: QuickTrainModelOption[] = [];
  for (const row of cachedRows) {
    if (!cachedCanTrain(row, deviceType)) continue;
    const option = optionFromCached(row, deviceType);
    if (option) models.push(option);
  }
  for (const row of localRows) {
    if (!localCanTrain(row, deviceType)) continue;
    const option = optionFromLocal(row, deviceType);
    if (option) models.push(option);
  }
  return dedupe(models).sort(compareQuickTrainModels);
}
