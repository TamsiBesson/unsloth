// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Short LoRA run used by the few-click trainer. Applied after model defaults settle. */

export const QUICK_TRAIN_CONTEXT_LENGTH = 2048;
export const QUICK_TRAIN_BATCH_SIZE = 1;
export const QUICK_TRAIN_GRADIENT_ACCUMULATION = 4;
export const QUICK_TRAIN_EPOCHS = 0;
export const QUICK_TRAIN_PASSES = 2;
export const QUICK_TRAIN_MIN_STEPS = 20;
export const QUICK_TRAIN_MAX_STEPS = 500;
export const QUICK_TRAIN_PERSONAL_LINE_LIMIT = 2000;
export const QUICK_TRAIN_PERSONAL_LINE_CHARS = 200_000;
export const QUICK_TRAIN_PROJECT_NAME = "Quick train";

const ABOUT_8B = /(?:^|[^a-z0-9])8b(?:[^a-z0-9]|$)/i;

export type QuickTrainMethod = "qlora" | "lora" | "full" | "cpt";

export function isAbout8BModel(label: string): boolean {
  return ABOUT_8B.test(label);
}

export function prefersFourBitLoad(label: string): boolean {
  const lower = label.toLowerCase();
  return (
    lower.includes("4bit") || lower.includes("4-bit") || lower.includes("int4")
  );
}

export function compareQuickTrainModels<T extends { label: string }>(
  left: T,
  right: T,
): number {
  const leftRank = isAbout8BModel(left.label) ? 0 : 1;
  const rightRank = isAbout8BModel(right.label) ? 0 : 1;
  if (leftRank !== rightRank) return leftRank - rightRank;
  return left.label.localeCompare(right.label);
}

export function preferredQuickTrainModel<T extends { label: string }>(
  models: readonly T[],
): T | null {
  return (
    models.find((model) => isAbout8BModel(model.label)) ?? models[0] ?? null
  );
}

/** Keep a hardware-chosen LoRA. QLoRA is the fallback when the checkpoint is 4-bit, defaults failed, or the current method would train every weight. */
export function quickTrainMethod(
  trainingMethod: QuickTrainMethod,
  modelLabel: string,
  defaultsFailed: boolean,
): "qlora" | "lora" | null {
  const desired: "qlora" | "lora" =
    prefersFourBitLoad(modelLabel) ||
    defaultsFailed ||
    trainingMethod === "full" ||
    trainingMethod === "cpt"
      ? "qlora"
      : trainingMethod === "lora"
        ? "lora"
        : "qlora";
  return desired === trainingMethod ? null : desired;
}

export function sampleQuickTrainLines(
  lines: readonly string[],
  limit: number,
): string[] {
  if (lines.length <= limit) {
    return [...lines];
  }
  const step = lines.length / limit;
  const picked: string[] = [];
  for (let index = 0; index < limit; index += 1) {
    const line = lines[Math.min(lines.length - 1, Math.floor(index * step))];
    if (line !== undefined) {
      picked.push(line);
    }
  }
  return picked;
}

/** About two passes over the examples, bounded so a tiny set still moves and a large one ends. */
export function quickTrainSteps(rows: number): number {
  const perPass = Math.ceil(
    Math.max(1, rows) /
      (QUICK_TRAIN_BATCH_SIZE * QUICK_TRAIN_GRADIENT_ACCUMULATION),
  );
  return Math.min(
    QUICK_TRAIN_MAX_STEPS,
    Math.max(QUICK_TRAIN_MIN_STEPS, perPass * QUICK_TRAIN_PASSES),
  );
}

export function personalLinesForQuickTrain(lines: readonly string[]): string[] {
  return sampleQuickTrainLines(lines, QUICK_TRAIN_PERSONAL_LINE_LIMIT).filter(
    (line) => line.length <= QUICK_TRAIN_PERSONAL_LINE_CHARS,
  );
}

export type QuickTrainRecipeActions = {
  setTrainingMethod: (method: "qlora" | "lora") => void;
  setContextLength: (value: number) => void;
  setBatchSize: (value: number) => void;
  setGradientAccumulation: (value: number) => void;
  setEpochs: (value: number) => void;
  setMaxSteps: (value: number) => void;
  setDatasetFormat: (format: "auto") => void;
  setTrainOnCompletions: (value: boolean) => void;
  setProjectName: (name: string) => void;
};

export function applyQuickTrainRecipe(
  input: {
    trainingMethod: QuickTrainMethod;
    defaultsFailed: boolean;
    modelLabel: string;
    rows: number;
  },
  actions: QuickTrainRecipeActions,
): void {
  const method = quickTrainMethod(
    input.trainingMethod,
    input.modelLabel,
    input.defaultsFailed,
  );
  if (method) actions.setTrainingMethod(method);
  actions.setContextLength(QUICK_TRAIN_CONTEXT_LENGTH);
  actions.setBatchSize(QUICK_TRAIN_BATCH_SIZE);
  actions.setGradientAccumulation(QUICK_TRAIN_GRADIENT_ACCUMULATION);
  actions.setEpochs(QUICK_TRAIN_EPOCHS);
  actions.setMaxSteps(quickTrainSteps(input.rows));
  actions.setDatasetFormat("auto");
  actions.setTrainOnCompletions(true);
  actions.setProjectName(QUICK_TRAIN_PROJECT_NAME);
}
