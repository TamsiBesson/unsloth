// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type QuickTrainRecipeActions,
  applyQuickTrainRecipe,
  isAbout8BModel,
  personalLinesForQuickTrain,
  preferredQuickTrainModel,
  prefersFourBitLoad,
  quickTrainSteps,
  sampleQuickTrainLines,
} from "../src/features/settings/lib/quick-train-recipe.ts";

function recordingActions(calls: string[]): QuickTrainRecipeActions {
  return {
    setTrainingMethod: (method) => calls.push(`method:${method}`),
    setContextLength: (value) => calls.push(`context:${value}`),
    setBatchSize: (value) => calls.push(`batch:${value}`),
    setGradientAccumulation: (value) => calls.push(`accum:${value}`),
    setEpochs: (value) => calls.push(`epochs:${value}`),
    setMaxSteps: (value) => calls.push(`steps:${value}`),
    setDatasetFormat: (format) => calls.push(`format:${format}`),
    setTrainOnCompletions: (value) =>
      calls.push(`completions:${String(value)}`),
    setProjectName: (name) => calls.push(`name:${name}`),
  };
}

test("an 8B name is preferred over a larger installed model", () => {
  assert.equal(isAbout8BModel("Qwen/Qwen3-8B"), true);
  assert.equal(isAbout8BModel("Qwen/Qwen3-80B"), false);
  assert.equal(isAbout8BModel("meta-llama/Llama-3.1-8B-Instruct"), true);
  assert.equal(prefersFourBitLoad("unsloth/Qwen3-8B-unsloth-bnb-4bit"), true);
  assert.equal(prefersFourBitLoad("Qwen/Qwen3-8B"), false);
  const preferred = preferredQuickTrainModel([
    { label: "Qwen/Qwen2.5-32B" },
    { label: "Qwen/Qwen3-8B-Instruct" },
  ]);
  assert.equal(preferred?.label, "Qwen/Qwen3-8B-Instruct");
});

test("the short run forces QLoRA off full finetune after the other settings", () => {
  const calls: string[] = [];
  applyQuickTrainRecipe(
    {
      trainingMethod: "full",
      defaultsFailed: false,
      modelLabel: "Qwen/Qwen3-8B",
      rows: 100,
    },
    recordingActions(calls),
  );
  assert.deepEqual(calls, [
    "method:qlora",
    "context:2048",
    "batch:1",
    "accum:4",
    "epochs:0",
    "steps:50",
    "format:auto",
    "completions:true",
    "name:Quick train",
  ]);
});

test("steps follow the example count within bounds", () => {
  assert.equal(quickTrainSteps(10), 20);
  assert.equal(quickTrainSteps(250), 126);
  assert.equal(quickTrainSteps(1000), 500);
  assert.equal(quickTrainSteps(5000), 500);
});

test("a hardware-chosen LoRA stays, and a 4-bit checkpoint switches to QLoRA", () => {
  const kept: string[] = [];
  applyQuickTrainRecipe(
    {
      trainingMethod: "lora",
      defaultsFailed: false,
      modelLabel: "Qwen/Qwen3-8B",
      rows: 100,
    },
    recordingActions(kept),
  );
  assert.equal(kept.includes("method:qlora"), false);
  assert.equal(kept.includes("method:lora"), false);

  const quantized: string[] = [];
  applyQuickTrainRecipe(
    {
      trainingMethod: "lora",
      defaultsFailed: false,
      modelLabel: "unsloth/Qwen3-8B-bnb-4bit",
      rows: 100,
    },
    recordingActions(quantized),
  );
  assert.equal(quantized[0], "method:qlora");
});

test("personal lines sent for requests stay within the request cap", () => {
  const lines = Array.from({ length: 5 }, (_, index) => `line-${index}`);
  assert.deepEqual(sampleQuickTrainLines(lines, 2), ["line-0", "line-2"]);
  assert.deepEqual(sampleQuickTrainLines(lines, 5), lines);
  const oversized = "x".repeat(200_001);
  assert.deepEqual(personalLinesForQuickTrain([oversized, "ok"]), ["ok"]);
});
