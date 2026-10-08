// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  TeacherNotAnsweringError,
  collectTeacherAnswers,
} from "../src/features/settings/lib/teacher-answers.ts";

function requests(count: number): string[] {
  return Array.from({ length: count }, (_, index) => `request ${index}`);
}

test("answers are collected with a bounded number of calls in flight", async () => {
  let inFlight = 0;
  let peak = 0;
  const result = await collectTeacherAnswers({
    prompts: requests(7),
    concurrency: 3,
    shouldStop: () => false,
    onProgress: () => undefined,
    answer: async (prompt) => {
      inFlight += 1;
      peak = Math.max(peak, inFlight);
      await new Promise((resolve) => setTimeout(resolve, 5));
      inFlight -= 1;
      return prompt.endsWith("3")
        ? { answer: "", error: "The answer timed out." }
        : { answer: `re: ${prompt}`, error: null };
    },
  });
  assert.equal(peak, 3);
  assert.equal(result.pairs.length, 6);
  assert.equal(result.skipped, 1);
  assert.equal(result.stopped, false);
});

test("a tool that fails from the start stops the batch with its message", async () => {
  let calls = 0;
  await assert.rejects(
    collectTeacherAnswers({
      prompts: requests(50),
      concurrency: 1,
      shouldStop: () => false,
      onProgress: () => undefined,
      answer: async () => {
        calls += 1;
        return { answer: "", error: "Credit balance is too low" };
      },
    }),
    (caught) =>
      caught instanceof TeacherNotAnsweringError &&
      caught.detail === "Credit balance is too low",
  );
  assert.equal(calls, 3);
});

test("stopping keeps the answers collected so far", async () => {
  let stop = false;
  const result = await collectTeacherAnswers({
    prompts: requests(10),
    concurrency: 1,
    shouldStop: () => stop,
    onProgress: (finished) => {
      if (finished === 4) stop = true;
    },
    answer: async (prompt) => ({ answer: prompt.toUpperCase(), error: null }),
  });
  assert.equal(result.pairs.length, 4);
  assert.equal(result.stopped, true);
});
