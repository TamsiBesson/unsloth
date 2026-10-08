// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A few CLI calls at once: each one waits on the provider, not on this machine. */
export const TEACHER_CONCURRENCY = 3;
/** Stop when the first answers all fail, so a signed-out tool does not burn the whole batch. */
export const TEACHER_FAIL_FAST_AFTER = 3;

export type TeacherPair = { prompt: string; answer: string };

export type TeacherReply = { answer: string; error: string | null };

export class TeacherNotAnsweringError extends Error {
  readonly detail: string;

  constructor(detail: string) {
    super(detail);
    this.name = "TeacherNotAnsweringError";
    this.detail = detail;
  }
}

export async function collectTeacherAnswers(args: {
  prompts: readonly string[];
  answer: (prompt: string) => Promise<TeacherReply>;
  shouldStop: () => boolean;
  onProgress: (finished: number) => void;
  concurrency?: number;
  failFastAfter?: number;
}): Promise<{ pairs: TeacherPair[]; skipped: number; stopped: boolean }> {
  const concurrency = Math.max(1, args.concurrency ?? TEACHER_CONCURRENCY);
  const failFastAfter = args.failFastAfter ?? TEACHER_FAIL_FAST_AFTER;
  const pairs: TeacherPair[] = [];
  let next = 0;
  let finished = 0;
  let skipped = 0;
  let firstError: string | null = null;
  let halted = false;

  const worker = async () => {
    while (!halted && !args.shouldStop()) {
      const prompt = args.prompts[next];
      next += 1;
      if (prompt === undefined) return;
      let reply: TeacherReply;
      try {
        reply = await args.answer(prompt);
      } catch (caught) {
        halted = true;
        throw caught;
      }
      finished += 1;
      if (reply.answer) {
        pairs.push({ prompt, answer: reply.answer });
      } else {
        skipped += 1;
        firstError ??= reply.error;
        if (pairs.length === 0 && skipped >= failFastAfter) {
          halted = true;
          throw new TeacherNotAnsweringError(firstError ?? "");
        }
      }
      args.onProgress(finished);
    }
  };

  await Promise.all(
    Array.from({ length: Math.min(concurrency, args.prompts.length) }, worker),
  );
  return {
    pairs,
    skipped,
    stopped: finished < args.prompts.length,
  };
}
