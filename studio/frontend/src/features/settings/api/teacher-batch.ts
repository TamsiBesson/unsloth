// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { hubTokenHeader } from "@/features/hub";
import { readFastApiError } from "@/lib/format-fastapi-error";

export const TEACHER_EXAMPLE_CHOICES = [50, 100, 250, 500, 1000] as const;
export const TEACHER_DEFAULT_EXAMPLES = 100;
export const TEACHER_AUTO_MODEL = "auto";

export type TeacherId = "cursor" | "claude" | "codex";
export type TeacherDatasetKind = "conversations" | "huggingface";

export type TeacherOption = {
  id: TeacherId;
  installed: boolean;
  signedIn: boolean;
  signingIn: boolean;
  usesApiKey: boolean;
  models: string[];
};

export type TeacherSources = {
  datasets: string[];
  teachers: TeacherOption[];
};

type ApiTeacherSources = {
  datasets: string[];
  teachers: {
    id: TeacherId;
    installed: boolean;
    signed_in: boolean;
    signing_in: boolean;
    uses_api_key: boolean;
    models: string[];
  }[];
};

export async function teacherSources(): Promise<TeacherSources> {
  const res = await authFetch("/api/hub/datasets/teacher-sources");
  if (!res.ok) {
    throw new Error(await readFastApiError(res, "Could not list answer tools"));
  }
  const payload = (await res.json()) as ApiTeacherSources;
  return {
    datasets: payload.datasets,
    teachers: payload.teachers.map((teacher) => ({
      id: teacher.id,
      installed: teacher.installed,
      signedIn: teacher.signed_in,
      signingIn: teacher.signing_in,
      usesApiKey: teacher.uses_api_key,
      models: teacher.models,
    })),
  };
}

export async function teacherLogin(
  teacher: TeacherId,
): Promise<{ url: string | null; running: boolean }> {
  const res = await authFetch("/api/hub/datasets/teacher-login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ teacher }),
  });
  if (!res.ok) {
    throw new Error(await readFastApiError(res, "Could not start the sign-in"));
  }
  const payload = (await res.json()) as {
    url?: string | null;
    running: boolean;
  };
  return { url: payload.url ?? null, running: payload.running };
}

export async function teacherPrompts(args: {
  source: TeacherDatasetKind;
  limit: number;
  personalLines?: readonly string[];
  datasetId?: string;
  hfToken?: string | null;
}): Promise<string[]> {
  const res = await authFetch("/api/hub/datasets/teacher-prompts", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...hubTokenHeader(args.hfToken),
    },
    body: JSON.stringify({
      source: args.source,
      personal_lines: args.personalLines ?? [],
      dataset_id: args.datasetId ?? "",
      limit: args.limit,
    }),
  });
  if (!res.ok) {
    throw new Error(await readFastApiError(res, "Could not read the examples"));
  }
  const payload = (await res.json()) as { prompts: string[] };
  return payload.prompts;
}

export async function teacherAnswer(args: {
  teacher: TeacherId;
  model: string;
  prompt: string;
}): Promise<{ answer: string; error: string | null }> {
  const res = await authFetch("/api/hub/datasets/teacher-answer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(args),
  });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(res, "Could not ask the local tool"),
    );
  }
  const payload = (await res.json()) as {
    answer: string;
    error?: string | null;
  };
  return { answer: payload.answer, error: payload.error ?? null };
}

export async function teacherSave(
  pairs: readonly { prompt: string; answer: string }[],
): Promise<{ storedPath: string; rows: number }> {
  const res = await authFetch("/api/hub/datasets/teacher-save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pairs }),
  });
  if (!res.ok) {
    throw new Error(await readFastApiError(res, "Could not save the answers"));
  }
  const payload = (await res.json()) as { stored_path: string; rows: number };
  return { storedPath: payload.stored_path, rows: payload.rows };
}
