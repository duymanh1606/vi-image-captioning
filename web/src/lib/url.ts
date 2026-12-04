import type { Split } from "../api/client";

export const SPLITS: Split[] = ["train", "val", "test"];

export function parseSplit(v: string | null): Split | null {
  return v && (SPLITS as string[]).includes(v) ? (v as Split) : null;
}

/** Đặt / xoá tham số trên URL; giá trị null hoặc "" thì xoá. */
export function withParams(params: URLSearchParams, patch: Record<string, string | null | undefined>): URLSearchParams {
  const next = new URLSearchParams(params);
  for (const [k, v] of Object.entries(patch)) {
    if (v == null) next.delete(k);
    else next.set(k, v);
  }
  return next;
}
