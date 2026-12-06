// Gọi API bằng openapi-fetch, kiểu sinh từ docs/openapi.json (npm run gen:api). Mọi lỗi -> ApiError.
import createClient from "openapi-fetch";
import type { components, paths } from "./schema";

export type Schemas = components["schemas"];
export type ModelInfo = Schemas["ModelInfo"];
export type ModelsResponse = Schemas["ModelsResponse"];
export type SearchResponse = Schemas["SearchResponse"];
export type SearchResult = Schemas["SearchResult"];
export type CompareResponse = Schemas["CompareResponse"];
export type CompareColumn = Schemas["CompareColumn"];
export type ImageMeta = Schemas["ImageMeta"];
export type ErrorInfo = Schemas["ErrorInfo"];
export type UiConfig = Schemas["UiConfig"];
export type Split = NonNullable<Schemas["SearchRequest"]["split"]>;

/** Lỗi thống nhất (docs/PLAN_C_api.md mục 3.5). status 0 = không tới được máy chủ. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: unknown;
  readonly requestId: string | null;

  constructor(status: number, code: string, message: string, details: unknown = null, requestId: string | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
    this.requestId = requestId;
  }
}

export const api = createClient<paths>({ baseUrl: "" });

type Result<T> = { data?: T; error?: unknown; response: Response };

async function unwrap<T>(call: Promise<Result<T>>): Promise<T> {
  let r: Result<T>;
  try {
    r = await call;
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(0, "NETWORK_ERROR", "Không kết nối được máy chủ.");
  }
  if (r.data !== undefined && r.response.ok) return r.data;
  const rid = r.response.headers.get("x-request-id");
  const body = r.error as { error?: ErrorInfo; request_id?: string | null } | undefined;
  if (body?.error?.code) {
    throw new ApiError(r.response.status, body.error.code, body.error.message, body.error.details ?? null,
      body.request_id ?? rid);
  }
  throw new ApiError(r.response.status, "HTTP_ERROR", `Máy chủ trả lỗi ${r.response.status}.`, null, rid);
}

export const fetchModels = (signal?: AbortSignal) => unwrap(api.GET("/api/models", { signal }));

export const fetchUiConfig = (signal?: AbortSignal) => unwrap(api.GET("/api/config", { signal }));

export const searchImages = (
  body: { query: string; model: string; k: number; split?: Split | null },
  signal?: AbortSignal,
) => unwrap(api.POST("/api/search", { body, signal }));

export const compareModels = (
  body: { query: string; models: string[]; k: number; split?: Split | null },
  signal?: AbortSignal,
) => unwrap(api.POST("/api/search/compare", { body, signal }));

export const fetchImageMeta = (imageId: number, signal?: AbortSignal) =>
  unwrap(api.GET("/api/images/{image_id}/meta", { params: { path: { image_id: imageId } }, signal }));
