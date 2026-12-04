// TanStack Query: cache /api/models, trạng thái tải / lỗi, huỷ request cũ khi khoá (câu, model...) đổi.
import { useQuery } from "@tanstack/react-query";
import { compareModels, fetchImageMeta, fetchModels, searchImages, type Split } from "../api/client";

export const MODELS_KEY = ["models"] as const;
export const MODELS_POLL_MS = 30_000;
export const SEARCH_K = 12;
export const COMPARE_K = 8;
export const COMPARE_MAX_MODELS = 6;

export function useModels() {
  return useQuery({
    queryKey: MODELS_KEY,
    queryFn: ({ signal }) => fetchModels(signal),
    staleTime: MODELS_POLL_MS,
    // có model đang nạp thì gọi lại để cập nhật tiến độ, không thì thôi (mục 5.3)
    refetchInterval: (q) => (q.state.data?.models.some((m) => m.state === "indexing") ? MODELS_POLL_MS : false),
  });
}

export function useSearch(query: string, model: string | null, split: Split | null, k = SEARCH_K) {
  return useQuery({
    queryKey: ["search", query, model, split, k],
    queryFn: ({ signal }) => searchImages({ query, model: model!, k, split }, signal),
    enabled: !!query && !!model,
    staleTime: 5 * 60_000,
  });
}

export function useCompare(query: string, models: string[], split: Split | null, k = COMPARE_K) {
  return useQuery({
    queryKey: ["compare", query, models, split, k],
    queryFn: ({ signal }) => compareModels({ query, models, k, split }, signal),
    enabled: !!query && models.length > 0,
    staleTime: 5 * 60_000,
  });
}

export function useImageMeta(imageId: number | null) {
  return useQuery({
    queryKey: ["meta", imageId],
    queryFn: ({ signal }) => fetchImageMeta(imageId!, signal),
    enabled: imageId != null,
    staleTime: Infinity,
  });
}
