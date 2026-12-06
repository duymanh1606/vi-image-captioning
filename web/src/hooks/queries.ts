import { useQuery } from "@tanstack/react-query";
import {
  compareModels,
  fetchImageMeta,
  fetchModels,
  fetchUiConfig,
  searchImages,
  type Split,
  type UiConfig,
} from "../api/client";

export const MODELS_KEY = ["models"] as const;

export const FALLBACK_UI: UiConfig = {
  search_k: 12,
  compare_k: 8,
  max_k: 50,
  compare_max_k: 20,
  compare_max_models: 6,
  query_max_len: 200,
  models_poll_ms: 30_000,
  examples: [],
};

export function useUiConfig() {
  const q = useQuery({
    queryKey: ["config"],
    queryFn: ({ signal }) => fetchUiConfig(signal),
    staleTime: Infinity,
    retry: 1,
  });
  return { ui: q.data ?? FALLBACK_UI, ready: q.isSuccess || q.isError };
}

export function useModels() {
  const { ui } = useUiConfig();
  return useQuery({
    queryKey: MODELS_KEY,
    queryFn: ({ signal }) => fetchModels(signal),
    staleTime: ui.models_poll_ms,

    refetchInterval: (q) => (q.state.data?.models.some((m) => m.state === "indexing") ? ui.models_poll_ms : false),
  });
}

export function useSearch(query: string, model: string | null, split: Split | null, k?: number) {
  const { ui, ready } = useUiConfig();
  const kk = k ?? ui.search_k;
  return useQuery({
    queryKey: ["search", query, model, split, kk],
    queryFn: ({ signal }) => searchImages({ query, model: model!, k: kk, split }, signal),
    enabled: !!query && !!model && ready,
    staleTime: 5 * 60_000,
  });
}

export function useCompare(query: string, models: string[], split: Split | null, k?: number) {
  const { ui, ready } = useUiConfig();
  const kk = k ?? ui.compare_k;
  return useQuery({
    queryKey: ["compare", query, models, split, kk],
    queryFn: ({ signal }) => compareModels({ query, models, k: kk, split }, signal),
    enabled: !!query && models.length > 0 && ready,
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
