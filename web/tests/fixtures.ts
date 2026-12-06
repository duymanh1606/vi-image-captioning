import type { CompareResponse, ModelInfo, SearchResult } from "../src/api/client";

const base = { total: 8174, text_encoder: "BAAI/bge-m3", dim: 1024, reference: false, progress: null };

export const MODELS: ModelInfo[] = [
  { ...base, code: "human", label: "Caption người viết (tham chiếu)", state: "open", searchable: true, count: 8174, coverage: 1, reference: true },
  { ...base, code: "vit_trf", label: "ViT (CLIP) + Transformer", state: "partial", searchable: true, count: 789, coverage: 0.0965 },
  { ...base, code: "qwen", label: "Qwen3.5 + LoRA", state: "indexing", searchable: false, count: 3100, coverage: 0.3793,
    progress: { done: 3100, total: 8174, eta_s: 95 } },
  { ...base, code: "cnn_lstm", label: "CNN + LSTM attention", state: "closed", searchable: false, count: 0, coverage: 0, text_encoder: null, dim: null },
  { ...base, code: "cnn_trf", label: "CNN + Transformer", state: "misconfigured", searchable: false, count: 8174, coverage: 1 },
];

export const result = (rank: number, image_id: number, score = 0.8 - rank / 20): SearchResult => ({
  rank, image_id, score, dense_score: score, caption: `caption ${image_id}`, split: "test", source: "uitviic",
  image_url: `/api/images/${image_id}`, thumb_url: `/api/images/${image_id}/thumb`,
});

export const COMPARE: CompareResponse = {
  request_id: "r1",
  query: "con chó",
  k: 3,
  latency_ms: { total: 120 },
  columns: [
    { model: "vit_trf", model_label: "ViT (CLIP) + Transformer", coverage: 0.0965,
      results: [result(1, 10), result(2, 11), result(3, 12)], latency_ms: { encode: 40, search: 3, rerank: 0 }, error: null },
    { model: "human", model_label: "Caption người viết (tham chiếu)", coverage: 1,
      results: [result(1, 11), result(2, 10), result(3, 99)], latency_ms: { encode: 41, search: 4, rerank: 0 }, error: null },
    { model: "qwen", model_label: "Qwen3.5 + LoRA", coverage: 0.3793, results: [], latency_ms: null,
      error: { code: "MODEL_NOT_READY", message: "Model Qwen3.5 + LoRA chưa sẵn sàng: đang nạp dữ liệu.",
        details: { state: "indexing" } } },
  ],
};
