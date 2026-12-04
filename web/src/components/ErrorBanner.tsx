import { ApiError } from "../api/client";

type Props = {
  error: unknown;
  onRetry?: () => void;
  /** MODEL_NOT_READY: gợi ý model khác tìm được */
  onPickModel?: (code: string) => void;
  modelLabel?: (code: string) => string;
  compact?: boolean;
};

type View = { title: string; body?: string; retry?: boolean; suggest?: string[]; requestId?: string | null };

/** Lỗi theo bảng mã ở docs/PLAN_C_api.md mục 3.5. */
export function describeError(error: unknown): View {
  if (!(error instanceof ApiError)) return { title: "Có lỗi xảy ra.", body: String(error), retry: true };
  const details = (error.details ?? {}) as Record<string, unknown>;
  switch (error.code) {
    case "VALIDATION_ERROR":
      return { title: "Câu tìm kiếm không hợp lệ.", body: validationText(error.details) };
    case "UNKNOWN_MODEL":
      return { title: "Không có model này.", body: "Danh sách model đã được tải lại, hãy chọn model khác." };
    case "MODEL_NOT_READY":
      return {
        title: "Model chưa sẵn sàng.",
        body: error.message,
        suggest: Array.isArray(details.searchable) ? (details.searchable as string[]) : [],
      };
    case "SEARCH_UNAVAILABLE":
      return { title: "Hệ thống đang khởi động.", body: error.message, retry: true };
    case "NETWORK_ERROR":
      return { title: "Không kết nối được máy chủ.", body: "Kiểm tra backend đang chạy rồi thử lại.", retry: true };
    default:
      return {
        title: "Lỗi hệ thống.",
        body: error.message,
        retry: true,
        requestId: error.status >= 500 ? error.requestId : null,
      };
  }
}

function validationText(details: unknown): string | undefined {
  if (!Array.isArray(details)) return undefined;
  return details.map((d: { field?: string; message?: string }) => `${d.field}: ${d.message}`).join("; ");
}

export function ErrorBanner({ error, onRetry, onPickModel, modelLabel, compact }: Props) {
  const v = describeError(error);
  return (
    <div
      role="alert"
      className={`rounded-lg border border-red-200 bg-red-50 text-red-900 ${compact ? "p-3 text-sm" : "p-4"}`}
    >
      <p className="font-semibold">{v.title}</p>
      {v.body ? <p className="mt-1 text-sm text-red-800">{v.body}</p> : null}
      {v.requestId ? (
        <p className="mt-1 text-xs text-red-700">
          Mã yêu cầu: <code className="font-mono">{v.requestId}</code>
        </p>
      ) : null}
      {v.suggest && v.suggest.length > 0 && onPickModel ? (
        <div className="mt-2 flex flex-wrap items-center gap-2 text-sm">
          <span>Thử model khác:</span>
          {v.suggest.map((c) => (
            <button
              key={c}
              type="button"
              onClick={() => onPickModel(c)}
              className="rounded-full border border-red-300 bg-white px-2.5 py-0.5 hover:bg-red-100"
            >
              {modelLabel ? modelLabel(c) : c}
            </button>
          ))}
        </div>
      ) : null}
      {v.retry && onRetry ? (
        <button
          type="button"
          onClick={onRetry}
          className="mt-2 rounded-md border border-red-300 bg-white px-3 py-1 text-sm font-medium hover:bg-red-100"
        >
          Thử lại
        </button>
      ) : null}
    </div>
  );
}
