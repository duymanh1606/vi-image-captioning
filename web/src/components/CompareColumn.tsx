import { ApiError, type CompareColumn as Column, type ModelInfo } from "../api/client";
import { coverageText, fmtInt, fmtMs, unavailableReason } from "../lib/format";
import { ErrorBanner } from "./ErrorBanner";
import { ResultCard, ResultCardSkeleton } from "./ResultCard";

type Props = {
  code: string;
  info: ModelInfo | undefined;
  column: Column | undefined;
  loading: boolean;
  k: number;
  shared: Map<number, number>;
  hovered: number | null;
  onHover: (id: number | null) => void;
  onOpen: (index: number) => void;
};

/** Một cột của màn So sánh: trạng thái riêng (đang tải / lỗi / kết quả). */
export function CompareColumn({ code, info, column, loading, k, shared, hovered, onHover, onOpen }: Props) {
  const label = column?.model_label ?? info?.label ?? code;
  const status = columnStatus(info, column);
  return (
    <section
      aria-label={label}
      data-model={code}
      className="flex w-60 min-w-60 max-w-sm flex-1 shrink-0 flex-col gap-2 rounded-xl border border-stone-200 bg-white p-2.5"
    >
      <header className="sticky top-0 z-10 -mx-2.5 -mt-2.5 rounded-t-xl border-b border-stone-100 bg-white/95 px-2.5 py-2 backdrop-blur">
        <h2 className="truncate font-semibold" title={label}>
          {label}
        </h2>
        <p className="truncate text-xs text-stone-500">{status}</p>
      </header>
      {loading ? (
        Array.from({ length: k }, (_, i) => <ResultCardSkeleton key={i} compact />)
      ) : column?.error ? (
        <ErrorBanner
          error={new ApiError(409, column.error.code, column.error.message, column.error.details ?? null)}
          compact
        />
      ) : column && column.results.length === 0 ? (
        <p className="p-2 text-sm text-stone-500">Không có kết quả.</p>
      ) : (
        <ol className="flex flex-col gap-2">
          {column?.results.map((r, i) => (
            <li key={r.image_id}>
              <ResultCard
                result={r}
                compact
                shared={shared.get(r.image_id)}
                highlighted={hovered === r.image_id && (shared.get(r.image_id) ?? 0) >= 2}
                onHover={onHover}
                onOpen={() => onOpen(i)}
              />
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}

function columnStatus(info: ModelInfo | undefined, column: Column | undefined): string {
  const parts: string[] = [];
  if (info) {
    const reason = unavailableReason(info);
    if (reason) return reason;
    parts.push(info.coverage >= 1 ? `${fmtInt(info.total)} ảnh` : coverageText(info));
    if (info.reference) parts.push("tham chiếu");
  }
  if (column?.latency_ms) parts.push(fmtMs(column.latency_ms.encode + column.latency_ms.search));
  return parts.join(" · ");
}
