import type { SearchResult } from "../api/client";
import { ScoreBar } from "./ScoreBar";

type Props = {
  result: SearchResult;
  onOpen: () => void;
  /** số model có ảnh này trong top-k (màn so sánh); chỉ hiện khi >= 2 */
  shared?: number;
  highlighted?: boolean;
  onHover?: (imageId: number | null) => void;
  compact?: boolean;
};

export function ResultCard({ result, onOpen, shared, highlighted, onHover, compact }: Props) {
  return (
    <button
      type="button"
      onClick={onOpen}
      onMouseEnter={() => onHover?.(result.image_id)}
      onMouseLeave={() => onHover?.(null)}
      onFocus={() => onHover?.(result.image_id)}
      onBlur={() => onHover?.(null)}
      data-image-id={result.image_id}
      data-highlighted={highlighted || undefined}
      aria-label={`Kết quả #${result.rank}: ${result.caption}. Mở ảnh lớn`}
      className={`group flex w-full flex-col overflow-hidden rounded-lg border bg-white text-left shadow-sm transition
        hover:shadow-md ${highlighted ? "border-amber-500 ring-2 ring-amber-400" : "border-stone-200"}`}
    >
      <div className="relative aspect-[4/3] w-full overflow-hidden bg-stone-200">
        <img
          src={result.thumb_url}
          alt={result.caption}
          loading="lazy"
          decoding="async"
          className="h-full w-full object-cover transition group-hover:scale-[1.02]"
        />
        {shared && shared >= 2 ? (
          <span
            className="absolute right-1.5 top-1.5 rounded-full bg-amber-500 px-1.5 py-0.5 text-xs font-semibold text-white shadow"
            title={`Ảnh này nằm trong top-k của ${shared} model`}
          >
            ●{shared}
          </span>
        ) : null}
      </div>
      <div className={`flex flex-col gap-1 ${compact ? "p-2" : "p-2.5"}`}>
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold text-stone-500">#{result.rank}</span>
          <ScoreBar score={result.score} />
        </div>
        <p className={`text-stone-700 ${compact ? "line-clamp-2 text-xs" : "line-clamp-3 text-sm"}`}>
          “{result.caption}”
        </p>
        {result.matched_caption && result.matched_caption !== result.caption ? (
          <p
            className={`text-stone-500 ${compact ? "line-clamp-1 text-[11px]" : "line-clamp-2 text-xs"}`}
            title="Caption khác của ảnh (n-best) khớp câu tìm nhất"
          >
            khớp: “{result.matched_caption}”
          </p>
        ) : null}
      </div>
    </button>
  );
}

export function ResultCardSkeleton({ compact }: { compact?: boolean }) {
  return (
    <div className="flex animate-pulse flex-col overflow-hidden rounded-lg border border-stone-200 bg-white" aria-hidden="true">
      <div className="aspect-[4/3] w-full bg-stone-200" />
      <div className={`flex flex-col gap-2 ${compact ? "p-2" : "p-2.5"}`}>
        <div className="h-3 w-1/3 rounded bg-stone-200" />
        <div className="h-3 w-full rounded bg-stone-200" />
      </div>
    </div>
  );
}
