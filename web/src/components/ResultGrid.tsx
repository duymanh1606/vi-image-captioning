import type { SearchResult } from "../api/client";
import { ResultCard, ResultCardSkeleton } from "./ResultCard";

const GRID = "grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-6";

export function ResultGrid({ results, onOpen }: { results: SearchResult[]; onOpen: (index: number) => void }) {
  return (
    <ul className={GRID}>
      {results.map((r, i) => (
        <li key={r.image_id}>
          <ResultCard result={r} onOpen={() => onOpen(i)} />
        </li>
      ))}
    </ul>
  );
}

export function ResultGridSkeleton({ n = 12 }: { n?: number }) {
  return (
    <div className={GRID} role="status" aria-label="Đang tìm">
      {Array.from({ length: n }, (_, i) => (
        <ResultCardSkeleton key={i} />
      ))}
    </div>
  );
}
