import { fmtScore } from "../lib/format";

const SEGMENTS = 5;

/** Điểm xếp hạng (reranker nếu bật, không thì cosine) dạng 5 vạch + số. Chỉ so được trong cùng một model. */
export function ScoreBar({ score }: { score: number }) {
  const filled = Math.round(Math.min(1, Math.max(0, score)) * SEGMENTS);
  return (
    <span className="inline-flex items-center gap-1.5" title={`Độ khớp giữa câu tìm và caption: ${fmtScore(score)}`}>
      <span className="flex gap-0.5" aria-hidden="true">
        {Array.from({ length: SEGMENTS }, (_, i) => (
          <span key={i} className={`h-2.5 w-1.5 rounded-sm ${i < filled ? "bg-teal-600" : "bg-stone-300"}`} />
        ))}
      </span>
      <span className="font-mono text-xs tabular-nums text-stone-700">{fmtScore(score)}</span>
    </span>
  );
}
