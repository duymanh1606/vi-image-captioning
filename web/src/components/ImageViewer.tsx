import { useEffect, useRef } from "react";
import { useImageMeta } from "../hooks/queries";
import { SOURCE_LABEL, SPLIT_LABEL } from "../lib/format";
import { ScoreBar } from "./ScoreBar";

export type ViewerCaption = { model: string; label: string; caption: string; score: number; rank: number };
export type ViewerItem = {
  image_id: number;
  image_url: string;
  split: string;
  source: string;
  /** caption của từng model đã trả ảnh này (màn Tìm kiếm: 1 dòng) */
  captions: ViewerCaption[];
};

/** Khung xem ảnh: ảnh gốc, caption model sinh, caption người viết. ← → chuyển ảnh, Esc đóng (mục 5.2). */
export function ImageViewer({
  items,
  index,
  onIndex,
  onClose,
}: {
  items: ViewerItem[];
  index: number;
  onIndex: (i: number) => void;
  onClose: () => void;
}) {
  const item = items[index];
  const meta = useImageMeta(item?.image_id ?? null);
  const dialog = useRef<HTMLDivElement>(null);
  const closeBtn = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const prev = document.activeElement as HTMLElement | null;
    closeBtn.current?.focus();
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = overflow;
      prev?.focus?.();
    };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft" && index > 0) onIndex(index - 1);
      else if (e.key === "ArrowRight" && index < items.length - 1) onIndex(index + 1);
      else if (e.key === "Tab" && dialog.current) {
        // giữ focus trong khung
        const f = dialog.current.querySelectorAll<HTMLElement>("button:not([disabled])");
        if (!f.length) return;
        const first = f[0], last = f[f.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [index, items.length, onClose, onIndex]);

  if (!item) return null;
  const titleId = `viewer-title-${item.image_id}`;
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-stone-950/70 p-2 sm:p-6"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        ref={dialog}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="flex max-h-full w-full max-w-5xl flex-col overflow-hidden rounded-xl bg-white shadow-2xl md:flex-row"
      >
        <div className="relative flex shrink-0 items-center justify-center bg-stone-900 md:w-3/5">
          <img
            src={item.image_url}
            alt={item.captions[0]?.caption ?? `Ảnh ${item.image_id}`}
            className="max-h-[45vh] w-full object-contain md:max-h-[85vh]"
          />
          <NavButton side="left" disabled={index === 0} onClick={() => onIndex(index - 1)} />
          <NavButton side="right" disabled={index >= items.length - 1} onClick={() => onIndex(index + 1)} />
        </div>
        <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-4 sm:p-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h2 id={titleId} className="text-lg font-semibold">
                Ảnh {item.image_id}
              </h2>
              <p className="text-sm text-stone-500">
                {SPLIT_LABEL[item.split] ?? item.split} · {SOURCE_LABEL[item.source] ?? item.source} · {index + 1}/
                {items.length}
              </p>
            </div>
            <button
              ref={closeBtn}
              type="button"
              onClick={onClose}
              aria-label="Đóng (Esc)"
              className="rounded-md px-2 py-1 text-xl leading-none text-stone-500 hover:bg-stone-100 hover:text-stone-900"
            >
              ✕
            </button>
          </div>

          <section>
            <h3 className="mb-2 text-sm font-semibold text-stone-600">Caption model sinh cho ảnh</h3>
            <ul className="flex flex-col gap-2">
              {item.captions.map((c) => (
                <li key={c.model} className="rounded-lg border border-stone-200 bg-stone-50 p-2.5">
                  <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs text-stone-500">
                    <span className="font-semibold text-stone-700">{c.label}</span>
                    <span className="flex items-center gap-2">
                      #{c.rank} <ScoreBar score={c.score} />
                    </span>
                  </div>
                  <p className="text-sm">“{c.caption}”</p>
                </li>
              ))}
            </ul>
          </section>

          <section>
            <h3 className="mb-2 text-sm font-semibold text-stone-600">Caption người viết (để đối chiếu)</h3>
            {meta.isPending ? (
              <p className="text-sm text-stone-500">Đang tải…</p>
            ) : meta.isError ? (
              <p className="text-sm text-red-700">Không tải được caption người viết.</p>
            ) : meta.data.references.length ? (
              <ul className="list-disc space-y-1 pl-5 text-sm text-stone-700">
                {meta.data.references.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
            ) : (
              <p className="text-sm text-stone-500">Không có.</p>
            )}
          </section>
          <p className="mt-auto text-xs text-stone-400">← → chuyển ảnh · Esc đóng</p>
        </div>
      </div>
    </div>
  );
}

function NavButton({ side, disabled, onClick }: { side: "left" | "right"; disabled: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-label={side === "left" ? "Ảnh trước (←)" : "Ảnh sau (→)"}
      className={`absolute top-1/2 -translate-y-1/2 rounded-full bg-white/85 px-3 py-2 text-lg font-bold text-stone-800 shadow
        hover:bg-white disabled:invisible ${side === "left" ? "left-2" : "right-2"}`}
    >
      {side === "left" ? "‹" : "›"}
    </button>
  );
}
