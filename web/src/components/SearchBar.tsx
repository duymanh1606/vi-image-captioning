import { useEffect, useId, useState } from "react";
import { useUiConfig } from "../hooks/queries";

/** Ô nhập câu. Enter để tìm. Lỗi nhập hiện ngay dưới ô (mục 3.5: VALIDATION_ERROR). */
export function SearchBar({
  value,
  onSubmit,
  buttonLabel = "Tìm",
  error,
}: {
  value: string;
  onSubmit: (q: string) => void;
  buttonLabel?: string;
  error?: string | null;
}) {
  const [text, setText] = useState(value);
  const [localError, setLocalError] = useState<string | null>(null);
  const id = useId();
  const { ui } = useUiConfig();
  useEffect(() => setText(value), [value]);

  const shownError = localError ?? error ?? null;
  return (
    <form
      role="search"
      className="flex min-w-0 flex-1 flex-col gap-1"
      onSubmit={(e) => {
        e.preventDefault();
        const q = text.trim();
        if (!q) {
          setLocalError("Nhập câu cần tìm.");
          return;
        }
        setLocalError(null);
        onSubmit(q);
      }}
    >
      <label htmlFor={id} className="text-sm font-medium text-stone-700">
        Câu tiếng Việt
      </label>
      <div className="flex gap-2">
        <input
          id={id}
          type="search"
          value={text}
          maxLength={ui.query_max_len}
          placeholder="vd: hai con chó chạy trên bãi biển"
          onChange={(e) => {
            setText(e.target.value);
            if (localError) setLocalError(null);
          }}
          aria-invalid={shownError ? true : undefined}
          aria-describedby={shownError ? `${id}-err` : undefined}
          className="h-11 min-w-0 flex-1 rounded-lg border border-stone-300 bg-white px-3 text-base shadow-sm placeholder:text-stone-400"
        />
        <button
          type="submit"
          className="h-11 shrink-0 rounded-lg bg-teal-700 px-5 font-semibold text-white shadow-sm hover:bg-teal-800"
        >
          {buttonLabel}
        </button>
      </div>
      {shownError ? (
        <p id={`${id}-err`} className="text-sm text-red-700">
          {shownError}
        </p>
      ) : null}
    </form>
  );
}
