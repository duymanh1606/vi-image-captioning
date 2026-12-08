import { useUiConfig } from "../hooks/queries";

type Props = { onPick: (q: string) => void; active?: string; compact?: boolean };

export function ExampleQueries({ onPick, active, compact }: Props) {
  const { ui } = useUiConfig();
  if (!ui.examples.length) return null;
  const chips = (
    <ul className="flex flex-wrap gap-2">
      {ui.examples.map((q) => {
        const on = q === active;
        return (
          <li key={q}>
            <button
              type="button"
              onClick={() => onPick(q)}
              aria-pressed={on}
              className={
                (compact ? "px-2.5 py-1 text-xs " : "px-3 py-1.5 text-sm ") +
                "rounded-full border " +
                (on
                  ? "border-teal-600 bg-teal-50 text-teal-800"
                  : "border-stone-300 bg-stone-50 text-stone-700 hover:border-teal-600 hover:bg-teal-50 hover:text-teal-800")
              }
            >
              {q}
            </button>
          </li>
        );
      })}
    </ul>
  );
  if (compact) {
    return (
      <nav aria-label="Câu gợi ý" className="flex flex-col gap-1.5 sm:flex-row sm:items-center sm:gap-2">
        <span className="shrink-0 text-xs font-medium text-stone-500">Gợi ý:</span>
        {chips}
      </nav>
    );
  }
  return (
    <section aria-labelledby="examples-title" className="rounded-xl border border-dashed border-stone-300 bg-white p-6">
      <h2 id="examples-title" className="mb-3 text-sm font-semibold text-stone-600">
        Thử một câu mẫu
      </h2>
      {chips}
    </section>
  );
}
