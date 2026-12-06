import { useUiConfig } from "../hooks/queries";

/** Câu mẫu: config/app.yaml (ui.examples), qua GET /api/config. */
export function ExampleQueries({ onPick }: { onPick: (q: string) => void }) {
  const { ui } = useUiConfig();
  if (!ui.examples.length) return null;
  return (
    <section aria-labelledby="examples-title" className="rounded-xl border border-dashed border-stone-300 bg-white p-6">
      <h2 id="examples-title" className="mb-3 text-sm font-semibold text-stone-600">
        Thử một câu mẫu
      </h2>
      <ul className="flex flex-wrap gap-2">
        {ui.examples.map((q) => (
          <li key={q}>
            <button
              type="button"
              onClick={() => onPick(q)}
              className="rounded-full border border-stone-300 bg-stone-50 px-3 py-1.5 text-sm text-stone-700 hover:border-teal-600 hover:bg-teal-50 hover:text-teal-800"
            >
              {q}
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
