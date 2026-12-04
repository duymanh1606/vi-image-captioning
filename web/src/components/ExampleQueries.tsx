export const EXAMPLES = [
  "hai con chó chạy trên bãi biển",
  "một người đàn ông đi xe máy trên phố",
  "đĩa thức ăn trên bàn gỗ",
  "những đứa trẻ chơi bóng trên sân cỏ",
  "chiếc xe buýt trên đường phố",
  "người phụ nữ cầm ô dưới mưa",
];

export function ExampleQueries({ onPick }: { onPick: (q: string) => void }) {
  return (
    <section aria-labelledby="examples-title" className="rounded-xl border border-dashed border-stone-300 bg-white p-6">
      <h2 id="examples-title" className="mb-3 text-sm font-semibold text-stone-600">
        Thử một câu mẫu
      </h2>
      <ul className="flex flex-wrap gap-2">
        {EXAMPLES.map((q) => (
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
