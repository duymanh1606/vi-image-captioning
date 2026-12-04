import type { ModelInfo } from "../api/client";
import { modelBadges, unavailableReason } from "../lib/format";

export function optionText(m: ModelInfo): string {
  const reason = unavailableReason(m);
  const extra = reason ? [reason] : modelBadges(m);
  return extra.length ? `${m.label} — ${extra.join(" · ")}` : m.label;
}

/** Chọn 1 model (màn Tìm kiếm). Model không tìm được thì mờ, không chọn được, kèm lý do (mục 5.3). */
export function ModelPicker({
  models,
  value,
  onChange,
}: {
  models: ModelInfo[];
  value: string | null;
  onChange: (code: string) => void;
}) {
  return (
    <label className="flex min-w-0 flex-col gap-1 text-sm font-medium text-stone-700">
      Model
      <select
        value={value ?? ""}
        onChange={(e) => onChange(e.target.value)}
        className="h-11 min-w-0 rounded-lg border border-stone-300 bg-white px-3 text-base text-stone-900 shadow-sm"
      >
        {value == null ? <option value="">— chọn model —</option> : null}
        {models.map((m) => (
          <option key={m.code} value={m.code} disabled={!m.searchable} title={unavailableReason(m) ?? undefined}>
            {optionText(m)}
          </option>
        ))}
      </select>
    </label>
  );
}

/** Chọn nhiều model (màn So sánh), tối đa `max`. */
export function ModelToggles({
  models,
  selected,
  onChange,
  max,
}: {
  models: ModelInfo[];
  selected: string[];
  onChange: (codes: string[]) => void;
  max: number;
}) {
  const full = selected.length >= max;
  const toggle = (code: string) => {
    const next = selected.includes(code) ? selected.filter((c) => c !== code) : [...selected, code];
    // giữ thứ tự cột theo thứ tự API trả về
    onChange(models.map((m) => m.code).filter((c) => next.includes(c)));
  };
  return (
    <fieldset className="flex flex-col gap-2">
      <legend className="mb-1 text-sm font-medium text-stone-700">
        Model so sánh <span className="font-normal text-stone-500">(tối đa {max})</span>
      </legend>
      <div className="flex flex-wrap gap-2">
        {models.map((m) => {
          const reason = unavailableReason(m);
          const checked = selected.includes(m.code);
          const disabled = (!m.searchable && !checked) || (full && !checked);
          const badges = reason ? [reason] : modelBadges(m);
          return (
            <label
              key={m.code}
              title={reason ?? (full && !checked ? `Tối đa ${max} model` : undefined)}
              className={`flex cursor-pointer items-center gap-2 rounded-full border px-3 py-1.5 text-sm transition
                ${checked ? "border-teal-600 bg-teal-50 text-teal-900" : "border-stone-300 bg-white text-stone-700"}
                ${disabled ? "cursor-not-allowed opacity-50" : "hover:border-teal-600"}`}
            >
              <input
                type="checkbox"
                className="accent-teal-700"
                checked={checked}
                disabled={disabled}
                onChange={() => toggle(m.code)}
              />
              <span>{m.label}</span>
              {badges.length ? <span className="text-xs text-stone-500">{badges.join(" · ")}</span> : null}
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}
