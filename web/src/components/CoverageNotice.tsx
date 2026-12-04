import type { ModelInfo } from "../api/client";
import { coverageText } from "../lib/format";

/** Model chỉ phủ một phần kho ảnh: nói rõ để người dùng không hiểu lầm kết quả. */
export function CoverageNotice({ model }: { model: ModelInfo | undefined }) {
  if (!model || !model.searchable || model.coverage >= 1) return null;
  return (
    <p className="rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900">
      <span aria-hidden="true">⚠ </span>
      Model này mới có {coverageText(model)}: kết quả chỉ nằm trong phần đó.
    </p>
  );
}
