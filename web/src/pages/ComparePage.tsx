import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router";
import type { CompareResponse } from "../api/client";
import { CompareColumn } from "../components/CompareColumn";
import { ErrorBanner } from "../components/ErrorBanner";
import { ExampleQueries } from "../components/ExampleQueries";
import { ImageViewer, type ViewerItem } from "../components/ImageViewer";
import { Notice } from "../components/Layout";
import { ModelToggles } from "../components/ModelPicker";
import { SearchBar } from "../components/SearchBar";
import { useCompare, useModels, useUiConfig } from "../hooks/queries";
import { fmtMs } from "../lib/format";
import { parseSplit, withParams } from "../lib/url";

/** Màn So sánh: /compare?q=...&models=vit_trf,cnn_trf,... Cùng một câu, mỗi model một cột. */
export function ComparePage() {
  const [params, setParams] = useSearchParams();
  const q = (params.get("q") ?? "").trim();
  const split = parseSplit(params.get("split"));
  const models = useModels();
  const { ui } = useUiConfig();
  const maxModels = ui.compare_max_models;
  const list = useMemo(() => models.data?.models ?? [], [models.data]);
  const byCode = useMemo(() => new Map(list.map((m) => [m.code, m])), [list]);

  // chưa chọn gì trên URL -> mọi model tìm được, trừ cổng tham chiếu (mục 5.2)
  const raw = params.get("models");
  const requested = useMemo(
    () => (raw == null ? null : [...new Set(raw.split(",").map((s) => s.trim()).filter(Boolean))]),
    [raw],
  );
  const selected = useMemo(() => {
    if (!models.data) return [];
    if (requested == null) return list.filter((m) => m.searchable && !m.reference).map((m) => m.code).slice(0, maxModels);
    return requested.filter((c) => byCode.has(c)).slice(0, maxModels);
  }, [models.data, requested, list, byCode, maxModels]);

  const [notice, setNotice] = useState<string | null>(null);
  useEffect(() => {
    if (!models.data || requested == null) return;
    const unknown = requested.filter((c) => !byCode.has(c));
    const extra = requested.filter((c) => byCode.has(c)).length > maxModels;
    if (!unknown.length && !extra) return;
    const msgs = [];
    if (unknown.length) msgs.push(`Bỏ qua model không tồn tại: ${unknown.join(", ")}.`);
    if (extra) msgs.push(`Chỉ so sánh tối đa ${maxModels} model.`);
    setNotice(msgs.join(" "));
    setParams((p) => withParams(p, { models: selected.join(",") }), { replace: true });
  }, [models.data, requested, byCode, selected, setParams, maxModels]);

  const compare = useCompare(q, selected, split);
  const data = compare.data;
  const columns = useMemo(() => new Map(data?.columns.map((c) => [c.model, c]) ?? []), [data]);
  const shared = useMemo(() => countShared(data), [data]);
  const [hovered, setHovered] = useState<number | null>(null);
  const [open, setOpen] = useState<{ model: string; index: number } | null>(null);
  useEffect(() => setOpen(null), [data]);

  const submit = (query: string) =>
    setParams((p) => withParams(p, { q: query, models: raw == null ? null : selected.join(",") }));
  const setSelected = (codes: string[]) => setParams((p) => withParams(p, { models: codes.join(",") }));

  return (
    <>
      <div className="flex flex-col gap-4 rounded-xl border border-stone-200 bg-white p-4 shadow-sm">
        <SearchBar value={q} onSubmit={submit} buttonLabel="So sánh" />
        {models.isError ? (
          <ErrorBanner error={models.error} onRetry={() => models.refetch()} compact />
        ) : models.isPending ? (
          <p className="text-sm text-stone-500">Đang tải danh sách model…</p>
        ) : (
          <ModelToggles models={list} selected={selected} onChange={setSelected} max={maxModels} />
        )}
      </div>

      {notice ? <Notice onClose={() => setNotice(null)}>{notice}</Notice> : null}

      {!q ? (
        <ExampleQueries onPick={submit} />
      ) : models.data && selected.length === 0 ? (
        <p className="rounded-lg bg-white p-6 text-center text-stone-500">Chọn ít nhất 1 model để so sánh.</p>
      ) : compare.isError ? (
        <ErrorBanner error={compare.error} onRetry={() => compare.refetch()} />
      ) : (
        <section aria-label="Kết quả so sánh" className="flex min-w-0 flex-col gap-2">
          <p className="text-sm text-stone-600">
            {data ? (
              <>
                <span className="font-semibold text-stone-900">{data.columns.length} model</span> · tổng{" "}
                {fmtMs(data.latency_ms.total)} ·{" "}
              </>
            ) : null}
            <span className="rounded-full bg-amber-500 px-1.5 text-xs font-semibold text-white">●n</span> = ảnh nằm trong
            top-{ui.compare_k} của n model; rê chuột vào ảnh để thấy nó ở các cột khác. Điểm chỉ so trong cùng một cột,
            không so điểm giữa các model.
          </p>
          <div className="-mx-4 overflow-x-auto px-4 pb-3">
            <div className="flex items-start gap-3">
              {selected.map((code) => (
                <CompareColumn
                  key={code}
                  code={code}
                  info={byCode.get(code)}
                  column={columns.get(code)}
                  loading={compare.isPending || (compare.isFetching && !columns.has(code))}
                  k={ui.compare_k}
                  shared={shared}
                  hovered={hovered}
                  onHover={setHovered}
                  onOpen={(index) => setOpen({ model: code, index })}
                />
              ))}
            </div>
          </div>
        </section>
      )}

      {open && data ? (
        <ImageViewer
          items={toViewerItems(data, open.model)}
          index={open.index}
          onIndex={(index) => setOpen({ ...open, index })}
          onClose={() => setOpen(null)}
        />
      ) : null}
    </>
  );
}

/** image_id -> số cột có ảnh này trong top-k (frontend tự tính, mục 3.3). */
export function countShared(data: CompareResponse | undefined): Map<number, number> {
  const n = new Map<number, number>();
  for (const col of data?.columns ?? []) {
    for (const id of new Set(col.results.map((r) => r.image_id))) n.set(id, (n.get(id) ?? 0) + 1);
  }
  return n;
}

/** Ảnh trong cột đang mở, kèm caption của từng model đã trả ảnh đó. */
function toViewerItems(data: CompareResponse, model: string): ViewerItem[] {
  const col = data.columns.find((c) => c.model === model);
  return (col?.results ?? []).map((r) => ({
    image_id: r.image_id,
    image_url: r.image_url,
    split: r.split,
    source: r.source,
    captions: data.columns.flatMap((c) =>
      c.results
        .filter((x) => x.image_id === r.image_id)
        .map((x) => ({ model: c.model, label: c.model_label, caption: x.caption, score: x.score, rank: x.rank })),
    ),
  }));
}
