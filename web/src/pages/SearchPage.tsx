import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router";
import { ApiError, type SearchResponse } from "../api/client";
import { CoverageNotice } from "../components/CoverageNotice";
import { ErrorBanner } from "../components/ErrorBanner";
import { ExampleQueries } from "../components/ExampleQueries";
import { ImageViewer, type ViewerItem } from "../components/ImageViewer";
import { Notice } from "../components/Layout";
import { ModelPicker } from "../components/ModelPicker";
import { ResultGrid, ResultGridSkeleton } from "../components/ResultGrid";
import { SearchBar } from "../components/SearchBar";
import { MODELS_KEY, useModels, useSearch, useUiConfig } from "../hooks/queries";
import { fmtMs } from "../lib/format";
import { parseSplit, SPLITS, withParams } from "../lib/url";

/** Màn Tìm kiếm: /?q=...&model=vit_trf[&split=test]. Mọi trạng thái suy ra từ URL. */
export function SearchPage() {
  const [params, setParams] = useSearchParams();
  const q = (params.get("q") ?? "").trim();
  const urlModel = params.get("model");
  const split = parseSplit(params.get("split"));
  const qc = useQueryClient();
  const models = useModels();
  const { ui } = useUiConfig();
  const list = useMemo(() => models.data?.models ?? [], [models.data]);
  const byCode = useMemo(() => new Map(list.map((m) => [m.code, m])), [list]);
  const [notice, setNotice] = useState<string | null>(null);

  // model trên URL không còn tìm được (vd link cũ) -> về default_model và báo (mục 5.3)
  const urlOk = !urlModel || !!byCode.get(urlModel)?.searchable;
  const model = models.data ? (urlModel && urlOk ? urlModel : models.data.default_model) : null;
  useEffect(() => {
    if (!models.data || urlOk || !urlModel) return;
    const bad = byCode.get(urlModel);
    const target = models.data.default_model;
    const targetLabel = target ? byCode.get(target)?.label ?? target : null;
    setNotice(
      `Model “${bad?.label ?? urlModel}” ${bad ? "hiện không tìm được" : "không tồn tại"}` +
        (targetLabel ? `, đã chuyển sang “${targetLabel}”.` : "."),
    );
    setParams((p) => withParams(p, { model: target }), { replace: true });
  }, [models.data, urlOk, urlModel, byCode, setParams]);

  const search = useSearch(q, model, split);
  const err = search.error;
  useEffect(() => {
    if (err instanceof ApiError && (err.code === "UNKNOWN_MODEL" || err.code === "MODEL_NOT_READY")) {
      qc.invalidateQueries({ queryKey: MODELS_KEY });
    }
  }, [err, qc]);

  const [open, setOpen] = useState<number | null>(null);
  useEffect(() => setOpen(null), [search.data]);

  const submit = (query: string) => setParams((p) => withParams(p, { q: query, model }));
  const pickModel = (code: string) => {
    setNotice(null);
    setParams((p) => withParams(p, { model: code })); // đổi model: tìm lại ngay với câu đang có
  };

  const validation = err instanceof ApiError && err.code === "VALIDATION_ERROR" ? err.message : null;

  return (
    <>
      <div className="flex flex-col gap-3 rounded-xl border border-stone-200 bg-white p-4 shadow-sm">
        <div className="flex flex-col gap-3 md:flex-row md:items-start">
          <div className="md:w-80 md:shrink-0">
            {models.isError ? (
              <ErrorBanner error={models.error} onRetry={() => models.refetch()} compact />
            ) : (
              <ModelPicker models={list} value={model} onChange={pickModel} />
            )}
          </div>
          <SearchBar value={q} onSubmit={submit} error={validation} />
        </div>
        <details className="text-sm text-stone-600" open={!!split || undefined}>
          <summary className="cursor-pointer select-none">Tuỳ chọn nâng cao</summary>
          <label className="mt-2 flex items-center gap-2">
            Chỉ tìm trong
            <select
              value={split ?? ""}
              onChange={(e) => setParams((p) => withParams(p, { split: e.target.value || null }))}
              className="rounded-md border border-stone-300 bg-white px-2 py-1"
            >
              <option value="">toàn bộ kho</option>
              {SPLITS.map((s) => (
                <option key={s} value={s}>
                  tập {s}
                </option>
              ))}
            </select>
          </label>
        </details>
        <CoverageNotice model={model ? byCode.get(model) : undefined} />
      </div>

      {notice ? <Notice onClose={() => setNotice(null)}>{notice}</Notice> : null}

      {!q ? (
        <ExampleQueries onPick={submit} />
      ) : search.isPending && model ? (
        <ResultGridSkeleton n={ui.search_k} />
      ) : search.isError ? (
        validation ? null : (
          <ErrorBanner
            error={search.error}
            onRetry={() => search.refetch()}
            onPickModel={pickModel}
            modelLabel={(c) => byCode.get(c)?.label ?? c}
          />
        )
      ) : search.data ? (
        <Results data={search.data} onOpen={setOpen} />
      ) : null}

      {open != null && search.data ? (
        <ImageViewer items={toViewerItems(search.data)} index={open} onIndex={setOpen} onClose={() => setOpen(null)} />
      ) : null}
    </>
  );
}

function Results({ data, onOpen }: { data: SearchResponse; onOpen: (i: number) => void }) {
  const l = data.latency_ms;
  return (
    <section aria-label="Kết quả" className="flex flex-col gap-3">
      <p className="text-sm text-stone-600" aria-live="polite">
        <span className="font-semibold text-stone-900">{data.results.length} kết quả</span> · {fmtMs(l.total)} (nhúng câu{" "}
        {Math.round(l.encode)} · tìm {Math.round(l.search)}) · {data.model_label}
      </p>
      {data.results.length ? (
        <ResultGrid results={data.results} onOpen={onOpen} />
      ) : (
        <p className="rounded-lg bg-white p-6 text-center text-stone-500">Không tìm thấy ảnh nào.</p>
      )}
    </section>
  );
}

function toViewerItems(data: SearchResponse): ViewerItem[] {
  return data.results.map((r) => ({
    image_id: r.image_id,
    image_url: r.image_url,
    split: r.split,
    source: r.source,
    captions: [{ model: data.model, label: data.model_label, caption: r.caption, score: r.score, rank: r.rank }],
  }));
}
