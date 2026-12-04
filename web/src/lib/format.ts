import type { ModelInfo } from "../api/client";

const nf = new Intl.NumberFormat("vi-VN");

export const fmtInt = (n: number) => nf.format(n);

export const fmtMs = (ms: number) => `${Math.round(ms)} ms`;

export const fmtScore = (s: number) => s.toFixed(2);

export function fmtEta(s: number | null | undefined): string | null {
  if (s == null || !Number.isFinite(s)) return null;
  if (s < 60) return "dưới 1 phút";
  const m = Math.round(s / 60);
  if (m < 60) return `khoảng ${m} phút`;
  const h = Math.floor(m / 60);
  return `khoảng ${h} giờ ${m % 60} phút`;
}

export const coverageText = (m: Pick<ModelInfo, "count" | "total">) => `${fmtInt(m.count)} / ${fmtInt(m.total)} ảnh`;

/** Vì sao model không chọn được (mục 5.3); null nếu chọn được. */
export function unavailableReason(m: ModelInfo): string | null {
  if (m.searchable) return null;
  switch (m.state) {
    case "closed":
      return "chưa có dữ liệu";
    case "indexing": {
      const p = m.progress;
      const pct = p && p.total ? Math.floor((100 * p.done) / p.total) : Math.floor(100 * m.coverage);
      const eta = fmtEta(p?.eta_s);
      return `đang nạp ${pct}%` + (eta ? `, còn ${eta}` : "");
    }
    case "misconfigured":
      return "lỗi cấu hình";
    default:
      return "chưa sẵn sàng";
  }
}

/** Nhãn phụ khi chọn được: tham chiếu / phủ một phần kho. */
export function modelBadges(m: ModelInfo): string[] {
  const out: string[] = [];
  if (m.reference) out.push("tham chiếu");
  if (m.searchable && m.state === "partial") out.push(coverageText(m));
  return out;
}

export const SPLIT_LABEL: Record<string, string> = { train: "train", val: "val", test: "test" };
export const SOURCE_LABEL: Record<string, string> = { uitviic: "UIT-ViIC", ktvic: "KTVIC" };
