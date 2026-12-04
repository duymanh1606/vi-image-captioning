import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiError } from "../src/api/client";
import { ErrorBanner } from "../src/components/ErrorBanner";

describe("ErrorBanner hiển thị theo mã lỗi (mục 3.5)", () => {
  it("MODEL_NOT_READY gợi ý model khác", async () => {
    const pick = vi.fn();
    const e = new ApiError(409, "MODEL_NOT_READY", "Model Qwen chưa sẵn sàng: đang nạp dữ liệu.",
      { state: "indexing", searchable: ["human", "vit_trf"] });
    render(<ErrorBanner error={e} onPickModel={pick} modelLabel={(c) => c.toUpperCase()} />);
    expect(screen.getByText("Model chưa sẵn sàng.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "VIT_TRF" }));
    expect(pick).toHaveBeenCalledWith("vit_trf");
    expect(screen.queryByRole("button", { name: "Thử lại" })).toBeNull();
  });

  it("SEARCH_UNAVAILABLE có nút thử lại", async () => {
    const retry = vi.fn();
    render(<ErrorBanner error={new ApiError(503, "SEARCH_UNAVAILABLE", "đang khởi động")} onRetry={retry} />);
    expect(screen.getByText("Hệ thống đang khởi động.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Thử lại" }));
    expect(retry).toHaveBeenCalled();
  });

  it("lỗi 500 kèm request_id", () => {
    render(<ErrorBanner error={new ApiError(500, "INTERNAL_ERROR", "Lỗi hệ thống.", null, "abc123")} />);
    expect(screen.getByText("abc123")).toBeInTheDocument();
  });

  it("mất kết nối", () => {
    render(<ErrorBanner error={new ApiError(0, "NETWORK_ERROR", "x")} />);
    expect(screen.getByText("Không kết nối được máy chủ.")).toBeInTheDocument();
  });
});
