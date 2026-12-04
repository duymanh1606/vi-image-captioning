import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { CompareColumn } from "../src/components/CompareColumn";
import { countShared } from "../src/pages/ComparePage";
import { COMPARE, MODELS } from "./fixtures";

const info = (code: string) => MODELS.find((m) => m.code === code);

function renderColumn(code: string, hovered: number | null = null) {
  const qc = new QueryClient();
  const shared = countShared(COMPARE);
  return render(
    <QueryClientProvider client={qc}>
      <CompareColumn
        code={code}
        info={info(code)}
        column={COMPARE.columns.find((c) => c.model === code)}
        loading={false}
        k={3}
        shared={shared}
        hovered={hovered}
        onHover={() => {}}
        onOpen={() => {}}
      />
    </QueryClientProvider>,
  );
}

describe("countShared", () => {
  it("đếm số cột có cùng image_id", () => {
    const n = countShared(COMPARE);
    expect(n.get(10)).toBe(2);
    expect(n.get(11)).toBe(2);
    expect(n.get(12)).toBe(1);
    expect(n.get(99)).toBe(1);
  });
});

describe("CompareColumn", () => {
  it("đánh dấu ảnh trùng giữa các cột", () => {
    renderColumn("vit_trf");
    const cards = screen.getAllByRole("button");
    expect(cards).toHaveLength(3);
    expect(within(cards[0]).getByText("●2")).toBeInTheDocument();
    expect(within(cards[1]).getByText("●2")).toBeInTheDocument();
    expect(within(cards[2]).queryByText(/●/)).toBeNull();
  });

  it("ảnh đang rê chuột sáng lên nếu có ở cột khác", () => {
    renderColumn("human", 10);
    const card = screen.getAllByRole("button").find((b) => b.dataset.imageId === "10")!;
    expect(card).toHaveAttribute("data-highlighted");
  });

  it("cột lỗi chỉ hiện lỗi của cột đó", () => {
    renderColumn("qwen");
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("Model chưa sẵn sàng.");
    expect(alert).toHaveTextContent("đang nạp dữ liệu");
    expect(screen.getByText(/đang nạp 37%/)).toBeInTheDocument();
  });

  it("mở ảnh khi bấm", () => {
    let opened = -1;
    const qc = new QueryClient();
    render(
      <QueryClientProvider client={qc}>
        <CompareColumn code="vit_trf" info={info("vit_trf")} column={COMPARE.columns[0]} loading={false} k={3}
          shared={new Map()} hovered={null} onHover={() => {}} onOpen={(i) => (opened = i)} />
      </QueryClientProvider>,
    );
    fireEvent.click(screen.getAllByRole("button")[1]);
    expect(opened).toBe(1);
  });
});
