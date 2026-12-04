import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ModelPicker, ModelToggles } from "../src/components/ModelPicker";
import { MODELS } from "./fixtures";

describe("ModelPicker", () => {
  it("giữ thứ tự API, mờ model không tìm được, ghi lý do theo state", () => {
    render(<ModelPicker models={MODELS} value="vit_trf" onChange={() => {}} />);
    const opts = screen.getAllByRole("option") as HTMLOptionElement[];
    expect(opts.map((o) => o.value)).toEqual(["human", "vit_trf", "qwen", "cnn_lstm", "cnn_trf"]);
    const by = Object.fromEntries(opts.map((o) => [o.value, o]));
    expect(by.human.disabled).toBe(false);
    expect(by.human.textContent).toContain("tham chiếu");
    expect(by.vit_trf.disabled).toBe(false);
    expect(by.vit_trf.textContent).toContain("789 / 8.174 ảnh");
    expect(by.qwen.disabled).toBe(true);
    expect(by.qwen.textContent).toContain("đang nạp 37%, còn khoảng 2 phút");
    expect(by.cnn_lstm.disabled).toBe(true);
    expect(by.cnn_lstm.textContent).toContain("chưa có dữ liệu");
    expect(by.cnn_trf.disabled).toBe(true);
    expect(by.cnn_trf.textContent).toContain("lỗi cấu hình");
  });

  it("đổi model gọi onChange", async () => {
    const onChange = vi.fn();
    render(<ModelPicker models={MODELS} value="vit_trf" onChange={onChange} />);
    await userEvent.selectOptions(screen.getByRole("combobox"), "human");
    expect(onChange).toHaveBeenCalledWith("human");
  });
});

describe("ModelToggles", () => {
  it("không chọn được model chưa sẵn sàng; giữ thứ tự API khi thêm", async () => {
    const onChange = vi.fn();
    render(<ModelToggles models={MODELS} selected={["vit_trf"]} onChange={onChange} max={6} />);
    expect(screen.getByRole("checkbox", { name: /Qwen3.5/ })).toBeDisabled();
    expect(screen.getByRole("checkbox", { name: /CNN \+ LSTM/ })).toBeDisabled();
    await userEvent.click(screen.getByRole("checkbox", { name: /Caption người viết/ }));
    expect(onChange).toHaveBeenCalledWith(["human", "vit_trf"]);
  });

  it("đủ tối đa thì khoá các ô chưa chọn", () => {
    render(<ModelToggles models={MODELS} selected={["human"]} onChange={() => {}} max={1} />);
    expect(screen.getByRole("checkbox", { name: /ViT/ })).toBeDisabled();
    expect(screen.getByRole("checkbox", { name: /Caption người viết/ })).toBeEnabled();
  });
});
