import { describe, expect, it } from "vitest";
import { fmtEta, fmtInt } from "../src/lib/format";

describe("format", () => {
  it("số kiểu Việt Nam", () => expect(fmtInt(8174)).toBe("8.174"));
  it("thời gian còn lại", () => {
    expect(fmtEta(30)).toBe("dưới 1 phút");
    expect(fmtEta(95)).toBe("khoảng 2 phút");
    expect(fmtEta(3 * 3600 + 600)).toBe("khoảng 3 giờ 10 phút");
    expect(fmtEta(null)).toBeNull();
  });
});
