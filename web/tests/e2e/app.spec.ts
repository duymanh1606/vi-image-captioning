import { expect, test } from "@playwright/test";

// DB giả: human open (12 ảnh), vit_trf partial (3 ảnh test), qwen đang nạp, cnn_trf lỗi cấu hình,
// cnn_lstm và qwen_zeroshot chưa có dữ liệu.

test("tìm trên từng model qua giao diện", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Thử một câu mẫu")).toBeVisible();
  const picker = page.getByRole("combobox", { name: "Model" });
  await expect(picker).toHaveValue("vit_trf");
  await page.getByRole("searchbox").fill("con chó chạy trên bãi biển");
  await page.getByRole("searchbox").press("Enter");
  await expect(page).toHaveURL(/q=con/);
  await expect(page.getByText("3 kết quả")).toBeVisible();
  await expect(page.getByText(/Model này mới có 3 \/ 12 ảnh/)).toBeVisible();

  await picker.selectOption("human"); // đổi model: tìm lại ngay, giữ câu
  await expect(page).toHaveURL(/model=human/);
  await expect(page.getByText("12 kết quả")).toBeVisible();
  await expect(page.locator("[data-image-id]").first()).toHaveAttribute("data-image-id", "0");
});

test("model chưa sẵn sàng không chọn được", async ({ page }) => {
  await page.goto("/");
  for (const [code, why] of [["qwen", "đang nạp 50%"], ["cnn_lstm", "chưa có dữ liệu"], ["cnn_trf", "lỗi cấu hình"]]) {
    const opt = page.locator(`option[value="${code}"]`);
    await expect(opt).toBeDisabled();
    await expect(opt).toContainText(why);
  }
});

test("link cũ với model không tìm được thì chuyển về model mặc định", async ({ page }) => {
  await page.goto("/?q=con%20m%C3%A8o&model=qwen");
  await expect(page.getByText(/hiện không tìm được, đã chuyển sang/)).toBeVisible();
  await expect(page).toHaveURL(/model=vit_trf/);
});

test("link có q + model mở ra đúng kết quả", async ({ page }) => {
  await page.goto("/?q=con%20m%C3%A8o%20n%E1%BA%B1m%20ng%E1%BB%A7&model=human&split=train");
  await expect(page.getByText("6 kết quả")).toBeVisible();
  await expect(page.getByRole("searchbox")).toHaveValue("con mèo nằm ngủ");
  await expect(page.locator("[data-image-id]").first()).toHaveAttribute("data-image-id", "3");
});

test("khung xem ảnh: bàn phím, caption người viết", async ({ page }) => {
  await page.goto("/?q=con%20ch%C3%B3&model=human");
  const first = page.locator("[data-image-id]").first();
  await first.focus();
  await page.keyboard.press("Enter");
  const dialog = page.getByRole("dialog");
  await expect(dialog).toBeVisible();
  await expect(dialog.getByText("Caption người viết (để đối chiếu)")).toBeVisible();
  await expect(dialog.locator("li")).toHaveCount(4); // 1 caption model + 3 caption người viết
  await expect(dialog.getByText("1/12")).toBeVisible();
  await page.keyboard.press("ArrowRight");
  await expect(dialog.getByText("2/12")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
});

test("màn so sánh: đủ cột, cột lỗi không làm hỏng cột khác", async ({ page }) => {
  await page.goto("/compare?q=con%20ch%C3%B3%20ch%E1%BA%A1y&models=human,vit_trf,qwen");
  const cols = page.locator("section[data-model]");
  await expect(cols).toHaveCount(3);
  await expect(cols.nth(0)).toHaveAttribute("data-model", "human");
  await expect(cols.nth(0).locator("[data-image-id]")).toHaveCount(8);
  await expect(cols.nth(1).locator("[data-image-id]")).toHaveCount(3);
  await expect(cols.nth(2).getByRole("alert")).toContainText("Model chưa sẵn sàng.");
  // ảnh test có ở cả human và vit_trf -> ●2
  await expect(cols.nth(1).getByText("●2").first()).toBeVisible();
});

test("màn so sánh mặc định bỏ cổng tham chiếu", async ({ page }) => {
  await page.goto("/compare?q=con%20ch%C3%B3");
  await expect(page.locator("section[data-model]")).toHaveCount(1);
  await expect(page.getByRole("checkbox", { name: /ViT/ })).toBeChecked();
  // URL cập nhật trong transition của React Router: click rồi chờ, không dùng check() (kiểm tra ngay lập tức)
  const human = page.getByRole("checkbox", { name: /Caption người viết/ });
  await human.click();
  await expect(human).toBeChecked();
  await expect(page).toHaveURL(/models=human%2Cvit_trf|models=human,vit_trf/);
  await expect(page.locator("section[data-model]")).toHaveCount(2);
});
