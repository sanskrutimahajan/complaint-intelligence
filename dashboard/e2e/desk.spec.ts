import { expect, test } from "@playwright/test";

test("review a complaint at the desk and find it in the audit log", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("waiting for a reviewer");

  // Select the second complaint in the queue, so selection is really exercised.
  const rows = page.getByTestId("queue-row");
  await expect(rows.first()).toBeVisible();
  const target = rows.nth(1);
  const button = target.getByRole("button");
  const id = ((await button.textContent()) ?? "").match(/\d+/)?.[0];
  expect(id).toBeTruthy();
  await button.click();
  await expect(page).toHaveURL(new RegExp(`\\?id=${id}$`));
  await expect(page.getByRole("heading", { name: `Complaint #${id}` })).toBeVisible();

  // Confirm the model's guess.
  await page.getByLabel("Reviewer name").fill("E2E Reviewer");
  const confirm = page.getByRole("button", { name: /^Confirm / });
  const product = ((await confirm.textContent()) ?? "").replace(/^Confirm /, "");
  await confirm.click();
  await expect(page.getByRole("status")).toContainText(`Review saved. Complaint #${id} confirmed as ${product}.`);
  await expect(page.getByRole("heading", { name: `Complaint #${id}` })).toHaveCount(0);

  // The audit log shows the confirmation.
  await page.getByRole("link", { name: "Audit log" }).click();
  await expect(page.getByRole("heading", { name: "Audit log", level: 1 })).toBeVisible();
  await expect(page.getByTestId("audit-row").first()).toBeVisible();
  await page.getByLabel("Outcome").selectOption("confirmed");
  // The log lists decisions newest first, so an older complaint may sit past the first page.
  const row = page.getByTestId("audit-row").filter({ hasText: `#${id}` });
  const more = page.getByRole("button", { name: "Load more" });
  await expect(page.getByTestId("audit-row").first()).toBeVisible();
  while ((await row.count()) === 0 && (await more.isVisible())) {
    await more.click();
    await page.waitForTimeout(300);
  }
  await expect(row.first()).toContainText("Confirmed by E2E Reviewer");
});
