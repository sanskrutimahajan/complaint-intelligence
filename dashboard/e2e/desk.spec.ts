import { expect, test } from "@playwright/test";

test("sign in, review a complaint, find it in the audit log, sign out", async ({ page }) => {
  // Pages need a session: the desk sends you to sign in first, then back.
  await page.goto("/");
  await expect(page).toHaveURL(/\/login$/);
  await page.getByRole("button", { name: "Try as supervisor" }).click();
  await expect(page).toHaveURL(/\/$/);
  await expect(page.getByRole("banner")).toContainText("J. Rivera");
  await expect(page.getByRole("banner")).toContainText("Supervisor");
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
  // No name to type: the review is recorded against the signed-in user.
  await expect(page.getByLabel("Reviewer name")).toHaveCount(0);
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
  await expect(row.first()).toContainText("Confirmed by J. Rivera");

  // Signing out ends the session: the desk asks to sign in again.
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page).toHaveURL(/\/login$/);
  await page.goto("/audit");
  await expect(page).toHaveURL(/\/login\?next=%2Faudit$/);
});

test("an auditor lands on the audit log and can't open the review queue", async ({ page }) => {
  await page.goto("/login");
  await page.getByRole("button", { name: "Try as auditor" }).click();
  await expect(page).toHaveURL(/\/audit$/);
  await expect(page.getByRole("navigation", { name: "Main" }).getByRole("link")).toHaveText(["Audit log", "Access log", "About the model"]);
  await page.goto("/");
  await expect(page.getByRole("main").getByRole("alert")).toContainText("Auditors can't see the review queue.");

  // The access log shows that refusal, named and timed.
  await page.getByRole("link", { name: "Access log" }).click();
  await expect(page.getByRole("heading", { name: "Access log", level: 1 })).toBeVisible();
  await page.getByLabel("Result").selectOption("false");
  await expect(page.getByTestId("access-row").first()).toContainText("GET /queue");
  await expect(page.getByTestId("access-row").first()).toContainText("Refused");
});
