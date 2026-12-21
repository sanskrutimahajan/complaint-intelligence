import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useSyncExternalStore } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { decision, fakeApi } from "@/test/fixtures";
import { AuditLog } from "./AuditLog";
import { DeadlineRail } from "./DeadlineRail";
import { QueueTable } from "./QueueTable";
import { ReviewDesk } from "./ReviewDesk";
import { ReviewForm } from "./ReviewForm";

// next/navigation stand-in: the URL's ?id= lives in a tiny store, so router.replace re-renders like the real thing.
const url = vi.hoisted(() => {
  let search = "";
  const subs = new Set<() => void>();
  return {
    get: () => search,
    set: (s: string) => {
      search = s;
      subs.forEach((f) => f());
    },
    subscribe: (f: () => void) => {
      subs.add(f);
      return () => subs.delete(f);
    },
  };
});
vi.mock("next/navigation", () => ({
  usePathname: () => "/",
  useRouter: () => ({ replace: (href: string) => url.set(href.split("?")[1] ?? "") }),
  useSearchParams: () => new URLSearchParams(useSyncExternalStore(url.subscribe, url.get, url.get)),
}));

beforeEach(() => url.set(""));

describe("DeadlineRail", () => {
  it("draws marks on the track, overdue ones in the bin, and selects on click", async () => {
    const onSelect = vi.fn();
    const items = [
      decision({ id: 1, days_left: -2 }),
      decision({ id: 2, days_left: 4, risk_flags: ["older_american"] }),
      decision({ id: 3, days_left: 10 }),
    ];
    render(<DeadlineRail items={items} selectedId={2} onSelect={onSelect} />);
    const rail = screen.getByRole("img");
    expect(rail).toHaveAccessibleName(/3 waiting complaints\. 1 overdue/);
    const marks = screen.getAllByTestId("rail-mark");
    expect(marks.map((m) => m.dataset.kind)).toEqual(["risk", "low_confidence"]);
    expect(marks[0]).toHaveStyle({ left: `${((15 - 4) / 15) * 100}%` });
    expect(marks[0].dataset.selected).toBe("true");
    expect(screen.getAllByTestId("overdue-mark")).toHaveLength(1);
    expect(screen.getByText("1 overdue")).toHaveClass("text-overdue");
    await userEvent.click(marks[1]);
    expect(onSelect).toHaveBeenCalledWith(3);
  });
});

describe("QueueTable", () => {
  it("shows quiet placeholder rows while loading", () => {
    render(<QueueTable items={null} selectedId={null} onSelect={() => {}} />);
    expect(screen.getAllByTestId("placeholder-row").length).toBeGreaterThan(0);
  });
  it("says so when the queue is empty", () => {
    render(<QueueTable items={[]} selectedId={null} onSelect={() => {}} />);
    expect(screen.getByText("No complaints waiting for review.")).toBeInTheDocument();
  });
  it("shows 8 at first, filters, and colours response text by rule", async () => {
    const items = Array.from({ length: 10 }, (_, i) =>
      decision({ id: 100 + i, days_left: i - 1, risk_flags: i % 2 ? ["servicemember"] : [] }),
    );
    render(<QueueTable items={items} selectedId={100} onSelect={() => {}} />);
    expect(screen.getAllByTestId("queue-row")).toHaveLength(8);
    expect(screen.getByText(/Showing 8 of 10\./)).toBeInTheDocument();
    expect(screen.getByText("Overdue 1 day")).toHaveClass("text-overdue", "font-semibold");
    expect(screen.getByText("Due in 2 days")).toHaveClass("text-due-soon-text");
    expect(screen.getByText("Due in 5 days")).toHaveClass("text-ink");
    const selected = screen.getAllByTestId("queue-row")[0];
    expect(selected).toHaveAttribute("aria-selected", "true");
    await userEvent.selectOptions(screen.getByLabelText("Show"), "risk");
    expect(screen.getAllByTestId("queue-row")).toHaveLength(5);
    await userEvent.selectOptions(screen.getByLabelText("Show"), "overdue");
    expect(screen.getAllByTestId("queue-row")).toHaveLength(1);
  });
});

describe("Channel", () => {
  it("shows how each complaint came in, in the queue", () => {
    render(<QueueTable items={[decision({ channel: "Phone" }), decision({ channel: null })]} selectedId={null} onSelect={() => {}} />);
    expect(screen.getAllByText(/^Via /)).toHaveLength(1);
    expect(screen.getByText("Via phone")).toBeInTheDocument();
  });

  it("filters the audit log by channel", async () => {
    const page = { items: [decision({ channel: "Phone", status: "reviewed", outcome: "confirmed", reviewer: "Ana" })], total: 1, limit: 25, offset: 0 };
    const api = fakeApi([], { audit: vi.fn(async () => page) });
    render(<AuditLog client={api} />);
    await screen.findByText("Via phone");
    await userEvent.selectOptions(screen.getByLabelText("Channel"), "Phone");
    await waitFor(() => expect(api.audit).toHaveBeenLastCalledWith({ channel: "Phone" }, 25, 0));
    expect(screen.getByRole("link", { name: "Download CSV" })).toHaveAttribute("href", "http://api/audit?format=csv");
    expect(api.auditCsvUrl).toHaveBeenLastCalledWith({ channel: "Phone" });
  });
});

describe("ReviewForm", () => {
  const products = ["Checking or savings account", "Credit card", "Mortgage"];

  it("enables Save correction only when the product changes", async () => {
    const onSave = vi.fn(async () => {});
    render(<ReviewForm decision={decision({ product: "Credit card" })} products={products} onSave={onSave} onSkip={() => {}} />);
    const correction = screen.getByRole("button", { name: "Save correction" });
    expect(correction).toBeDisabled();
    await userEvent.selectOptions(screen.getByLabelText("Product"), "Mortgage");
    expect(correction).toBeEnabled();
    await userEvent.click(correction);
    expect(onSave).toHaveBeenCalledWith("Mortgage", "");
    await userEvent.selectOptions(screen.getByLabelText("Product"), "Credit card");
    expect(correction).toBeDisabled();
  });

  it("confirms the prediction with a note, and has no reviewer field: the reviewer is whoever is signed in", async () => {
    const onSave = vi.fn(async () => {});
    render(<ReviewForm decision={decision({ product: "Credit card" })} products={products} onSave={onSave} onSkip={() => {}} />);
    expect(screen.queryByLabelText(/Reviewer/)).not.toBeInTheDocument();
    await userEvent.type(screen.getByLabelText(/Note/), "Checked the statement");
    await userEvent.click(screen.getByRole("button", { name: "Confirm Credit card" }));
    expect(onSave).toHaveBeenCalledWith("Credit card", "Checked the statement");
  });

  it("shows the API's refusal, e.g. a role that can't review", async () => {
    const onSave = vi.fn(async () => Promise.reject(new Error("Auditors can't review complaints.")));
    render(<ReviewForm decision={decision()} products={products} onSave={onSave} onSkip={() => {}} />);
    await userEvent.click(screen.getByRole("button", { name: /Confirm/ }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Auditors can't review complaints.");
  });
});

describe("ReviewDesk", () => {
  it("saves a review, removes the row and selects the next complaint", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const queue = [
      decision({ id: 1, complaint_id: "2481930", risk_flags: ["older_american"], due_date: "2026-12-20", days_left: 1 }),
      decision({ id: 2, complaint_id: "2481931", due_date: "2026-12-22", days_left: 3 }),
      decision({ id: 3, complaint_id: "2481932", due_date: "2026-12-26", days_left: 7 }),
    ];
    const api = fakeApi(queue);
    url.set("id=2481930");
    render(<ReviewDesk client={api} />);
    await screen.findByRole("heading", { name: "Complaint #2481930" });
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("3 complaints are waiting for a reviewer.");

    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    await user.click(screen.getByRole("button", { name: "Confirm Credit card" }));
    expect(api.review).toHaveBeenCalledWith(1, "Credit card", "");
    expect(screen.getByRole("status")).toHaveTextContent("Review saved.");
    // the row slides out, then leaves the queue and the next complaint opens
    expect(within(screen.getByRole("table")).getAllByTestId("queue-row")[0]).toHaveClass("row-leaving");
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    await waitFor(() => expect(url.get()).toBe("id=2481931"));
    expect(within(screen.getByRole("table")).getAllByTestId("queue-row")).toHaveLength(2);
    expect(screen.getByRole("heading", { name: "Complaint #2481931" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("2 complaints are waiting for a reviewer.");
    vi.useRealTimers();
  });

  it("shows how to fix it when the API is down", async () => {
    const { ApiError, unreachableMessage } = await import("@/lib/api");
    const api = fakeApi([], { queue: vi.fn(async () => Promise.reject(new ApiError(unreachableMessage("http://localhost:8000")))) });
    render(<ReviewDesk client={api} />);
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Can't reach the routing service at http://localhost:8000. Start it with make serve.",
    );
  });

  it("works for analysts, who can't see desk statistics: the heading comes from the queue", async () => {
    const { ApiError } = await import("@/lib/api");
    const queue = [decision({ id: 1, days_left: -1 }), decision({ id: 2, days_left: 4 })];
    const api = fakeApi(queue, { stats: vi.fn(async () => Promise.reject(new ApiError("Analysts can't see desk statistics.", 403))) });
    render(<ReviewDesk client={api} />);
    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent("2 complaints are waiting for a reviewer.");
    expect(screen.getByText("1 is past its response date.")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("says when nothing is waiting", async () => {
    render(<ReviewDesk client={fakeApi([])} />);
    expect(await screen.findByText("No complaints waiting for review.")).toBeInTheDocument();
  });
});

describe("RedactedText", () => {
  it("shows each placeholder as a labelled chip and leaves the rest as text", async () => {
    const { RedactedText, splitRedactions, redactionSummary } = await import("./RedactedText");
    expect(splitRedactions("Card [CARD_NUMBER] and [REDACTED].")).toEqual(["Card ", { type: "CARD_NUMBER" }, " and ", { type: "REDACTED" }, "."]);
    render(<p data-testid="t"><RedactedText text="My SSN [SSN] was printed; call [PHONE]. [NOT_A_TYPE] stays." /></p>);
    expect(screen.getByRole("img", { name: "SSN removed" })).toHaveTextContent("SSN");
    expect(screen.getByRole("img", { name: "phone removed" })).toBeInTheDocument();
    expect(screen.getByTestId("t")).toHaveTextContent("[NOT_A_TYPE] stays.");
    expect(redactionSummary({ CARD_NUMBER: 2, SSN: 1 })).toBe("2 card numbers, 1 SSN removed");
    expect(redactionSummary({})).toBeNull();
  });
});
