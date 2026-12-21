import { describe, expect, it } from "vitest";
import { decision } from "@/test/fixtures";
import {
  formatConfidence,
  headingText,
  historySentences,
  nextAfter,
  outcomeView,
  partitionRail,
  railLabel,
  railPosition,
  responseText,
  sortQueue,
  subheadingText,
  whyHere,
} from "./desk";

describe("railPosition", () => {
  it("places a complaint by days left: received at 0, due at 1", () => {
    expect(railPosition(15)).toBe(0);
    expect(railPosition(0)).toBe(1);
    expect(railPosition(10)).toBeCloseTo(1 / 3);
    expect(railPosition(5)).toBeCloseTo(2 / 3);
  });
  it("clamps to the track", () => {
    expect(railPosition(20)).toBe(0); // a future-dated complaint stays at "Received"
    expect(railPosition(-2)).toBe(1);
  });
});

describe("partitionRail", () => {
  it("puts overdue complaints in the bin, never on the track", () => {
    const items = [
      decision({ id: 1, days_left: -2 }),
      decision({ id: 2, days_left: 4, risk_flags: ["older_american"] }),
      decision({ id: 3, days_left: 0 }),
      decision({ id: 4, days_left: -1 }),
    ];
    const { marks, overdue } = partitionRail(items);
    expect(overdue).toEqual([1, 4]);
    expect(marks.map((m) => m.id)).toEqual([2, 3]);
    expect(marks[0]).toMatchObject({ kind: "risk", left: (15 - 4) / 15 });
    expect(marks[1]).toMatchObject({ kind: "low_confidence", left: 1 });
  });
  it("stacks marks on the same day so none hides another", () => {
    const { marks } = partitionRail([decision({ days_left: 6 }), decision({ days_left: 6 }), decision({ days_left: 7 })]);
    expect(marks.map((m) => m.stack)).toEqual([0, 1, 0]);
  });
  it("describes the rail in words", () => {
    const { marks, overdue } = partitionRail([
      decision({ days_left: -1 }),
      decision({ days_left: 2, risk_flags: ["servicemember"] }),
      decision({ days_left: 9 }),
    ]);
    expect(railLabel(marks, overdue.length)).toBe(
      "Response deadlines for 3 waiting complaints. 1 overdue, 1 due within 3 days, 1 with more time. " +
        "1 of those on the track have a risk flag, 1 are low confidence only.",
    );
  });
});

describe("sortQueue", () => {
  it("puts risk-flagged complaints first, then the earliest due date", () => {
    const sorted = sortQueue([
      decision({ id: 1, due_date: "2026-12-20" }),
      decision({ id: 2, due_date: "2026-12-30", risk_flags: ["servicemember"] }),
      decision({ id: 3, due_date: "2026-12-18" }),
      decision({ id: 4, due_date: "2026-12-22", risk_flags: ["older_american"] }),
    ]);
    expect(sorted.map((d) => d.id)).toEqual([4, 2, 3, 1]);
  });
});

describe("responseText", () => {
  it.each([
    [-3, "Overdue 3 days", "overdue"],
    [-1, "Overdue 1 day", "overdue"],
    [0, "Due today", "soon"],
    [1, "Due in 1 day", "soon"],
    [3, "Due in 3 days", "soon"],
    [4, "Due in 4 days", "normal"],
    [null, "No due date", "normal"],
  ] as const)("%s days left -> %s (%s)", (days, text, tone) => {
    expect(responseText(days)).toEqual({ text, tone });
  });
});

describe("wording", () => {
  it("explains why a complaint is in the queue", () => {
    expect(whyHere(decision({ risk_flags: ["older_american"], confidence: 0.9, reasons: ["risk flags: older_american"] }))).toBe(
      "Risk flag: Older American",
    );
    expect(whyHere(decision({ confidence: 0.42 }))).toBe("Confidence below 0.60");
    // A v0.2 decision carries its own, higher threshold; the desk shows the one that applied.
    expect(whyHere(decision({ confidence: 0.9, reasons: ["low confidence (0.90 < 0.95)"] }))).toBe("Confidence below 0.95");
    expect(whyHere(decision({ risk_flags: ["older_american", "servicemember"], confidence: 0.5 }))).toBe(
      "Risk flags: Older American, Servicemember; confidence below 0.60",
    );
  });
  it("writes the history as plain sentences", () => {
    const d = decision({
      reviews: [{ reviewed_at: "2026-12-09T10:02:00+00:00", reviewer: "A. Patel", final_product: "Mortgage", note: "Servicer issue" }],
    });
    expect(historySentences(d, "UTC")).toEqual([
      "Dec 8, 9:14 AM. Routed by the TF-IDF model (v0.1) and sent to review.",
      "Older American score 0.12, below the 0.34 threshold. Servicemember score 0.05, below the 0.49 threshold.",
      "Dec 9, 10:02 AM. Corrected to Mortgage by A. Patel. Note: Servicer issue",
    ]);
  });
  it("names audit outcomes", () => {
    expect(outcomeView({ outcome: "confirmed", reviewer: "Ana", final_product: "Credit card", days_left: 3 })).toEqual({
      word: "Confirmed", rest: " by Ana", tone: "cleared",
    });
    expect(outcomeView({ outcome: "corrected", reviewer: "Ana", final_product: "Mortgage", days_left: 3 })).toMatchObject({
      word: "Corrected", rest: " to Mortgage by Ana", tone: "soon",
    });
    expect(outcomeView({ outcome: "waiting", reviewer: null, final_product: null, days_left: -1 }).word).toBe("Overdue, still waiting");
    expect(outcomeView({ outcome: "waiting", reviewer: null, final_product: null, days_left: 2 }).word).toBe("Waiting");
  });
  it("writes the page heading", () => {
    expect(headingText(97)).toBe("97 complaints are waiting for a reviewer.");
    expect(headingText(1)).toBe("1 complaint is waiting for a reviewer.");
    expect(subheadingText(17, 0.4667)).toBe("17 are past their response date. 47% of today's complaints were routed without review.");
    expect(subheadingText(1, null)).toBe("1 is past its response date. No complaints have been routed today yet.");
    // analysts can't see desk statistics, so only the overdue count shows
    expect(subheadingText(2)).toBe("2 are past their response date.");
  });
  it("rounds confidence down for display, so it never seems to clear a threshold it missed", () => {
    expect(formatConfidence(0.9497)).toBe("0.94");
    expect(formatConfidence(0.95)).toBe("0.95");
    expect(formatConfidence(0.4)).toBe("0.40");
    expect(formatConfidence(null)).toBe("0.00");
  });
  it("picks the next complaint after one leaves", () => {
    const q = [decision({ id: 1 }), decision({ id: 2 }), decision({ id: 3 })];
    expect(nextAfter(q, 2)?.id).toBe(3);
    expect(nextAfter(q, 3)?.id).toBe(2);
    expect(nextAfter([q[0]], 1)).toBeNull();
  });
});
