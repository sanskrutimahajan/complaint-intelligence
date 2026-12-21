import { vi } from "vitest";
import type { Api } from "@/lib/api";
import type { Decision, Me, Stats } from "@/lib/types";

const ALL = ["reference"];
export const ME: Record<Me["role"], Me> = {
  analyst: { username: "analyst", display_name: "A. Patel", role: "analyst", permissions: [...ALL, "queue", "review", "route_preview"] },
  supervisor: {
    username: "supervisor", display_name: "J. Rivera", role: "supervisor",
    permissions: [...ALL, "audit", "corrections", "queue", "review", "route_preview", "stats"],
  },
  auditor: { username: "auditor", display_name: "M. Chen", role: "auditor", permissions: [...ALL, "access_log", "audit", "corrections", "stats"] },
};

let nextId = 1;

export function decision(over: Partial<Decision> = {}): Decision {
  const id = over.id ?? nextId++;
  return {
    id,
    complaint_id: String(1000 + id),
    created_at: "2026-12-08T09:14:00+00:00",
    model: "tfidf_logreg",
    model_version: "0.1",
    product: "Credit card",
    confidence: 0.42,
    runner_up: "Checking or savings account",
    runner_up_confidence: 0.31,
    risk_flags: [],
    risk_scores: {
      older_american: { score: 0.12, threshold: 0.34 },
      servicemember: { score: 0.05, threshold: 0.49 },
    },
    action: "human_review",
    reasons: ["low confidence (0.42 < 0.60)"],
    due_date: "2026-12-24",
    days_left: 5,
    status: "pending_review",
    outcome: "waiting",
    text: "My card was charged twice for the same purchase and the bank will not refund it.",
    date_received: "2026-12-09",
    channel: "Web",
    reviewer: null,
    final_product: null,
    reviewed_at: null,
    review_note: null,
    corrected: null,
    reviews: [],
    ...over,
  };
}

export const STATS: Stats = {
  waiting: 3, overdue: 1, reviewed: 0, auto_routed: 2, total: 5, today_total: 5, today_auto_route_share: 0.4,
};

export function fakeApi(queue: Decision[], over: Partial<Api> = {}): Api {
  return {
    queue: vi.fn(async () => queue),
    stats: vi.fn(async () => ({ ...STATS, waiting: queue.length })),
    products: vi.fn(async () => ["Checking or savings account", "Credit card", "Mortgage"]),
    model: vi.fn(),
    decision: vi.fn(),
    audit: vi.fn(),
    auditCsvUrl: vi.fn(() => "http://api/audit?format=csv"),
    corrections: vi.fn(async () => []),
    accessLog: vi.fn(async () => ({ items: [], total: 0, limit: 50, offset: 0 })),
    review: vi.fn(async () => queue[0]),
    preview: vi.fn(),
    me: vi.fn(async () => ME.supervisor),
    authOptions: vi.fn(async () => ({ demo_mode: true, demo_roles: ["analyst", "supervisor", "auditor"] })),
    signIn: vi.fn(),
    demo: vi.fn(),
    signOut: vi.fn(async () => ({ signed_out: true })),
    ...over,
  } as unknown as Api;
}
