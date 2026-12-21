// Shapes returned by the routing API (src/complaint_intel/service/app.py).

export type RiskFlag = "older_american" | "servicemember" | (string & {});

export interface RiskScore {
  score: number;
  threshold: number;
}

export interface Review {
  reviewed_at: string;
  reviewer: string;
  final_product: string;
  note: string | null;
}

export type Outcome = "routed" | "waiting" | "confirmed" | "corrected";

export interface Decision {
  id: number;
  complaint_id: string;
  created_at: string;
  model: string;
  model_version: string | null;
  product: string;
  confidence: number;
  runner_up: string | null;
  runner_up_confidence: number | null;
  risk_flags: RiskFlag[];
  risk_scores: Record<string, RiskScore>;
  action: "auto_route" | "human_review";
  reasons: string[];
  due_date: string | null;
  days_left: number | null;
  status: "routed" | "pending_review" | "reviewed";
  outcome: Outcome;
  text: string | null;
  date_received: string | null;
  channel: string | null;
  reviewer: string | null;
  final_product: string | null;
  reviewed_at: string | null;
  review_note: string | null;
  /** Set when the text was deleted under the retention policy (ADR 011); the decision and reviews stay. */
  text_deleted_at?: string | null;
  text_deleted_reason?: string | null;
  corrected: boolean | null;
  reviews?: Review[];
}

export interface Stats {
  waiting: number;
  overdue: number;
  reviewed: number;
  auto_routed: number;
  total: number;
  today_total: number;
  today_auto_route_share: number | null;
}

export interface AuditPage {
  items: Decision[];
  total: number;
  limit: number;
  offset: number;
}

export interface Correction {
  product: string;
  reviewed: number;
  corrected: number;
  correction_rate: number;
}

export interface ComparisonRow {
  key: string;
  name: string;
  status: "done" | "pending";
  macro_f1: number | null;
  accuracy: number | null;
  f1_ci: [number, number] | null;
  p95_ms: number | null;
  measured_on: string;
  eligible: boolean;
  why_not: string;
}

export interface ModelInfo {
  name: string;
  display_name: string;
  version: string;
  fingerprint: string;
  trained_at: string;
  test_macro_f1: number | null;
  test_accuracy: number | null;
  routing_rules: {
    min_confidence: number;
    target_recall: Record<string, number>;
    response_days: number;
    threshold_rule?: string | null;
    target_auto_route_accuracy?: number | null;
    min_product_accuracy?: number | null;
  };
  calibration?: { method: string | null; test_ece_before: number | null; test_ece_after: number | null } | null;
  comparison: {
    rows: ComparisonRow[];
    decision: { model: string | null; reason: string };
    budget: { max_p95_ms: number; max_cost_per_1k_usd: number; max_unparseable_rate: number };
  } | null;
}

export interface RouteResult {
  decision_id: number;
  duplicate: boolean;
  complaint_id: string;
  product: string;
  confidence: number;
  runner_up: string | null;
  runner_up_confidence: number | null;
  risk_flags: RiskFlag[];
  risk_scores: Record<string, RiskScore>;
  action: "auto_route" | "human_review";
  reasons: string[];
  due_date: string | null;
}

/** What the router would decide for pasted text (`POST /route/preview`). Nothing is stored. */
export type PreviewResult = Omit<RouteResult, "decision_id" | "duplicate" | "complaint_id"> & {
  stored: false;
  /** The text as the service would keep it: personal details replaced by placeholders (ADR 011). */
  redacted_text: string;
  /** How many of each type were removed, e.g. {"CARD_NUMBER": 1}. */
  redacted: Record<string, number>;
};

export type Role = "analyst" | "supervisor" | "auditor";

/** The signed-in user, with what their role may do (from `GET /auth/me`). */
export interface Me {
  username: string;
  display_name: string;
  role: Role;
  permissions: string[];
}

export interface AuthOptions {
  demo_mode: boolean;
  demo_roles: Role[];
}

export type AccessEvent = "login" | "login_failed" | "lockout" | "logout" | "request" | "view_text" | "retention";

/** One row of the access log (`GET /access-log`, auditors only). */
export interface AccessEntry {
  id: number;
  at: string;
  username: string | null;
  role: string | null;
  event: AccessEvent;
  endpoint: string | null;
  complaint_id: string | null;
  allowed: boolean;
  detail: string | null;
  client: string | null;
}

export interface AccessPage {
  items: AccessEntry[];
  total: number;
  limit: number;
  offset: number;
}
