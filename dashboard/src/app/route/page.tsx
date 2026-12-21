import type { Metadata } from "next";
import { RouteForm } from "@/components/RouteForm";

export const metadata: Metadata = { title: "Route a complaint · Complaints desk" };

export default function RoutePage() {
  return (
    <div>
      <h1 className="text-2xl font-semibold">Route a complaint</h1>
      <p className="mt-1 mb-5 text-ink-muted">
        Paste a complaint to see where the service sends it. It is logged like live traffic and, if it needs a person,
        joins the review queue.
      </p>
      <RouteForm />
    </div>
  );
}
