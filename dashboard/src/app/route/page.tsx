import type { Metadata } from "next";
import { RouteForm } from "@/components/RouteForm";

export const metadata: Metadata = { title: "Try the router · Complaints desk" };

export default function RoutePage() {
  return (
    <div>
      <h1 className="text-2xl font-semibold">Try the router</h1>
      <p className="mt-1 mb-5 text-ink-muted">
        Paste a complaint to see where the service would send it, and why. Nothing is saved: live complaints come in
        from the intake service, not from this page.
      </p>
      <RouteForm />
    </div>
  );
}
