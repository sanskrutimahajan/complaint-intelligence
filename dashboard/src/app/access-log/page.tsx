import type { Metadata } from "next";
import { AccessLog } from "@/components/AccessLog";

export const metadata: Metadata = { title: "Access log · Complaints desk" };

export default function AccessLogPage() {
  return <AccessLog />;
}
