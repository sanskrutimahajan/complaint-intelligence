import type { Metadata } from "next";
import { Suspense } from "react";
import { SignIn } from "@/components/SignIn";

export const metadata: Metadata = { title: "Sign in · Complaints desk" };

export default function LoginPage() {
  return (
    <Suspense fallback={<h1 className="text-2xl font-semibold">Sign in</h1>}>
      <SignIn />
    </Suspense>
  );
}
