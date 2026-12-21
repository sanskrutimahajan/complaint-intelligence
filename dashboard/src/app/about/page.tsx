import type { Metadata } from "next";
import { AboutModel } from "@/components/AboutModel";

export const metadata: Metadata = { title: "About the model · Complaints desk" };

export default function AboutPage() {
  return (
    <div>
      <h1 className="mb-5 text-2xl font-semibold">About the model</h1>
      <AboutModel />
    </div>
  );
}
