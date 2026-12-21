import { Suspense } from "react";
import { ReviewDesk } from "@/components/ReviewDesk";

export default function ReviewDeskPage() {
  // The desk reads the selected complaint from the URL, so it renders in the browser (inside Suspense).
  return (
    <Suspense fallback={<h1 className="text-2xl font-semibold">Loading the review queue.</h1>}>
      <ReviewDesk />
    </Suspense>
  );
}
