import type { Metadata } from "next";
import { Public_Sans, Source_Serif_4 } from "next/font/google";
import { AppHeader } from "@/components/AppHeader";
import { SessionProvider } from "@/components/Session";
import "./globals.css";

// Public Sans for the interface; Source Serif 4 for complaint text only.
const publicSans = Public_Sans({ variable: "--font-public-sans", subsets: ["latin"] });
const sourceSerif = Source_Serif_4({ variable: "--font-source-serif", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Complaints desk",
  description: "Review queue, routing and audit log for consumer banking complaints",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${publicSans.variable} ${sourceSerif.variable} antialiased`}>
      <body className="min-h-screen bg-paper text-ink">
        <SessionProvider>
          <AppHeader />
          <main className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6">{children}</main>
        </SessionProvider>
      </body>
    </html>
  );
}
