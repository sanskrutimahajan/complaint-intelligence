"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const NAV = [
  { href: "/", label: "Review queue" },
  { href: "/route", label: "Route a complaint" },
  { href: "/audit", label: "Audit log" },
  { href: "/about", label: "About the model" },
];

export function AppHeader() {
  const pathname = usePathname();
  return (
    <header className="on-ink bg-ink text-white">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center gap-x-10 gap-y-1 px-4 sm:px-6">
        <p className="flex items-baseline gap-3 py-3">
          <span className="text-lg font-semibold">Complaints desk</span>
          <span className="text-sm text-white/75">Consumer banking</span>
        </p>
        <nav aria-label="Main">
          <ul className="flex flex-wrap gap-x-6">
            {NAV.map(({ href, label }) => {
              const current = href === "/" ? pathname === "/" : pathname.startsWith(href);
              return (
                <li key={href}>
                  <Link
                    href={href}
                    aria-current={current ? "page" : undefined}
                    className={
                      "inline-flex min-h-11 items-center border-b-2 pt-0.5 " +
                      (current ? "border-white font-semibold text-white" : "border-transparent text-white/80 hover:text-white")
                    }
                  >
                    {label}
                  </Link>
                </li>
              );
            })}
          </ul>
        </nav>
      </div>
    </header>
  );
}
