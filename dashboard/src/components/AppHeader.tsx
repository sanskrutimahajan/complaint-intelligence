"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useSession } from "./Session";

// Each link shows only to roles that may use the page behind it.
const NAV = [
  { href: "/", label: "Review queue", needs: "queue" },
  { href: "/route", label: "Try the router", needs: "route_preview" },
  { href: "/audit", label: "Audit log", needs: "audit" },
  { href: "/access-log", label: "Access log", needs: "access_log" },
  { href: "/about", label: "About the model", needs: "reference" },
];

const ROLE_LABEL: Record<string, string> = { analyst: "Analyst", supervisor: "Supervisor", auditor: "Auditor" };

export function AppHeader() {
  const pathname = usePathname();
  const { me, can, signOut } = useSession();
  return (
    <header className="on-ink bg-ink text-white">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center gap-x-10 gap-y-1 px-4 sm:px-6">
        <p className="flex items-baseline gap-3 py-3">
          <span className="text-lg font-semibold">Complaints desk</span>
          <span className="text-sm text-white/75">Consumer banking</span>
        </p>
        {me && (
          <>
            <nav aria-label="Main">
              <ul className="flex flex-wrap gap-x-6">
                {NAV.filter((n) => can(n.needs)).map(({ href, label }) => {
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
            <div className="ml-auto flex items-center gap-4 py-2 text-sm">
              <p>
                <span className="font-semibold">{me.display_name}</span>
                <span className="text-white/75"> · {ROLE_LABEL[me.role] ?? me.role}</span>
              </p>
              <button type="button" className="min-h-11 font-semibold underline" onClick={() => void signOut()}>
                Sign out
              </button>
            </div>
          </>
        )}
      </div>
    </header>
  );
}
