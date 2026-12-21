"use client";

import { createContext, useContext, useEffect, useRef, useState } from "react";
import { usePathname } from "next/navigation";
import { type Api, api as defaultApi } from "@/lib/api";
import type { Me } from "@/lib/types";

interface SessionState {
  me: Me | null;
  /** Whether the signed-in user's role allows this (the API decides; this only shapes the page). */
  can: (permission: string) => boolean;
  signOut: () => Promise<void>;
}

const SessionContext = createContext<SessionState>({ me: null, can: () => false, signOut: async () => {} });

export const useSession = () => useContext(SessionContext);

/** Who is signed in, fetched once per page load. The sign-in page has no session to fetch. */
export function SessionProvider({ children, client = defaultApi, initial = null }: { children: React.ReactNode; client?: Api; initial?: Me | null }) {
  const pathname = usePathname();
  const [me, setMe] = useState<Me | null>(initial);
  // Set while signing out, so the page doesn't ask "who am I?" again on its way to the sign-in page.
  const leaving = useRef(false);

  useEffect(() => {
    if (pathname === "/login" || me || leaving.current) return;
    let live = true;
    client.me().then((m) => live && setMe(m)).catch(() => {});
    return () => {
      live = false;
    };
  }, [client, pathname, me]);

  const value: SessionState = {
    me: pathname === "/login" ? null : me,
    can: (p) => !!me?.permissions.includes(p),
    signOut: async () => {
      leaving.current = true;
      try {
        await client.signOut();
      } finally {
        setMe(null);
        // A full page load on purpose: it drops everything the signed-out user had loaded in memory.
        // eslint-disable-next-line @next/next/no-location-assign-relative-destination
        window.location.assign("/login");
      }
    },
  };
  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}
