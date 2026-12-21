import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiError } from "@/lib/api";
import { ME, fakeApi } from "@/test/fixtures";
import { AppHeader } from "./AppHeader";
import { SessionProvider } from "./Session";
import { SignIn, landingPage } from "./SignIn";

const nav = vi.hoisted(() => ({ path: "/", search: "" }));
vi.mock("next/navigation", () => ({
  usePathname: () => nav.path,
  useSearchParams: () => new URLSearchParams(nav.search),
}));

describe("AppHeader", () => {
  it.each([
    ["analyst", ["Review queue", "Try the router", "About the model"]],
    ["supervisor", ["Review queue", "Try the router", "Audit log", "About the model"]],
    ["auditor", ["Audit log", "Access log", "About the model"]],
  ] as const)("shows %s the name, role and only the pages the role may use", async (role, links) => {
    nav.path = "/about";
    render(
      <SessionProvider client={fakeApi([])} initial={ME[role]}>
        <AppHeader />
      </SessionProvider>,
    );
    expect(screen.getByText(ME[role].display_name)).toBeInTheDocument();
    expect(screen.getByText(new RegExp(role, "i"), { selector: "span" })).toBeInTheDocument();
    expect(screen.getAllByRole("link").map((a) => a.textContent)).toEqual(links);
  });

  it("signs out through the API, then goes to the sign-in page", async () => {
    nav.path = "/";
    const assign = vi.fn();
    vi.stubGlobal("location", { ...window.location, assign });
    const api = fakeApi([]);
    render(
      <SessionProvider client={api} initial={ME.analyst}>
        <AppHeader />
      </SessionProvider>,
    );
    await userEvent.click(screen.getByRole("button", { name: "Sign out" }));
    expect(api.signOut).toHaveBeenCalled();
    await waitFor(() => expect(assign).toHaveBeenCalledWith("/login"));
    expect(api.me).not.toHaveBeenCalled(); // no stray "who am I?" call after signing out
    vi.unstubAllGlobals();
  });

  it("shows no navigation on the sign-in page", () => {
    nav.path = "/login";
    render(
      <SessionProvider client={fakeApi([])} initial={ME.supervisor}>
        <AppHeader />
      </SessionProvider>,
    );
    expect(screen.queryByRole("navigation")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Sign out" })).not.toBeInTheDocument();
  });
});

describe("SignIn", () => {
  it("offers one demo button per role and lands each role on its home page", async () => {
    nav.search = "";
    const api = fakeApi([], { demo: vi.fn(async (role: string) => ({ user: ME[role as keyof typeof ME] })) });
    const go = vi.fn();
    render(<SignIn client={api} go={go} />);
    await userEvent.click(await screen.findByRole("button", { name: "Try as auditor" }));
    expect(api.demo).toHaveBeenCalledWith("auditor");
    expect(go).toHaveBeenCalledWith("/audit");
    expect(screen.getByRole("button", { name: "Try as analyst" })).toBeInTheDocument();
    expect(screen.queryByText(/create an account|sign up|register/i)).not.toBeInTheDocument();
  });

  it("hides the demo buttons when demo mode is off", async () => {
    const api = fakeApi([], { authOptions: vi.fn(async () => ({ demo_mode: false, demo_roles: [] })) });
    render(<SignIn client={api} go={vi.fn()} />);
    await waitFor(() => expect(api.authOptions).toHaveBeenCalled());
    expect(screen.queryByRole("button", { name: /Try as/ })).not.toBeInTheDocument();
  });

  it("signs in with a password and shows the API's refusal as-is", async () => {
    const signIn = vi
      .fn()
      .mockRejectedValueOnce(new ApiError("Wrong username or password.", 401))
      .mockResolvedValueOnce({ user: ME.supervisor });
    nav.search = "next=%2Faudit%3Foutcome%3Dcorrected";
    const go = vi.fn();
    render(<SignIn client={fakeApi([], { signIn })} go={go} />);
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Enter your username and password.");
    await userEvent.type(screen.getByLabelText("Username"), "supervisor");
    await userEvent.type(screen.getByLabelText("Password"), "wrong-password");
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Wrong username or password.");
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    await waitFor(() => expect(go).toHaveBeenCalledWith("/audit?outcome=corrected"));
    expect(signIn).toHaveBeenLastCalledWith("supervisor", "wrong-password");
  });

  it("never follows a next= link off the site", () => {
    expect(landingPage(ME.analyst, "//evil.example/x")).toBe("/");
    expect(landingPage(ME.analyst, "https://evil.example")).toBe("/");
    expect(landingPage(ME.auditor, "/login")).toBe("/audit");
    expect(landingPage(ME.supervisor, "/audit")).toBe("/audit");
  });
});
