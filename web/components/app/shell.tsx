"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { RotateCw, TriangleAlert } from "lucide-react";

import { Button } from "@/components/ui/button";
import { API_URL } from "@/lib/api";
import { cn } from "@/lib/utils";
import { useMeta } from "./meta-provider";

const NAV = [
  { href: "/plan", label: "Plan a campaign" },
  { href: "/customer", label: "Check one customer" },
  { href: "/about", label: "How it works" },
];

export function SiteHeader() {
  const path = usePathname();
  return (
    <header className="border-b border-border bg-background">
      <div className="mx-auto flex max-w-[1240px] flex-wrap items-center gap-x-8 gap-y-2 px-6 py-4">
        <Link href="/" className="flex items-baseline gap-2 text-foreground">
          <span className="text-xl font-bold tracking-tight">Uplift planner</span>
          <span className="hidden text-sm text-muted-foreground sm:inline">for e-mail campaigns</span>
        </Link>
        <nav aria-label="Main" className="flex flex-wrap gap-1">
          {NAV.map((n) => (
            <Link
              key={n.href}
              href={n.href}
              aria-current={path === n.href ? "page" : undefined}
              className={cn(
                "rounded-md px-3 py-1.5 text-[0.95rem] text-muted-foreground hover:bg-surface hover:text-foreground",
                path === n.href && "bg-primary-soft font-semibold text-accent-foreground",
              )}
            >
              {n.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}

/** Shown on every page when the planning service does not answer. */
export function ApiBanner() {
  const { status, message, retry } = useMeta();
  if (status !== "down" && status !== "error") return null;
  return (
    <div role="alert" data-testid="api-down" className="border-b border-destructive/30 bg-[#fdf0ef]">
      <div className="mx-auto flex max-w-[1240px] flex-wrap items-center gap-3 px-6 py-3 text-[0.95rem]">
        <TriangleAlert className="size-5 text-destructive" aria-hidden />
        <p className="flex-1 text-foreground">
          {status === "down" ? (
            <>
              <strong>The planning service is not running.</strong> Start it with <code>scripts/dev.sh</code> (it
              should answer at {API_URL}), then retry.
            </>
          ) : (
            <>
              <strong>The planning service answered with an error:</strong> {message}
            </>
          )}
        </p>
        <Button variant="outline" size="lg" onClick={retry}>
          <RotateCw aria-hidden /> Retry
        </Button>
      </div>
    </div>
  );
}

export function SiteFooter() {
  return (
    <footer className="mt-auto border-t border-border bg-surface">
      <div className="mx-auto max-w-[1240px] px-6 py-5 text-sm text-muted-foreground" data-testid="disclaimer">
        Model estimates. ₹ values are assumptions. Trained on Hillstrom (US) e-mail experiment.
      </div>
    </footer>
  );
}
