"use client";

import { Fragment, useMemo, useState } from "react";
import { ChevronDown, ChevronRight, Loader2, TriangleAlert } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { api, customerOf, type Meta, type Reason, type ScoredRow } from "@/lib/api";
import { categoryLabel, count, pct, pp } from "@/lib/format";
import { cn } from "@/lib/utils";

const PAGE = 20;
type SortKey = "rank" | "naive" | "baseline" | "spread";
const SORTS: { key: SortKey; label: string }[] = [
  { key: "rank", label: "Uplift rank (best first)" },
  { key: "naive", label: "Chance of visiting (naive)" },
  { key: "baseline", label: "Visits anyway (baseline)" },
  { key: "spread", label: "Model disagreement (spread)" },
];

export function featureSummary(r: ScoredRow, meta: Meta): string {
  const f = r.features as Record<string, string | number>;
  const zip = meta.features.find((x) => x.name === "zip_code");
  const bought = [f.womens ? "women's" : null, f.mens ? "men's" : null].filter(Boolean).join(" and ") || "no";
  return `Last bought ${f.recency} mo ago, spent $${Number(f.history).toLocaleString("en-IN", { maximumFractionDigits: 0 })}, ` +
    `${bought} items, ${f.newbie ? "new" : "returning"}, ${categoryLabel(zip?.allowed, zip?.allowed_labels, String(f.zip_code)).toLowerCase()}, ${String(f.channel).toLowerCase()}`;
}

/** Out-of-range flag -> readable label from /meta ("mens+womens" = a combination never seen in training). */
export function oorLabel(flag: string, meta: Meta): string {
  if (flag === "mens+womens") return "bought neither men's nor women's items (no such customer in the training data)";
  const f = meta.features.find((x) => x.name === flag);
  const n = (v: number | null | undefined) => (v ?? 0).toLocaleString("en-IN", { maximumFractionDigits: 2 });
  return f ? `${f.label.toLowerCase()} (training range ${n(f.train_min)} to ${n(f.train_max)})` : flag;
}

function Reasons({ value }: { value: Reason[] | "loading" | "error" }) {
  if (value === "loading") {
    return <p className="mt-2 flex items-center gap-2 text-sm text-muted-foreground"><Loader2 className="size-4 animate-spin" aria-hidden />Loading reasons…</p>;
  }
  if (value === "error") return <p className="mt-2 text-sm text-destructive">Could not load the reasons. Is the planning service running?</p>;
  return (
    <ol className="mt-2 list-decimal space-y-0.5 pl-5 text-[0.95rem]" data-testid="row-reasons">
      {value.map((x) => (
        <li key={x.feature}>
          {x.text} <span className="num-col text-muted-foreground">({x.effect_pp > 0 ? "+" : ""}{x.effect_pp.toFixed(2)} pp)</span>
        </li>
      ))}
    </ol>
  );
}

export function RankedTable({ rows, rank, targeted, meta }: {
  rows: ScoredRow[]; rank: Map<string, number>; targeted: Set<string>; meta: Meta;
}) {
  const [sort, setSort] = useState<SortKey>("rank");
  const [persona, setPersona] = useState("all");
  const [inPlan, setInPlan] = useState("all");
  const [page, setPage] = useState(0);
  const [open, setOpen] = useState<Set<string>>(new Set());
  // Reasons arrive with /score only for the best-ranked customers; others are fetched on expand (POST /reasons).
  const [fetched, setFetched] = useState<Record<string, Reason[] | "loading" | "error">>({});

  function ensureReasons(r: ScoredRow) {
    if (r.reasons || fetched[r.id]) return;
    setFetched((f) => ({ ...f, [r.id]: "loading" }));
    api.reasons([customerOf(r)])
      .then((out) => setFetched((f) => ({ ...f, [r.id]: out.reasons[r.id] ?? "error" })))
      .catch(() => setFetched((f) => ({ ...f, [r.id]: "error" })));
  }

  const sorted = useMemo(() => {
    const key: Record<SortKey, (r: ScoredRow) => number> = {
      rank: (r) => rank.get(r.id) ?? 0,
      naive: (r) => -r.naive_score,
      baseline: (r) => -r.baseline,
      spread: (r) => -r.uplift_std,
    };
    const k = key[sort];
    return [...rows].sort((a, b) => k(a) - k(b));
  }, [rows, rank, sort]);

  const filtered = useMemo(
    () => sorted.filter((r) => (persona === "all" || r.persona === persona) &&
      (inPlan === "all" || (inPlan === "in") === targeted.has(r.id))),
    [sorted, persona, inPlan, targeted],
  );
  const pages = Math.max(1, Math.ceil(filtered.length / PAGE));
  const p = Math.min(page, pages - 1);
  const shown = filtered.slice(p * PAGE, p * PAGE + PAGE);

  function toggle(r: ScoredRow) {
    const next = new Set(open);
    if (next.has(r.id)) next.delete(r.id);
    else {
      next.add(r.id);
      ensureReasons(r);
    }
    setOpen(next);
  }

  return (
    <section aria-labelledby="table-title" data-testid="ranked-table">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 id="table-title" className="text-lg font-semibold">Ranked customers</h2>
          <p className="text-[0.95rem] text-muted-foreground">Open a row to see the three reasons behind its score.</p>
        </div>
        <div className="flex flex-wrap gap-3">
          <label className="grid gap-1 text-sm text-muted-foreground">
            Sort by
            <Select value={sort} onValueChange={(v) => { setSort(v as SortKey); setPage(0); }}>
              <SelectTrigger className="h-9 w-56" aria-label="Sort by"><SelectValue /></SelectTrigger>
              <SelectContent>{SORTS.map((s) => <SelectItem key={s.key} value={s.key}>{s.label}</SelectItem>)}</SelectContent>
            </Select>
          </label>
          <label className="grid gap-1 text-sm text-muted-foreground">
            Persona
            <Select value={persona} onValueChange={(v) => { setPersona(v); setPage(0); }}>
              <SelectTrigger className="h-9 w-52" aria-label="Filter by persona" data-testid="filter-persona"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="all">All personas</SelectItem>
                {meta.personas.definitions.map((d) => <SelectItem key={d.name} value={d.name}>{d.name}</SelectItem>)}
              </SelectContent>
            </Select>
          </label>
          <label className="grid gap-1 text-sm text-muted-foreground">
            In plan
            <Select value={inPlan} onValueChange={(v) => { setInPlan(v); setPage(0); }}>
              <SelectTrigger className="h-9 w-40" aria-label="Filter by plan" data-testid="filter-plan"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="all">Everyone</SelectItem>
                <SelectItem value="in">E-mailed</SelectItem>
                <SelectItem value="out">Not e-mailed</SelectItem>
              </SelectContent>
            </Select>
          </label>
        </div>
      </div>

      <div className="mt-4 overflow-x-auto">
        <table className="w-full min-w-[760px] text-left text-[0.95rem]">
          <thead className="text-sm text-muted-foreground">
            <tr className="border-b border-border">
              <th className="w-8 py-2" aria-label="Expand" />
              <th className="py-2 pr-3 font-medium">Rank</th>
              <th className="py-2 pr-3 font-medium">Customer</th>
              <th className="py-2 pr-3 font-medium">Persona</th>
              <th className="py-2 pr-3 text-right font-medium">E-mail effect, calibrated (± spread)</th>
              <th className="py-2 pr-3 text-right font-medium">Visits anyway</th>
              <th className="py-2 pr-3 text-right font-medium">Naive score</th>
              <th className="py-2 font-medium">Plan</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((r) => {
              const isOpen = open.has(r.id);
              const inP = targeted.has(r.id);
              return (
                <Fragment key={r.id}>
                  <tr
                    className={cn("cursor-pointer border-b border-border/60 hover:bg-surface", isOpen && "bg-surface")}
                    onClick={() => toggle(r)}
                    data-testid="table-row"
                  >
                    <td className="py-2">
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        aria-label={`${isOpen ? "Hide" : "Show"} reasons for ${r.id}`}
                        onClick={(e) => { e.stopPropagation(); toggle(r); }}
                        className="rounded p-0.5 text-muted-foreground hover:text-foreground"
                      >
                        {isOpen ? <ChevronDown className="size-4" /> : <ChevronRight className="size-4" />}
                      </button>
                    </td>
                    <td className="num-col py-2 pr-3">{count(rank.get(r.id) ?? 0)}</td>
                    <td className="py-2 pr-3 font-medium">
                      {r.id}
                      {r.out_of_range.length > 0 && (
                        <TriangleAlert className="ml-1 inline size-3.5 text-warning-ink" aria-label="outside the training range" />
                      )}
                    </td>
                    <td className="py-2 pr-3">{r.persona}</td>
                    <td className="num-col py-2 pr-3 text-right">
                      {pp(r.uplift_calibrated)} <span className="text-muted-foreground">± {(r.uplift_std * 100).toFixed(2)}</span>
                    </td>
                    <td className="num-col py-2 pr-3 text-right">{pct(r.baseline)}</td>
                    <td className="num-col py-2 pr-3 text-right">{pct(r.naive_score)}</td>
                    <td className="py-2">
                      {inP ? <span className="rounded bg-primary-soft px-2 py-0.5 text-sm font-medium text-accent-foreground">E-mail</span>
                        : <span className="text-sm text-muted-foreground">Skip</span>}
                    </td>
                  </tr>
                  {isOpen && (
                    <tr className="border-b border-border/60 bg-surface" data-testid="row-detail">
                      <td />
                      <td colSpan={7} className="pb-4 pr-3 pt-1">
                        <p className="text-sm text-muted-foreground">{featureSummary(r, meta)}</p>
                        <p className="mt-2 text-[0.95rem]">
                          E-mail effect <strong>{pp(r.uplift_calibrated)}</strong> on the chance of a visit (calibrated; the
                          models&apos; raw average is {pp(r.uplift_raw)}, spread ± {(r.uplift_std * 100).toFixed(2)} pp across the{" "}
                          {meta.model.n_seeds} models). Visits anyway: {pct(r.baseline)}.
                        </p>
                        <Reasons value={r.reasons ?? fetched[r.id] ?? "loading"} />
                        {r.out_of_range.length > 0 && (
                          <p className="mt-2 text-sm text-warning-ink">
                            Outside the training data: {r.out_of_range.map((f) => oorLabel(f, meta)).join("; ")}. Treat this score with care.
                          </p>
                        )}
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
            {shown.length === 0 && (
              <tr><td colSpan={8} className="py-6 text-center text-muted-foreground">No customers match these filters.</td></tr>
            )}
          </tbody>
        </table>
      </div>
      <div className="mt-3 flex items-center justify-between text-sm text-muted-foreground">
        <span>{count(filtered.length)} customers{filtered.length !== rows.length ? ` (of ${count(rows.length)})` : ""}</span>
        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" disabled={p === 0} onClick={() => setPage(p - 1)}>Previous</Button>
          <span className="num-col">Page {p + 1} of {count(pages)}</span>
          <Button variant="outline" size="sm" disabled={p >= pages - 1} onClick={() => setPage(p + 1)}>Next</Button>
        </div>
      </div>
    </section>
  );
}
