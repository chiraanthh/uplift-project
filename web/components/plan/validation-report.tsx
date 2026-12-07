"use client";

import { CircleAlert, CircleCheck, Download, Info } from "lucide-react";

import { Button } from "@/components/ui/button";
import type { Validation } from "@/lib/api";
import { count } from "@/lib/format";
import { download, toCsv } from "@/lib/csv";

const SHOWN = 8;

export function ValidationReport({ v, source, templateColumns }: { v: Validation; source: string; templateColumns: string[] }) {
  const clean = v.ok && v.n_invalid === 0 && v.warnings.length === 0;
  return (
    <section aria-labelledby="validation" data-testid="validation" className="rounded-lg border border-border p-5">
      <h2 id="validation" className="flex items-center gap-2 text-lg font-semibold">
        {v.ok ? <CircleCheck className="size-5 text-primary" aria-hidden /> : <CircleAlert className="size-5 text-destructive" aria-hidden />}
        {v.ok
          ? `Scored ${count(v.n_scored)} of ${count(v.n_input)} customers from ${source}`
          : `Nothing could be scored from ${source}`}
      </h2>
      {clean && <p className="mt-1 text-[0.95rem] text-muted-foreground">Every row passed the checks.</p>}

      {v.file_errors.map((e) => (
        <p key={e} className="mt-3 rounded-md bg-[#fdf0ef] px-3 py-2 text-[0.95rem] text-destructive" role="alert">
          {e}
        </p>
      ))}

      {v.warnings.length > 0 && (
        <ul className="mt-3 space-y-1 text-[0.95rem]">
          {v.warnings.map((w) => (
            <li key={w.code} className="flex gap-2 rounded-md bg-warning-bg px-3 py-2 text-warning-ink">
              <Info className="mt-0.5 size-4 shrink-0" aria-hidden />
              {w.message}
            </li>
          ))}
        </ul>
      )}

      {v.n_errors_total > 0 && (
        <div className="mt-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-[0.95rem]">
              <strong>{count(v.bad_rows.length)} rows were rejected</strong> ({count(v.n_errors_total)} problems). Fix them and
              upload again; the other rows are already scored.
            </p>
            <Button
              variant="outline"
              size="lg"
              data-testid="download-bad-rows"
              onClick={() =>
                download(
                  "rejected_rows.csv",
                  toCsv(
                    ["row", ...templateColumns, "problems"],
                    v.bad_rows.map((b) => [b.row, ...templateColumns.map((c) => b.values[c] ?? ""), b.errors.join("; ")]),
                  ),
                )
              }
            >
              <Download aria-hidden /> Download rejected rows
            </Button>
          </div>
          <table className="mt-3 w-full text-left text-[0.92rem]">
            <thead className="text-muted-foreground">
              <tr className="border-b border-border">
                <th className="py-1.5 pr-3 font-medium">Row</th>
                <th className="py-1.5 pr-3 font-medium">Customer</th>
                <th className="py-1.5 pr-3 font-medium">Column</th>
                <th className="py-1.5 font-medium">Problem</th>
              </tr>
            </thead>
            <tbody>
              {v.errors.slice(0, SHOWN).map((e, i) => (
                <tr key={i} className="border-b border-border/60 align-top">
                  <td className="num-col py-1.5 pr-3">{e.row}</td>
                  <td className="py-1.5 pr-3">{e.id}</td>
                  <td className="py-1.5 pr-3">{e.column ?? "whole row"}</td>
                  <td className="py-1.5">{e.message}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {v.n_errors_total > SHOWN && (
            <p className="mt-2 text-sm text-muted-foreground">
              Showing {SHOWN} of {count(v.n_errors_total)} problems. The download has every rejected row.
            </p>
          )}
        </div>
      )}
    </section>
  );
}
