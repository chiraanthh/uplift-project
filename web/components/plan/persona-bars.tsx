import type { Meta, ScoredRow } from "@/lib/api";
import { count } from "@/lib/format";

/** One whole per persona: e-mailed part (accent) + not e-mailed part (light), widths on one shared scale. */
export function PersonaBars({ rows, targeted, meta }: { rows: ScoredRow[]; targeted: Set<string>; meta: Meta }) {
  const defs = meta.personas.definitions;
  const stats = defs.map((d) => {
    let total = 0;
    let inPlan = 0;
    for (const r of rows) {
      if (r.persona !== d.name) continue;
      total++;
      if (targeted.has(r.id)) inPlan++;
    }
    return { ...d, total, inPlan };
  });
  const max = Math.max(1, ...stats.map((s) => s.total));
  return (
    <section aria-labelledby="personas-title" data-testid="personas">
      <h2 id="personas-title" className="text-lg font-semibold">Who is in the list</h2>
      <p className="text-[0.95rem] text-muted-foreground">
        Every customer gets one of five labels from the predicted uplift and the chance of visiting without an e-mail.
      </p>
      <div className="mt-3 flex flex-wrap gap-x-5 text-sm">
        <span className="inline-flex items-center gap-2"><span className="h-2.5 w-4 rounded-sm bg-series-uplift" />E-mailed in your plan</span>
        <span className="inline-flex items-center gap-2"><span className="h-2.5 w-4 rounded-sm bg-[#cfd6d3]" />Not e-mailed</span>
      </div>
      <ul className="mt-4 space-y-4">
        {stats.map((s) => (
          <li key={s.name} className="grid gap-x-5 gap-y-1 md:grid-cols-[19rem_minmax(0,1fr)]">
            <div>
              <p className="font-semibold">
                {s.name}
                <span className="ml-2 text-sm font-normal text-muted-foreground">{s.action === "target" ? "worth e-mailing" : "usually skip"}</span>
              </p>
              <p className="text-sm text-muted-foreground" title={s.rule}>{s.meaning}</p>
            </div>
            <div className="flex items-center gap-3">
              <div
                className="flex h-3 flex-1 gap-[2px]"
                role="img"
                aria-label={`${s.name}: ${count(s.total)} customers, ${count(s.inPlan)} e-mailed`}
              >
                <div style={{ width: `${(s.total / max) * 100}%` }} className="flex h-full gap-[2px]">
                  {s.inPlan > 0 && <div className="h-full rounded-l-sm bg-series-uplift" style={{ flexGrow: s.inPlan }} />}
                  {s.total - s.inPlan > 0 && (
                    <div className={`h-full bg-[#cfd6d3] ${s.inPlan === 0 ? "rounded-l-sm" : ""} rounded-r-sm`} style={{ flexGrow: s.total - s.inPlan }} />
                  )}
                </div>
              </div>
              <span className="num-col w-36 shrink-0 text-right text-sm">
                {count(s.total)} <span className="text-muted-foreground">({count(s.inPlan)} e-mailed)</span>
              </span>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
