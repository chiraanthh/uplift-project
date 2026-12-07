"use client";

import { Suspense, useCallback, useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Download, FlaskConical, RotateCcw } from "lucide-react";

import { useMeta } from "@/components/app/meta-provider";
import { Controls, type BudgetState } from "@/components/plan/controls";
import { GapNote, Kpis, MeasuredCard } from "@/components/plan/kpis";
import { PersonaBars } from "@/components/plan/persona-bars";
import { ProfitChart } from "@/components/plan/profit-chart";
import { RankedTable } from "@/components/plan/ranked-table";
import { UploadPanel } from "@/components/plan/upload-panel";
import { ValidationReport } from "@/components/plan/validation-report";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { toRows, type ScoreOut } from "@/lib/api";
import { download, toCsv } from "@/lib/csv";
import { count, inr, inrPrice, visits } from "@/lib/format";
import { planFromPrepared, preparePlan, targetedSet } from "@/lib/plan";

function PlanSkeleton() {
  return (
    <div className="space-y-4" aria-busy="true" aria-label="Loading">
      <Skeleton className="h-10 w-2/3" />
      <div className="grid gap-3 sm:grid-cols-6">
        {Array.from({ length: 5 }, (_, i) => <Skeleton key={i} className={`h-28 ${i < 3 ? "sm:col-span-2" : "sm:col-span-3"}`} />)}
      </div>
      <Skeleton className="h-[340px]" />
    </div>
  );
}

function PlanPage() {
  const { meta, status, reportDown } = useMeta();
  const params = useSearchParams();
  const [scored, setScored] = useState<ScoreOut | null>(null);
  const [source, setSource] = useState("");
  const [isSample, setIsSample] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [budget, setBudget] = useState<BudgetState | null>(null);
  const [cost, setCost] = useState<number | null>(null);
  const [value, setValue] = useState<number | null>(null);
  const autoSample = useRef(false);

  useEffect(() => {
    if (!meta) return;
    setBudget((b) => b ?? { mode: "pct", pct: meta.defaults.budget_pct, count: 1 });
    setCost((c) => c ?? meta.defaults.cost_per_email_inr);
    setValue((v) => v ?? meta.defaults.value_per_visit_inr);
  }, [meta]);

  const onScored = useCallback((out: ScoreOut, src: string, sample: boolean) => {
    setScored(out);
    setSource(src);
    setIsSample(sample);
  }, []);

  // "Try with sample data" from the landing page: /plan?sample=1
  const sampleBtn = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (meta && params.get("sample") && !autoSample.current && !scored) {
      autoSample.current = true;
      sampleBtn.current?.querySelector<HTMLButtonElement>("[data-testid=load-sample]")?.click();
    }
  }, [meta, params, scored]);

  const rows = useMemo(() => (scored ? toRows(scored) : []), [scored]);
  const prepared = useMemo(() => (rows.length ? preparePlan(rows) : null), [rows]);
  const rank = useMemo(() => {
    const m = new Map<string, number>();
    prepared?.order.forEach((i, pos) => m.set(prepared.ids[i], pos + 1));
    return m;
  }, [prepared]);

  const plan = useMemo(() => {
    if (!prepared || !budget || cost === null || value === null) return null;
    const b = budget.mode === "pct" ? { pct: budget.pct } : { count: budget.count };
    return planFromPrepared(prepared, b, cost, value, meta?.measured_table ?? null);
  }, [prepared, budget, cost, value, meta]);

  const targeted = useMemo(() => (prepared && plan ? targetedSet(prepared, plan.contacts) : new Set<string>()), [prepared, plan]);
  const deferredTargeted = useDeferredValue(targeted);

  function downloadTargets() {
    if (!plan || !meta) return;
    const byId = new Map(rows.map((r) => [r.id, r]));
    const action = Object.fromEntries(meta.personas.definitions.map((d) => [d.name, d.action]));
    const header = ["rank", "id", "persona", "action", "uplift_calibrated_pp", "uplift_raw_pp", "spread_pp",
      "visits_anyway_pct", "naive_score_pct", "reason_1", "reason_2", "reason_3", "out_of_range",
      ...meta.features.map((f) => f.name)];
    const body = plan.targeted_ids.map((id, i) => {
      const r = byId.get(id)!;
      // Reasons ship only for the best-ranked customers (/score reasons_limit); the rest are left blank here.
      const reasons = (r.reasons ?? []).map((x) => x.text);
      return [i + 1, r.id, r.persona, action[r.persona] ?? "", (r.uplift_calibrated * 100).toFixed(3),
        (r.uplift_raw * 100).toFixed(3), (r.uplift_std * 100).toFixed(3), (r.baseline * 100).toFixed(2),
        (r.naive_score * 100).toFixed(2), reasons[0] ?? "", reasons[1] ?? "", reasons[2] ?? "", r.out_of_range.join(" "),
        ...meta.features.map((f) => r.features[f.name])];
    });
    download(`email_list_${plan.contacts}_customers.csv`, toCsv(header, body));
  }

  const ready = meta && budget && cost !== null && value !== null;

  return (
    <div className="mx-auto max-w-[1240px] px-6 py-10">
      <h1 className="text-3xl font-bold">Plan a campaign</h1>
      <p className="mt-1 max-w-[70ch] text-muted-foreground">
        Upload customers, set the budget and costs, and download who to e-mail. Numbers update as you move the sliders.
      </p>

      {status === "loading" && <div className="mt-8"><PlanSkeleton /></div>}
      {(status === "down" || status === "error") && (
        <p className="mt-10 max-w-[60ch] text-muted-foreground" data-testid="down-empty">
          Nothing to show until the planning service answers. Your settings are not lost: once it is running, press Retry
          in the banner above.
        </p>
      )}

      {meta && !scored && (
        <div className="mt-8" ref={sampleBtn}>
          <UploadPanel meta={meta} busy={busy} setBusy={setBusy} onScored={onScored} onDown={reportDown} />
          {!busy && (
            <p className="mt-8 text-center text-muted-foreground" data-testid="empty-state">
              No customers loaded yet. Upload a CSV, or try the sample to see how a plan looks.
            </p>
          )}
        </div>
      )}

      {scored && meta && isSample && (
        <p className="mt-6 flex items-center gap-2 rounded-md bg-warning-bg px-4 py-2.5 text-[0.95rem] text-warning-ink" data-testid="sample-label">
          <FlaskConical className="size-4 shrink-0" aria-hidden />
          {meta.sample_label}
        </p>
      )}

      {scored && meta && (
        <div className="mt-6">
          <ValidationReport v={scored.validation} source={source} templateColumns={meta.template_columns} />
          <div className="mt-3 flex justify-end">
            <Button variant="ghost" onClick={() => { setScored(null); setSource(""); }} data-testid="start-over">
              <RotateCcw aria-hidden /> Load a different file
            </Button>
          </div>
        </div>
      )}

      {scored && !scored.validation.ok && meta && (
        <div className="mt-6">
          <UploadPanel meta={meta} busy={busy} setBusy={setBusy} onScored={onScored} onDown={reportDown} compact />
        </div>
      )}

      {ready && plan && prepared && (
        <div className="mt-8 grid gap-10 lg:grid-cols-[300px_minmax(0,1fr)]">
          <aside className="lg:sticky lg:top-6 lg:self-start" aria-label="Plan settings">
            <Controls
              n={prepared.n}
              budget={budget}
              setBudget={setBudget}
              contacts={plan.contacts}
              cost={cost}
              setCost={setCost}
              costRange={[meta.defaults.cost_min_inr, meta.defaults.cost_max_inr]}
              value={value}
              setValue={setValue}
              valueMax={Math.ceil((meta.defaults.value_per_visit_inr * 3) / 100) * 100}
              valueNote={`Default ${inr(meta.defaults.value_per_visit_inr)}: average spend per visit ($${meta.defaults.value_per_visit_usd.toFixed(2)}) × ₹${meta.defaults.fx_inr_per_usd} per $.`}
            />
            <Button
              variant="outline"
              className="mt-6 h-10 w-full"
              onClick={() => setBudget({ mode: "pct", pct: plan.best.budget_pct, count: plan.best.contacts })}
              disabled={!plan.best.profitable}
              data-testid="use-best"
            >
              Use the best budget ({plan.best.budget_pct}%)
            </Button>
          </aside>

          <div className="min-w-0 space-y-10">
            <section aria-labelledby="summary" className="space-y-5">
              <h2 id="summary" className="text-[1.6rem] font-semibold leading-snug" data-testid="plan-summary">
                E-mail {count(plan.contacts)} of {count(plan.n_customers)} customers for an expected{" "}
                {visits(plan.uplift.extra_visits)} extra visits and {inr(plan.uplift.profit_inr)} profit.
              </h2>
              <Kpis plan={plan} />
              <p className="text-[0.95rem]" data-testid="best-note">
                {plan.best.profitable ? (
                  <>Best budget at these assumptions: <strong>{plan.best.budget_pct}%</strong> ({count(plan.best.contacts)} customers) for {inr(plan.best.profit_inr)}.</>
                ) : (
                  <>No budget makes money at these assumptions: a contact costs more than the visits it is expected to bring.</>
                )}
              </p>
              <GapNote plan={plan} />
              <div className="flex flex-wrap items-center gap-3">
                <Button onClick={downloadTargets} className="h-11 px-5 text-base" data-testid="download-targets">
                  <Download aria-hidden /> Download e-mail list ({count(plan.contacts)} customers)
                </Button>
                <span className="text-sm text-muted-foreground">
                  CSV with rank, persona, calibrated and raw score, spread; reasons for the top {count(meta.model.reasons_top)}.
                </span>
              </div>
            </section>

            <MeasuredCard plan={plan} meta={meta} cost={cost} value={value} />
            <ProfitChart plan={plan} />
            <PersonaBars rows={rows} targeted={deferredTargeted} meta={meta} />
            <RankedTable rows={rows} rank={rank} targeted={deferredTargeted} meta={meta} />
          </div>
        </div>
      )}
    </div>
  );
}

export default function Page() {
  return (
    <Suspense fallback={<div className="mx-auto max-w-[1240px] px-6 py-10"><PlanSkeleton /></div>}>
      <PlanPage />
    </Suspense>
  );
}
