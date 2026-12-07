import { ArrowDownRight, ArrowUpRight, FlaskConical, Minus } from "lucide-react";

import type { Meta, PlanOut } from "@/lib/api";
import { count, inr, inrPrice, inrSigned, visits } from "@/lib/format";

function Delta({ x, more, less }: { x: number; more: string; less: string }) {
  const r = Math.round(x);
  const Icon = r > 0 ? ArrowUpRight : r < 0 ? ArrowDownRight : Minus;
  return (
    <span>
      <Icon className="mr-1 inline size-4 align-[-3px]" aria-hidden />
      {r === 0 ? "Same profit as" : r > 0 ? more : less}
    </span>
  );
}

function Tile({ label, value, sub, testId }: { label: React.ReactNode; value: string; sub: React.ReactNode; testId: string }) {
  return (
    <div className="rounded-lg bg-surface p-4">
      <p className="text-[0.95rem] text-muted-foreground">{label}</p>
      <p className="mt-1 text-[1.9rem] font-semibold leading-tight" data-testid={testId}>{value}</p>
      <div className="mt-1 text-sm text-muted-foreground">{sub}</div>
    </div>
  );
}

const Estimate = () => (
  <span className="mt-0.5 block text-xs font-medium text-muted-foreground">model estimate</span>
);

export function Kpis({ plan }: { plan: PlanOut }) {
  const all = plan.send_to_all;
  return (
    <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
      <Tile testId="kpi-contacts" label={<>Customers to e-mail<span className="mt-0.5 block text-xs">&nbsp;</span></>} value={count(plan.contacts)}
            sub={`${plan.budget_pct_effective.toFixed(1)}% of ${count(plan.n_customers)}`} />
      <Tile testId="kpi-visits" label={<>Expected extra visits<Estimate /></>} value={visits(plan.uplift.extra_visits)}
            sub="calibrated to held-out results" />
      <Tile testId="kpi-profit" label={<>Expected profit<Estimate /></>} value={inr(plan.uplift.profit_inr)}
            sub="value of extra visits minus e-mail cost" />
      <Tile testId="kpi-vs-all" label={<>Compared with e-mailing everyone<Estimate /></>}
            value={inrSigned(plan.vs_send_to_all_inr)}
            sub={<><Delta x={plan.vs_send_to_all_inr} more="More profit than" less="Less profit than" /> all {count(all.contacts)} ({inr(all.profit_inr)})</>} />
    </div>
  );
}

const LABEL = { send_to_all: "E-mail everyone", naive: "Naive plan (rank by chance of visiting)", uplift: "Best uplift plan" } as const;

/** What the held-out experiment measured at this cost and value (no model valuation). */
export function MeasuredCard({ plan, meta, cost, value }: { plan: PlanOut; meta: Meta; cost: number; value: number }) {
  const m = plan.measured;
  const t = meta.measured_table;
  const v = meta.verdicts.find((x) => x.outcome === "visit" && x.model === "slearner");
  return (
    <section aria-labelledby="measured-title" className="rounded-lg border-2 border-primary/30 p-5" data-testid="measured-card">
      <h2 id="measured-title" className="flex items-center gap-2 text-lg font-semibold">
        <FlaskConical className="size-5 text-primary" aria-hidden />
        Measured on the held-out experiment
      </h2>
      <p className="mt-1 text-[0.95rem] text-muted-foreground">
        Real visits of test customers the models never saw, averaged over {t.n_seeds} splits. Each plan&apos;s budget was chosen on
        separate validation customers. Not a model estimate.
      </p>
      {!m || !m.in_range ? (
        <p className="mt-3 text-[0.95rem]" data-testid="measured-out">
          {value <= 0
            ? "With a visit worth ₹0 nothing can be measured."
            : `No measured result at this cost and value: it corresponds to ${inrPrice(Math.round((m?.equivalent_cost_inr ?? 0) * 100) / 100)} per contact at the experiment's ${inr(t.value_per_visit_inr)} a visit, outside the tested ${inrPrice(t.costs[0])} to ${inrPrice(t.costs[t.costs.length - 1])}.`}
        </p>
      ) : (
        <>
          <table className="mt-3 w-full max-w-2xl text-left text-[0.95rem]">
            <thead className="text-sm text-muted-foreground">
              <tr className="border-b border-border">
                <th className="py-1.5 pr-3 font-medium">Plan</th>
                <th className="py-1.5 pr-3 text-right font-medium">Budget chosen</th>
                <th className="py-1.5 text-right font-medium">Profit per 1,000 customers</th>
              </tr>
            </thead>
            <tbody className="num-col">
              {(["send_to_all", "naive", "uplift"] as const).map((k) => (
                <tr key={k} className={`border-b border-border/60 ${m.best === k ? "font-semibold" : ""}`} data-testid={`measured-${k}`}>
                  <td className="py-1.5 pr-3">{LABEL[k]}{m.best === k ? " (best)" : ""}</td>
                  <td className="py-1.5 pr-3 text-right">
                    {k === "send_to_all" ? "100%" : `${(k === "naive" ? m.naive_budget_pct : m.uplift_budget_pct)?.toFixed(0)}% (median)`}
                  </td>
                  <td className="py-1.5 text-right">{inr(m[`${k}_per_1000`] ?? 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-sm text-muted-foreground">
            At {inrPrice(cost)} per contact and {inr(value)} a visit (the same ratio as {inrPrice(Math.round((m.equivalent_cost_inr ?? 0) * 100) / 100)} at
            the experiment&apos;s {inr(t.value_per_visit_inr)}). The best uplift plan beat both others in {m.uplift_ahead_splits} of {m.n_seeds} splits.
            {v && <> Ranking quality: the S-learner beat naive in {v.wins} of {v.n_seeds} splits (Qini, Holm-adjusted p = {v.p_holm?.toFixed(4)}).</>}
          </p>
        </>
      )}
    </section>
  );
}

/** Explains, with numbers, when the model's best budget and the measured best plan disagree. */
export function GapNote({ plan }: { plan: PlanOut }) {
  const m = plan.measured;
  if (!m || !m.in_range) return null;
  const measuredBudget = m.best === "send_to_all" ? 100 : m.best === "naive" ? m.naive_budget_pct ?? 100 : m.uplift_budget_pct ?? 100;
  const modelBudget = plan.best.profitable ? plan.best.budget_pct : 0;
  const gap = modelBudget - measuredBudget;
  if (Math.abs(gap) <= 10) {
    return (
      <p className="text-[0.95rem]" data-testid="gap-note">
        The model&apos;s best budget ({modelBudget}%) agrees with the measured best plan ({measuredBudget.toFixed(0)}%) within 10 points.
      </p>
    );
  }
  return (
    <p className="rounded-md bg-warning-bg px-4 py-3 text-[0.95rem] text-warning-ink" data-testid="gap-note">
      The model&apos;s best budget is {modelBudget}%, but in the held-out experiment the best plan at this cost was{" "}
      {m.best === "send_to_all" ? "e-mailing everyone (100%)" : `the ${m.best === "naive" ? "naive" : "uplift"} plan at a median ${measuredBudget.toFixed(0)}%`}:{" "}
      {Math.abs(gap).toFixed(0)} points {gap < 0 ? "more" : "fewer"} customers. Your customers differ from the experiment&apos;s and the calibrated
      estimates carry noise, so use the measured result for the overall strategy.
    </p>
  );
}
