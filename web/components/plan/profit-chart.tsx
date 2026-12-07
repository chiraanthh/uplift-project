"use client";

import {
  CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

import type { PlanOut } from "@/lib/api";
import { count, inr } from "@/lib/format";

const compact = new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", notation: "compact", maximumFractionDigits: 1 });
const C = { uplift: "var(--series-uplift)", ref: "var(--series-reference)", grid: "var(--grid)", ink: "var(--foreground)" };

function Key({ color, label, kind = "line" }: { color: string; label: string; kind?: "line" | "dot" | "rule" }) {
  return (
    <span className="inline-flex items-center gap-2">
      {kind === "dot" ? (
        <span className="size-2.5 rounded-full" style={{ background: color, boxShadow: "0 0 0 2px #fff" }} />
      ) : (
        <span className="h-0.5 w-5" style={{ background: color, height: kind === "rule" ? 1 : 2 }} />
      )}
      {label}
    </span>
  );
}

type TipProps = { active?: boolean; payload?: { payload: PlanOut["curve"][number] }[] };

function Tip({ active, payload }: TipProps) {
  if (!active || !payload?.length) return null;
  const p = payload[0].payload;
  return (
    <div className="rounded-md border border-border bg-background px-3 py-2 text-sm shadow-sm">
      <p className="font-semibold">
        {p.budget_pct}% budget ({count(p.contacts)} e-mails)
      </p>
      <p>Expected profit: {inr(p.profit_inr)}</p>
    </div>
  );
}

export function ProfitChart({ plan }: { plan: PlanOut }) {
  const current = plan.budget_pct_effective;
  return (
    <figure aria-labelledby="chart-title" data-testid="profit-chart">
      <figcaption>
        <h2 id="chart-title" className="text-lg font-semibold">Expected profit at every budget (model estimate)</h2>
        <p className="text-[0.95rem] text-muted-foreground">
          Customers ranked by the model, best first; extra visits use calibrated uplift. The naive ranking appears only in the
          measured results above.
        </p>
        <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-sm text-foreground">
          <Key color={C.uplift} label="Ranked by uplift (this planner)" />
          <Key color={C.ref} label="E-mail everyone" kind="rule" />
          <Key color={C.uplift} label="Best budget" kind="dot" />
          <Key color={C.ink} label="Your budget" kind="rule" />
        </div>
      </figcaption>
      <div className="mt-2 h-[340px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={plan.curve} margin={{ top: 22, right: 24, bottom: 8, left: 8 }}>
            <CartesianGrid vertical={false} stroke={C.grid} />
            <XAxis
              dataKey="budget_pct" type="number" domain={[1, 100]} ticks={[1, 20, 40, 60, 80, 100]}
              tickFormatter={(v) => `${v}%`} tick={{ fill: "var(--muted-foreground)", fontSize: 13 }}
              axisLine={{ stroke: C.grid }} tickLine={false}
              label={{ value: "Budget: % of customers e-mailed, best first", position: "insideBottom", offset: -4, fill: "var(--muted-foreground)", fontSize: 13 }}
              height={44}
            />
            <YAxis
              tickFormatter={(v) => compact.format(v)} width={72} tick={{ fill: "var(--muted-foreground)", fontSize: 13 }}
              axisLine={false} tickLine={false}
            />
            <ReferenceLine y={0} stroke="var(--muted-foreground)" strokeWidth={1} />
            <ReferenceLine
              y={plan.send_to_all.profit_inr} stroke={C.ref} strokeWidth={1.5}
              label={{ value: "E-mail everyone", position: "insideBottomLeft", fill: "var(--muted-foreground)", fontSize: 12 }}
            />
            <ReferenceLine
              x={current} stroke={C.ink} strokeWidth={1}
              label={{ value: "Your budget", position: "top", fill: C.ink, fontSize: 12 }}
            />
            <Tooltip content={<Tip />} cursor={{ stroke: "var(--muted-foreground)", strokeWidth: 1 }} />
            <Line type="linear" dataKey="profit_inr" stroke={C.uplift} strokeWidth={2} dot={false} isAnimationActive={false} name="Expected profit" />
            <ReferenceDot
              x={plan.best.budget_pct} y={plan.best.profit_inr} r={5} fill={C.uplift} stroke="#fff" strokeWidth={2}
              label={{ value: `Best ${plan.best.budget_pct}%`, position: "top", fill: C.ink, fontSize: 12 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <details className="mt-2 text-sm">
        <summary className="cursor-pointer text-muted-foreground">Show the chart as a table</summary>
        <table className="mt-2 w-full max-w-xl text-left">
          <thead className="text-muted-foreground">
            <tr className="border-b border-border">
              <th className="py-1 pr-3 font-medium">Budget</th>
              <th className="py-1 pr-3 font-medium">E-mails</th>
              <th className="py-1 pr-3 text-right font-medium">Extra visits</th>
              <th className="py-1 text-right font-medium">Expected profit</th>
            </tr>
          </thead>
          <tbody className="num-col">
            {plan.curve.filter((p) => p.budget_pct % 10 === 0 || p.budget_pct === 1).map((p) => (
              <tr key={p.budget_pct} className="border-b border-border/60">
                <td className="py-1 pr-3">{p.budget_pct}%</td>
                <td className="py-1 pr-3">{count(p.contacts)}</td>
                <td className="py-1 pr-3 text-right">{p.extra_visits.toFixed(1)}</td>
                <td className="py-1 text-right">{inr(p.profit_inr)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-1 text-muted-foreground">E-mail everyone: {inr(plan.send_to_all.profit_inr)}.</p>
      </details>
    </figure>
  );
}
