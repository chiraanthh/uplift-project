"use client";

import { useEffect, useState } from "react";

import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { count, inrPrice } from "@/lib/format";

export type BudgetState = { mode: "pct" | "count"; pct: number; count: number };

/** Number field that lets the user type freely and only commits valid numbers. */
function NumberField({
  id, value, onCommit, min, max, step, prefix, testId,
}: {
  id: string; value: number; onCommit: (v: number) => void; min: number; max?: number; step: number;
  prefix?: string; testId?: string;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  return (
    <div className="relative">
      {prefix && <span className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground">{prefix}</span>}
      <Input
        id={id}
        data-testid={testId}
        inputMode="decimal"
        value={text}
        className={`h-10 text-base ${prefix ? "pl-7" : ""}`}
        onChange={(e) => {
          setText(e.target.value);
          const v = Number(e.target.value);
          if (e.target.value.trim() !== "" && Number.isFinite(v) && v >= min && (max === undefined || v <= max)) onCommit(v);
        }}
        onBlur={() => setText(String(value))}
        step={step}
      />
    </div>
  );
}

type Props = {
  n: number;
  budget: BudgetState;
  setBudget: (b: BudgetState) => void;
  contacts: number;
  cost: number;
  setCost: (v: number) => void;
  costRange: [number, number];
  value: number;
  setValue: (v: number) => void;
  valueMax: number;
  valueNote: string;
};

export function Controls({ n, budget, setBudget, contacts, cost, setCost, costRange, value, setValue, valueMax, valueNote }: Props) {
  const pctShown = budget.mode === "pct" ? budget.pct : (contacts / n) * 100;
  return (
    <div className="space-y-7">
      <fieldset className="space-y-3">
        <legend className="text-[0.95rem] font-semibold">Budget</legend>
        <div className="flex items-baseline justify-between">
          <span className="text-3xl font-semibold" data-testid="budget-pct">
            {pctShown.toFixed(pctShown % 1 ? 1 : 0)}%
          </span>
          <span className="text-muted-foreground">{count(contacts)} of {count(n)} customers</span>
        </div>
        <Slider
          aria-label="Budget, % of customers to e-mail"
          data-testid="budget-slider"
          min={1}
          max={100}
          step={1}
          value={[Math.round(pctShown)]}
          onValueChange={([v]) => setBudget({ ...budget, mode: "pct", pct: v })}
        />
        <div className="grid grid-cols-[auto_1fr] items-center gap-3">
          <Label htmlFor="budget-count" className="text-[0.95rem] text-muted-foreground">
            Or exactly
          </Label>
          <NumberField
            id="budget-count"
            testId="budget-count"
            value={contacts}
            min={1}
            max={n}
            step={1}
            onCommit={(v) => setBudget({ ...budget, mode: "count", count: Math.round(v) })}
          />
        </div>
      </fieldset>

      <fieldset className="space-y-3">
        <legend className="text-[0.95rem] font-semibold">All-in cost per contact</legend>
        <div className="grid grid-cols-[1fr_7rem] items-center gap-3">
          <Slider
            aria-label="All-in cost per contact in rupees"
            data-testid="cost-slider"
            min={costRange[0]}
            max={costRange[1]}
            step={0.5}
            value={[Math.min(Math.max(cost, costRange[0]), costRange[1])]}
            onValueChange={([v]) => setCost(v)}
          />
          <NumberField id="cost" testId="cost-input" value={cost} min={0} step={0.5} prefix="₹" onCommit={setCost} />
        </div>
        <p className="text-sm text-muted-foreground">Plain e-mail costs very little to send. Higher values are a what-if for real extra cost per customer; the experiment tested e-mail only.</p>
      </fieldset>

      <fieldset className="space-y-3">
        <legend className="text-[0.95rem] font-semibold">Value of one extra visit</legend>
        <div className="grid grid-cols-[1fr_7rem] items-center gap-3">
          <Slider
            aria-label="Value of one extra visit in rupees"
            data-testid="value-slider"
            min={0}
            max={valueMax}
            step={1}
            value={[Math.min(value, valueMax)]}
            onValueChange={([v]) => setValue(v)}
          />
          <NumberField id="value" testId="value-input" value={Math.round(value * 100) / 100} min={0} step={1} prefix="₹" onCommit={setValue} />
        </div>
        <p className="text-sm text-muted-foreground">{valueNote}</p>
      </fieldset>
      <p className="text-sm text-muted-foreground">Current assumptions: {inrPrice(cost)} per contact, {inrPrice(value)} per visit.</p>
    </div>
  );
}
