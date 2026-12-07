"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Loader2, TriangleAlert } from "lucide-react";

import { useMeta } from "@/components/app/meta-provider";
import { oorLabel } from "@/components/plan/ranked-table";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { api, ApiError, toRows, type FeatureSpec, type Meta, type ScoredRow, type Validation } from "@/lib/api";
import { pct, pp } from "@/lib/format";

type Form = Record<string, string>;
const DEBOUNCE_MS = 300;

/** Horizontal scale over the reference distribution (p1..p99 of the 30-model mean), with spread band. */
function UpliftGauge({ row, meta }: { row: ScoredRow; meta: Meta }) {
  const q = meta.model.uplift_pp_percentiles;
  const u = row.uplift_calibrated * 100;
  const s = row.uplift_std * 100;
  const thr = meta.personas.thresholds.uplift_median_nonneg * 100;
  const lo = Math.min(q.p1, u - s, 0);
  const hi = Math.max(q.p99, u + s, thr);
  const pad = (hi - lo) * 0.04;
  const x = (v: number) => ((v - lo + pad) / (hi - lo + 2 * pad)) * 100;
  const clamp = (v: number) => Math.min(100, Math.max(0, v));
  return (
    <figure data-testid="gauge" aria-label={`Predicted e-mail effect ${u.toFixed(2)} pp, spread ${s.toFixed(2)} pp`}>
      <div className="relative mt-8 h-14">
        <div className="absolute inset-x-0 top-5 h-2 rounded-full bg-[#e3e8e6]" />
        <div
          className="absolute top-5 h-2 rounded-full bg-primary-soft"
          style={{ left: `${x(q.p25)}%`, width: `${x(q.p75) - x(q.p25)}%` }}
          title="Middle half of reference customers"
        />
        <div className="absolute top-3 h-6 w-px bg-foreground" style={{ left: `${x(0)}%` }} />
        <span className="absolute -top-3 -translate-x-1/2 text-xs text-muted-foreground" style={{ left: `${x(0)}%` }}>0</span>
        <div className="absolute top-3 h-6 w-px bg-muted-foreground" style={{ left: `${x(thr)}%` }} />
        <span className="absolute -top-3 -translate-x-1/2 whitespace-nowrap text-xs text-muted-foreground" style={{ left: `${x(thr)}%` }}>
          high-uplift line
        </span>
        <div
          className="absolute top-[18px] h-3 rounded-full bg-primary/35"
          style={{ left: `${clamp(x(u - s))}%`, width: `${clamp(x(u + s)) - clamp(x(u - s))}%` }}
        />
        <div
          className="absolute top-[14px] size-5 -translate-x-1/2 rounded-full border-2 border-white bg-primary shadow"
          style={{ left: `${x(u)}%` }}
        />
        <span className="absolute top-9 -translate-x-1/2 whitespace-nowrap text-sm font-semibold" style={{ left: `${clamp(x(u))}%` }}>
          {pp(row.uplift_calibrated)}
        </span>
      </div>
      <figcaption className="mt-2 text-sm text-muted-foreground">
        Dot = calibrated change in the chance of a visit; dark band = ± spread across the {meta.model.n_seeds} models; light band =
        the middle half of {meta.model.reference_rows.toLocaleString("en-IN")} reference customers.
      </figcaption>
    </figure>
  );
}

function Field({ f, value, set, error }: { f: FeatureSpec; value: string; set: (v: string) => void; error?: string }) {
  const id = `f-${f.name}`;
  if (f.type === "binary") {
    return (
      <div className="flex items-center justify-between gap-4 rounded-md border border-border px-3 py-2.5">
        <Label htmlFor={id} className="text-[0.95rem] font-normal">{f.label}</Label>
        <Switch id={id} checked={value === "1"} onCheckedChange={(c) => set(c ? "1" : "0")} />
      </div>
    );
  }
  if (f.type === "category") {
    return (
      <div className="grid gap-1.5">
        <Label htmlFor={id} className="text-[0.95rem]">{f.label}</Label>
        <Select value={value} onValueChange={set}>
          <SelectTrigger id={id} className="h-10 w-full" data-testid={`field-${f.name}`}><SelectValue /></SelectTrigger>
          <SelectContent>
            {(f.allowed ?? []).map((a, i) => <SelectItem key={a} value={a}>{f.allowed_labels?.[i] ?? a}</SelectItem>)}
          </SelectContent>
        </Select>
      </div>
    );
  }
  return (
    <div className="grid gap-1.5">
      <Label htmlFor={id} className="text-[0.95rem]">
        {f.label}{f.unit && !f.label.toLowerCase().includes(f.unit.toLowerCase()) ? ` (${f.unit})` : ""}
      </Label>
      <Input
        id={id}
        data-testid={`field-${f.name}`}
        inputMode={f.type === "integer" ? "numeric" : "decimal"}
        value={value}
        aria-invalid={!!error}
        aria-describedby={`${id}-hint`}
        onChange={(e) => set(e.target.value)}
        className="h-10 text-base"
      />
      <p id={`${id}-hint`} className={`text-sm ${error ? "text-destructive" : "text-muted-foreground"}`}>
        {error ?? `Training customers: ${f.train_min?.toLocaleString("en-IN")} to ${f.train_max?.toLocaleString("en-IN")}`}
      </p>
    </div>
  );
}

export default function CustomerPage() {
  const { meta, status, reportDown } = useMeta();
  const [form, setForm] = useState<Form | null>(null);
  const [row, setRow] = useState<ScoredRow | null>(null);
  const [validation, setValidation] = useState<Validation | null>(null);
  const [loading, setLoading] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const ctrl = useRef<AbortController | null>(null);

  useEffect(() => {
    if (meta && !form) setForm(Object.fromEntries(meta.features.map((f) => [f.name, String(f.example)])));
  }, [meta, form]);

  useEffect(() => {
    if (!form) return;
    const t = setTimeout(() => {
      ctrl.current?.abort();
      const c = new AbortController();
      ctrl.current = c;
      setLoading(true);
      api
        .score([{ id: "form", ...form }], c.signal)
        .then((out) => {
          setValidation(out.validation);
          setRow(toRows(out)[0] ?? null);
          setFailed(null);
        })
        .catch((e) => {
          if (c.signal.aborted) return;
          if (e instanceof ApiError && e.kind === "down") reportDown();
          setFailed(e instanceof Error ? e.message : String(e));
        })
        .finally(() => !c.signal.aborted && setLoading(false));
    }, DEBOUNCE_MS);
    return () => clearTimeout(t);
  }, [form, reportDown]);

  const errors = useMemo(() => {
    const m: Record<string, string> = {};
    validation?.errors.forEach((e) => { if (e.column) m[e.column] = e.message; });
    return m;
  }, [validation]);

  const def = meta && row ? meta.personas.definitions.find((d) => d.name === row.persona) : undefined;

  return (
    <div className="mx-auto max-w-[1240px] px-6 py-10">
      <h1 className="text-3xl font-bold">Check one customer</h1>
      <p className="mt-1 max-w-[70ch] text-muted-foreground">
        Describe a customer and see, as you type, whether an e-mail is likely to change what they do.
      </p>
      {meta && (
        <p className="mt-2 text-sm text-muted-foreground" data-testid="demo-note">
          The form starts with one of the demo customers. {meta.sample_label}
        </p>
      )}
      {status === "loading" && <Skeleton className="mt-8 h-96" />}
      {(status === "down" || status === "error") && (
        <p className="mt-10 max-w-[60ch] text-muted-foreground" data-testid="down-empty">
          Nothing to show until the planning service answers. Your settings are not lost: once it is running, press Retry
          in the banner above.
        </p>
      )}
      {meta && form && (
        <div className="mt-8 grid gap-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
          <form className="grid content-start gap-4" onSubmit={(e) => e.preventDefault()} aria-label="Customer details">
            {meta.features.map((f) => (
              <Field key={f.name} f={f} value={form[f.name]} error={errors[f.name]}
                     set={(v) => setForm({ ...form, [f.name]: v })} />
            ))}
          </form>

          <section aria-live="polite" aria-labelledby="result" className="min-w-0">
            <div className="flex items-center gap-2 text-sm text-muted-foreground">
              {loading && <Loader2 className="size-4 animate-spin" aria-hidden />}
              <span id="result">{loading ? "Scoring…" : "Result"}</span>
            </div>
            {failed && <p className="mt-3 text-destructive">{failed}</p>}
            {!row && validation && !validation.ok && (
              <p className="mt-3 rounded-md bg-[#fdf0ef] px-4 py-3 text-destructive" data-testid="form-invalid">
                Fix the highlighted field to see a score.
              </p>
            )}
            {row && def && (
              <div className={loading ? "opacity-60 transition-opacity" : ""}>
                <p className="mt-2 text-[2.75rem] font-bold leading-none" data-testid="persona-label">{row.persona}</p>
                <p className="mt-3 max-w-[60ch] text-lg">{def.meaning}</p>
                <p className="mt-1 text-sm text-muted-foreground">Rule: {def.rule}.</p>
                <UpliftGauge row={row} meta={meta} />
                <dl className="mt-6 grid grid-cols-3 gap-3">
                  <div className="rounded-lg bg-surface p-3">
                    <dt className="text-sm text-muted-foreground">E-mail effect</dt>
                    <dd className="text-xl font-semibold" data-testid="effect">{pp(row.uplift_calibrated)}</dd>
                    <dd className="text-xs text-muted-foreground">calibrated; raw model {pp(row.uplift_raw)}</dd>
                  </div>
                  <div className="rounded-lg bg-surface p-3">
                    <dt className="text-sm text-muted-foreground">Visits anyway</dt>
                    <dd className="text-xl font-semibold">{pct(row.baseline)}</dd>
                  </div>
                  <div className="rounded-lg bg-surface p-3">
                    <dt className="text-sm text-muted-foreground">Naive score</dt>
                    <dd className="text-xl font-semibold">{pct(row.naive_score)}</dd>
                  </div>
                </dl>
                <h2 className="mt-7 text-lg font-semibold">Why</h2>
                <ol className="mt-2 list-decimal space-y-1 pl-5" data-testid="reasons">
                  {(row.reasons ?? []).map((r) => (
                    <li key={r.feature}>
                      {r.text} <span className="text-muted-foreground">({r.effect_pp > 0 ? "+" : ""}{r.effect_pp.toFixed(2)} pp)</span>
                    </li>
                  ))}
                </ol>
                <p className="mt-2 text-sm text-muted-foreground">
                  Reasons come from the {meta.model.reasons_model} and approximate the {meta.model.n_seeds}-model
                  average (R² {meta.model.surrogate_r2_vs_30_model_mean.toFixed(2)}).
                </p>
                {row.out_of_range.length > 0 && (
                  <p className="mt-4 flex gap-2 rounded-md bg-warning-bg px-3 py-2 text-warning-ink" data-testid="oor">
                    <TriangleAlert className="mt-1 size-4 shrink-0" aria-hidden />
                    Outside the training data: {row.out_of_range.map((f) => oorLabel(f, meta)).join("; ")}. The score is an
                    extrapolation.
                  </p>
                )}
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
