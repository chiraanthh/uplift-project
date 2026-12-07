"use client";

import { useMeta } from "@/components/app/meta-provider";
import { Skeleton } from "@/components/ui/skeleton";
import { EVIDENCE_URL, type Meta } from "@/lib/api";
import { count, inr, inrPrice, pp } from "@/lib/format";

const VAR: Record<string, string> = {
  mens: "men's-wear purchases", womens: "women's-wear purchases", channel: "purchase channel",
  history_segment: "spend band", newbie: "new vs returning", zip_code: "area", recency_bin: "months since last purchase",
};

function Evidence({ meta }: { meta: Meta }) {
  const v = meta.verdicts.find((x) => x.outcome === "visit" && x.model === "slearner");
  const x = meta.evidence.crossover;
  const d = meta.evidence.at_default_cost;
  const differs = meta.evidence.segments.filter((s) => s.differs);
  const flat = meta.evidence.segments.filter((s) => !s.differs);
  const seg = (variable: string, level: string) =>
    meta.evidence.segment_uplift.find((s) => s.variable === variable && s.level === level);
  const w1 = seg("womens", "1");
  const w0 = seg("womens", "0");
  const c = meta.calibration;
  return (
    <div className="grid gap-6 md:grid-cols-2">
      <article className="rounded-lg bg-surface p-5" data-testid="evidence-seeds">
        <h3 className="font-semibold">Better targeting than naive, on {v?.n_seeds} splits</h3>
        {v && (
          <p className="mt-2 text-[0.95rem]">
            Over {v.n_seeds} pre-registered train/test splits, the {v.model_label} ranked customers better than the naive
            model in {v.wins} of {v.n_seeds} (Qini difference {v.mean_diff.toFixed(3)}, 95% CI {v.ci95_low.toFixed(3)} to{" "}
            {v.ci95_high.toFixed(3)}, Holm-adjusted p = {v.p_holm?.toFixed(4)}).
          </p>
        )}
      </article>
      <article className="rounded-lg bg-surface p-5" data-testid="evidence-segments">
        <h3 className="font-semibold">The effect differs by what people bought</h3>
        <p className="mt-2 text-[0.95rem]">
          In the raw experiment, the e-mail effect differs with {differs.map((s) => VAR[s.variable] ?? s.variable).join(" and ")}{" "}
          (Holm-adjusted p &lt; 0.05)
          {w1 && w0 && (
            <>: {w1.uplift_pp.toFixed(1)} pp more visits among women&apos;s-wear buyers, {w0.uplift_pp.toFixed(1)} pp among the rest</>
          )}
          . No detectable difference by {flat.map((s) => VAR[s.variable] ?? s.variable).join(", ")}.
        </p>
      </article>
      <article className="rounded-lg bg-surface p-5" data-testid="evidence-calibration">
        <h3 className="font-semibold">The model&apos;s effect sizes are about right</h3>
        <p className="mt-2 text-[0.95rem]">
          On held-out test customers ({c.n_seeds} splits × {c.n_bins} score bands), measured uplift ≈ {c.slope.toFixed(2)} × predicted{" "}
          {c.intercept >= 0 ? "+" : "−"} {Math.abs(c.intercept * 100).toFixed(2)} pp. On average the model predicts {pp(c.mean_predicted)} and{" "}
          {pp(c.mean_measured)} was measured; the top band predicts {pp(c.top_decile_predicted)} vs {pp(c.top_decile_measured)} measured, the
          bottom band {pp(c.bottom_decile_predicted)} vs {pp(c.bottom_decile_measured)}. The planner uses the measured map, not the raw score.
        </p>
      </article>
      <article className="rounded-lg bg-surface p-5" data-testid="evidence-cost">
        <h3 className="font-semibold">Targeting pays only when e-mails are not nearly free</h3>
        <p className="mt-2 text-[0.95rem]">
          At {inr(x.value_per_visit_inr)} per visit, the best targeted plan beat both e-mailing everyone and naive ranking
          at costs from {inrPrice(x.cost_from_inr)} to {inrPrice(x.cost_to_inr)} per contact (largest gain {inr(x.peak_advantage_inr)} per
          test split at {inrPrice(x.peak_cost_inr)}, ahead in {x.splits_ahead_at_peak} of {x.n_seeds}). At {inrPrice(d.cost_per_email_inr)},{" "}
          {d.slearner_gain_vs_everyone_inr < 0 ? "e-mailing everyone did better" : "the targeted plan did better"}: the S-learner plan
          (budget chosen on validation) was {inr(Math.abs(d.slearner_gain_vs_everyone_inr))}{" "}
          {d.slearner_gain_vs_everyone_inr < 0 ? "behind" : "ahead"} on average and ahead in only {d.splits_better_than_everyone} of {d.n_seeds} splits.
        </p>
      </article>
    </div>
  );
}

export default function About() {
  const { meta, status } = useMeta();
  return (
    <div className="mx-auto max-w-[1240px] px-6 py-10">
      <h1 className="text-3xl font-bold">How it works</h1>
      <div className="mt-6 grid gap-12 lg:grid-cols-[minmax(0,6fr)_minmax(0,5fr)]">
        <ol className="max-w-[62ch] list-decimal space-y-3 pl-5 text-lg" data-testid="how-it-works">
          <li>The models learned from a real experiment in which a retailer randomly chose which customers got an e-mail; this planner uses the women&apos;s-wear e-mail against no e-mail.</li>
          <li>For each of your customers they estimate two chances of a store visit, with and without the e-mail; the difference is the e-mail effect.</li>
          {meta ? (
            <li>That estimate is the average of {meta.model.n_seeds} models, each trained on a different random split, and the spread shows how much they disagree.</li>
          ) : (
            <li>That estimate is the average of several models, each trained on a different random split, and the spread shows how much they disagree.</li>
          )}
          <li>Customers are ranked by that effect, which is then calibrated to the effect actually measured on customers the models never saw, so the planner can add up expected extra visits and their value, minus e-mail costs.</li>
          <li>You choose the budget, the cost of a contact and the value of a visit, then download the list; the top-ranked customers come with three reasons each, and any row in the table shows its reasons when opened.</li>
        </ol>
        <section aria-labelledby="limits">
          <h2 id="limits" className="text-xl font-semibold">Honest limits</h2>
          <ul className="mt-3 list-disc space-y-2 pl-5 text-[0.95rem]" data-testid="limits">
            <li>{meta ? `The training data is the ${meta.dataset.source}, not Indian customers.` : "The training data is a US retailer's e-mail test, not Indian customers."}</li>
            <li>₹ values are assumptions: you set the cost of a contact and the value of a visit.</li>
            <li>Every number is a model estimate, not a measured result. Only a controlled test on your own customers can measure the real effect.</li>
            <li>Scores are valid only for customers similar to those in the training data; rows outside it are flagged.</li>
            {meta?.disclaimers.slice(2).map((d) => <li key={d}>{d}</li>)}
          </ul>
        </section>
      </div>

      <section aria-labelledby="evidence" className="mt-14 border-t border-border pt-10">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <h2 id="evidence" className="text-2xl font-semibold">What the evidence says</h2>
          <a href={EVIDENCE_URL} className="font-medium text-primary underline underline-offset-4">
            Open the full evidence app
          </a>
        </div>
        <div className="mt-6">
          {status === "loading" && <Skeleton className="h-40" />}
          {meta && <Evidence meta={meta} />}
        </div>
        {meta && (
          <p className="mt-6 max-w-[80ch] text-[0.95rem] text-muted-foreground" data-testid="criteo-note">
            {meta.excluded} The model scores the {meta.dataset.label.split(": ")[1]} experiment ({count(meta.dataset.n_customers)} customers, outcome: {meta.dataset.outcome}).
          </p>
        )}
      </section>
    </div>
  );
}
