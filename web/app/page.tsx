import Link from "next/link";

import { Button } from "@/components/ui/button";
import { EVIDENCE_URL } from "@/lib/api";

const STEPS = [
  {
    title: "Upload your customers",
    body: "A CSV with recency, past-year spend, what they bought, area and channel. Every row is checked before it is scored.",
  },
  {
    title: "Set your budget",
    body: "Choose how many people to e-mail, what each contact costs and what one extra store visit is worth to you.",
  },
  {
    title: "Download the list",
    body: "Get the customers the e-mail is most likely to bring in, with the reasons behind the top-ranked ones.",
  },
];

export default function Landing() {
  return (
    <div className="mx-auto max-w-[1240px] px-6">
      <section className="grid gap-10 py-16 md:grid-cols-[minmax(0,7fr)_minmax(0,5fr)] md:py-24">
        <div>
          <h1 className="max-w-[16ch] text-[2.75rem] font-bold leading-[1.05] sm:text-[3.5rem]">
            E-mail the customers it will actually change.
          </h1>
          <p className="mt-6 max-w-[54ch] text-lg text-muted-foreground">
            Most campaigns go to people who would have come anyway. This planner estimates how much an e-mail raises
            each customer&apos;s chance of visiting, so your budget goes where it makes a difference.
          </p>
          <div className="mt-9 flex flex-wrap items-center gap-3">
            <Button asChild className="h-11 px-5 text-base">
              <Link href="/plan">Plan a campaign</Link>
            </Button>
            <Button asChild variant="outline" className="h-11 px-5 text-base">
              <Link href="/plan?sample=1">Try with sample data</Link>
            </Button>
          </div>
          <p className="mt-6 text-[0.95rem] text-muted-foreground">
            Want the statistics first?{" "}
            <a href={EVIDENCE_URL} className="font-medium text-primary underline underline-offset-4">
              See the evidence
            </a>
          </p>
        </div>
        <figure className="self-center" aria-labelledby="quadrant-caption">
          <div className="grid grid-cols-[auto_1fr_1fr] grid-rows-[1fr_1fr_auto_auto] gap-1.5 text-[0.95rem]">
            <span className="row-span-2 flex items-center pr-2 text-sm text-muted-foreground [writing-mode:vertical-rl] rotate-180">
              Effect of the e-mail
            </span>
            <div className="rounded-md bg-primary p-4 text-primary-foreground">
              <p className="font-semibold">Persuadable</p>
              <p className="text-sm opacity-90">Comes because of the e-mail. Send it.</p>
            </div>
            <div className="rounded-md bg-primary-soft p-4 text-accent-foreground">
              <p className="font-semibold">Persuadable, high base</p>
              <p className="text-sm">Comes often, comes more with it.</p>
            </div>
            <div className="rounded-md bg-surface p-4">
              <p className="font-semibold">Lost cause</p>
              <p className="text-sm text-muted-foreground">Rarely comes, e-mail or not.</p>
            </div>
            <div className="rounded-md bg-surface p-4">
              <p className="font-semibold">Sure thing</p>
              <p className="text-sm text-muted-foreground">Comes anyway. Save the e-mail.</p>
            </div>
            <span />
            <div className="col-span-2 rounded-md border border-dashed border-destructive/50 px-4 py-2 text-sm">
              <span className="font-semibold">Sleeping dog</span>{" "}
              <span className="text-muted-foreground">is put off by the e-mail. Skip them.</span>
            </div>
            <span />
            <span className="col-span-2 pt-1 text-center text-sm text-muted-foreground">Chance of visiting without an e-mail</span>
          </div>
          <figcaption id="quadrant-caption" className="mt-3 text-sm text-muted-foreground">
            The planner ranks by the effect of the e-mail, not by how likely someone is to visit.
          </figcaption>
        </figure>
      </section>

      <section aria-labelledby="how" className="border-t border-border py-14">
        <h2 id="how" className="text-2xl font-semibold">
          Three steps
        </h2>
        <ol className="mt-8 grid gap-8 md:grid-cols-3">
          {STEPS.map((s, i) => (
            <li key={s.title} className="flex gap-4">
              <span
                aria-hidden
                className="flex size-9 shrink-0 items-center justify-center rounded-full bg-primary-soft text-lg font-semibold text-accent-foreground"
              >
                {i + 1}
              </span>
              <div>
                <h3 className="text-lg font-semibold">{s.title}</h3>
                <p className="mt-1 max-w-[42ch] text-muted-foreground">{s.body}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>
    </div>
  );
}
