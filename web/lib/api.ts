// Typed client for the FastAPI service. Types are generated from its OpenAPI schema (npm run gen:api).
import type { components } from "./api-types";

export type Meta = components["schemas"]["Meta"];
export type ScoreOut = components["schemas"]["ScoreOut"];
export type Reason = components["schemas"]["Reason"];
export type MeasuredTable = components["schemas"]["MeasuredTable"];
export type ReasonsOut = components["schemas"]["ReasonsOut"];
export type Validation = components["schemas"]["Validation"];
export type CustomerIn = components["schemas"]["CustomerIn"];
export type SampleOut = components["schemas"]["SampleOut"];
export type PlanOut = components["schemas"]["PlanOut"];
export type PlanIn = components["schemas"]["PlanIn"];
export type FeatureSpec = components["schemas"]["FeatureSpec"];

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
export const EVIDENCE_URL = process.env.NEXT_PUBLIC_EVIDENCE_URL ?? "http://localhost:8501/story";

export class ApiError extends Error {
  /** "down" = no response at all (service not running); "http" = the service answered with an error. */
  constructor(public kind: "down" | "http", message: string, public status?: number) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError("down", `The planning service at ${API_URL} is not reachable.`);
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
      else if (Array.isArray(body?.detail)) detail = body.detail.map((d: { msg?: string }) => d.msg).join("; ");
    } catch {
      /* not JSON */
    }
    throw new ApiError("http", detail, res.status);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => request<components["schemas"]["Health"]>("/health"),
  meta: () => request<Meta>("/meta"),
  sample: (n?: number) => request<SampleOut>(n ? `/sample?n=${n}` : "/sample"),
  score: (customers: CustomerIn[], signal?: AbortSignal) =>
    request<ScoreOut>("/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(customers),
      signal,
    }),
  reasons: (customers: CustomerIn[]) =>
    request<ReasonsOut>("/reasons", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(customers),
    }),
  scoreCsv: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<ScoreOut>("/score/csv", { method: "POST", body: form });
  },
  templateUrl: `${API_URL}/template.csv`,
};

/** One scored customer, rebuilt in the browser from the columnar /score response. */
export type ScoredRow = {
  id: string;
  features: Record<string, string | number>;
  uplift_raw: number;
  uplift_calibrated: number;
  uplift_std: number;
  baseline: number;
  naive_score: number;
  persona: string;
  out_of_range: string[];
  reasons: Reason[] | null; // null = not sent (outside the top reasons_limit); fetch with api.reasons
};

export function toRows(out: ScoreOut): ScoredRow[] {
  const f = out.features as unknown as Record<string, (string | number)[]>;
  const names = Object.keys(f);
  return out.ids.map((id, i) => ({
    id,
    features: Object.fromEntries(names.map((n) => [n, f[n][i]])),
    uplift_raw: out.uplift_raw[i],
    uplift_calibrated: out.uplift_calibrated[i],
    uplift_std: out.uplift_std[i],
    baseline: out.baseline[i],
    naive_score: out.naive_score[i],
    persona: out.persona[i],
    out_of_range: out.out_of_range[id] ?? [],
    reasons: out.reasons[id] ?? null,
  }));
}

/** The customer fields /reasons needs (id + model features). */
export function customerOf(r: ScoredRow): CustomerIn {
  return { id: r.id, ...(r.features as CustomerIn) };
}
