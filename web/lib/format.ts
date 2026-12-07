// Number formatting for an Indian audience: en-IN grouping (1,23,45,678) and the ₹ sign.

const inr0 = new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 0 });
const inr2 = new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", minimumFractionDigits: 0, maximumFractionDigits: 2 });
const int = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 });
const one = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 1, minimumFractionDigits: 1 });

/** ₹1,23,456 (no decimals). Negative values keep the sign: -₹4,532. */
export function inr(x: number): string {
  return inr0.format(Math.round(x) === 0 ? 0 : x);
}

/** ₹5 or ₹0.25: decimals only when the value has them (unit prices). */
export function inrPrice(x: number): string {
  return inr2.format(x);
}

/** Signed rupees for comparisons: +₹12,000 / -₹4,532. */
export function inrSigned(x: number): string {
  const r = Math.round(x);
  if (r === 0) return inr0.format(0);
  return (r > 0 ? "+" : "-") + inr0.format(Math.abs(x));
}

export function count(x: number): string {
  return int.format(x);
}

export function visits(x: number): string {
  return Math.abs(x) >= 100 ? int.format(x) : one.format(x);
}

/** Probability -> percentage points of visit probability, e.g. 0.0468 -> "+4.68 pp". */
export function pp(prob: number, signed = true): string {
  const v = prob * 100;
  const s = v.toFixed(2);
  return `${signed && v > 0 ? "+" : ""}${s} pp`;
}

export function pct(prob: number, digits = 1): string {
  return `${(prob * 100).toFixed(digits)}%`;
}

/** Category display label from /meta (e.g. "Surburban" -> "Suburban"). */
export function categoryLabel(allowed: string[] | null | undefined, labels: string[] | null | undefined,
                              value: string): string {
  if (!allowed || !labels) return value;
  const i = allowed.indexOf(value);
  return i >= 0 ? labels[i] : value;
}
