"use client";

import { useRef, useState } from "react";
import { FileUp, Download, Loader2 } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { api, ApiError, type Meta, type ScoreOut } from "@/lib/api";
import { count } from "@/lib/format";
import { cn } from "@/lib/utils";

type Props = {
  meta: Meta | null;
  busy: string | null;
  setBusy: (label: string | null) => void;
  onScored: (out: ScoreOut, source: string, sample: boolean) => void;
  onDown: () => void;
  compact?: boolean;
};

export function UploadPanel({ meta, busy, setBusy, onScored, onDown, compact }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const maxMb = meta?.limits.max_csv_mb;

  async function run(label: string, job: () => Promise<ScoreOut>, source: string, sample = false) {
    setBusy(label);
    try {
      onScored(await job(), source, sample);
    } catch (e) {
      if (e instanceof ApiError && e.kind === "down") onDown();
      toast.error(e instanceof Error ? e.message : "Scoring failed");
    } finally {
      setBusy(null);
    }
  }

  function uploadFile(file: File | undefined) {
    if (!file) return;
    if (!/\.csv$/i.test(file.name)) {
      toast.error(`${file.name} is not a .csv file. Save the sheet as CSV (UTF-8) and try again.`);
      return;
    }
    if (maxMb && file.size > maxMb * 1e6) {
      toast.error(`${file.name} is ${(file.size / 1e6).toFixed(1)} MB. The limit is ${maxMb} MB.`);
      return;
    }
    const estRows = Math.round(file.size / 40);
    run(
      estRows > 5000
        ? `Scoring ${file.name}. Large files take up to a minute.`
        : `Scoring ${file.name}…`,
      () => api.scoreCsv(file),
      file.name,
    );
  }

  function loadSample() {
    run(
      "Loading sample customers…",
      async () => {
        const s = await api.sample();
        return api.score(s.customers);
      },
      "the demo customers",
      true,
    );
  }

  return (
    <div className={cn("grid gap-4", !compact && "md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]")}>
      <div
        role="button"
        tabIndex={0}
        aria-label="Upload a customer CSV: drop a file here or press Enter to choose one"
        data-testid="dropzone"
        onClick={() => input.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          uploadFile(e.dataTransfer.files?.[0]);
        }}
        className={cn(
          "flex cursor-pointer flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed border-input bg-surface px-6 text-center transition-colors hover:border-primary",
          compact ? "py-5" : "py-12",
          over && "border-primary bg-primary-soft",
          busy && "pointer-events-none opacity-60",
        )}
      >
        {busy ? <Loader2 className="size-7 animate-spin text-primary" aria-hidden /> : <FileUp className="size-7 text-primary" aria-hidden />}
        <p className="text-lg font-semibold">{busy ? "Working…" : "Drop a customer CSV here, or click to choose"}</p>
        <p className="text-sm text-muted-foreground">
          {maxMb && meta ? `Up to ${maxMb} MB and ${count(meta.limits.max_rows)} customers.` : " "}
        </p>
        <input
          ref={input}
          type="file"
          accept=".csv,text/csv"
          className="sr-only"
          data-testid="file-input"
          onChange={(e) => {
            uploadFile(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </div>
      {!compact && (
        <div className="flex flex-col justify-center gap-3">
          <Button onClick={loadSample} disabled={!!busy || !meta} className="h-11 justify-start px-4 text-base" data-testid="load-sample">
            Try with sample data
          </Button>
          <Button asChild variant="outline" className="h-11 justify-start px-4 text-base">
            <a href={api.templateUrl} download>
              <Download aria-hidden /> Download the CSV template
            </a>
          </Button>
          {meta && (
            <p className="text-sm text-muted-foreground">
              Columns: {meta.template_columns.join(", ")}. Past-year spend (history) is in US$, as in the training
              data.
            </p>
          )}
        </div>
      )}
      {busy && (
        <p role="status" className="text-[0.95rem] text-muted-foreground md:col-span-2">
          {busy}
        </p>
      )}
    </div>
  );
}
