"use client";

import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";

import { api, ApiError, type Meta } from "@/lib/api";

type Status = "loading" | "ready" | "down" | "error";
type Ctx = { meta: Meta | null; status: Status; message: string | null; retry: () => void; reportDown: () => void };

const MetaContext = createContext<Ctx | null>(null);

/** Loads /meta once for the whole app. Every number the UI shows about the model comes from here. */
export function MetaProvider({ children }: { children: ReactNode }) {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [status, setStatus] = useState<Status>("loading");
  const [message, setMessage] = useState<string | null>(null);

  const load = useCallback(() => {
    setStatus("loading");
    api
      .meta()
      .then((m) => {
        setMeta(m);
        setStatus("ready");
        setMessage(null);
      })
      .catch((e: unknown) => {
        setStatus(e instanceof ApiError && e.kind === "down" ? "down" : "error");
        setMessage(e instanceof Error ? e.message : String(e));
      });
  }, []);

  useEffect(load, [load]);

  const reportDown = useCallback(() => setStatus("down"), []);

  return (
    <MetaContext.Provider value={{ meta, status, message, retry: load, reportDown }}>{children}</MetaContext.Provider>
  );
}

export function useMeta(): Ctx {
  const ctx = useContext(MetaContext);
  if (!ctx) throw new Error("useMeta outside MetaProvider");
  return ctx;
}
