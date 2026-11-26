// Thin fetch wrapper around the FastAPI backend. In dev, /api is proxied by Vite.
export const API_BASE: string = import.meta.env.VITE_API_URL ?? "/api";

async function handle<T>(res: Response): Promise<T> {
  if (res.ok) return res.json() as Promise<T>;
  let message = `${res.status} ${res.statusText}`;
  try {
    const body = await res.json();
    const d = body.detail;
    if (typeof d === "string") message = d;
    else if (d?.errors) message = d.errors.join("; ");
    else if (Array.isArray(d)) message = d.map((e: { msg: string; loc?: string[] }) => `${e.loc?.slice(-1)[0] ?? ""}: ${e.msg}`).join("; ");
  } catch {
    /* non-JSON error */
  }
  throw new Error(message);
}

export const getJSON = <T>(path: string) => fetch(API_BASE + path).then((r) => handle<T>(r));

export const postJSON = <T>(path: string, body: unknown) =>
  fetch(API_BASE + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }).then((r) => handle<T>(r));

export const postForm = <T>(path: string, fields: Record<string, string | number | Blob | undefined | null>) => {
  const form = new FormData();
  Object.entries(fields).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") form.append(k, v instanceof Blob ? v : String(v));
  });
  return fetch(API_BASE + path, { method: "POST", body: form }).then((r) => handle<T>(r));
};

// ---------------------------------------------------------------- shared types
export type Compound = "SOFT" | "MEDIUM" | "HARD";
export const COMPOUNDS: Compound[] = ["SOFT", "MEDIUM", "HARD"];
export const COMPOUND_COLOR: Record<string, string> = {
  SOFT: "#da291c", MEDIUM: "#ffd12e", HARD: "#f0f0ec", INTERMEDIATE: "#43b02a", WET: "#0067ad",
};

export interface EventInfo { round: number; name: string; country: string; location: string; date: string; completed: boolean }
export interface SessionInfo { code: string; name: string; date_utc: string }
export interface DriverInfo { driver: string; team: string; best_lap_s: number | null; laps: number }
export interface LapInfo { lap: number; time_s: number | null; compound: string | null; tyre_life: number | null; pit: boolean; deleted: boolean; status: string; fastest: boolean }

export interface SessionSel { year: number; round: number | null; session: string; driver: string | null; lap: number | null }

export interface Stint { compound: string; start_lap: number; end_lap: number; laps?: number }
export interface Strategy { stops: number; sequence: string[]; stints: Stint[]; pit_laps: number[]; total_time_loss: number; gap_to_best: number }
export interface StrategyResult { pit_loss: number; strategies: Strategy[]; windows: { stop: number; optimal_lap: number; earliest: number; latest: number }[]; recommendations: string[]; circuit_known: boolean }

export function fmtLap(s: number | null | undefined): string {
  if (s === null || s === undefined || Number.isNaN(s)) return "–";
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(3).padStart(6, "0")}`;
}

export const signed = (v: number, digits = 3) => `${v > 0 ? "+" : ""}${v.toFixed(digits)}`;
