// Thin fetch wrapper around the FastAPI backend. In dev, /api is proxied by Vite.
export const API_BASE: string = import.meta.env.VITE_API_URL ?? "/api";

// ---------------------------------------------------------------- static demo
// `npm run build:demo` builds a copy of the site that answers from saved responses in demo/
// (recorded by backend/scripts/build_demo.py) instead of calling the API, so it can be hosted
// as plain files. A request that wasn't recorded gets DEMO_MISSING.
export const DEMO = import.meta.env.MODE === "demo";
export const REPO_URL: string | undefined = import.meta.env.VITE_REPO_URL || undefined;
/** The qualifying session the demo has every driver of (DEMO_QUALI in build_demo.py). */
export const DEMO_QUALI: SessionSel = { year: 2026, round: 9, session: "Q", driver: null, lap: null };
export const DEMO_MISSING = "This static demo only has saved results, and this one isn't among them. "
  + "To analyse any session, run PitWall AI on your computer (see the README).";
export const DEMO_UPLOAD = "Uploads need the PitWall AI server, so they're off in this static demo. "
  + "Run it on your computer to use them (see the README).";
export const demoFile = (name: string) => `${import.meta.env.BASE_URL}demo/${name}`;

/** Sorted keys, so the key doesn't depend on how a body was put together (as in build_demo.py). */
function canonical(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(canonical).join(",")}]`;
  if (v !== null && typeof v === "object") {
    const o = v as Record<string, unknown>;
    return `{${Object.keys(o).sort().map((k) => `${JSON.stringify(k)}:${canonical(o[k])}`).join(",")}}`;
  }
  return JSON.stringify(v);
}
function canonicalPath(path: string): string {
  const i = path.indexOf("?");
  if (i < 0) return path;
  const query = new URLSearchParams(path.slice(i + 1));
  query.sort();
  return `${path.slice(0, i)}?${query}`;
}
/** The key of a request in demo/index.json. The body goes through JSON first, like a real request. */
export const demoKey = (method: string, path: string, body?: unknown) =>
  `${method} ${canonicalPath(path)}${body === undefined ? "" : ` ${canonical(JSON.parse(JSON.stringify(body)))}`}`;

type DemoEntry = string | [string, number];   // file name, or [file name, HTTP status] for errors
let demoIndex: Promise<Record<string, DemoEntry>> | null = null;
let demoSaved: Record<string, DemoEntry> = {};

/** Loads the list of saved answers. main.tsx waits for it, so demoHas() can answer at once. */
export function loadDemo(): Promise<Record<string, DemoEntry>> {
  demoIndex ??= fetch(demoFile("index.json"))
    .then((r) => { if (!r.ok) throw new Error(`Demo data unavailable (${r.status})`); return r.json(); })
    .then((m: { responses: Record<string, DemoEntry> }) => (demoSaved = m.responses))
    .catch((e) => { demoIndex = null; throw e; });
  return demoIndex;
}

/** Whether the static demo has an answer for this request (always true on the real site). The
 *  pages grey out choices that would ask for something it doesn't have. */
export const demoHas = (method: string, path: string, body?: unknown) => !DEMO || demoKey(method, path, body) in demoSaved;
/** Whether any saved request passes `test` (e.g. "some session of this weekend has drivers"). */
export const demoHasAny = (test: (key: string) => boolean) => !DEMO || Object.keys(demoSaved).some(test);
/** Option label suffix for a choice the demo doesn't have. */
export const notInDemo = (saved: boolean) => (saved ? "" : " (not in demo)");

async function fromDemo<T>(method: string, path: string, body?: unknown): Promise<T> {
  const entry = (await loadDemo())[demoKey(method, path, body)];
  if (!entry) throw new Error(DEMO_MISSING);
  const [file, status] = typeof entry === "string" ? [entry, 200] : entry;
  const res = await fetch(demoFile(`r/${file}`));
  if (!res.ok) throw new Error(`Demo data unavailable (${res.status})`);
  return handle<T>(new Response(await res.text(), { status, headers: { "Content-Type": "application/json" } }));
}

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

export const getJSON = <T>(path: string) => DEMO ? fromDemo<T>("GET", path) : fetch(API_BASE + path).then((r) => handle<T>(r));

export const postJSON = <T>(path: string, body: unknown) => DEMO ? fromDemo<T>("POST", path, body) :
  fetch(API_BASE + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }).then((r) => handle<T>(r));

export const putJSON = <T>(path: string, body: unknown) =>
  fetch(API_BASE + path, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .then((r) => handle<T>(r));

export const postForm = <T>(path: string, fields: Record<string, string | number | Blob | undefined | null>) => {
  if (DEMO) return Promise.reject<T>(new Error(DEMO_UPLOAD));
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
export interface PitWindow { stop: number; optimal_lap: number; earliest: number; latest: number; curve?: { lap: number; delta: number }[] }
export interface SimPlan { sequence: string[]; stops: number; pit_laps: number[]; expected_loss: number; expected_gap: number; win_rate: number; p10: number; p90: number }
export interface Simulation { races: number; sc_chance: number; plans: SimPlan[]; note: string }
export interface StrategyResult {
  pit_loss: number; sc_pit_loss?: number; strategies: Strategy[]; windows: PitWindow[]; recommendations: string[];
  circuit_known: boolean; simulation?: Simulation | null; undercut?: number;
}

export function fmtLap(s: number | null | undefined): string {
  if (s === null || s === undefined || Number.isNaN(s)) return "–";
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(3).padStart(6, "0")}`;
}

export const signed = (v: number, digits = 3) => `${v > 0 ? "+" : ""}${v.toFixed(digits)}`;
