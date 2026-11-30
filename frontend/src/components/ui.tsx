import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { COMPOUND_COLOR, DEMO, DEMO_UPLOAD, getJSON, type Stint } from "../lib/api";

const OPENF1_DATA: Record<string, string> = {
  laps: "lap times", car_data: "car telemetry", location: "car positions", stints: "tyre stints", pit: "pit stops",
  race_control: "race control messages", weather: "weather", intervals: "gaps between cars", drivers: "the drivers",
  session_result: "results", meetings: "the calendar", sessions: "the calendar",
};
interface Status { openf1: { endpoint: string | null; seconds_ago: number | null; rate_limited: boolean } }

/** What the backend is downloading from OpenF1 right now (polled while mounted). */
export function ServerActivity() {
  const q = useQuery({ queryKey: ["status"], queryFn: () => getJSON<Status>("/status"), refetchInterval: 1000, staleTime: 0, gcTime: 0, enabled: !DEMO });
  const a = q.data?.openf1;
  if (!a || a.seconds_ago === null || a.seconds_ago > 4) return null;
  return (
    <span className="block text-xs text-muted" aria-live="polite">
      {a.rate_limited ? "Waiting for OpenF1's rate limit (about 30 requests a minute)…" : `Downloading ${OPENF1_DATA[a.endpoint ?? ""] ?? a.endpoint} from OpenF1…`}
      {" "}Only the first time: it's cached after this.
    </span>
  );
}

export function Card({ title, subtitle, children, right, className = "" }: {
  title?: ReactNode; subtitle?: ReactNode; children: ReactNode; right?: ReactNode; className?: string;
}) {
  return (
    <section className={`panel p-4 sm:p-5 ${className}`}>
      {(title || right) && (
        <header className="mb-3 flex items-start justify-between gap-3">
          <div>
            {title && <h2 className="text-[15px] font-semibold text-white">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-[13px] text-muted">{subtitle}</p>}
          </div>
          {right}
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: ReactNode; tone?: "good" | "bad" }) {
  const color = tone === "good" ? "text-good" : tone === "bad" ? "text-bad" : "text-white";
  return (
    <div className="panel px-4 py-3">
      <div className="label">{label}</div>
      <div className={`mono mt-1 text-xl font-semibold ${color}`}>{value}</div>
      {hint && <div className="mt-0.5 text-xs text-muted">{hint}</div>}
    </div>
  );
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <label className="block">
      <span className="label mb-1 block">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-xs text-muted">{hint}</span>}
    </label>
  );
}

export function Loading({ text = "Loading…", activity = false }: { text?: string; activity?: boolean }) {
  return (
    <div className="flex items-center gap-3 py-6 text-sm text-muted" role="status">
      <span className="h-4 w-4 shrink-0 animate-spin rounded-full border-2 border-edge border-t-accent" />
      <span>{text}{activity && <ServerActivity />}</span>
    </div>
  );
}

export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null;
  return (
    <div className="rounded-lg border border-red-900/60 bg-red-950/40 px-4 py-3 text-sm text-red-200">
      {error instanceof Error ? error.message : String(error)}
    </div>
  );
}

export function Tabs<T extends string>({ value, onChange, options, label }: {
  value: T; onChange: (v: T) => void; options: { value: T; label: string; disabled?: boolean; title?: string }[]; label?: string;
}) {
  return (
    <div className="inline-flex flex-wrap gap-1 rounded-lg border border-edge bg-ink p-1" role="tablist" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" role="tab" aria-selected={value === o.value} onClick={() => onChange(o.value)}
          disabled={o.disabled} title={o.title} className={`tab ${value === o.value ? "tab-active" : ""} disabled:cursor-not-allowed disabled:opacity-40`}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function CompoundDot({ compound, size = 10 }: { compound: string; size?: number }) {
  return <span className="inline-block rounded-full ring-1 ring-black/40"
    style={{ width: size, height: size, background: COMPOUND_COLOR[compound] ?? "#777" }} title={compound} />;
}

// Horizontal race timeline: one coloured block per stint.
export function StintBar({ stints, totalLaps, neutralised = [] }: { stints: Stint[]; totalLaps: number; neutralised?: number[] }) {
  return (
    <div className="relative h-5 w-full overflow-hidden rounded bg-panel2">
      {stints.map((s, i) => {
        const left = ((s.start_lap - 1) / totalLaps) * 100;
        const width = ((s.end_lap - s.start_lap + 1) / totalLaps) * 100;
        const dark = s.compound === "HARD" || s.compound === "MEDIUM";
        return (
          <div key={i} className="absolute top-0.5 flex h-4 items-center justify-center overflow-hidden rounded-sm text-[10px] font-bold"
            style={{ left: `calc(${left}% + 1px)`, width: `calc(${width}% - 2px)`, background: COMPOUND_COLOR[s.compound] ?? "#666", color: dark ? "#111" : "#fff" }}
            title={`${s.compound} laps ${s.start_lap}–${s.end_lap}`}>
            {width > 7 ? `${s.compound[0]} ${s.end_lap - s.start_lap + 1}` : ""}
          </div>
        );
      })}
      {/* SC / VSC / red-flag laps drawn on top as a translucent stripe along the bottom edge */}
      {neutralised.map((l) => (
        <div key={`n${l}`} className="pointer-events-none absolute bottom-0 h-1.5 bg-amber-400/90"
          style={{ left: `${((l - 1) / totalLaps) * 100}%`, width: `${100 / totalLaps}%` }} title={`Lap ${l}: SC/VSC`} />
      ))}
    </div>
  );
}

export function FileInput({ onFile, accept = ".csv", label = "Choose CSV file" }: { onFile: (f: File | null) => void; accept?: string; label?: string }) {
  if (DEMO) return <p className="rounded-lg border border-dashed border-edge bg-panel2 px-4 py-3 text-sm text-muted">{DEMO_UPLOAD}</p>;
  return (
    <label className="flex cursor-pointer items-center gap-3 rounded-lg border border-dashed border-edge bg-panel2 px-4 py-3 text-sm text-muted hover:border-accent">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M12 16V4m0 0l-4 4m4-4l4 4M4 20h16" /></svg>
      <span>{label}</span>
      <input type="file" accept={accept} className="hidden" onChange={(e) => onFile(e.target.files?.[0] ?? null)} />
    </label>
  );
}

export function SimBadge() {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-amber-300">
      SIMULATION · real ERS data isn't public
    </span>
  );
}

export function Recommendations({ items }: { items: string[] }) {
  if (!items.length) return null;
  return (
    <ul className="space-y-2">
      {items.map((t, i) => (
        <li key={i} className="flex gap-3 rounded-lg bg-panel2 px-3 py-2.5 text-sm leading-relaxed">
          <span className="mono mt-0.5 text-xs font-semibold text-accent">{String(i + 1).padStart(2, "0")}</span>
          <span>{t}</span>
        </li>
      ))}
    </ul>
  );
}
