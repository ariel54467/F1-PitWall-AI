import { useQuery } from "@tanstack/react-query";
import { useEffect } from "react";
import { demoHas, demoHasAny, fmtLap, getJSON, notInDemo, type DriverInfo, type EventInfo, type LapInfo, type SessionInfo, type SessionSel } from "../lib/api";
import { Field, ServerActivity } from "./ui";

export const YEARS = [2026, 2025, 2024, 2023];

interface Props {
  value: SessionSel;
  onChange: (v: SessionSel) => void;
  showDriver?: boolean;
  showLap?: boolean;
  sessions?: string[];          // restrict selectable sessions (e.g. ["R"])
  driverLabel?: string;
  driverOptional?: string;      // label of the "no driver" option, e.g. "Session fastest"
  compact?: boolean;
  // Static demo: whether the page has a saved answer for this driver (null: the "no driver"
  // option) or lap. Choices it doesn't have are greyed out. Always true on the real site.
  driverSaved?: (driver: string | null) => boolean;
  lapSaved?: (lap: number) => boolean;
}

// Cascading selects: year → event → session → driver → lap. Each level fetches from the API.
export function SessionPicker({ value, onChange, showDriver = true, showLap = true, sessions, driverLabel = "Driver", driverOptional, compact,
  driverSaved = () => true, lapSaved = () => true }: Props) {
  const set = (patch: Partial<SessionSel>) => onChange({ ...value, ...patch });
  // What the static demo has, level by level (all true on the real site): a weekend counts if
  // the next list this picker would load for it is saved.
  const yearSaved = (y: number) => demoHas("GET", `/sessions/events?year=${y}`);
  const roundSaved = (r: number) => showDriver
    ? demoHasAny((k) => k.startsWith(`GET /sessions/${value.year}/${r}/`) && k.endsWith("/drivers"))
    : demoHas("GET", `/sessions/${value.year}/${r}`);
  const sessionSaved = (s: string) => !showDriver || demoHas("GET", `/sessions/${value.year}/${value.round}/${s}/drivers`);

  const events = useQuery({ queryKey: ["events", value.year], queryFn: () => getJSON<EventInfo[]>(`/sessions/events?year=${value.year}`), staleTime: 3600e3 });
  const sess = useQuery({
    queryKey: ["sessions", value.year, value.round], enabled: !!value.round, staleTime: 3600e3,
    queryFn: () => getJSON<SessionInfo[]>(`/sessions/${value.year}/${value.round}`),
  });
  const ready = !!value.round && !!value.session;
  const drivers = useQuery({
    queryKey: ["drivers", value.year, value.round, value.session], enabled: ready && showDriver, staleTime: 3600e3,
    queryFn: () => getJSON<DriverInfo[]>(`/sessions/${value.year}/${value.round}/${value.session}/drivers`),
  });
  const laps = useQuery({
    queryKey: ["laps", value.year, value.round, value.session, value.driver], enabled: ready && !!value.driver && showLap, staleTime: 3600e3,
    queryFn: () => getJSON<LapInfo[]>(`/sessions/${value.year}/${value.round}/${value.session}/laps?driver=${value.driver}`),
  });

  // Default to the most recent completed event when the year changes.
  useEffect(() => {
    if (events.data && !value.round) {
      const done = events.data.filter((e) => e.completed && roundSaved(e.round));
      if (done.length) set({ round: done[done.length - 1].round });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [events.data]);

  const sessionOptions = (sess.data ?? []).filter((s) => !sessions || sessions.includes(s.code));
  useEffect(() => {
    const usable = sessionOptions.filter((s) => sessionSaved(s.code));
    if (usable.length && !usable.some((s) => s.code === value.session)) set({ session: usable[usable.length - 1].code, driver: null, lap: null });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sess.data]);

  const failed = [events, sess, drivers, laps].find((q) => q.error)?.error;
  const grid = compact ? "grid-cols-2 sm:grid-cols-4" : "grid-cols-2 lg:grid-cols-5";
  return (
    <div>
    <div className={`grid gap-3 ${grid}`}>
      <Field label="Season">
        <select className="input" value={value.year} onChange={(e) => onChange({ year: +e.target.value, round: null, session: value.session, driver: null, lap: null })}>
          {YEARS.map((y) => <option key={y} value={y} disabled={!yearSaved(y)}>{y}{notInDemo(yearSaved(y))}</option>)}
        </select>
      </Field>
      <Field label="Grand Prix">
        <select className="input" value={value.round ?? ""} onChange={(e) => set({ round: +e.target.value, driver: null, lap: null })}>
          {!events.data && <option>{events.isError ? "unavailable" : "loading…"}</option>}
          {events.data?.map((e) => {
            const saved = !e.completed || roundSaved(e.round);
            return (
              <option key={e.round} value={e.round} disabled={!e.completed || !saved}>
                R{e.round} · {e.name.replace(" Grand Prix", " GP")}{e.completed ? notInDemo(saved) : " (upcoming)"}
              </option>
            );
          })}
        </select>
      </Field>
      <Field label="Session">
        <select className="input" value={value.session} onChange={(e) => set({ session: e.target.value, driver: null, lap: null })}>
          {sessionOptions.map((s) => <option key={s.code} value={s.code} disabled={!sessionSaved(s.code)}>{s.name}{notInDemo(sessionSaved(s.code))}</option>)}
        </select>
      </Field>
      {showDriver && (
        <Field label={driverLabel}>
          <select className="input" value={value.driver ?? ""} onChange={(e) => set({ driver: e.target.value || null, lap: null })}>
            {driverOptional && <option value="" disabled={!driverSaved(null)}>{driverOptional}{notInDemo(driverSaved(null))}</option>}
            {!driverOptional && <option value="">{drivers.isLoading ? "loading… (first load ~15 s)" : "select driver"}</option>}
            {drivers.data?.map((d) => (
              <option key={d.driver} value={d.driver} disabled={!driverSaved(d.driver)}>
                {d.driver} · {d.team} · {fmtLap(d.best_lap_s)}{notInDemo(driverSaved(d.driver))}
              </option>
            ))}
          </select>
        </Field>
      )}
      {showDriver && showLap && (
        <Field label="Lap">
          <select className="input" value={value.lap ?? ""} disabled={!value.driver} onChange={(e) => set({ lap: e.target.value ? +e.target.value : null })}>
            <option value="">Fastest lap</option>
            {laps.data?.filter((l) => l.time_s).map((l) => (
              <option key={l.lap} value={l.lap} disabled={!lapSaved(l.lap)}>
                L{l.lap} · {fmtLap(l.time_s)} · {l.compound?.[0] ?? "?"}{l.tyre_life ? ` (${l.tyre_life})` : ""}{l.pit ? " · pit" : ""}{l.deleted ? " · deleted" : ""}{l.status !== "1" ? " · SC/VSC" : ""}{notInDemo(lapSaved(l.lap))}
              </option>
            ))}
          </select>
        </Field>
      )}
    </div>
    {(drivers.isLoading || events.isLoading) && <div className="mt-2"><ServerActivity /></div>}
    {failed && <p className="mt-2 text-xs text-amber-300" role="alert">{failed instanceof Error ? failed.message : String(failed)}</p>}
    </div>
  );
}
