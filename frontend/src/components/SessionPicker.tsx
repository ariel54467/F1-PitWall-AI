import { useQuery } from "@tanstack/react-query";
import { useEffect } from "react";
import { fmtLap, getJSON, type DriverInfo, type EventInfo, type LapInfo, type SessionInfo, type SessionSel } from "../lib/api";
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
}

// Cascading selects: year → event → session → driver → lap. Each level fetches from the API.
export function SessionPicker({ value, onChange, showDriver = true, showLap = true, sessions, driverLabel = "Driver", driverOptional, compact }: Props) {
  const set = (patch: Partial<SessionSel>) => onChange({ ...value, ...patch });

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
      const done = events.data.filter((e) => e.completed);
      if (done.length) set({ round: done[done.length - 1].round });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [events.data]);

  const sessionOptions = (sess.data ?? []).filter((s) => !sessions || sessions.includes(s.code));
  useEffect(() => {
    if (sessionOptions.length && !sessionOptions.some((s) => s.code === value.session)) set({ session: sessionOptions[sessionOptions.length - 1].code, driver: null, lap: null });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sess.data]);

  const failed = [events, sess, drivers, laps].find((q) => q.error)?.error;
  const grid = compact ? "grid-cols-2 sm:grid-cols-4" : "grid-cols-2 lg:grid-cols-5";
  return (
    <div>
    <div className={`grid gap-3 ${grid}`}>
      <Field label="Season">
        <select className="input" value={value.year} onChange={(e) => onChange({ year: +e.target.value, round: null, session: value.session, driver: null, lap: null })}>
          {YEARS.map((y) => <option key={y}>{y}</option>)}
        </select>
      </Field>
      <Field label="Grand Prix">
        <select className="input" value={value.round ?? ""} onChange={(e) => set({ round: +e.target.value, driver: null, lap: null })}>
          {!events.data && <option>{events.isError ? "unavailable" : "loading…"}</option>}
          {events.data?.map((e) => (
            <option key={e.round} value={e.round} disabled={!e.completed}>R{e.round} · {e.name.replace(" Grand Prix", " GP")}{e.completed ? "" : " (upcoming)"}</option>
          ))}
        </select>
      </Field>
      <Field label="Session">
        <select className="input" value={value.session} onChange={(e) => set({ session: e.target.value, driver: null, lap: null })}>
          {sessionOptions.map((s) => <option key={s.code} value={s.code}>{s.name}</option>)}
        </select>
      </Field>
      {showDriver && (
        <Field label={driverLabel}>
          <select className="input" value={value.driver ?? ""} onChange={(e) => set({ driver: e.target.value || null, lap: null })}>
            {driverOptional && <option value="">{driverOptional}</option>}
            {!driverOptional && <option value="">{drivers.isLoading ? "loading… (first load ~15 s)" : "select driver"}</option>}
            {drivers.data?.map((d) => (
              <option key={d.driver} value={d.driver}>{d.driver} · {d.team} · {fmtLap(d.best_lap_s)}</option>
            ))}
          </select>
        </Field>
      )}
      {showDriver && showLap && (
        <Field label="Lap">
          <select className="input" value={value.lap ?? ""} disabled={!value.driver} onChange={(e) => set({ lap: e.target.value ? +e.target.value : null })}>
            <option value="">Fastest lap</option>
            {laps.data?.filter((l) => l.time_s).map((l) => (
              <option key={l.lap} value={l.lap}>
                L{l.lap} · {fmtLap(l.time_s)} · {l.compound?.[0] ?? "?"}{l.tyre_life ? ` (${l.tyre_life})` : ""}{l.pit ? " · pit" : ""}{l.deleted ? " · deleted" : ""}{l.status !== "1" ? " · SC/VSC" : ""}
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
