import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Chart } from "../components/Chart";
import { SessionPicker } from "../components/SessionPicker";
import { Card, ErrorBox, Field, FileInput, Loading, Stat, Tabs } from "../components/ui";
import { DEMO, DEMO_MISSING, DEMO_QUALI, demoHas, fmtLap, getJSON, notInDemo, postForm, postJSON, signed, type DriverInfo, type LapInfo, type SessionSel } from "../lib/api";
import { readNum, readSessionSel, readStr, sessionSelParams, useInitialParams, useUrlSync } from "../lib/urlState";

interface Summary { lap_time: number; full_throttle_pct: number; braking_pct: number; coasting_pct: number; top_speed: number; avg_speed: number; brake_events: number }
interface Cause { feature: string; seconds: number | null; share: number | null; tip: string }
interface CornerRow {
  corner: string; start: number; end: number; time_lost: number; has_apex?: boolean;
  user_flat?: boolean; ref_flat?: boolean; [key: string]: string | number | boolean | null | undefined;
}
interface TracePoint { distance: number; delta: number; speed_user: number; speed_ref: number; throttle_user: number; throttle_ref: number; brake_user: number; brake_ref: number; x?: number; y?: number }
export interface Compare {
  user: { label: string; name?: string; summary: Summary }; ref: { label: string; name?: string; summary: Summary }; lap_delta: number;
  trace: TracePoint[]; corners: CornerRow[]; markers: { label: string; distance: number; x: number; y: number }[];
  recommendations: { corner: string; time_lost: number; causes: Cause[]; headline: string }[];
  model_used: boolean; model_metrics: Record<string, number> | null; warnings?: string[];
}

const YOU = "#e10600", REF = "#7dd3fc";

export default function DrivingCoach() {
  const init = useInitialParams();
  const [source, setSource] = useState<"session" | "upload">(init.get("src") === "upload" ? "upload" : "session");
  const [sel, setSel] = useState<SessionSel>(() => readSessionSel(init, DEMO ? DEMO_QUALI : { year: 2026, round: null, session: "Q", driver: null, lap: null }));
  const [refDriver, setRefDriver] = useState(readStr(init, "ref_driver") ?? "");
  const [refLap, setRefLap] = useState<number | null>(readNum(init, "ref_lap"));
  const [file, setFile] = useState<File | null>(null);
  const [ran, setRan] = useState(false);   // the URL says "go" only while it matches what is shown

  const ready = !!sel.round && !!sel.session;
  const drivers = useQuery({ queryKey: ["drivers", sel.year, sel.round, sel.session], enabled: ready, staleTime: 3600e3,
    queryFn: () => getJSON<DriverInfo[]>(`/sessions/${sel.year}/${sel.round}/${sel.session}/drivers`) });
  const refLaps = useQuery({ queryKey: ["laps", sel.year, sel.round, sel.session, refDriver], enabled: ready && !!refDriver, staleTime: 3600e3,
    queryFn: () => getJSON<LapInfo[]>(`/sessions/${sel.year}/${sel.round}/${sel.session}/laps?driver=${refDriver}`) });

  type Body = { year: number; round: number | null; session: string; driver: string | null; lap: number | null; ref_driver: string | null; ref_lap: number | null };
  const body = (change: Partial<Body> = {}): Body => ({ year: sel.year, round: sel.round, session: sel.session, driver: sel.driver, lap: sel.lap, ref_driver: refDriver || null, ref_lap: refLap, ...change });
  // Static demo: is this comparison (the current one, or with one choice changed) saved?
  const saved = (change: Partial<Body> = {}) => demoHas("POST", "/telemetry/compare", body(change));
  const compare = useMutation({
    mutationFn: () => source === "session"
      ? postJSON<Compare>("/telemetry/compare", body())
      : postForm<Compare>("/telemetry/compare-upload", { file: file!, year: sel.year, round: sel.round!, session: sel.session, ref_driver: refDriver, ref_lap: refLap }),
    onSuccess: () => setRan(source === "session"),
  });
  const canRun = ready && (source === "session" ? !!sel.driver : !!file);
  const inDemo = source !== "session" || !canRun || saved();   // only false in the demo, via a link
  const refSaved = (driver: string | null) => !sel.driver || saved({ ref_driver: driver, ref_lap: null });

  useUrlSync({ ...sessionSelParams(sel, "", source === "session"), ref_driver: refDriver, ref_lap: refLap,
    src: source === "upload" ? "upload" : null, go: ran });

  // A shared link with go=1 re-runs its analysis once on open. Scheduled rather than called
  // directly: React's dev StrictMode mounts twice, and a mutation started on the first mount
  // would lose its observer.
  const autoRan = useRef(false);
  useEffect(() => {
    if (autoRan.current || init.get("go") !== "1" || source !== "session" || !canRun) return;
    const id = setTimeout(() => { autoRan.current = true; compare.mutate(); }, 0);
    return () => clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [canRun]);

  const changed = () => setRan(false);
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white">Driving coach</h1>
          <p className="text-sm text-muted">Corner-by-corner comparison with a reference lap. A SHAP-explained model splits each corner's time loss into causes.</p>
        </div>
        <Tabs label="Lap source" value={source} onChange={(v) => { setSource(v); changed(); }} options={[{ value: "session", label: "Real lap" }, { value: "upload", label: "Upload my lap" }]} />
      </div>

      <Card>
        <div className="space-y-4">
          <div>
            <div className="label mb-2">{source === "session" ? "Lap to analyse" : "Session (circuit + reference)"}</div>
            <SessionPicker value={sel} onChange={(v) => { setSel(v); changed(); }} showDriver={source === "session"}
              driverSaved={(d) => saved({ driver: d, lap: null })} lapSaved={(l) => saved({ lap: l })} />
          </div>
          {source === "upload" && <FileInput onFile={(f) => { setFile(f); changed(); }} label={file ? file.name : "Choose telemetry CSV (Distance, Speed, Throttle, Brake…)"} />}
          <div className="grid gap-3 sm:grid-cols-[1fr_1fr_auto] sm:items-end">
            <Field label="Reference driver">
              <select className="input" value={refDriver} onChange={(e) => { setRefDriver(e.target.value); setRefLap(null); changed(); }}>
                <option value="" disabled={!refSaved(null)}>Session fastest lap{notInDemo(refSaved(null))}</option>
                {drivers.data?.map((d) => (
                  <option key={d.driver} value={d.driver} disabled={!refSaved(d.driver)}>{d.driver} · {fmtLap(d.best_lap_s)}{notInDemo(refSaved(d.driver))}</option>
                ))}
              </select>
            </Field>
            <Field label="Reference lap">
              <select className="input" value={refLap ?? ""} disabled={!refDriver} onChange={(e) => { setRefLap(e.target.value ? +e.target.value : null); changed(); }}>
                <option value="">Fastest</option>
                {refLaps.data?.filter((l) => l.time_s).map((l) => (
                  <option key={l.lap} value={l.lap} disabled={!saved({ ref_lap: l.lap })}>L{l.lap} · {fmtLap(l.time_s)}{notInDemo(saved({ ref_lap: l.lap }))}</option>
                ))}
              </select>
            </Field>
            <button className="btn" disabled={!canRun || !inDemo || compare.isPending} onClick={() => compare.mutate()}>
              {compare.isPending ? "Analysing…" : "Analyse lap"}
            </button>
          </div>
          {!inDemo && !compare.error && <p className="text-xs text-amber-300">{DEMO_MISSING}</p>}
        </div>
      </Card>

      <ErrorBox error={compare.error} />
      {compare.isPending && <Loading activity text="Fetching telemetry and comparing corners…" />}
      {compare.data && <Result c={compare.data} shareable={ran} />}
    </div>
  );
}

function CopyLink() {
  const [done, setDone] = useState(false);
  return (
    <button className="btn btn-ghost !px-3 !py-1.5 text-xs" onClick={() => {
      navigator.clipboard?.writeText(window.location.href).then(() => { setDone(true); setTimeout(() => setDone(false), 1500); });
    }}>{done ? "Link copied" : "Copy link to this analysis"}</button>
  );
}

export function Result({ c, shareable }: { c: Compare; shareable: boolean }) {
  const u = c.user.summary, r = c.ref.summary;
  const you = c.user.name ?? "You", ref = c.ref.name ?? "Reference";
  const [focus, setFocus] = useState<string | null>(null);
  const focused = c.corners.find((row) => row.corner === focus) ?? null;
  const toggle = (corner: string) => setFocus((f) => (f === corner ? null : corner));
  return (
    <div className="space-y-5">
      {c.warnings?.map((w) => <p key={w} className="text-xs text-amber-300">{w}</p>)}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <Stat label={you} value={fmtLap(u.lap_time)} hint={c.user.label} />
        <Stat label={`${ref} (reference)`} value={fmtLap(r.lap_time)} hint={c.ref.label} />
        <Stat label="Gap" value={`${signed(c.lap_delta)}s`} tone={c.lap_delta > 0 ? "bad" : "good"} />
        <Stat label="Full throttle" value={`${u.full_throttle_pct}%`} hint={`${ref} ${r.full_throttle_pct}%`} />
        <Stat label="Coasting" value={`${u.coasting_pct}%`} hint={`${ref} ${r.coasting_pct}%`} tone={u.coasting_pct > r.coasting_pct + 1 ? "bad" : undefined} />
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
        <Card title="Where the time goes" right={shareable ? <CopyLink /> : undefined}
          subtitle={c.model_used ? "Ranked by measured corner loss; causes from SHAP attribution. Click a corner to zoom in on it." : "Corner model not trained: causes from rule-based differences."}>
          {c.recommendations.length === 0 && <p className="text-sm text-muted">No corner costs more than 0.03 s. This lap is on the reference's pace.</p>}
          <div className="space-y-3">
            {c.recommendations.map((rec) => (
              <button key={rec.corner} type="button" onClick={() => toggle(rec.corner)}
                className={`block w-full rounded-lg bg-panel2 p-3 text-left transition hover:ring-1 hover:ring-accent/60 ${focus === rec.corner ? "ring-1 ring-accent" : ""}`}>
                <div className="flex items-baseline justify-between">
                  <span className="font-semibold text-white">{rec.corner}</span>
                  <span className="mono text-sm text-bad">+{rec.time_lost.toFixed(3)}s</span>
                </div>
                <ul className="mt-2 space-y-1.5">
                  {rec.causes.map((cause) => (
                    <li key={cause.feature} className="text-sm">
                      <div className="flex justify-between gap-2"><span>{cause.tip[0].toUpperCase() + cause.tip.slice(1)}</span>
                        {cause.seconds !== null && <span className="mono shrink-0 text-xs text-muted">{cause.seconds.toFixed(3)}s</span>}</div>
                      {cause.share !== null && <div className="mt-1 h-1 rounded bg-edge"><div className="h-1 rounded bg-accent" style={{ width: `${Math.min(100, cause.share * 100)}%` }} /></div>}
                    </li>
                  ))}
                  {rec.causes.length === 0 && <li className="text-sm text-muted">Small differences spread across the corner.</li>}
                </ul>
              </button>
            ))}
          </div>
        </Card>
        <TrackMap c={c} focused={focused} onPick={toggle} you={you} ref_={ref} />
      </div>

      <GapBuildUp c={c} focus={focus} onPick={toggle} />
      <Traces c={c} focused={focused} onClear={() => setFocus(null)} you={you} ref_={ref} />
      <CornerTable c={c} focus={focus} onPick={toggle} you={you} ref_={ref} />
    </div>
  );
}

function cornerAt(c: Compare, distance: number): string | null {
  return c.corners.find((row) => distance >= row.start && distance <= row.end)?.corner ?? null;
}

function TrackMap({ c, focused, onPick, you, ref_ }: { c: Compare; focused: CornerRow | null; onPick: (corner: string) => void; you: string; ref_: string }) {
  const pts = c.trace.filter((p) => p.x !== undefined && p.x !== null);
  if (!pts.length) return null;
  // Local loss rate: change of the gap over the next ~50 m (red = losing time there).
  const rate = pts.map((p, i) => pts[Math.min(i + 5, pts.length - 1)].delta - p.delta);
  const lim = Math.max(0.02, ...rate.map(Math.abs)) * 0.8;
  const text = pts.map((p) => `${cornerAt(c, p.distance) ?? ""} · ${Math.round(p.distance)} m<br>${you} ${Math.round(p.speed_user)} km/h · ${ref_} ${Math.round(p.speed_ref)} km/h<br>gap ${signed(p.delta)} s`);
  const inFocus = focused ? pts.filter((p) => p.distance >= focused.start && p.distance <= focused.end) : [];
  return (
    <Card title="Track map" subtitle="Red = losing time to the reference, blue = gaining. Hover for speeds; click to pick a corner.">
      <Chart height={360} onClick={(e) => { const corner = cornerAt(c, Number(e.points[0]?.customdata)); if (corner) onPick(corner); }} data={[
        { x: pts.map((p) => p.x), y: pts.map((p) => p.y), customdata: pts.map((p) => p.distance), text, mode: "markers",
          marker: { size: 5, color: rate, colorscale: "RdBu", reversescale: true, cmin: -lim, cmax: lim }, hovertemplate: "%{text}<extra></extra>", showlegend: false },
        ...(inFocus.length ? [{ x: inFocus.map((p) => p.x), y: inFocus.map((p) => p.y), mode: "markers", marker: { size: 10, color: "rgba(0,0,0,0)", line: { color: "#ffffff", width: 1.5 } }, hoverinfo: "skip", showlegend: false }] : []),
        { x: c.markers.map((m) => m.x), y: c.markers.map((m) => m.y), mode: "text", text: c.markers.map((m) => m.label), textfont: { size: 10, color: "#e6e9ee" }, hoverinfo: "skip", showlegend: false },
      ]} layout={{ xaxis: { visible: false, scaleanchor: "y" }, yaxis: { visible: false }, margin: { l: 8, r: 8, t: 8, b: 8 }, hovermode: "closest" }} />
    </Card>
  );
}

function GapBuildUp({ c, focus, onPick }: { c: Compare; focus: string | null; onPick: (corner: string) => void }) {
  let cum = 0;
  const labels = c.corners.map((r) => r.corner);
  const bases = c.corners.map((r) => { const b = cum; cum += r.time_lost; return b; });
  const after = bases.map((b, i) => b + c.corners[i].time_lost);
  return (
    <Card title="How the gap builds up" subtitle={`Each bar is one corner: red = time lost, green = time gained, ending at the ${signed(c.lap_delta)} s lap gap. Click a bar to zoom in on that corner.`}>
      <Chart height={240} onClick={(e) => { const x = e.points[0]?.x; if (x !== undefined) onPick(String(x)); }} data={[
        { type: "bar", x: labels, y: c.corners.map((r) => r.time_lost), base: bases, name: "This corner",
          marker: { color: c.corners.map((r) => (r.time_lost > 0 ? "#ef4444" : "#22c55e")), line: { color: labels.map((l) => (l === focus ? "#ffffff" : "rgba(0,0,0,0)")), width: 2 } },
          hovertemplate: "%{x}: %{y:+.3f} s<extra></extra>" },
        { type: "scatter", mode: "lines+markers", x: labels, y: after, name: "Gap so far", line: { color: "#fbbf24", width: 1.5 }, marker: { size: 4 }, hovertemplate: "after %{x}: %{y:+.3f} s<extra></extra>" },
      ]} layout={{ yaxis: { title: { text: "Gap (s)" }, zeroline: true }, hovermode: "closest", bargap: 0.25, margin: { l: 56, r: 16, t: 28, b: 48 } }} />
    </Card>
  );
}

function Traces({ c, focused, onClear, you, ref_ }: { c: Compare; focused: CornerRow | null; onClear: () => void; you: string; ref_: string }) {
  const d = c.trace.map((p) => p.distance);
  const shapes: Record<string, unknown>[] = c.markers.map((m) => ({ type: "line", x0: m.distance, x1: m.distance, yref: "paper", y0: 0, y1: 1, line: { color: "#2d3440", width: 1, dash: "dot" } }));
  if (focused) shapes.push({ type: "rect", x0: focused.start, x1: focused.end, yref: "paper", y0: 0, y1: 1, fillcolor: "rgba(225,6,0,0.07)", line: { width: 0 }, layer: "below" });
  const annotations = c.markers.map((m) => ({ x: m.distance, y: 1.02, yref: "paper", text: m.label, showarrow: false, font: { size: 9, color: "#8b95a3" } }));
  const xaxis: Record<string, unknown> = { title: { text: "Distance (m)" }, anchor: "y4" };
  if (focused) xaxis.range = [focused.start - 30, focused.end + 30];
  return (
    <Card title="Telemetry" subtitle={`${c.user.label} (red) vs ${c.ref.label} (blue)`}
      right={focused ? <button className="btn btn-ghost !px-3 !py-1.5 text-xs" onClick={onClear}>Show the whole lap</button> : undefined}>
      <Chart height={640} data={[
        { x: d, y: c.trace.map((p) => p.delta), name: "Gap (s)", line: { color: "#fbbf24", width: 2 }, yaxis: "y" },
        { x: d, y: c.trace.map((p) => p.speed_user), name: `Speed ${you}`, line: { color: YOU, width: 1.6 }, yaxis: "y2" },
        { x: d, y: c.trace.map((p) => p.speed_ref), name: `Speed ${ref_}`, line: { color: REF, width: 1.6 }, yaxis: "y2" },
        { x: d, y: c.trace.map((p) => p.throttle_user), name: `Throttle ${you}`, line: { color: YOU, width: 1.2 }, yaxis: "y3", showlegend: false },
        { x: d, y: c.trace.map((p) => p.throttle_ref), name: `Throttle ${ref_}`, line: { color: REF, width: 1.2 }, yaxis: "y3", showlegend: false },
        { x: d, y: c.trace.map((p) => p.brake_user), name: `Brake ${you}`, line: { color: YOU, width: 1, shape: "hv" }, fill: "tozeroy", yaxis: "y4", showlegend: false },
        { x: d, y: c.trace.map((p) => -p.brake_ref), name: `Brake ${ref_}`, line: { color: REF, width: 1, shape: "hv" }, fill: "tozeroy", yaxis: "y4", showlegend: false },
      ]} layout={{
        shapes, annotations, margin: { l: 56, r: 16, t: 40, b: 40 }, xaxis,
        yaxis: { domain: [0.8, 1], title: { text: "Gap s" } },
        yaxis2: { domain: [0.36, 0.76], title: { text: "km/h" } },
        yaxis3: { domain: [0.14, 0.32], title: { text: "Thr %" }, range: [-5, 105] },
        yaxis4: { domain: [0, 0.1], title: { text: "Brk" }, range: [-1.1, 1.1], showticklabels: false },
      }} />
    </Card>
  );
}

function CornerTable({ c, focus, onPick, you, ref_ }: { c: Compare; focus: string | null; onPick: (corner: string) => void; you: string; ref_: string }) {
  const [byLoss, setByLoss] = useState(false);
  const rows = byLoss ? [...c.corners].sort((a, b) => b.time_lost - a.time_lost) : c.corners;
  // Braking point 0 = no braking; a corner taken flat out has no throttle pick-up to measure.
  const fmt = (row: CornerRow, who: "user" | "ref", k: string, unit: string) => {
    const v = row[`${who}_${k}`];
    if (v === null || v === undefined || typeof v !== "number") return "–";
    if (k === "brake_point" && v === 0) return "–";
    if ((k === "throttle_on" || k === "full_throttle") && (row[`${who}_flat`] || v < 0)) return "flat";
    return `${v.toFixed(0)}${unit}`;
  };
  const cell = (row: CornerRow, k: string, unit = "") => (
    <td className="mono whitespace-nowrap">{fmt(row, "user", k, unit)} <span className="text-muted">/ {fmt(row, "ref", k, unit)}</span></td>
  );
  return (
    <Card title="Corner breakdown" subtitle={`${you} / ${ref_}. Braking point = metres before the corner marker; throttle = metres after it. * = no slow apex: speed at the corner marker.`}
      right={<Tabs label="Sort corners" value={byLoss ? "loss" : "lap"} onChange={(v) => setByLoss(v === "loss")} options={[{ value: "lap", label: "Lap order" }, { value: "loss", label: "Biggest loss" }]} />}>
      <div className="overflow-x-auto">
        <table className="data">
          <thead><tr><th>Corner</th><th>Time</th><th>Brake point</th><th>Entry</th><th>Min speed</th><th>Throttle on</th><th>Full throttle</th><th>Coast</th><th>Exit</th></tr></thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.corner} onClick={() => onPick(row.corner)} className={`cursor-pointer hover:bg-panel2 ${focus === row.corner ? "bg-panel2" : ""}`}>
                <td className="font-semibold text-white">{row.corner}{row.has_apex === false ? "*" : ""}</td>
                <td className={`mono ${row.time_lost > 0.02 ? "text-bad" : row.time_lost < -0.02 ? "text-good" : ""}`}>{signed(row.time_lost)}</td>
                {cell(row, "brake_point", "m")}{cell(row, "entry_speed")}{cell(row, "min_speed")}
                {cell(row, "throttle_on", "m")}{cell(row, "full_throttle", "m")}{cell(row, "coast", "m")}{cell(row, "exit_speed")}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
