import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Chart } from "../components/Chart";
import { SessionPicker } from "../components/SessionPicker";
import { Card, ErrorBox, Field, FileInput, Loading, Stat, Tabs } from "../components/ui";
import { fmtLap, getJSON, postForm, postJSON, signed, type DriverInfo, type LapInfo, type SessionSel } from "../lib/api";

interface Summary { lap_time: number; full_throttle_pct: number; braking_pct: number; coasting_pct: number; top_speed: number; avg_speed: number; brake_events: number }
interface Cause { feature: string; seconds: number | null; share: number | null; tip: string }
interface Compare {
  user: { label: string; summary: Summary }; ref: { label: string; summary: Summary }; lap_delta: number;
  trace: { distance: number; delta: number; speed_user: number; speed_ref: number; throttle_user: number; throttle_ref: number; brake_user: number; brake_ref: number; x?: number; y?: number }[];
  corners: Record<string, any>[]; markers: { label: string; distance: number; x: number; y: number }[];
  recommendations: { corner: string; time_lost: number; causes: Cause[]; headline: string }[];
  model_used: boolean; model_metrics: Record<string, any> | null; warnings?: string[];
}

export default function DrivingCoach() {
  const [source, setSource] = useState<"session" | "upload">("session");
  const [sel, setSel] = useState<SessionSel>({ year: 2026, round: null, session: "Q", driver: null, lap: null });
  const [refDriver, setRefDriver] = useState("");
  const [refLap, setRefLap] = useState<number | null>(null);
  const [file, setFile] = useState<File | null>(null);

  const ready = !!sel.round && !!sel.session;
  const drivers = useQuery({ queryKey: ["drivers", sel.year, sel.round, sel.session], enabled: ready, staleTime: 3600e3,
    queryFn: () => getJSON<DriverInfo[]>(`/sessions/${sel.year}/${sel.round}/${sel.session}/drivers`) });
  const refLaps = useQuery({ queryKey: ["laps", sel.year, sel.round, sel.session, refDriver], enabled: ready && !!refDriver, staleTime: 3600e3,
    queryFn: () => getJSON<LapInfo[]>(`/sessions/${sel.year}/${sel.round}/${sel.session}/laps?driver=${refDriver}`) });

  const compare = useMutation({
    mutationFn: () => source === "session"
      ? postJSON<Compare>("/telemetry/compare", { year: sel.year, round: sel.round, session: sel.session, driver: sel.driver, lap: sel.lap, ref_driver: refDriver || null, ref_lap: refLap })
      : postForm<Compare>("/telemetry/compare-upload", { file: file!, year: sel.year, round: sel.round!, session: sel.session, ref_driver: refDriver, ref_lap: refLap }),
  });
  const canRun = ready && (source === "session" ? !!sel.driver : !!file);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white">Driving coach</h1>
          <p className="text-sm text-muted">Corner-by-corner comparison with a reference lap. A SHAP-explained model splits each corner's time loss into causes.</p>
        </div>
        <Tabs value={source} onChange={setSource} options={[{ value: "session", label: "Real lap" }, { value: "upload", label: "Upload my lap" }]} />
      </div>

      <Card>
        <div className="space-y-4">
          <div>
            <div className="label mb-2">{source === "session" ? "Lap to analyse" : "Session (circuit + reference)"}</div>
            <SessionPicker value={sel} onChange={setSel} showDriver={source === "session"} />
          </div>
          {source === "upload" && <FileInput onFile={setFile} label={file ? file.name : "Choose telemetry CSV (Distance, Speed, Throttle, Brake…)"} />}
          <div className="grid gap-3 sm:grid-cols-[1fr_1fr_auto] sm:items-end">
            <Field label="Reference driver">
              <select className="input" value={refDriver} onChange={(e) => { setRefDriver(e.target.value); setRefLap(null); }}>
                <option value="">Session fastest lap</option>
                {drivers.data?.map((d) => <option key={d.driver} value={d.driver}>{d.driver} · {fmtLap(d.best_lap_s)}</option>)}
              </select>
            </Field>
            <Field label="Reference lap">
              <select className="input" value={refLap ?? ""} disabled={!refDriver} onChange={(e) => setRefLap(e.target.value ? +e.target.value : null)}>
                <option value="">Fastest</option>
                {refLaps.data?.filter((l) => l.time_s).map((l) => <option key={l.lap} value={l.lap}>L{l.lap} · {fmtLap(l.time_s)}</option>)}
              </select>
            </Field>
            <button className="btn" disabled={!canRun || compare.isPending} onClick={() => compare.mutate()}>
              {compare.isPending ? "Analysing…" : "Analyse lap"}
            </button>
          </div>
        </div>
      </Card>

      <ErrorBox error={compare.error} />
      {compare.isPending && <Loading text="Fetching telemetry and comparing corners…" />}
      {compare.data && <Result c={compare.data} />}
    </div>
  );
}

function Result({ c }: { c: Compare }) {
  const u = c.user.summary, r = c.ref.summary;
  return (
    <div className="space-y-5">
      {c.warnings?.map((w) => <p key={w} className="text-xs text-amber-300">{w}</p>)}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <Stat label="Your lap" value={fmtLap(u.lap_time)} hint={c.user.label} />
        <Stat label="Reference" value={fmtLap(r.lap_time)} hint={c.ref.label} />
        <Stat label="Gap" value={`${signed(c.lap_delta)}s`} tone={c.lap_delta > 0 ? "bad" : "good"} />
        <Stat label="Full throttle" value={`${u.full_throttle_pct}%`} hint={`ref ${r.full_throttle_pct}%`} />
        <Stat label="Coasting" value={`${u.coasting_pct}%`} hint={`ref ${r.coasting_pct}%`} tone={u.coasting_pct > r.coasting_pct + 1 ? "bad" : undefined} />
      </div>

      <div className="grid gap-5 lg:grid-cols-[1.1fr_1fr]">
        <Card title="Where you lose time" subtitle={c.model_used ? "Ranked by measured corner loss; causes from SHAP attribution." : "Corner model not trained: causes from rule-based differences."}>
          {c.recommendations.length === 0 && <p className="text-sm text-muted">No corner costs more than 0.03 s. This lap is on the reference's pace.</p>}
          <div className="space-y-3">
            {c.recommendations.map((rec) => (
              <div key={rec.corner} className="rounded-lg bg-panel2 p-3">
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
              </div>
            ))}
          </div>
        </Card>
        <TrackMap c={c} />
      </div>

      <Traces c={c} />
      <CornerTable c={c} />
    </div>
  );
}

function TrackMap({ c }: { c: Compare }) {
  const pts = c.trace.filter((p) => p.x !== undefined && p.x !== null);
  if (!pts.length) return null;
  // Local loss rate: change of the gap over the next ~50 m (red = losing time there).
  const rate = pts.map((p, i) => (pts[Math.min(i + 5, pts.length - 1)].delta - p.delta));
  const lim = Math.max(0.02, ...rate.map(Math.abs)) * 0.8;
  return (
    <Card title="Track map" subtitle="Red = losing time to the reference, blue = gaining.">
      <Chart height={360} data={[
        { x: pts.map((p) => p.x), y: pts.map((p) => p.y), mode: "markers", marker: { size: 5, color: rate, colorscale: "RdBu", reversescale: true, cmin: -lim, cmax: lim }, hoverinfo: "skip", showlegend: false },
        { x: c.markers.map((m) => m.x), y: c.markers.map((m) => m.y), mode: "text", text: c.markers.map((m) => m.label), textfont: { size: 10, color: "#e6e9ee" }, hoverinfo: "skip", showlegend: false },
      ]} layout={{ xaxis: { visible: false, scaleanchor: "y" }, yaxis: { visible: false }, margin: { l: 8, r: 8, t: 8, b: 8 }, hovermode: false }} />
    </Card>
  );
}

function Traces({ c }: { c: Compare }) {
  const d = c.trace.map((p) => p.distance);
  const shapes = c.markers.map((m) => ({ type: "line", x0: m.distance, x1: m.distance, yref: "paper", y0: 0, y1: 1, line: { color: "#2d3440", width: 1, dash: "dot" } }));
  const annotations = c.markers.map((m) => ({ x: m.distance, y: 1.02, yref: "paper", text: m.label, showarrow: false, font: { size: 9, color: "#8b95a3" } }));
  const you = "#e10600", ref = "#7dd3fc";
  return (
    <Card title="Telemetry" subtitle={`${c.user.label} (red) vs ${c.ref.label} (blue)`}>
      <Chart height={640} data={[
        { x: d, y: c.trace.map((p) => p.delta), name: "Gap (s)", line: { color: "#fbbf24", width: 2 }, yaxis: "y" },
        { x: d, y: c.trace.map((p) => p.speed_user), name: "Speed you", line: { color: you, width: 1.6 }, yaxis: "y2" },
        { x: d, y: c.trace.map((p) => p.speed_ref), name: "Speed ref", line: { color: ref, width: 1.6 }, yaxis: "y2" },
        { x: d, y: c.trace.map((p) => p.throttle_user), name: "Throttle you", line: { color: you, width: 1.2 }, yaxis: "y3", showlegend: false },
        { x: d, y: c.trace.map((p) => p.throttle_ref), name: "Throttle ref", line: { color: ref, width: 1.2 }, yaxis: "y3", showlegend: false },
        { x: d, y: c.trace.map((p) => p.brake_user), name: "Brake you", line: { color: you, width: 1, shape: "hv" }, fill: "tozeroy", yaxis: "y4", showlegend: false },
        { x: d, y: c.trace.map((p) => -p.brake_ref), name: "Brake ref", line: { color: ref, width: 1, shape: "hv" }, fill: "tozeroy", yaxis: "y4", showlegend: false },
      ]} layout={{
        shapes, annotations, margin: { l: 56, r: 16, t: 40, b: 40 },
        xaxis: { title: { text: "Distance (m)" }, anchor: "y4" },
        yaxis: { domain: [0.8, 1], title: { text: "Gap s" } },
        yaxis2: { domain: [0.36, 0.76], title: { text: "km/h" } },
        yaxis3: { domain: [0.14, 0.32], title: { text: "Thr %" }, range: [-5, 105] },
        yaxis4: { domain: [0, 0.1], title: { text: "Brk" }, range: [-1.1, 1.1], showticklabels: false },
      }} />
    </Card>
  );
}

function CornerTable({ c }: { c: Compare }) {
  // Braking point 0 = no braking; throttle points before the corner = never lifted ("flat").
  const fmt = (k: string, v: number | null, unit: string, digits: number) => {
    if (v === null || v === undefined) return "–";
    if (k === "brake_point" && v === 0) return "–";
    if ((k === "throttle_on" || k === "full_throttle") && v < 0) return "flat";
    return `${v.toFixed(digits)}${unit}`;
  };
  const cell = (row: Record<string, any>, k: string, unit = "", digits = 0) => (
    <td className="mono whitespace-nowrap">{fmt(k, row[`user_${k}`], unit, digits)} <span className="text-muted">/ {fmt(k, row[`ref_${k}`], unit, digits)}</span></td>
  );
  return (
    <Card title="Corner breakdown" subtitle="You / reference. Braking point = metres before the corner marker; throttle = metres after it.">
      <div className="overflow-x-auto">
        <table className="data">
          <thead><tr><th>Corner</th><th>Time</th><th>Brake point</th><th>Entry</th><th>Min speed</th><th>Throttle on</th><th>Full throttle</th><th>Coast</th><th>Exit</th></tr></thead>
          <tbody>
            {c.corners.map((row) => (
              <tr key={row.corner}>
                <td className="font-semibold text-white">{row.corner}</td>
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
