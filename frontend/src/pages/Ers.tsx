import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { Chart } from "../components/Chart";
import { SessionPicker } from "../components/SessionPicker";
import { Card, ErrorBox, Field, FileInput, Loading, Recommendations, SimBadge, Stat, Tabs } from "../components/ui";
import { postForm, postJSON, type SessionSel } from "../lib/api";

interface Point { distance: number; speed_kmh: number; deploy_kw: number; harvest_kw: number; soc_mj: number; mode: string; value_ms_per_100kj: number; x?: number; y?: number }
interface ErsResult {
  lap: string; mode: string; rules: Record<string, any>;
  totals: { deployed_mj: number; harvested_braking_mj: number; harvested_clipping_mj: number; soc_start_mj: number; soc_end_mj: number; time_gain_s: number; naive_gain_s: number; improvement_vs_naive_s: number; value_of_100kj_s: number | null };
  zones: { type: "deploy" | "harvest" | "clip"; start_m: number; end_m: number; energy_kj: number; label: string }[];
  trace: Point[]; recommendations: string[]; warnings?: string[];
}

const ZONE_COLOR = { deploy: "#22c55e", harvest: "#38bdf8", clip: "#a78bfa" };

export default function Ers() {
  const [source, setSource] = useState<"session" | "upload">("session");
  const [sel, setSel] = useState<SessionSel>({ year: 2026, round: null, session: "Q", driver: null, lap: null });
  const [preset, setPreset] = useState<"auto" | "2022-2025" | "2026">("auto");
  const [mode, setMode] = useState<"race" | "quali">("race");
  const [file, setFile] = useState<File | null>(null);

  const presetValue = preset === "auto" ? (sel.year >= 2026 ? "2026" : "2022-2025") : preset;
  const run = useMutation({
    mutationFn: () => source === "session"
      ? postJSON<ErsResult>("/ers/optimise", { year: sel.year, round: sel.round, session: sel.session, driver: sel.driver, lap: sel.lap, preset: presetValue, mode })
      : postForm<ErsResult>("/ers/optimise-upload", { file: file!, preset: presetValue, mode, year: sel.round ? sel.year : undefined, round: sel.round ?? undefined, session: sel.round ? sel.session : undefined }),
  });
  const canRun = source === "session" ? !!sel.round : !!file;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-3"><h1 className="text-2xl font-bold text-white">ERS deployment</h1><SimBadge /></div>
          <p className="text-sm text-muted">Linear program: where to spend and recover battery energy on this lap to minimise lap time, under the FIA energy rules.</p>
        </div>
        <Tabs value={source} onChange={setSource} options={[{ value: "session", label: "Real lap" }, { value: "upload", label: "Upload my lap" }]} />
      </div>

      <Card>
        <div className="space-y-4">
          <SessionPicker value={sel} onChange={setSel} showDriver={source === "session"} driverOptional={source === "session" ? "Session fastest lap" : undefined} />
          {source === "upload" && <FileInput onFile={setFile} label={file ? file.name : "Choose telemetry CSV (the session above is only used for corner names)"} />}
          <div className="grid gap-3 sm:grid-cols-[1fr_1fr_auto] sm:items-end">
            <Field label="Energy rules">
              <select className="input" value={preset} onChange={(e) => setPreset(e.target.value as typeof preset)}>
                <option value="auto">Auto (from season): {sel.year >= 2026 ? "2026" : "2022–2025"}</option>
                <option value="2022-2025">2022–2025: 120 kW MGU-K + MGU-H</option>
                <option value="2026">2026: 350 kW MGU-K, no MGU-H</option>
              </select>
            </Field>
            <Field label="Mode">
              <select className="input" value={mode} onChange={(e) => setMode(e.target.value as typeof mode)}>
                <option value="race">Race (energy-neutral lap)</option>
                <option value="quali">Qualifying (full battery, empty it)</option>
              </select>
            </Field>
            <button className="btn" disabled={!canRun || run.isPending} onClick={() => run.mutate()}>{run.isPending ? "Optimising…" : "Optimise ERS"}</button>
          </div>
        </div>
      </Card>

      <ErrorBox error={run.error} />
      {run.isPending && <Loading text="Building the energy model and solving the LP…" />}
      {run.data && <Result r={run.data} />}
    </div>
  );
}

function Result({ r }: { r: ErsResult }) {
  const t = r.totals;
  const d = r.trace.map((p) => p.distance);
  return (
    <div className="space-y-5">
      {r.warnings?.map((w) => <p key={w} className="text-xs text-amber-300">{w}</p>)}
      <p className="text-sm text-muted">{r.lap} · {r.rules.name} rules · {r.mode} mode</p>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <Stat label="Lap time from ERS" value={`−${t.time_gain_s.toFixed(2)}s`} tone="good" hint="vs no deployment" />
        <Stat label="vs naive deploy" value={`−${t.improvement_vs_naive_s.toFixed(2)}s`} tone="good" hint={`naive: −${t.naive_gain_s.toFixed(2)}s`} />
        <Stat label="Deployed" value={`${t.deployed_mj.toFixed(2)} MJ`} />
        <Stat label="Harvested" value={`${(t.harvested_braking_mj + t.harvested_clipping_mj).toFixed(2)} MJ`} hint={`${t.harvested_clipping_mj.toFixed(2)} MJ at full throttle`} />
        <Stat label="Battery" value={`${t.soc_start_mj.toFixed(1)} → ${t.soc_end_mj.toFixed(1)} MJ`} />
      </div>
      <div className="grid gap-5 lg:grid-cols-[1fr_1fr]">
        <Card title="Recommendations"><Recommendations items={r.recommendations} /></Card>
        <TrackMap r={r} />
      </div>
      <Card title="Energy plan along the lap" subtitle="Green = deploy, blue = harvest under braking, purple = harvest at full throttle (super-clipping).">
        <Chart height={520} data={[
          { x: d, y: r.trace.map((p) => p.speed_kmh), name: "Speed", line: { color: "#c4cad3", width: 1.5 }, yaxis: "y3" },
          { x: d, y: r.trace.map((p) => p.deploy_kw), name: "Deploy kW", type: "bar", marker: { color: ZONE_COLOR.deploy }, yaxis: "y2" },
          { x: d, y: r.trace.map((p) => -p.harvest_kw), name: "Harvest kW", type: "bar", marker: { color: r.trace.map((p) => (p.mode === "full" ? ZONE_COLOR.clip : ZONE_COLOR.harvest)) }, yaxis: "y2" },
          { x: d, y: r.trace.map((p) => p.soc_mj), name: "Battery MJ", line: { color: "#fbbf24", width: 2 }, yaxis: "y" },
        ]} layout={{
          barmode: "overlay", bargap: 0, margin: { l: 56, r: 16, t: 36, b: 40 },
          xaxis: { title: { text: "Distance (m)" } },
          yaxis: { domain: [0, 0.26], title: { text: "SOC MJ" }, rangemode: "tozero" },
          yaxis2: { domain: [0.32, 0.64], title: { text: "kW" } },
          yaxis3: { domain: [0.7, 1], title: { text: "km/h" } },
        }} />
      </Card>
      <Card title="Zones">
        <div className="overflow-x-auto">
          <table className="data">
            <thead><tr><th>Type</th><th>Where</th><th>Distance</th><th>Energy</th></tr></thead>
            <tbody>
              {[...r.zones].sort((a, b) => a.start_m - b.start_m).map((z, i) => (
                <tr key={i}>
                  <td><span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: ZONE_COLOR[z.type] }} /> {z.type === "clip" ? "harvest (full throttle)" : z.type}</td>
                  <td>{z.label}</td><td className="mono">{z.start_m}–{z.end_m} m</td><td className="mono">{z.energy_kj} kJ</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

function TrackMap({ r }: { r: ErsResult }) {
  const pts = r.trace.filter((p) => p.x !== undefined && p.x !== null);
  if (!pts.length) return null;
  const color = pts.map((p) => (p.deploy_kw > 1 ? ZONE_COLOR.deploy : p.harvest_kw > 1 ? (p.mode === "full" ? ZONE_COLOR.clip : ZONE_COLOR.harvest) : "#3a424e"));
  return (
    <Card title="Track map">
      <Chart height={340} data={[{ x: pts.map((p) => p.x), y: pts.map((p) => p.y), mode: "markers", marker: { size: 6, color }, hoverinfo: "skip", showlegend: false }]}
        layout={{ xaxis: { visible: false, scaleanchor: "y" }, yaxis: { visible: false }, margin: { l: 8, r: 8, t: 8, b: 8 }, hovermode: false }} />
    </Card>
  );
}
