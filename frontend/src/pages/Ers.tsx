import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Chart } from "../components/Chart";
import { SessionPicker } from "../components/SessionPicker";
import { Card, ErrorBox, Field, FileInput, Loading, Recommendations, SimBadge, Stat, Tabs } from "../components/ui";
import { DEMO, DEMO_MISSING, DEMO_QUALI, demoHas, getJSON, notInDemo, postForm, postJSON, type SessionSel } from "../lib/api";
import { readNum, readSessionSel, sessionSelParams, useInitialParams, useUrlSync } from "../lib/urlState";

interface Point {
  distance: number; speed_kmh: number; deploy_kw: number; harvest_kw: number; harvest_brake_kw?: number; harvest_clip_kw?: number;
  naive_deploy_kw?: number; soc_mj: number; mode: string; value_ms_per_100kj: number; x?: number; y?: number;
}
interface Rules { name: string; mgu_k_kw: number; harvest_limit_mj: number; soc_window_mj: number; taper_start_kmh: number | null; taper_end_kmh: number | null; [k: string]: unknown }
interface ErsResult {
  lap: string; mode: string; rules: Rules;
  totals: { deployed_mj: number; harvested_braking_mj: number; harvested_clipping_mj: number; soc_start_mj: number; soc_end_mj: number; time_gain_s: number; naive_gain_s: number; improvement_vs_naive_s: number; value_of_100kj_s: number | null };
  zones: { type: "deploy" | "harvest" | "clip"; start_m: number; end_m: number; energy_kj: number; label: string }[];
  trace: Point[]; recommendations: string[]; warnings?: string[];
}
type Preset = "2022-2025" | "2026";
type Overrides = { mgu_k_kw?: number; harvest_limit_mj?: number; soc_window_mj?: number; taper_start_kmh?: number; taper_end_kmh?: number };

const ZONE_COLOR = { deploy: "#22c55e", harvest: "#38bdf8", clip: "#a78bfa" };
const KNOBS: { key: keyof Overrides; label: string; min: number; max: number; step: number; unit: string }[] = [
  { key: "mgu_k_kw", label: "MGU-K power", min: 50, max: 600, step: 10, unit: "kW" },
  { key: "harvest_limit_mj", label: "Harvest limit per lap", min: 0.5, max: 15, step: 0.5, unit: "MJ" },
  { key: "soc_window_mj", label: "Usable battery", min: 0.5, max: 10, step: 0.5, unit: "MJ" },
  { key: "taper_start_kmh", label: "Deploy fades from", min: 150, max: 400, step: 5, unit: "km/h" },
  { key: "taper_end_kmh", label: "…down to zero at", min: 160, max: 420, step: 5, unit: "km/h" },
];

export default function Ers() {
  const init = useInitialParams();
  const [source, setSource] = useState<"session" | "upload">(init.get("src") === "upload" ? "upload" : "session");
  const [sel, setSel] = useState<SessionSel>(() => readSessionSel(init, DEMO ? DEMO_QUALI : { year: 2026, round: null, session: "Q", driver: null, lap: null }));
  const [preset, setPreset] = useState<"auto" | Preset>((init.get("preset") as Preset) ?? "auto");
  const [mode, setMode] = useState<"race" | "quali">(init.get("mode") === "quali" ? "quali" : "race");
  const [overrides, setOverrides] = useState<Overrides>(() => {
    const o: Overrides = {};
    for (const k of KNOBS) { const v = readNum(init, k.key); if (v !== null) o[k.key] = v; }
    return o;
  });
  const [file, setFile] = useState<File | null>(null);
  const [ran, setRan] = useState(false);

  const presetValue: Preset = preset === "auto" ? (sel.year >= 2026 ? "2026" : "2022-2025") : preset;
  const custom = Object.keys(overrides).length > 0;
  type Body = { year: number; round: number | null; session: string; driver: string | null; lap: number | null; preset: Preset; mode: string; overrides: Overrides | null };
  const body = (change: Partial<Body> = {}): Body => ({ year: sel.year, round: sel.round, session: sel.session, driver: sel.driver, lap: sel.lap,
    preset: presetValue, mode, overrides: custom ? overrides : null, ...change });
  // Static demo: is this plan (the current one, or with one choice changed) saved?
  const saved = (change: Partial<Body> = {}) => demoHas("POST", "/ers/optimise", body(change));
  const run = useMutation({
    mutationFn: () => source === "session"
      ? postJSON<ErsResult>("/ers/optimise", body())
      : postForm<ErsResult>("/ers/optimise-upload", { file: file!, preset: presetValue, mode, year: sel.round ? sel.year : undefined, round: sel.round ?? undefined, session: sel.round ? sel.session : undefined, overrides: custom ? JSON.stringify(overrides) : undefined }),
    onSuccess: () => setRan(source === "session"),
  });
  const canRun = source === "session" ? !!sel.round : !!file;
  const inDemo = source !== "session" || !canRun || saved();   // only false in the demo, via a link
  const changed = () => setRan(false);

  useUrlSync({ ...sessionSelParams(sel, "", source === "session"), preset: preset === "auto" ? null : preset, mode: mode === "race" ? null : mode,
    src: source === "upload" ? "upload" : null, ...overrides, go: ran });
  const autoRan = useRef(false);
  useEffect(() => {   // a shared link with go=1 runs once on open (scheduled: see DrivingCoach)
    if (autoRan.current || init.get("go") !== "1" || source !== "session" || !canRun) return;
    const id = setTimeout(() => { autoRan.current = true; run.mutate(); }, 0);
    return () => clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [canRun]);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-3"><h1 className="text-2xl font-bold text-white">ERS deployment</h1><SimBadge /></div>
          <p className="text-sm text-muted">Linear program: where to spend and recover battery energy on this lap to minimise lap time, under the FIA energy rules.</p>
        </div>
        <Tabs label="Lap source" value={source} onChange={(v) => { setSource(v); changed(); }} options={[{ value: "session", label: "Real lap" }, { value: "upload", label: "Upload my lap" }]} />
      </div>

      <Card>
        <div className="space-y-4">
          <SessionPicker value={sel} onChange={(v) => { setSel(v); changed(); }} showDriver={source === "session"} driverOptional={source === "session" ? "Session fastest lap" : undefined}
            driverSaved={(d) => saved({ driver: d, lap: null })} lapSaved={(l) => saved({ lap: l })} />
          {source === "upload" && <FileInput onFile={(f) => { setFile(f); changed(); }} label={file ? file.name : "Choose telemetry CSV (the session above is only used for corner names)"} />}
          <div className="grid gap-3 sm:grid-cols-[1fr_1fr_auto] sm:items-end">
            <Field label="Energy rules">
              <select className="input" value={preset} onChange={(e) => { setPreset(e.target.value as typeof preset); changed(); }}>
                <option value="auto">Auto (from season): {sel.year >= 2026 ? "2026" : "2022–2025"}</option>
                <option value="2022-2025" disabled={!saved({ preset: "2022-2025" })}>2022–2025: 120 kW MGU-K + MGU-H{notInDemo(saved({ preset: "2022-2025" }))}</option>
                <option value="2026" disabled={!saved({ preset: "2026" })}>2026: 350 kW MGU-K, no MGU-H{notInDemo(saved({ preset: "2026" }))}</option>
              </select>
            </Field>
            <Field label="Mode">
              <select className="input" value={mode} onChange={(e) => { setMode(e.target.value as typeof mode); changed(); }}>
                <option value="race" disabled={!saved({ mode: "race" })}>Race (energy-neutral lap){notInDemo(saved({ mode: "race" }))}</option>
                <option value="quali" disabled={!saved({ mode: "quali" })}>Qualifying (full battery, empty it){notInDemo(saved({ mode: "quali" }))}</option>
              </select>
            </Field>
            <button className="btn" disabled={!canRun || !inDemo || run.isPending} onClick={() => run.mutate()}>{run.isPending ? "Optimising…" : "Optimise ERS"}</button>
          </div>
          {!inDemo && !run.error && <p className="text-xs text-amber-300">{DEMO_MISSING}</p>}
          <RuleKnobs preset={presetValue} overrides={overrides} onChange={(o) => { setOverrides(o); changed(); }} />
        </div>
      </Card>

      <ErrorBox error={run.error} />
      {run.isPending && <Loading activity text="Building the energy model and solving the LP…" />}
      {run.data && <Result r={run.data} />}
    </div>
  );
}

function RuleKnobs({ preset, overrides, onChange }: { preset: Preset; overrides: Overrides; onChange: (o: Overrides) => void }) {
  const presets = useQuery({ queryKey: ["ers-presets"], queryFn: () => getJSON<Record<Preset, Rules>>("/ers/presets"), staleTime: Infinity });
  const base = presets.data?.[preset];
  const count = Object.keys(overrides).length;
  return (
    <details className="rounded-lg border border-edge bg-panel2/40 px-4 py-3" open={count > 0}>
      <summary className="cursor-pointer text-sm font-semibold text-white">
        What if the rules were different?{count > 0 && <span className="ml-2 text-xs font-normal text-amber-300">{count} setting{count > 1 ? "s" : ""} changed</span>}
      </summary>
      <p className="mt-2 text-xs text-muted">Start from the {preset} rules and change any of these, then optimise again. A deploy taper is optional: leave it unset to deploy at full power at any speed.</p>
      {DEMO && <p className="mt-1 text-xs text-amber-300">Each new set of rules needs the PitWall AI server to optimise, so these are off in the static demo.</p>}
      {base && (
        <div className="mt-3 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {KNOBS.map((k) => {
            const presetValue = base[k.key] as number | null;
            const value = overrides[k.key] ?? presetValue;
            return (
              <label key={k.key} className="block">
                <span className="label mb-1 flex justify-between">
                  <span>{k.label}</span>
                  <span className={`mono normal-case ${overrides[k.key] !== undefined ? "text-amber-300" : "text-muted"}`}>{value === null ? "off" : `${value} ${k.unit}`}</span>
                </span>
                <input type="range" min={k.min} max={k.max} step={k.step} value={value ?? k.max} disabled={DEMO}
                  onChange={(e) => onChange({ ...overrides, [k.key]: +e.target.value })} aria-label={k.label} />
              </label>
            );
          })}
        </div>
      )}
      {count > 0 && <button className="btn btn-ghost mt-3 !px-3 !py-1.5 text-xs" onClick={() => onChange({})}>Reset to the {preset} rules</button>}
    </details>
  );
}

function Result({ r }: { r: ErsResult }) {
  const t = r.totals;
  const d = r.trace.map((p) => p.distance);
  const window = r.rules.soc_window_mj;
  const hasSplit = r.trace[0]?.harvest_brake_kw !== undefined;
  return (
    <div className="space-y-5">
      {r.warnings?.map((w) => <p key={w} className="text-xs text-amber-300">{w}</p>)}
      <p className="text-sm text-muted">{r.lap} · {r.rules.name} rules · {r.mode} mode</p>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <Stat label="Lap time from ERS" value={`−${t.time_gain_s.toFixed(2)}s`} tone="good" hint="vs no deployment" />
        <Stat label="vs naive deploy" value={`−${t.improvement_vs_naive_s.toFixed(2)}s`} tone="good" hint={`naive: −${t.naive_gain_s.toFixed(2)}s`} />
        <Stat label="Deployed" value={`${t.deployed_mj.toFixed(2)} MJ`} />
        <Stat label="Harvested" value={`${(t.harvested_braking_mj + t.harvested_clipping_mj).toFixed(2)} MJ`} hint={`${t.harvested_clipping_mj.toFixed(2)} MJ at full throttle`} />
        <Stat label="Battery" value={`${t.soc_start_mj.toFixed(1)} → ${t.soc_end_mj.toFixed(1)} MJ`} hint={`usable window ${window} MJ`} />
      </div>
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <Card title="Recommendations"><Recommendations items={r.recommendations} /></Card>
        <TrackMap r={r} />
      </div>
      <Card title="Energy plan along the lap" subtitle="Green = deploy (dotted outline = the naive plan), blue = harvest under braking, purple = harvest at full throttle (super-clipping). Dashed lines = battery limits.">
        <Chart height={540} data={[
          { x: d, y: r.trace.map((p) => p.speed_kmh), name: "Speed", line: { color: "#c4cad3", width: 1.5 }, yaxis: "y3" },
          { x: d, y: r.trace.map((p) => p.deploy_kw), name: "Deploy", type: "bar", marker: { color: ZONE_COLOR.deploy }, yaxis: "y2" },
          ...(hasSplit ? [
            { x: d, y: r.trace.map((p) => -(p.harvest_brake_kw ?? 0)), name: "Harvest (braking)", type: "bar", marker: { color: ZONE_COLOR.harvest }, yaxis: "y2" },
            { x: d, y: r.trace.map((p) => -(p.harvest_clip_kw ?? 0)), name: "Harvest (full throttle)", type: "bar", marker: { color: ZONE_COLOR.clip }, yaxis: "y2" },
          ] : [
            { x: d, y: r.trace.map((p) => -p.harvest_kw), name: "Harvest", type: "bar", marker: { color: r.trace.map((p) => (p.mode === "full" ? ZONE_COLOR.clip : ZONE_COLOR.harvest)) }, yaxis: "y2" },
          ]),
          ...(r.trace[0]?.naive_deploy_kw !== undefined ? [{ x: d, y: r.trace.map((p) => p.naive_deploy_kw ?? 0), name: "Naive deploy", mode: "lines", line: { color: "#22c55e", width: 1, dash: "dot", shape: "hv" }, yaxis: "y2" }] : []),
          { x: d, y: r.trace.map((p) => p.soc_mj), name: "Battery", line: { color: "#fbbf24", width: 2 }, yaxis: "y" },
        ]} layout={{
          barmode: "relative", bargap: 0, margin: { l: 56, r: 16, t: 36, b: 40 },
          xaxis: { title: { text: "Distance (m)" } },
          yaxis: { domain: [0, 0.26], title: { text: "Battery MJ" }, range: [-0.2, window + 0.3] },
          yaxis2: { domain: [0.32, 0.64], title: { text: "kW" } },
          yaxis3: { domain: [0.7, 1], title: { text: "km/h" } },
          shapes: [0, window].map((y) => ({ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: y, y1: y, line: { color: "#8b95a3", width: 1, dash: "dash" } })),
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
  const text = pts.map((p) => `${Math.round(p.distance)} m · ${Math.round(p.speed_kmh)} km/h<br>${p.deploy_kw > 1 ? `deploy ${Math.round(p.deploy_kw)} kW` : p.harvest_kw > 1 ? `harvest ${Math.round(p.harvest_kw)} kW` : "no ERS"} · battery ${p.soc_mj.toFixed(2)} MJ`);
  return (
    <Card title="Track map">
      <Chart height={340} data={[{ x: pts.map((p) => p.x), y: pts.map((p) => p.y), text, mode: "markers", marker: { size: 6, color }, hovertemplate: "%{text}<extra></extra>", showlegend: false }]}
        layout={{ xaxis: { visible: false, scaleanchor: "y" }, yaxis: { visible: false }, margin: { l: 8, r: 8, t: 8, b: 8 }, hovermode: "closest" }} />
    </Card>
  );
}
