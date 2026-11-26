import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Chart } from "../components/Chart";
import { SessionPicker } from "../components/SessionPicker";
import { Card, CompoundDot, ErrorBox, Field, FileInput, Loading, Recommendations, StintBar, Tabs } from "../components/ui";
import {
  COMPOUND_COLOR, COMPOUNDS, getJSON, postForm, postJSON,
  type Compound, type SessionSel, type Stint, type StrategyResult,
} from "../lib/api";

interface Meta {
  circuits: { name: string; total_laps: number | null; track_temp: number | null; air_temp: number | null; pit_loss: number | null }[];
  metrics: Record<string, any>;
}
interface Degradation { curves: Record<string, number[]>; stint_cap: Record<string, number>; cliff: Record<string, number | null>; circuit_known: boolean }
interface RaceResp {
  event: string; params: Params & { pit_loss: number }; neutralised_laps: number[]; wet: boolean;
  actual: { driver: string; team: string; finish_position: number | null; stints: Stint[] }[];
  recommended: StrategyResult;
}
interface StintsResp {
  warnings: string[]; deg_scale: Record<string, number>;
  stints: { stint: number; compound: string; laps: number; start_lap: number; end_lap: number; slope_s_per_lap: number; model_slope_s_per_lap: number; ratio: number | null; verdict: string }[];
  points: { Lap: number; Compound: string; FuelCorrected: number; Stint: number }[];
  personal_strategy: StrategyResult | null;
}
interface Params { circuit: string; season: number; total_laps: number; track_temp: number; air_temp: number }

export default function TyreStrategy() {
  const meta = useQuery({ queryKey: ["tyre-meta"], queryFn: () => getJSON<Meta>("/tyres/meta") });
  const [p, setP] = useState<Params>({ circuit: "", season: 2026, total_laps: 57, track_temp: 35, air_temp: 25 });
  const [pitLoss, setPitLoss] = useState<string>("");
  const [maxStops, setMaxStops] = useState(3);
  const [mode, setMode] = useState<"plan" | "live">("plan");
  const [live, setLive] = useState({ laps_completed: 20, compound: "MEDIUM" as Compound, tyre_age: 20, used: ["MEDIUM"] as Compound[] });
  const [race, setRace] = useState<SessionSel>({ year: 2026, round: null, session: "R", driver: null, lap: null });
  const [tab, setTab] = useState<"plan" | "race" | "upload">("plan");

  const circuitInfo = meta.data?.circuits.find((c) => c.name === p.circuit);
  useEffect(() => {
    if (meta.data && !p.circuit) {
      const first = meta.data.circuits.find((c) => c.name === "Sakhir") ?? meta.data.circuits[0];
      if (first) pickCircuit(first.name);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meta.data]);

  function pickCircuit(name: string) {
    const c = meta.data?.circuits.find((x) => x.name === name);
    setP((old) => ({ ...old, circuit: name, total_laps: c?.total_laps ?? old.total_laps, track_temp: c?.track_temp ?? old.track_temp, air_temp: c?.air_temp ?? old.air_temp }));
    setPitLoss("");
  }

  const body = {
    ...p, max_stops: maxStops, pit_loss: pitLoss ? +pitLoss : null,
    current: mode === "live" ? { laps_completed: live.laps_completed, compound: live.compound, tyre_age: live.tyre_age, used_compounds: Array.from(new Set([...live.used, live.compound])) } : null,
  };
  const strategy = useMutation({ mutationFn: () => postJSON<StrategyResult>("/tyres/strategy", body) });
  const deg = useMutation({ mutationFn: () => postJSON<Degradation>("/tyres/degradation", { ...p, max_life: Math.min(60, Math.max(30, p.total_laps)) }) });
  const raceQ = useMutation({ mutationFn: () => getJSON<RaceResp>(`/tyres/race/${race.year}/${race.round}`) });
  const [file, setFile] = useState<File | null>(null);
  const stints = useMutation({ mutationFn: () => postForm<StintsResp>("/tyres/stints", { file: file!, ...p }) });

  const run = () => { strategy.mutate(); deg.mutate(); };
  useEffect(() => { if (p.circuit) run(); /* first load */ // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.circuit]);

  if (meta.isLoading) return <Loading text="Loading tyre model…" />;
  if (meta.error) return <ErrorBox error={meta.error} />;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white">Tyre strategy</h1>
          <p className="text-sm text-muted">Degradation model + exhaustive pit-stop optimiser. Two-compound rule enforced.</p>
        </div>
        <Tabs value={tab} onChange={setTab} options={[{ value: "plan", label: "Plan / live" }, { value: "race", label: "Compare with a real race" }, { value: "upload", label: "Upload your stints" }]} />
      </div>

      <div className="grid gap-5 lg:grid-cols-[340px_1fr]">
        <Card title="Race parameters">
          <div className="space-y-3">
            <Field label="Circuit">
              <select className="input" value={p.circuit} onChange={(e) => pickCircuit(e.target.value)}>
                {meta.data!.circuits.map((c) => <option key={c.name}>{c.name}</option>)}
              </select>
            </Field>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Race laps"><input className="input" type="number" value={p.total_laps} onChange={(e) => setP({ ...p, total_laps: +e.target.value })} /></Field>
              <Field label="Season"><input className="input" type="number" value={p.season} onChange={(e) => setP({ ...p, season: +e.target.value })} /></Field>
              <Field label="Track °C"><input className="input" type="number" value={p.track_temp} onChange={(e) => setP({ ...p, track_temp: +e.target.value })} /></Field>
              <Field label="Air °C"><input className="input" type="number" value={p.air_temp} onChange={(e) => setP({ ...p, air_temp: +e.target.value })} /></Field>
              <Field label="Pit loss (s)" hint={circuitInfo?.pit_loss ? `measured: ${circuitInfo.pit_loss}s` : "default 22s"}>
                <input className="input" type="number" placeholder={String(circuitInfo?.pit_loss ?? 22)} value={pitLoss} onChange={(e) => setPitLoss(e.target.value)} />
              </Field>
              <Field label="Max stops">
                <select className="input" value={maxStops} onChange={(e) => setMaxStops(+e.target.value)}>{[1, 2, 3].map((n) => <option key={n}>{n}</option>)}</select>
              </Field>
            </div>
            <div className="border-t border-edge pt-3">
              <Tabs value={mode} onChange={setMode} options={[{ value: "plan", label: "Pre-race plan" }, { value: "live", label: "Live: box or stay out?" }]} />
              {mode === "live" && (
                <div className="mt-3 grid grid-cols-2 gap-3">
                  <Field label="Laps completed"><input className="input" type="number" value={live.laps_completed} onChange={(e) => setLive({ ...live, laps_completed: +e.target.value })} /></Field>
                  <Field label="Tyre age (laps)"><input className="input" type="number" value={live.tyre_age} onChange={(e) => setLive({ ...live, tyre_age: +e.target.value })} /></Field>
                  <Field label="Current tyre">
                    <select className="input" value={live.compound} onChange={(e) => setLive({ ...live, compound: e.target.value as Compound })}>{COMPOUNDS.map((c) => <option key={c}>{c}</option>)}</select>
                  </Field>
                  <Field label="Already used">
                    <div className="flex gap-2 pt-1.5">
                      {COMPOUNDS.map((c) => (
                        <label key={c} className="flex items-center gap-1 text-xs">
                          <input type="checkbox" checked={live.used.includes(c)} onChange={(e) => setLive({ ...live, used: e.target.checked ? [...live.used, c] : live.used.filter((x) => x !== c) })} />
                          <CompoundDot compound={c} />
                        </label>
                      ))}
                    </div>
                  </Field>
                </div>
              )}
            </div>
            <button className="btn w-full" onClick={run} disabled={strategy.isPending}>{strategy.isPending ? "Optimising…" : "Recommend strategy"}</button>
            {meta.data?.metrics?.cross_validation && (
              <p className="text-xs leading-relaxed text-muted">
                Model MAE {meta.data.metrics.cross_validation.lightgbm.toFixed(3)} s/lap (GroupKFold by race) on {meta.data.metrics.clean_laps.toLocaleString()} clean laps from {meta.data.metrics.races} races.
              </p>
            )}
          </div>
        </Card>

        <div className="space-y-5">
          {tab === "plan" && <PlanView strategy={strategy} deg={deg} totalLaps={p.total_laps} />}
          {tab === "race" && (
            <Card title="Compare with a real race" subtitle="Loads the race, fills the parameters, and shows what the top 10 actually did next to the model's plan.">
              <SessionPicker value={race} onChange={setRace} showDriver={false} sessions={["R"]} compact />
              <button className="btn mt-3" disabled={!race.round || raceQ.isPending} onClick={() => raceQ.mutate(undefined, {
                onSuccess: (r) => { setP({ circuit: r.params.circuit, season: r.params.season, total_laps: r.params.total_laps, track_temp: r.params.track_temp, air_temp: r.params.air_temp }); setPitLoss(String(r.params.pit_loss)); },
              })}>{raceQ.isPending ? "Loading race (first time ~20 s)…" : "Load race"}</button>
              <div className="mt-4"><ErrorBox error={raceQ.error} />{raceQ.data && <RaceView r={raceQ.data} />}</div>
            </Card>
          )}
          {tab === "upload" && (
            <Card title="Upload your own stints" subtitle="CSV with Lap, Compound, TyreLife, LapTime (optional Stint). Uses the circuit and temperatures on the left.">
              <div className="flex flex-wrap items-center gap-3">
                <FileInput onFile={setFile} label={file ? file.name : "Choose stints CSV"} />
                <button className="btn" disabled={!file || stints.isPending} onClick={() => stints.mutate()}>Analyse stints</button>
              </div>
              <div className="mt-4 space-y-4"><ErrorBox error={stints.error} />{stints.data && <StintsView s={stints.data} />}</div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

function PlanView({ strategy, deg, totalLaps }: { strategy: { data?: StrategyResult; error: unknown; isPending: boolean }; deg: { data?: Degradation }; totalLaps: number }) {
  return (
    <>
      <Card title="Recommendation" right={strategy.data && <span className="mono text-xs text-muted">pit loss {strategy.data.pit_loss}s</span>}>
        <ErrorBox error={strategy.error} />
        {strategy.isPending && <Loading text="Searching every 1–3 stop plan…" />}
        {strategy.data && !strategy.data.circuit_known && <p className="mb-2 text-xs text-amber-300">Circuit not in training data. Predictions use the average circuit.</p>}
        {strategy.data && <Recommendations items={strategy.data.recommendations} />}
      </Card>
      {strategy.data && <StrategyTable res={strategy.data} totalLaps={totalLaps} />}
      {deg.data && <DegChart d={deg.data} />}
    </>
  );
}

function StrategyTable({ res, totalLaps, title = "Top strategies" }: { res: StrategyResult; totalLaps: number; title?: string }) {
  return (
    <Card title={title} subtitle="Time lost to tyres + pit stops, relative to an ideal fresh-tyre race. Lower is better.">
      <div className="space-y-2.5">
        {res.strategies.slice(0, 6).map((s, i) => (
          <div key={i} className="grid grid-cols-[110px_1fr_70px] items-center gap-3 text-sm">
            <div>
              <div className="font-semibold text-white">{s.stops}-stop</div>
              <div className="mono text-[11px] text-muted">{s.pit_laps.length ? `box L${s.pit_laps.join(", L")}` : "no stop"}</div>
            </div>
            <StintBar stints={s.stints} totalLaps={totalLaps} />
            <div className={`mono text-right text-xs ${i === 0 ? "text-good" : "text-muted"}`}>{i === 0 ? "best" : `+${s.gap_to_best.toFixed(1)}s`}</div>
          </div>
        ))}
      </div>
      {res.windows.length > 0 && (
        <div className="mt-4 flex flex-wrap gap-2">
          {res.windows.map((w) => (
            <span key={w.stop} className="rounded-md bg-panel2 px-2.5 py-1 text-xs">
              Stop {w.stop}: optimal <b className="text-white">L{w.optimal_lap}</b>, window L{w.earliest}–L{w.latest}
            </span>
          ))}
        </div>
      )}
    </Card>
  );
}

function DegChart({ d }: { d: Degradation }) {
  const data: Plotly.Data[] = [];
  for (const c of COMPOUNDS) {
    const cap = d.stint_cap[c];
    const y = d.curves[c].slice(0, cap);
    data.push({ x: y.map((_, i) => i + 1), y, name: c, mode: "lines", line: { color: COMPOUND_COLOR[c], width: 2.5 } });
    const cliff = d.cliff[c];
    if (cliff && cliff <= cap) data.push({ x: [cliff], y: [d.curves[c][cliff - 1]], mode: "markers", marker: { color: COMPOUND_COLOR[c], size: 10, symbol: "x" }, name: `${c} cliff`, showlegend: false });
  }
  return (
    <Card title="Predicted degradation" subtitle="Lap time vs the driver's reference pace (fuel effect removed). Curves stop at the longest stints seen in data; × marks a degradation cliff.">
      <Chart data={data} layout={{ xaxis: { title: { text: "Tyre age (laps)" } }, yaxis: { title: { text: "Δ lap time (s)" } } }} />
    </Card>
  );
}

function RaceView({ r }: { r: RaceResp }) {
  const total = r.params.total_laps;
  const best = r.recommended.strategies[0];
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2 text-xs">
        <span className="rounded bg-panel2 px-2 py-1">{r.event}</span>
        <span className="rounded bg-panel2 px-2 py-1">{total} laps · track {r.params.track_temp}°C · pit loss {r.params.pit_loss}s</span>
        {r.neutralised_laps.length > 0 && <span className="rounded bg-amber-500/15 px-2 py-1 text-amber-300">SC/VSC/red on {r.neutralised_laps.length} laps (amber marks)</span>}
        {r.wet && <span className="rounded bg-sky-500/15 px-2 py-1 text-sky-300">Rain during the race</span>}
      </div>
      <div className="space-y-1.5">
        {best && (
          <div className="grid grid-cols-[110px_1fr] items-center gap-3 text-sm">
            <div className="font-semibold text-accent">Model plan</div>
            <StintBar stints={best.stints} totalLaps={total} neutralised={r.neutralised_laps} />
          </div>
        )}
        {r.actual.slice(0, 10).map((a) => (
          <div key={a.driver} className="grid grid-cols-[110px_1fr] items-center gap-3 text-sm">
            <div><span className="mono text-muted">P{a.finish_position ?? "–"}</span> <b className="text-white">{a.driver}</b></div>
            <StintBar stints={a.stints} totalLaps={total} neutralised={r.neutralised_laps} />
          </div>
        ))}
      </div>
      <Recommendations items={r.recommended.recommendations} />
      <p className="text-xs text-muted">Real strategies react to safety cars, traffic and rivals. The model plans a clean race, so expect differences when the race was neutralised.</p>
    </div>
  );
}

function StintsView({ s }: { s: StintsResp }) {
  const comps = Array.from(new Set(s.points.map((p) => p.Compound)));
  return (
    <>
      {s.warnings.map((w) => <p key={w} className="text-xs text-amber-300">{w}</p>)}
      <Chart height={240} data={comps.map((c) => {
        const pts = s.points.filter((p) => p.Compound === c);
        return { x: pts.map((p) => p.Lap), y: pts.map((p) => p.FuelCorrected), name: c, mode: "markers", marker: { color: COMPOUND_COLOR[c], size: 6 } };
      })} layout={{ xaxis: { title: { text: "Lap" } }, yaxis: { title: { text: "Fuel-corrected lap time (s)" } }, hovermode: "closest" }} />
      <table className="data">
        <thead><tr><th>Stint</th><th>Compound</th><th>Laps</th><th>Your deg</th><th>Typical</th><th>Verdict</th></tr></thead>
        <tbody>
          {s.stints.map((st) => (
            <tr key={st.stint}>
              <td className="mono">{st.stint} (L{st.start_lap}–{st.end_lap})</td>
              <td><CompoundDot compound={st.compound} /> {st.compound}</td>
              <td className="mono">{st.laps}</td>
              <td className="mono">{st.slope_s_per_lap.toFixed(3)} s/lap</td>
              <td className="mono">{st.model_slope_s_per_lap.toFixed(3)} s/lap</td>
              <td className="text-[13px]">{st.verdict}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {s.personal_strategy && <StrategyTable res={s.personal_strategy} totalLaps={s.personal_strategy.strategies[0]?.stints.slice(-1)[0]?.end_lap ?? 50} title="Strategy using YOUR degradation" />}
    </>
  );
}
