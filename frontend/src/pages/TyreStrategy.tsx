import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Chart } from "../components/Chart";
import { SessionPicker } from "../components/SessionPicker";
import { Card, CompoundDot, ErrorBox, Field, FileInput, Loading, Recommendations, StintBar, Tabs } from "../components/ui";
import {
  COMPOUND_COLOR, COMPOUNDS, DEMO, DEMO_MISSING, demoHas, getJSON, postForm, postJSON,
  type Compound, type SessionSel, type Stint, type Strategy, type StrategyResult,
} from "../lib/api";
import { readNum, readSessionSel, readStr, sessionSelParams, useInitialParams, useUrlSync } from "../lib/urlState";

interface CircuitMeta { name: string; total_laps: number | null; track_temp: number | null; air_temp: number | null; pit_loss: number | null; sc_pit_loss?: number | null; sc_chance?: number | null }
interface Meta { circuits: CircuitMeta[]; metrics: Record<string, any> }
interface Degradation {
  curves: Record<string, number[]>; stint_cap: Record<string, number>; cliff: Record<string, number | null>; circuit_known: boolean;
  bands?: Record<string, { lo: number[]; hi: number[] }>;
}
interface ActualStrategy { driver: string; team: string; finish_position: number | null; stints: Stint[]; model_cost?: number | null; model_gap?: number | null; note?: string | null; sc_stops?: number }
interface RaceResp { event: string; params: Params & { pit_loss: number }; neutralised_laps: number[]; wet: boolean; actual: ActualStrategy[]; recommended: StrategyResult }
interface StintsResp {
  warnings: string[]; deg_scale: Record<string, number>;
  stints: { stint: number; compound: string; laps: number; start_lap: number; end_lap: number; slope_s_per_lap: number; model_slope_s_per_lap: number; ratio: number | null; verdict: string }[];
  points: { Lap: number; Compound: string; FuelCorrected: number; Stint: number }[];
  personal_strategy: StrategyResult | null;
}
interface Params { circuit: string; season: number; total_laps: number; track_temp: number; air_temp: number }
interface Live { laps_completed: number; compound: Compound; tyre_age: number; used: Compound[]; sc_now: boolean }

const isCompound = (c: string): c is Compound => (COMPOUNDS as string[]).includes(c);

export default function TyreStrategy() {
  const init = useInitialParams();
  const meta = useQuery({ queryKey: ["tyre-meta"], queryFn: () => getJSON<Meta>("/tyres/meta") });
  const [p, setP] = useState<Params>({
    circuit: readStr(init, "circuit") ?? "", season: readNum(init, "season") ?? 2026, total_laps: readNum(init, "laps") ?? 57,
    track_temp: readNum(init, "track") ?? 35, air_temp: readNum(init, "air") ?? 25,
  });
  const [pitLoss, setPitLoss] = useState<string>(readStr(init, "pit") ?? "");
  const [maxStops, setMaxStops] = useState(readNum(init, "stops") ?? 3);
  const [mode, setMode] = useState<"plan" | "live">(init.get("mode") === "live" ? "live" : "plan");
  const [live, setLive] = useState<Live>(() => {
    const cmp = readStr(init, "cmp") ?? "MEDIUM";
    return {
      laps_completed: readNum(init, "done") ?? 20, compound: isCompound(cmp) ? cmp : "MEDIUM", tyre_age: readNum(init, "age") ?? 20,
      used: (readStr(init, "used") ?? "MEDIUM").split(",").filter(isCompound), sc_now: init.get("sc") === "1",
    };
  });
  const [race, setRace] = useState<SessionSel>(() => readSessionSel(init, { year: 2026, round: null, session: "R", driver: null, lap: null }, "r"));
  const tabParam = init.get("tab");
  const [tab, setTab] = useState<"plan" | "race" | "upload">(tabParam === "race" || tabParam === "upload" ? tabParam : "plan");
  const [hydrated, setHydrated] = useState(false);
  const [raceShown, setRaceShown] = useState(false);

  const circuitInfo = meta.data?.circuits.find((c) => c.name === p.circuit);
  function pickCircuit(name: string) {
    const c = meta.data?.circuits.find((x) => x.name === name);
    setP((old) => ({ ...old, circuit: name, total_laps: c?.total_laps ?? old.total_laps, track_temp: c?.track_temp ?? old.track_temp, air_temp: c?.air_temp ?? old.air_temp }));
    setPitLoss("");
  }
  // Once the circuits are known: default to Sakhir, or complete a link that only named a circuit.
  useEffect(() => {
    if (!meta.data || hydrated) return;
    if (!p.circuit) pickCircuit((meta.data.circuits.find((c) => c.name === "Sakhir") ?? meta.data.circuits[0])?.name ?? "");
    else if (!init.has("laps")) pickCircuit(p.circuit);
    setHydrated(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meta.data]);

  const liveState = { laps_completed: live.laps_completed, compound: live.compound, tyre_age: live.tyre_age, used_compounds: Array.from(new Set([...live.used, live.compound])), sc_now: live.sc_now };
  const bodyFor = (m: "plan" | "live") => ({ ...p, max_stops: maxStops, pit_loss: pitLoss ? +pitLoss : null, current: m === "live" ? liveState : null });
  const body = bodyFor(mode);
  // Static demo: saved plans are each circuit's defaults, a loaded race's settings, and live
  // mode at a few circuits.
  const planSaved = demoHas("POST", "/tyres/strategy", body);
  const liveSaved = demoHas("POST", "/tyres/strategy", bodyFor("live"));
  const strategy = useMutation({ mutationFn: () => postJSON<StrategyResult>("/tyres/strategy", body) });
  const deg = useMutation({ mutationFn: () => postJSON<Degradation>("/tyres/degradation", { ...p, max_life: Math.min(60, Math.max(30, p.total_laps)) }) });
  const raceQ = useMutation({ mutationFn: () => getJSON<RaceResp>(`/tyres/race/${race.year}/${race.round}`) });
  const [file, setFile] = useState<File | null>(null);
  const stints = useMutation({ mutationFn: () => postForm<StintsResp>("/tyres/stints", { file: file!, ...p }) });

  const run = () => { strategy.mutate(); deg.mutate(); };
  useEffect(() => { if (hydrated && p.circuit) run(); // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hydrated, p.circuit]);

  // Live mode answers as you move the lap slider or call a safety car (debounced).
  const firstLive = useRef(true);
  useEffect(() => {
    if (firstLive.current) { firstLive.current = false; return; }
    if (mode !== "live" || !hydrated) return;
    const id = setTimeout(() => strategy.mutate(), 300);
    return () => clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [live, mode]);

  const loadRace = () => raceQ.mutate(undefined, {
    onSuccess: (r) => {
      setP({ circuit: r.params.circuit, season: r.params.season, total_laps: r.params.total_laps, track_temp: r.params.track_temp, air_temp: r.params.air_temp });
      setPitLoss(String(r.params.pit_loss));
      setRaceShown(true);
    },
  });
  const raceAuto = useRef(false);
  useEffect(() => {   // a shared link with go=1 loads its race once (scheduled: see DrivingCoach)
    if (raceAuto.current || !hydrated || tab !== "race" || init.get("go") !== "1" || !race.round) return;
    const id = setTimeout(() => { raceAuto.current = true; loadRace(); }, 0);
    return () => clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hydrated, race.round]);

  useUrlSync({
    circuit: p.circuit, season: p.season, laps: p.total_laps, track: p.track_temp, air: p.air_temp, pit: pitLoss, stops: maxStops === 3 ? null : maxStops,
    tab: tab === "plan" ? null : tab,
    ...(mode === "live" ? { mode: "live", done: live.laps_completed, cmp: live.compound, age: live.tyre_age, used: live.used.join(","), sc: live.sc_now } : {}),
    ...(tab === "race" ? { ...sessionSelParams(race, "r", false), rsession: null, go: raceShown } : {}),
  });

  if (meta.isLoading) return <Loading text="Loading tyre model…" />;
  if (meta.error) return <ErrorBox error={meta.error} />;
  const scLoss = strategy.data?.sc_pit_loss ?? circuitInfo?.sc_pit_loss;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white">Tyre strategy</h1>
          <p className="text-sm text-muted">Degradation model + exhaustive pit-stop optimiser + safety-car simulation. Two-compound rule enforced.</p>
        </div>
        <Tabs label="View" value={tab} onChange={setTab} options={[{ value: "plan", label: "Plan / live" }, { value: "race", label: "Compare with a real race" }, { value: "upload", label: "Upload your stints" }]} />
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[340px_minmax(0,1fr)]">
        <Card title="Race parameters">
          <div className="space-y-3">
            <Field label="Circuit">
              <select className="input" value={p.circuit} onChange={(e) => pickCircuit(e.target.value)}>
                {meta.data!.circuits.map((c) => <option key={c.name}>{c.name}</option>)}
              </select>
            </Field>
            <fieldset className="grid min-w-0 grid-cols-2 gap-3" disabled={DEMO}>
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
            </fieldset>
            {DEMO && <p className="text-xs text-muted">In the static demo these follow the circuit, or the race you load.</p>}
            <div className="border-t border-edge pt-3">
              <Tabs label="Mode" value={mode} onChange={setMode} options={[{ value: "plan", label: "Pre-race plan" },
                { value: "live", label: "Live: box or stay out?", disabled: !liveSaved && mode !== "live", title: liveSaved ? undefined : "In the static demo, live mode is saved for Sakhir and Silverstone" }]} />
              {mode === "live" && <LiveControls live={live} setLive={setLive} totalLaps={p.total_laps} scLoss={scLoss} />}
            </div>
            <button className="btn w-full" onClick={run} disabled={strategy.isPending || !planSaved}>{strategy.isPending ? "Optimising…" : "Recommend strategy"}</button>
            {!planSaved && !strategy.error && <p className="text-xs text-amber-300">{DEMO_MISSING}</p>}
            {meta.data?.metrics?.cross_validation && (
              <p className="text-xs leading-relaxed text-muted">
                Model MAE {meta.data.metrics.cross_validation.lightgbm.toFixed(3)} s/lap (GroupKFold by race) on {meta.data.metrics.clean_laps.toLocaleString()} clean laps from {meta.data.metrics.races} races.
                {circuitInfo?.sc_chance != null && <> At {p.circuit}, {Math.round(circuitInfo.sc_chance * 100)}% of races had a safety car or VSC.</>}
              </p>
            )}
          </div>
        </Card>

        <div className="space-y-5">
          {tab === "plan" && <PlanView strategy={strategy} deg={deg} totalLaps={p.total_laps} />}
          {tab === "race" && (
            <Card title="Compare with a real race" subtitle="Loads the race, fills the parameters, and shows what the top 10 actually did next to the model's plan, with the model's verdict on each.">
              <SessionPicker value={race} onChange={(v) => { setRace(v); setRaceShown(false); }} showDriver={false} sessions={["R"]} compact />
              <button className="btn mt-3" disabled={!race.round || raceQ.isPending || !demoHas("GET", `/tyres/race/${race.year}/${race.round}`)} onClick={loadRace}>
                {raceQ.isPending ? "Loading race (first time ~20 s)…" : "Load race"}
              </button>
              <div className="mt-4"><ErrorBox error={raceQ.error} />{raceQ.isPending && <Loading activity text="Loading the race…" />}{raceQ.data && !raceQ.isPending && <RaceView r={raceQ.data} />}</div>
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

function LiveControls({ live, setLive, totalLaps, scLoss }: { live: Live; setLive: (l: Live) => void; totalLaps: number; scLoss?: number | null }) {
  const lap = Math.min(live.laps_completed, totalLaps - 1);
  return (
    <div className="mt-3 space-y-3">
      <label className="block">
        <span className="label mb-1 flex justify-between"><span>Lap {lap} of {totalLaps}</span><span className="mono normal-case">tyre {live.tyre_age} laps old</span></span>
        <input type="range" min={1} max={totalLaps - 1} value={lap} aria-label="Laps completed"
          onChange={(e) => { const v = +e.target.value; setLive({ ...live, laps_completed: v, tyre_age: Math.max(0, live.tyre_age + v - lap) }); }} />
      </label>
      <fieldset className="grid min-w-0 grid-cols-2 gap-3" disabled={DEMO}>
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
      </fieldset>
      {DEMO && <p className="text-xs text-muted">In the static demo, move the slider or call a safety car; the rest is fixed.</p>}
      <button type="button" aria-pressed={live.sc_now} onClick={() => setLive({ ...live, sc_now: !live.sc_now })}
        className={`btn w-full ${live.sc_now ? "!bg-amber-500 !text-black" : "btn-ghost"}`}>
        {live.sc_now ? "Safety car / VSC out now (tap to clear)" : "Safety car / VSC now?"}
      </button>
      {live.sc_now && <p className="text-xs text-amber-300">A stop this lap costs {scLoss ? `about ${scLoss.toFixed(1)} s` : "much less"} instead of the full pit loss, because the field is slowed too.</p>}
    </div>
  );
}

function PlanView({ strategy, deg, totalLaps }: { strategy: { data?: StrategyResult; error: unknown; isPending: boolean }; deg: { data?: Degradation }; totalLaps: number }) {
  return (
    <>
      <Card title="Recommendation" right={strategy.data && <span className="mono text-xs text-muted">pit loss {strategy.data.pit_loss}s</span>}>
        <ErrorBox error={strategy.error} />
        {strategy.isPending && !strategy.data && <Loading text="Searching every 1–3 stop plan…" />}
        {strategy.data && !strategy.data.circuit_known && <p className="mb-2 text-xs text-amber-300">Circuit not in training data. Predictions use the average circuit.</p>}
        {strategy.data && <Recommendations items={strategy.data.recommendations} />}
      </Card>
      {strategy.data && <StrategyTable res={strategy.data} totalLaps={totalLaps} />}
      {strategy.data?.windows.some((w) => w.curve?.length) && <PitWindowChart res={strategy.data} />}
      {strategy.data?.simulation && <SimulationCard res={strategy.data} />}
      {deg.data && <DegChart d={deg.data} />}
    </>
  );
}

/** Plans that stop on the same laps and differ only in compound order are one row. */
function groupPlans(strategies: Strategy[]): Strategy[][] {
  const groups = new Map<string, Strategy[]>();
  for (const s of strategies) {
    const key = `${s.stops}|${s.pit_laps.join(",")}`;
    groups.set(key, [...(groups.get(key) ?? []), s]);
  }
  return [...groups.values()];
}

const short = (seq: string[]) => seq.map((c) => c[0]).join("→");

function StrategyTable({ res, totalLaps, title = "Top strategies" }: { res: StrategyResult; totalLaps: number; title?: string }) {
  const groups = groupPlans(res.strategies).slice(0, 6);
  return (
    <Card title={title} subtitle={`Time lost to tyres${res.undercut ? ", pit stops and expected undercuts" : " and pit stops"} vs an ideal fresh-tyre race (lower is better). Plans with the same pit laps are one row; chips are the other compound orders. The best plan for each number of stops is always listed.`}>
      <div className="space-y-3">
        {groups.map((g, i) => {
          const s = g[0];
          return (
            <div key={`${s.stops}-${s.pit_laps.join(",")}`} className="grid grid-cols-[110px_1fr_70px] items-start gap-3 text-sm">
              <div>
                <div className="font-semibold text-white">{s.stops ? `${s.stops}-stop` : "Stay out"}</div>
                <div className="mono text-[11px] text-muted">{s.pit_laps.length ? `box L${s.pit_laps.join(", L")}` : "no stop"}</div>
              </div>
              <div className="space-y-1.5 pt-0.5">
                <StintBar stints={s.stints} totalLaps={totalLaps} />
                {g.length > 1 && (
                  <div className="flex flex-wrap gap-1.5">
                    {g.slice(1, 5).map((o) => <span key={o.sequence.join()} className="chip mono text-muted" title={o.sequence.join(" → ")}>{short(o.sequence)} <span className="text-[10px]">+{(o.gap_to_best - s.gap_to_best).toFixed(1)}s</span></span>)}
                    {g.length > 5 && <span className="chip text-muted">+{g.length - 5} more</span>}
                  </div>
                )}
              </div>
              <div className={`mono pt-0.5 text-right text-xs ${i === 0 ? "text-good" : "text-muted"}`}>{i === 0 ? "best" : `+${s.gap_to_best.toFixed(1)}s`}</div>
            </div>
          );
        })}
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

function PitWindowChart({ res }: { res: StrategyResult }) {
  const colors = ["#e10600", "#fbbf24", "#7dd3fc"];
  const curves = res.windows.filter((w) => w.curve?.length);
  const top = Math.min(6, Math.max(2, ...curves.flatMap((w) => w.curve!.map((pt) => pt.delta))));
  return (
    <Card title="Pit window" subtitle="Extra race time if a stop moves to another lap (the rest of the plan adjusts). Shaded: within 0.5 s of the best lap.">
      <Chart height={240} data={curves.map((w, i) => ({
        x: w.curve!.map((pt) => pt.lap), y: w.curve!.map((pt) => pt.delta), name: `Stop ${w.stop}`, mode: "lines+markers",
        line: { color: colors[i % 3], width: 2 }, marker: { size: 4 }, hovertemplate: `Stop ${w.stop}, lap %{x}: +%{y:.2f} s<extra></extra>`,
      }))} layout={{
        xaxis: { title: { text: "Pit lap" } }, yaxis: { title: { text: "Extra time (s)" }, range: [-0.15, top] }, hovermode: "closest",
        shapes: curves.map((w, i) => ({ type: "rect", x0: w.earliest - 0.5, x1: w.latest + 0.5, yref: "paper", y0: 0, y1: 1, fillcolor: colors[i % 3], opacity: 0.08, line: { width: 0 }, layer: "below" })),
      }} />
    </Card>
  );
}

function SimulationCard({ res }: { res: StrategyResult }) {
  const sim = res.simulation!;
  return (
    <Card title="With safety cars" subtitle={`${sim.races.toLocaleString()} simulated races with safety cars and VSCs at this circuit's historical rate (${Math.round(sim.sc_chance * 100)}% of races had one). A stop under a safety car costs less, so plans that can react to one gain.`}>
      <div className="overflow-x-auto">
      <table className="data">
        <thead><tr><th>Plan</th><th>Planned stops</th><th>Expected vs best</th><th>Fastest in</th><th>Typical range</th></tr></thead>
        <tbody>
          {sim.plans.map((pl, i) => (
            <tr key={i}>
              <td><span className="mono">{short(pl.sequence)}</span> <span className="text-muted">({pl.stops ? `${pl.stops}-stop` : "no stop"})</span></td>
              <td className="mono">{pl.pit_laps.length ? `L${pl.pit_laps.join(", L")}` : "–"}</td>
              <td className={`mono ${i === 0 ? "text-good" : ""}`}>{i === 0 ? "best" : `+${pl.expected_gap.toFixed(1)}s`}</td>
              <td className="mono">{Math.round(pl.win_rate * 100)}% of races</td>
              <td className="mono text-muted">{pl.p10.toFixed(1)}–{pl.p90.toFixed(1)}s</td>
            </tr>
          ))}
        </tbody>
      </table>
      </div>
      <p className="mt-3 text-xs text-muted">{sim.note}</p>
    </Card>
  );
}

function DegChart({ d }: { d: Degradation }) {
  const data: Plotly.Data[] = [];
  for (const c of COMPOUNDS) {
    const cap = d.stint_cap[c];
    const y = d.curves[c].slice(0, cap);
    const x = y.map((_, i) => i + 1);
    const band = d.bands?.[c];
    if (band) {
      data.push({ x, y: band.hi.slice(0, cap), mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false });
      data.push({ x, y: band.lo.slice(0, cap), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: `${COMPOUND_COLOR[c]}22`, hoverinfo: "skip", showlegend: false });
    }
    data.push({ x, y, name: c, mode: "lines", line: { color: COMPOUND_COLOR[c], width: 2.5 } });
    const cliff = d.cliff[c];
    if (cliff && cliff <= cap) data.push({ x: [cliff], y: [d.curves[c][cliff - 1]], mode: "markers", marker: { color: COMPOUND_COLOR[c], size: 10, symbol: "x" }, name: `${c} cliff`, showlegend: false });
  }
  return (
    <Card title="Predicted degradation" subtitle={`Lap time vs the driver's reference pace (fuel effect removed). Curves stop at the longest stints seen in data; × marks a degradation cliff.${d.bands ? " Shaded: where 80% of single laps fall." : ""}`}>
      <Chart data={data} layout={{ xaxis: { title: { text: "Tyre age (laps)" } }, yaxis: { title: { text: "Δ lap time (s)" } } }} />
    </Card>
  );
}

function RaceView({ r }: { r: RaceResp }) {
  const total = r.params.total_laps;
  const best = r.recommended.strategies[0];
  const scored = r.actual.slice(0, 10).some((a) => a.model_gap != null);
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
          <div className="grid grid-cols-[110px_1fr_90px] items-center gap-3 text-sm">
            <div className="font-semibold text-accent">Model plan</div>
            <StintBar stints={best.stints} totalLaps={total} neutralised={r.neutralised_laps} />
            <div />
          </div>
        )}
        {r.actual.slice(0, 10).map((a) => (
          <div key={a.driver} className="grid grid-cols-[110px_1fr_90px] items-center gap-3 text-sm">
            <div><span className="mono text-muted">P{a.finish_position ?? "–"}</span> <b className="text-white">{a.driver}</b></div>
            <StintBar stints={a.stints} totalLaps={total} neutralised={r.neutralised_laps} />
            <div className="mono text-right text-xs text-muted" title={a.note ?? "Model cost of this strategy vs the model's plan, with stops under a safety car charged the cheaper safety-car pit loss"}>
              {a.model_gap != null ? `${a.model_gap >= 0 ? "+" : ""}${a.model_gap.toFixed(1)}s` : a.note ? "n/a" : ""}{a.sc_stops ? <span className="text-amber-300"> · {a.sc_stops} SC</span> : null}
            </div>
          </div>
        ))}
      </div>
      {scored && <p className="text-xs text-muted">Right column: what the model thinks each actual strategy cost compared with its own plan (lower is better; stops made under a safety car are charged the cheaper safety-car pit loss). It scores tyre and pit time only, not traffic or track position.</p>}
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
      <div className="overflow-x-auto">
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
      </div>
      {s.personal_strategy && <StrategyTable res={s.personal_strategy} totalLaps={s.personal_strategy.strategies[0]?.stints.slice(-1)[0]?.end_lap ?? 50} title="Strategy using YOUR degradation" />}
    </>
  );
}
