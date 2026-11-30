import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Card } from "../components/ui";
import { DEMO, getJSON } from "../lib/api";

interface Health { status: string; models: { tyre: boolean; corner: boolean } }
interface Metrics {
  tyre?: { races: number; clean_laps: number; mae_s: number; mae_stint_avg_s: number; holdout_mae_s: number; holdout_season: number;
    backtest_dry?: { races: number; stop_count_accuracy: number; first_pit_within_5_laps: number } | null };
  corner?: { mae_s: number; r2: number; baseline_median_mae_s: number; rows: number; sessions: number };
}

// One click to a finished analysis: these links carry their settings (and go=1 runs them).
const DEMOS = [
  { to: "/coach?year=2026&round=9&session=Q&driver=HAM&go=1", title: "Hamilton vs pole", text: "British GP 2026 qualifying: where 0.35 s went, corner by corner." },
  { to: "/tyres?circuit=Silverstone&tab=race&ryear=2026&rround=9&go=1", title: "Model vs the real race", text: "British GP 2026: the model's plan next to what the top 10 did." },
  { to: "/ers?year=2026&round=9&session=Q&go=1", title: "2026 energy plan", text: "Where the pole lap should deploy and harvest under the 2026 rules." },
];

const MODULES = [
  {
    to: "/live", title: "Live race engineer", tag: "EA SPORTS F1 game · live telemetry",
    text: "Listens to the F1 game while you drive: re-plans your pit stops every lap from your real tyre wear and degradation, makes team calls (team orders, no double-stacking, covering undercuts, the title fight) and coaches every lap from wheel slip, brake and tyre temperatures. With a radio voice.",
  },
  {
    to: "/tyres", title: "Tyre strategy", tag: "LightGBM · optimiser · simulation",
    text: "Predicts lap-time loss from tyre age, compound, circuit and temperature, then searches every 1–3 stop plan for the fastest race and tests it against simulated safety cars. Includes a live mode (box now or extend?) and a backtest against real races.",
  },
  {
    to: "/coach", title: "Driving coach", tag: "Gradient boosting · SHAP",
    text: "Compares a lap with a reference corner by corner (braking point, apex speed, throttle pick-up, coasting) and explains where the time goes using SHAP attributions.",
  },
  {
    to: "/ers", title: "ERS deployment", tag: "Physics model · linear programming",
    text: "Finds where to deploy and harvest battery energy on a lap under 2022–25 or 2026 rules, compares it with a naive strategy, and lets you try your own rules. A simulation, because real ERS data isn't public.",
  },
];

function Kpi({ value, label, hint }: { value: string; label: string; hint: string }) {
  return (
    <div className="panel px-4 py-3">
      <div className="mono text-xl font-semibold text-white">{value}</div>
      <div className="mt-0.5 text-sm text-white">{label}</div>
      <div className="mt-0.5 text-xs text-muted">{hint}</div>
    </div>
  );
}

export default function Home() {
  const health = useQuery({ queryKey: ["health"], queryFn: () => getJSON<Health>("/health") });
  const metrics = useQuery({ queryKey: ["metrics"], queryFn: () => getJSON<Metrics>("/metrics"), staleTime: 600e3 });
  const t = metrics.data?.tyre, c = metrics.data?.corner;
  return (
    <div className="space-y-6">
      <section className="panel relative overflow-hidden px-6 py-10 sm:px-10">
        <div className="pointer-events-none absolute -right-20 -top-24 h-72 w-72 rounded-full bg-accent/20 blur-3xl" />
        <p className="label">AI race engineer</p>
        <h1 className="mt-2 max-w-3xl text-3xl font-bold leading-tight text-white sm:text-4xl">
          Tyre strategy, driving technique and ERS recommendations from real F1 data
        </h1>
        <p className="mt-3 max-w-2xl text-muted">
          {DEMO ? "Run it on your computer to pick any session from 2023–2026 or upload your own laps; this demo shows saved examples. "
            : "Pick any session from 2023–2026 or upload your own laps. "}
          PitWall AI predicts tyre degradation, finds the fastest pit strategy, explains where a lap loses time,
          and optimises hybrid energy use.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <Link to="/tyres" className="btn">Plan a race strategy</Link>
          <Link to="/coach" className="btn btn-ghost">Analyse a lap</Link>
          <Link to="/live" className="btn btn-ghost">Live engineer (F1 game)</Link>
        </div>
        <div className="mt-6 flex flex-wrap gap-4 text-xs text-muted">
          {DEMO ? <span>API: <b className="text-amber-300">static demo (saved results)</b></span>
            : <span>API: <b className={health.data ? "text-good" : "text-bad"}>{health.data ? "online" : health.isLoading ? "…" : "offline"}</b></span>}
          <span>Tyre model: <b className={health.data?.models.tyre ? "text-good" : "text-amber-300"}>{health.data?.models.tyre ? "trained" : "not trained"}</b></span>
          <span>Corner model: <b className={health.data?.models.corner ? "text-good" : "text-amber-300"}>{health.data?.models.corner ? "trained" : "not trained (rule-based fallback)"}</b></span>
        </div>
      </section>

      <section aria-labelledby="demos">
        <h2 id="demos" className="label mb-2">Try it in one click</h2>
        <div className="grid gap-3 md:grid-cols-3">
          {DEMOS.map((d) => (
            <Link key={d.to} to={d.to} className="panel block px-4 py-3 transition hover:border-accent/60">
              <div className="font-semibold text-white">{d.title} →</div>
              <div className="mt-1 text-sm text-muted">{d.text}</div>
            </Link>
          ))}
        </div>
      </section>

      {(t || c) && (
        <section aria-labelledby="accuracy">
          <h2 id="accuracy" className="label mb-2">How accurate is it?</h2>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            {t && <Kpi value={`${t.mae_s.toFixed(2)} s`} label="Tyre model error per lap" hint={`${t.mae_stint_avg_s.toFixed(2)} s on 5-lap averages · ${t.races} races, cross-validated`} />}
            {t && <Kpi value={`${t.holdout_mae_s.toFixed(2)} s`} label={`On an unseen season (${t.holdout_season})`} hint="trained only on earlier seasons" />}
            {t?.backtest_dry && <Kpi value={`${Math.round(t.backtest_dry.stop_count_accuracy * 100)}%`} label="Right number of stops" hint={`${t.backtest_dry.races} dry races of ${t.holdout_season}; first stop within ±5 laps ${Math.round(t.backtest_dry.first_pit_within_5_laps * 100)}%`} />}
            {c && <Kpi value={`${(c.mae_s * 1000).toFixed(0)} ms`} label="Corner time error (coach)" hint={`vs ${(c.baseline_median_mae_s * 1000).toFixed(0)} ms for a baseline · ${c.sessions} qualifying sessions`} />}
          </div>
        </section>
      )}

      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        {MODULES.map((m) => (
          <Link key={m.to} to={m.to} className="group">
            <Card className="h-full transition group-hover:border-accent/60">
              <div className="label text-accent">{m.tag}</div>
              <h3 className="mt-1 text-lg font-semibold text-white">{m.title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-muted">{m.text}</p>
            </Card>
          </Link>
        ))}
      </div>
    </div>
  );
}
