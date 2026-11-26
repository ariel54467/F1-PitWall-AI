import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Card } from "../components/ui";
import { getJSON } from "../lib/api";

interface Health { status: string; models: { tyre: boolean; corner: boolean } }

const MODULES = [
  {
    to: "/tyres", title: "Tyre strategy", tag: "LightGBM · optimiser",
    text: "Predicts lap-time loss from tyre age, compound, circuit and temperature, then searches every 1–3 stop plan for the fastest race. Includes a live mode (box now or extend?) and a backtest against real races.",
  },
  {
    to: "/coach", title: "Driving coach", tag: "Gradient boosting · SHAP",
    text: "Compares a lap with a reference corner by corner (braking point, apex speed, throttle pick-up, coasting) and explains where the time goes using SHAP attributions.",
  },
  {
    to: "/ers", title: "ERS deployment", tag: "Physics model · linear programming",
    text: "Finds where to deploy and harvest battery energy on a lap under 2022–25 or 2026 rules, and compares it with a naive strategy. A simulation, because real ERS data isn't public.",
  },
];

export default function Home() {
  const health = useQuery({ queryKey: ["health"], queryFn: () => getJSON<Health>("/health") });
  return (
    <div className="space-y-6">
      <section className="panel relative overflow-hidden px-6 py-10 sm:px-10">
        <div className="pointer-events-none absolute -right-20 -top-24 h-72 w-72 rounded-full bg-accent/20 blur-3xl" />
        <p className="label">AI race engineer</p>
        <h1 className="mt-2 max-w-3xl text-3xl font-bold leading-tight text-white sm:text-4xl">
          Tyre strategy, driving technique and ERS recommendations from real F1 data
        </h1>
        <p className="mt-3 max-w-2xl text-muted">
          Pick any session from 2023–2026 or upload your own laps. PitWall AI predicts tyre degradation,
          finds the fastest pit strategy, explains where a lap loses time, and optimises hybrid energy use.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <Link to="/tyres" className="btn">Plan a race strategy</Link>
          <Link to="/coach" className="btn btn-ghost">Analyse a lap</Link>
        </div>
        <div className="mt-6 flex flex-wrap gap-4 text-xs text-muted">
          <span>API: <b className={health.data ? "text-good" : "text-bad"}>{health.data ? "online" : health.isLoading ? "…" : "offline"}</b></span>
          <span>Tyre model: <b className={health.data?.models.tyre ? "text-good" : "text-amber-300"}>{health.data?.models.tyre ? "trained" : "not trained"}</b></span>
          <span>Corner model: <b className={health.data?.models.corner ? "text-good" : "text-amber-300"}>{health.data?.models.corner ? "trained" : "not trained (rule-based fallback)"}</b></span>
        </div>
      </section>
      <div className="grid gap-4 md:grid-cols-3">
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
