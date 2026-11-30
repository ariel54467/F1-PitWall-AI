import { lazy, Suspense } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { Loading } from "./components/ui";
import { DEMO, REPO_URL } from "./lib/api";
import Home from "./pages/Home";

// Each page is its own chunk, downloaded when first visited.
const TyreStrategy = lazy(() => import("./pages/TyreStrategy"));
const DrivingCoach = lazy(() => import("./pages/DrivingCoach"));
const Ers = lazy(() => import("./pages/Ers"));
const Upload = lazy(() => import("./pages/Upload"));
const Live = lazy(() => import("./pages/Live"));

const NAV = [
  { to: "/live", label: "Live engineer" },
  { to: "/tyres", label: "Tyre strategy" },
  { to: "/coach", label: "Driving coach" },
  { to: "/ers", label: "ERS" },
  { to: "/upload", label: "Upload data" },
];

export default function App() {
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-edge bg-ink/85 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3">
          <NavLink to="/" className="flex items-center gap-2" aria-label="PitWall AI home">
            <span className="grid h-7 w-7 place-items-center rounded-md bg-accent">
              <svg width="14" height="14" viewBox="0 0 32 32" aria-hidden="true"><path d="M4 26l8-20h16l-8 20z" fill="white" /></svg>
            </span>
            <span className="text-[15px] font-bold tracking-wide text-white">PITWALL<span className="text-accent"> AI</span></span>
          </NavLink>
          <nav className="flex flex-wrap gap-1" aria-label="Main">
            {NAV.map((n) => (
              <NavLink key={n.to} to={n.to} className={({ isActive }) => `tab ${isActive ? "tab-active" : ""}`}>{n.label}</NavLink>
            ))}
          </nav>
        </div>
      </header>
      {DEMO && <DemoBanner />}
      <main className="mx-auto max-w-7xl px-4 py-6">
        <Suspense fallback={<Loading text="Loading page…" />}>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/tyres" element={<TyreStrategy />} />
            <Route path="/coach" element={<DrivingCoach />} />
            <Route path="/ers" element={<Ers />} />
            <Route path="/upload" element={<Upload />} />
            <Route path="/live" element={<Live />} />
          </Routes>
        </Suspense>
      </main>
      <footer className="mx-auto max-w-7xl px-4 pb-8 pt-2 text-xs text-muted">
        Data: OpenF1 (unofficial, not associated with Formula 1). ERS figures are physics-based estimates.
      </footer>
    </div>
  );
}

// What the static demo has saved: keep in step with backend/scripts/build_demo.py.
function DemoBanner() {
  const local = REPO_URL
    ? <a className="font-semibold text-white underline underline-offset-2" href={`${REPO_URL}#running-it-locally`}>run it on your computer</a>
    : "run it on your computer (see the README)";
  return (
    <div className="border-b border-amber-500/30 bg-amber-500/10">
      <p className="mx-auto max-w-7xl px-4 py-2 text-xs leading-relaxed text-amber-100">
        <b>Static demo:</b> the pages replay saved answers from the real models. Saved: the 2026 British GP qualifying
        (every driver) on the coach and ERS pages, each circuit's pre-race tyre plan, live mode at Sakhir and Silverstone,
        and every 2026 race in the race comparison. For anything else, or to upload laps, {local}.
      </p>
    </div>
  );
}
