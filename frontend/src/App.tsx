import { NavLink, Route, Routes } from "react-router-dom";
import DrivingCoach from "./pages/DrivingCoach";
import Ers from "./pages/Ers";
import Home from "./pages/Home";
import TyreStrategy from "./pages/TyreStrategy";
import Upload from "./pages/Upload";

const NAV = [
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
          <NavLink to="/" className="flex items-center gap-2">
            <span className="grid h-7 w-7 place-items-center rounded-md bg-accent">
              <svg width="14" height="14" viewBox="0 0 32 32"><path d="M4 26l8-20h16l-8 20z" fill="white" /></svg>
            </span>
            <span className="text-[15px] font-bold tracking-wide text-white">PITWALL<span className="text-accent"> AI</span></span>
          </NavLink>
          <nav className="flex flex-wrap gap-1">
            {NAV.map((n) => (
              <NavLink key={n.to} to={n.to} className={({ isActive }) => `tab ${isActive ? "tab-active" : ""}`}>{n.label}</NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-4 py-6">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/tyres" element={<TyreStrategy />} />
          <Route path="/coach" element={<DrivingCoach />} />
          <Route path="/ers" element={<Ers />} />
          <Route path="/upload" element={<Upload />} />
        </Routes>
      </main>
      <footer className="mx-auto max-w-7xl px-4 pb-8 pt-2 text-xs text-muted">
        Data: OpenF1 (unofficial, not associated with Formula 1). ERS figures are physics-based estimates.
      </footer>
    </div>
  );
}
