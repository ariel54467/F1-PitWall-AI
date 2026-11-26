import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { SessionPicker } from "../components/SessionPicker";
import { Card, ErrorBox, FileInput, Tabs } from "../components/ui";
import { API_BASE, DEMO, demoFile, postForm, type SessionSel } from "../lib/api";
import { readSessionSel, sessionSelParams, useInitialParams, useUrlSync } from "../lib/urlState";

interface Validation { ok: boolean; errors: string[]; warnings: string[]; rows?: number; columns?: string[]; lap_length_m?: number; lap_time_s?: number; stints?: number; preview?: Record<string, unknown>[] }

const FORMATS = {
  telemetry: {
    title: "Telemetry (one lap)",
    used: "Driving coach and ERS pages",
    cols: [["Distance", "metres from the start of the lap", true], ["Speed", "km/h", true], ["Throttle", "0–100 (0–1 is rescaled)", true],
      ["Brake", "0/1, true/false, or pressure % (on above 10%)", true], ["Time", "seconds; integrated from speed if missing", false],
      ["nGear", "gear", false], ["X, Y", "track position for the map", false]] as [string, string, boolean][],
  },
  stints: {
    title: "Stints (one row per lap)",
    used: "Tyre strategy page → Upload your stints",
    cols: [["Lap", "lap number in the race", true], ["Compound", "SOFT / MEDIUM / HARD", true], ["TyreLife", "laps on this set (incl. this lap)", true],
      ["LapTime", "seconds or m:ss.sss", true], ["Stint", "stint number; inferred if missing", false],
      ["Green", "1 = green-flag lap, 0 = SC/VSC/yellow (ignored)", false]] as [string, string, boolean][],
  },
};

export default function Upload() {
  const init = useInitialParams();
  const [kind, setKind] = useState<"telemetry" | "stints">(init.get("kind") === "stints" ? "stints" : "telemetry");
  const [file, setFile] = useState<File | null>(null);
  const [sel, setSel] = useState<SessionSel>(() => readSessionSel(init, { year: 2026, round: null, session: "Q", driver: null, lap: null }));
  useUrlSync({ kind: kind === "stints" ? "stints" : null, ...(kind === "telemetry" ? sessionSelParams(sel) : {}) });
  const validate = useMutation({ mutationFn: () => postForm<Validation>("/upload/validate", { kind, file: file! }) });
  const f = FORMATS[kind];
  const exportUrl = sel.round && sel.driver
    ? `${API_BASE}/sessions/${sel.year}/${sel.round}/${sel.session}/telemetry.csv?driver=${sel.driver}${sel.lap ? `&lap=${sel.lap}` : ""}` : null;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white">Upload data</h1>
          <p className="text-sm text-muted">Bring laps from a sim, a game telemetry tool, or a data logger. Check the file here first, then analyse it on the module pages.</p>
        </div>
        <Tabs label="File type" value={kind} onChange={(k) => { setKind(k); validate.reset(); }} options={[{ value: "telemetry", label: "Telemetry" }, { value: "stints", label: "Stints" }]} />
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title={f.title} subtitle={`Used by: ${f.used}`} right={DEMO
          ? <a className="btn btn-ghost" href={demoFile(`files/template-${kind}.csv`)} download={`${kind}_template.csv`}>Template</a>
          : <a className="btn btn-ghost" href={`${API_BASE}/upload/template/${kind}`}>Template</a>}>
          <table className="data">
            <thead><tr><th>Column</th><th>Meaning</th><th /></tr></thead>
            <tbody>{f.cols.map(([c, m, req]) => <tr key={c}><td className="mono text-white">{c}</td><td>{m}</td><td className="text-xs">{req ? "required" : <span className="text-muted">optional</span>}</td></tr>)}</tbody>
          </table>
          <p className="mt-3 text-xs text-muted">Column names are case-insensitive.</p>
        </Card>

        <Card title="Validate a file">
          <div className="flex flex-wrap items-center gap-3">
            <FileInput onFile={(x) => { setFile(x); validate.reset(); }} label={file ? file.name : `Choose ${kind} CSV`} />
            <button className="btn" disabled={!file || validate.isPending} onClick={() => validate.mutate()}>Validate</button>
          </div>
          <div className="mt-4 space-y-2 text-sm">
            <ErrorBox error={validate.error} />
            {validate.data && (validate.data.ok ? (
              <>
                <p className="text-good">✓ Valid: {validate.data.rows} rows{validate.data.lap_length_m ? `, lap ${validate.data.lap_length_m} m in ${validate.data.lap_time_s} s` : ""}{validate.data.stints ? `, ${validate.data.stints} stints` : ""}.</p>
                {validate.data.warnings.map((w) => <p key={w} className="text-xs text-amber-300">• {w}</p>)}
                {validate.data.preview && (
                  <div className="overflow-x-auto">
                    <table className="data"><thead><tr>{Object.keys(validate.data.preview[0] ?? {}).map((k) => <th key={k}>{k}</th>)}</tr></thead>
                      <tbody>{validate.data.preview.map((row, i) => <tr key={i}>{Object.values(row).map((v, j) => <td key={j} className="mono">{String(v)}</td>)}</tr>)}</tbody></table>
                  </div>
                )}
              </>
            ) : validate.data.errors.map((e) => <p key={e} className="text-bad">✗ {e}</p>))}
          </div>
        </Card>
      </div>

      {kind === "telemetry" && (
        <Card title="Export a real lap as CSV" subtitle="Download any lap in the upload format. Useful as an example, or to edit and re-upload.">
          {DEMO ? <p className="text-sm text-muted">Lap downloads come from the PitWall AI server, so they're off in this static demo.</p> : (
            <>
              <SessionPicker value={sel} onChange={setSel} />
              <div className="mt-3">
                {exportUrl ? <a className="btn" href={exportUrl}>Download lap CSV</a> : <span className="text-sm text-muted">Pick a driver to enable the download.</span>}
              </div>
            </>
          )}
        </Card>
      )}
    </div>
  );
}
