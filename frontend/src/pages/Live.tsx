import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useReducer, useRef, useState } from "react";
import { Chart } from "../components/Chart";
import { Card, CompoundDot, ErrorBox, Field, Loading, Stat, StintBar, Tabs } from "../components/ui";
import { API_BASE, DEMO, fmtLap, getJSON, postJSON, putJSON, REPO_URL, signed, type Strategy } from "../lib/api";
import {
  DEFAULT_VOICE, EngineerVoice, englishVoices, onVoicesChanged, VOICE_MODES, type RadioMessage, type VoiceMode, type VoiceSettings,
} from "../lib/radio";
import { Mic } from "../lib/mic";
import RadioWorker from "../lib/radioWorker?worker";
import { Result, type Compare } from "./DrivingCoach";

// ---------------------------------------------------------------- what /live/state returns
type Wheel = "RL" | "RR" | "FL" | "FR";
type Wheels = Record<Wheel, number> | null;
interface CarView {
  index: number; name: string; team: string | null; position: number; gap_ahead: number | null; compound: string | null;
  tyre_age: number | null; stops: number; in_pit: boolean; last_lap: number | null; retired: boolean; pace: number | null;
}
interface Snapshot {
  context: { track: string | null; total_laps: number | null; track_length: number | null; track_temp: number | null; air_temp: number | null;
    safety_car: string | null; session: string; is_race: boolean };
  info: { weather?: string; forecast?: { minutes: number; weather: string; rain: number }[]; pit_window?: { ideal: number; latest: number } | null };
  car: null | {
    lap: number | null; lap_time: number | null; position: number | null; in_pit: boolean; lap_invalid: boolean; penalties_s: number | null;
    cc_warnings: number | null; speed: number | null; gear: number | null; drs: boolean | null; compound: string | null; tyre_age: number | null;
    tyre_wear: Wheels; tyre_surface: Wheels; tyre_inner: Wheels; brake_temp: Wheels; tyre_pressure: Wheels;
    wings: { front_left: number; front_right: number; rear: number } | null; fuel_kg: number | null; fuel_laps: number | null;
    ers_pct: number | null; ers_mode: string | null; stops: number;
  };
  cars: CarView[]; player: number | null; teammate: number | null;
}
interface Message extends RadioMessage { lap: number | null; clock: string }
interface LapRow {
  lap: number; time: number; delta: number | null; invalid: boolean; pit: boolean; complete: boolean; compound: string; tyre_life: number | null;
  neutralised: boolean; tip: string | null; events: { kind: string; corner: string | null; detail: string }[]; is_best: boolean;
  wear: number | null; analysable: boolean; thermal: { tyre_inner?: Record<Wheel, number>; brake_peak?: Record<Wheel, number> } | null;
}
interface Call {
  kind: "box" | "stay" | "stay_to_flag"; lap?: number; compound: string | null; laps_to_go?: number; window?: [number, number] | null;
  driver?: boolean;   // the plan follows the driver's own wishes
}
interface StrategyState {
  status: "ok" | "off" | "error"; reason: string | null; call?: Call; best?: Strategy; alternatives?: Strategy[]; recommendations?: string[];
  wants?: Record<string, string | number> | null; driver_notes?: string[]; driver_warnings?: string[];
  deg?: { compound: string; ratio: number | null; laps: number }[]; wear?: { limit_pct: number; now_pct: number | null; per_lap: number | null; laps_left: number | null };
  pit_loss?: number; sc_pit_loss?: number; circuit_known?: boolean; game_window?: { ideal: number; latest: number } | null; total_laps?: number;
}
type Priority = "team" | "me" | "teammate" | "off";
interface Team {
  priority: Priority; sprint: boolean; my_points: number | null; teammate_points: number | null; rival_driver: string | null;
  rival_driver_points: number | null; team_points: number | null; rival_team: string | null; rival_team_points: number | null;
}
interface Champ {
  me: number; teammate: number | null; team: number; rival_driver?: { name: string; position: number; points: number };
  rival_team?: { name: string; points: number }; wdc_gap?: number; teammate_wdc_gap?: number; wcc_gap?: number;
}
interface Status { listening: boolean; port: number | null; error: string | null; packets: number; packets_per_s: number; receiving: boolean; folder: string }
/** Who answers when you talk: the AI engineer (Claude), or the basic one (why_not says why). */
interface TalkStatus { ai: boolean; model: string | null; why_not: string | null; error: string | null }
interface LiveState {
  status: Status; snapshot: Snapshot | null; messages: Message[]; last_id: number; laps: LapRow[]; strategy: StrategyState | null;
  delta: { best_lap: number; best_time: number; delta: number; predicted: number } | null; best?: { lap: number; time: number } | null;
  ideal?: number | null; team: Team; championship: Champ | null; talk?: TalkStatus; coaching?: boolean;
}
interface SayResult { heard: Message; reply: Message | null; engineer: "ai" | "basic" }
interface Series { distance: number[]; speed: number[]; throttle: number[]; brake: number[]; delta?: number[] }
interface Trace { length: number | null; best_lap: number | null; best: Series | null; current: Series | null }

const WHEELS: Wheel[] = ["FL", "FR", "RL", "RR"];
const TEAM_KEY = "pitwall.live.team", PORT_KEY = "pitwall.live.port", VOICE_KEY = "pitwall.live.voice";
const DEFAULT_TEAM: Team = { priority: "team", sprint: false, my_points: null, teammate_points: null, rival_driver: null,
  rival_driver_points: null, team_points: null, rival_team: null, rival_team_points: null };
const plural = (c: string) => `${c.toLowerCase()}s`;
const readStore = <T,>(key: string, fallback: T): T => {
  try { const v = localStorage.getItem(key); return v ? { ...fallback, ...JSON.parse(v) } : fallback; } catch { return fallback; }
};

// ---------------------------------------------------------------- polling and the radio voice
function useLive(enabled: boolean) {
  const [state, setState] = useState<LiveState | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [baseline, setBaseline] = useState<number | null>(null);   // messages up to here were already there: not read out
  const last = useRef(0);
  useEffect(() => {
    if (!enabled) return;
    let stop = false, timer = 0;
    const tick = async () => {
      try {
        let s = await getJSON<LiveState>(`/live/state?since=${last.current}`);
        if (s.last_id < last.current) {      // the server restarted: start the feed again
          last.current = 0;
          s = await getJSON<LiveState>("/live/state?since=0");
          setMessages([]);
        }
        if (stop) return;
        setBaseline((b) => b ?? s.last_id);
        if (s.messages.length) {
          last.current = s.messages[s.messages.length - 1].id;
          setMessages((m) => [...m, ...s.messages].slice(-300));
        }
        setState(s);
        setError(null);
      } catch (e) {
        if (!stop) setError(e instanceof Error ? e.message : String(e));
      }
      if (!stop) timer = window.setTimeout(tick, 300);
    };
    tick();
    return () => { stop = true; window.clearTimeout(timer); };
  }, [enabled]);
  return { state, messages, error, baseline };
}

const isAnswer = (m: RadioMessage) => m.kind === "answer" || m.kind === "radio";
/** Your conversation with the engineer: what you said, and its replies. */
const isChat = (m: RadioMessage) => m.kind === "driver" || (m.kind === "answer" && (m.topic === "chat" || m.reply_to != null));
/** The call the engineer panel shows: what's being said, or the last one worth acting on. */
const lastCall = (messages: Message[]) =>
  [...messages].reverse().find((m) => m.kind !== "radio" && m.kind !== "driver" && (m.priority !== "info" || m.kind === "answer")) ?? null;
const hasClicked = () => (navigator as Navigator & { userActivation?: { hasBeenActive: boolean } }).userActivation?.hasBeenActive ?? false;

/** The engineer's voice: its settings, what it's saying now, and the radio feed it reads from. */
function useEngineerVoice() {
  const [settings, setSettings] = useState<VoiceSettings>(() => readStore(VOICE_KEY, DEFAULT_VOICE));
  const engine = useMemo(() => new EngineerVoice(settings), []);   // eslint-disable-line react-hooks/exhaustive-deps
  const [speaking, setSpeaking] = useState<RadioMessage | null>(null);
  const [unlocked, setUnlocked] = useState(hasClicked);
  const [voices, setVoices] = useState(englishVoices);
  const [feedOk, setFeedOk] = useState<boolean | null>(null);
  const current = useRef(settings);
  const before = useRef<VoiceMode>(settings.mode === "urgent" || settings.mode === "off" ? "key" : settings.mode);   // after "quiet please"
  const listen = useRef<(() => void) | null>(null);   // push to talk from the wheel (set by useTalk)

  useEffect(() => {
    engine.settings = current.current = settings;
    localStorage.setItem(VOICE_KEY, JSON.stringify(settings));
  }, [engine, settings]);
  useEffect(() => engine.subscribe(setSpeaking), [engine]);
  useEffect(() => onVoicesChanged(() => setVoices(englishVoices())), []);
  useEffect(() => {   // browsers only allow sound after a click on the page
    const unlock = () => { engine.unlock(); setUnlocked(true); };
    if (hasClicked()) unlock();
    document.addEventListener("pointerdown", unlock, true);
    document.addEventListener("keydown", unlock, true);
    return () => { document.removeEventListener("pointerdown", unlock, true); document.removeEventListener("keydown", unlock, true); };
  }, [engine]);
  useEffect(() => () => engine.stop(), [engine]);   // leaving the page: stop talking

  useEffect(() => {
    const worker = new RadioWorker();
    worker.onmessage = (e: MessageEvent<{ type: "messages"; messages: RadioMessage[] } | { type: "status"; ok: boolean }>) => {
      if (e.data.type === "status") { setFeedOk(e.data.ok); return; }
      const setMode = (mode: VoiceMode) => {
        if (mode === "urgent" && current.current.mode !== "urgent") before.current = current.current.mode;
        const next = { ...current.current, mode };
        engine.settings = current.current = next;
        setSettings(next);
      };
      for (const m of e.data.messages) {
        if (m.voice === "listen") { listen.current?.(); continue; }   // push to talk from the wheel
        if (m.voice === "toggle") {        // "quiet please" (or back to the full radio) from a wheel button
          const mode = current.current.mode;
          if (mode === "off") continue;
          const quiet = mode !== "urgent";
          setMode(quiet ? "urgent" : before.current);
          engine.push({ ...m, say: quiet ? "Copy. Urgent calls only." : "Copy. Back to the full radio." });
          continue;
        }
        if (m.voice) {                     // the driver asked the engineer for less (or more) radio: it says so itself
          if (current.current.mode !== "off") setMode(m.voice);
          continue;
        }
        engine.push(m);
      }
    };
    worker.postMessage({ type: "start", base: API_BASE });
    return () => worker.terminate();
  }, [engine]);

  const update = (patch: Partial<VoiceSettings>) => setSettings((s) => ({ ...s, ...patch }));
  return { settings, update, engine, speaking, unlocked, voices, feedOk, listen };
}
type Voice = ReturnType<typeof useEngineerVoice>;

const OPEN_MIC_KEY = "pitwall.live.openmic";

/** Talking to the engineer: the microphone (push to talk or open mic), typed lines, and the reply. */
function useTalk(voice: Voice, canTalk: boolean) {
  const [openMic, setOpenMic] = useState(() => localStorage.getItem(OPEN_MIC_KEY) === "1");
  const [, redraw] = useReducer((n: number) => n + 1, 0);
  const sendRef = useRef<(text: string, alternatives: string[], source: "voice" | "typed" | "open_mic") => void>(() => {});
  const mic = useMemo(() => new Mic((h) => sendRef.current(h.text, h.alternatives, h.open ? "open_mic" : "voice")), []);
  const say = useMutation({
    mutationFn: (body: { text: string; alternatives: string[]; source: string }) => postJSON<SayResult>("/live/say", body),
  });
  sendRef.current = (text, alternatives, source) => { if (canTalk) say.mutate({ text, alternatives, source }); };

  useEffect(() => mic.subscribe(redraw), [mic]);
  useEffect(() => () => mic.dispose(), [mic]);
  useEffect(() => { voice.engine.hold(mic.state === "push"); }, [mic.state, voice.engine]);   // one radio channel
  useEffect(() => { mic.speaking(voice.speaking?.say ?? null); }, [mic, voice.speaking]);
  useEffect(() => {
    localStorage.setItem(OPEN_MIC_KEY, openMic ? "1" : "0");
    mic.open(openMic && canTalk);
  }, [mic, openMic, canTalk]);
  useEffect(() => {   // the wheel's push to talk, and holding T on the page
    voice.listen.current = () => { if (canTalk) mic.push(); };
    const typing = ({ target: t }: KeyboardEvent) => t instanceof HTMLTextAreaElement || t instanceof HTMLSelectElement
      || (t instanceof HTMLElement && t.isContentEditable)
      || (t instanceof HTMLInputElement && !["checkbox", "radio", "range", "button", "submit"].includes(t.type));
    const down = (e: KeyboardEvent) => { if (e.key.toLowerCase() === "t" && !e.repeat && !typing(e) && canTalk) mic.push(); };
    const up = (e: KeyboardEvent) => { if (e.key.toLowerCase() === "t") mic.release(); };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); voice.listen.current = null; };
  }, [mic, voice.listen, canTalk]);

  return { mic, openMic, setOpenMic, say, send: (text: string) => sendRef.current(text, [], "typed") };
}
type Talk = ReturnType<typeof useTalk>;

// ---------------------------------------------------------------- the page
export default function Live() {
  if (DEMO) return <DemoNote />;
  return <LiveEngineer />;
}

function DemoNote() {
  return (
    <div className="space-y-5">
      <h1 className="text-2xl font-bold text-white">Live race engineer</h1>
      <Card title="Runs next to the game">
        <p className="text-sm leading-relaxed text-muted">
          Live mode listens to the EA SPORTS F1 game's telemetry while you drive: radio calls for strategy, team orders, tyres,
          brakes, fuel and weather, and coaching after every lap. It needs PitWall AI running on your computer, so it's off in this
          static demo. {REPO_URL ? <a className="text-white underline" href={`${REPO_URL}#live-race-engineer`}>How to run it</a> : "See the README to run it."}
        </p>
      </Card>
    </div>
  );
}

function LiveEngineer() {
  const [port, setPort] = useState<number>(() => readStore(PORT_KEY, { port: 20777 }).port);
  const start = useMutation({ mutationFn: (p: number) => postJSON<Status>("/live/start", { port: p }) });
  const stopL = useMutation({ mutationFn: () => postJSON<Status>("/live/stop", {}) });
  const { state, messages, error } = useLive(true);
  const voice = useEngineerVoice();
  const talk = useTalk(voice, !!state?.snapshot?.car);
  const [selected, setSelected] = useState<number | null>(null);
  const [board, setBoard] = useState(false);

  useEffect(() => { start.mutate(port); }, []);   // eslint-disable-line react-hooks/exhaustive-deps

  if (error && !state) return <ErrorBox error={`The PitWall AI server isn't answering (${error}). Start it with dev.ps1, then reload.`} />;
  if (!state) return <Loading text="Connecting to the live engineer…" />;
  const st = state.status, snap = state.snapshot;
  const car = snap?.car ?? null, ctx = snap?.context;
  const cars = snap?.cars ?? [];
  const me = cars.find((c) => c.index === snap?.player) ?? null;
  const mate = snap?.teammate != null ? cars.find((c) => c.index === snap.teammate) ?? null : null;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="max-w-3xl">
          <h1 className="text-2xl font-bold text-white">Live race engineer</h1>
          <p className="text-sm text-muted">Your pit wall while you drive the EA SPORTS F1 game: it talks you through strategy, team orders, tyres, brakes, fuel, weather and your driving, and answers when you ask.</p>
        </div>
        {car && ctx && <button className="btn btn-ghost !px-3 !py-1.5 text-xs" onClick={() => setBoard(true)} title="Big numbers for a second screen or a tablet by the wheel">Pit board view</button>}
      </div>

      <StatusBar st={st} port={port} setPort={setPort} onStart={() => { localStorage.setItem(PORT_KEY, JSON.stringify({ port })); start.mutate(port); }}
        onStop={() => stopL.mutate()} startError={start.error} busy={start.isPending} />
      {error && <ErrorBox error={`Lost the server: ${error}`} />}
      <EngineerPanel voice={voice} talk={talk} status={state.talk} messages={messages} canAsk={!!car} />
      {!st.receiving && <Setup port={st.port ?? port} />}

      {snap && car && ctx && (
        <>
          <TopTiles state={state} />
          <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_400px]">
            <div className="min-w-0 space-y-5">
              <Radio messages={messages} onReplay={voice.engine.supported ? (m) => voice.engine.push(m, true) : undefined} />
              <CurrentLap enabled={st.receiving} />
              <LapsTable laps={state.laps} selected={selected} onPick={(n) => setSelected((s) => (s === n ? null : n))} />
            </div>
            <div className="min-w-0 space-y-5">
              {ctx.is_race && <StrategyCard s={state.strategy} totalLaps={ctx.total_laps ?? 0} />}
              {ctx.is_race && <TeamCard state={state} me={me} mate={mate} cars={cars} />}
              <TyresCard car={car} />
              <CarCard car={car} snap={snap} />
              {ctx.is_race && <RunningOrder cars={cars} player={snap.player} teammate={snap.teammate} />}
            </div>
          </div>
          {selected !== null && <LapAnalysis lap={selected} best={state.best?.lap ?? null} />}
          {board && <PitBoard state={state} call={voice.speaking ?? lastCall(messages)} speaking={!!voice.speaking} onClose={() => setBoard(false)} />}
        </>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- the engineer: voice, last call, questions
const ASKS: { topic: string; label: string; title: string }[] = [   // in UDP Action order: WHEEL in backend/app/live/answers.py
  { topic: "plan", label: "Plan", title: "The pit plan from here, plan B, and how long the tyres last" },
  { topic: "gaps", label: "Gaps", title: "The cars ahead and behind: gaps, tyres and pace" },
  { topic: "tyres", label: "Tyres", title: "Compound, age, wear and temperatures" },
  { topic: "pace", label: "Pace", title: "Your last lap against your best, and where the time went" },
  { topic: "fuel", label: "Fuel & battery", title: "Fuel against the laps left, and the battery" },
  { topic: "weather", label: "Weather", title: "Now and the forecast" },
  { topic: "team", label: "Team", title: "Your teammate, and the points as they stand" },
  { topic: "repeat", label: "Say again", title: "Repeat the last call" },
  { topic: "quiet", label: "Quiet please", title: "Urgent calls only (press again for the full radio)" },
];
const WHEEL_ACTIONS = [...ASKS.map((a) => a.label), "Talk (push to talk)"];   // UDP Action 1, 2, ...

function Bars({ on }: { on: boolean }) {
  return (
    <span className={`inline-flex h-4 items-end gap-[2px] ${on ? "" : "opacity-50"}`} aria-hidden>
      {[0, 1, 2, 3].map((i) => <span key={i} className={`w-[3px] rounded-sm bg-current ${on ? "radio-bar" : ""}`}
        style={{ height: on ? "100%" : `${35 + (i % 2) * 25}%`, animationDelay: `${i * 0.13}s` }} />)}
    </span>
  );
}

function EngineerPanel({ voice, talk, status: talkStatus, messages, canAsk }: {
  voice: Voice; talk: Talk; status?: TalkStatus; messages: Message[]; canAsk: boolean;
}) {
  const { settings, update, engine, speaking, unlocked, feedOk } = voice;
  const [open, setOpen] = useState(false);
  const ask = useMutation({ mutationFn: (topic: string) => postJSON<RadioMessage>("/live/ask", { topic }) });
  const shown = speaking ?? lastCall(messages);
  const urgent = shown?.priority === "urgent";
  const status = !engine.supported ? "This browser can't speak: open the page in Edge or Chrome to hear the engineer."
    : settings.mode === "off" ? "Voice off: the calls are only written."
      : speaking ? "On the radio" : feedOk === false ? "Can't reach the radio feed: is the server running?"
        : "Listening. Keep this tab open while you drive: the engineer talks even with the game in front.";
  return (
    <section className="panel overflow-hidden" aria-label="Race engineer">
      <div className="flex flex-wrap items-center gap-3 border-b border-edge px-4 py-3">
        <span className={`grid h-10 w-10 shrink-0 place-items-center rounded-full ${speaking ? "bg-accent text-white" : "bg-panel2 text-muted"}`}><Bars on={!!speaking} /></span>
        <div className="min-w-0">
          <div className="text-sm font-semibold text-white">Your race engineer</div>
          <div className="text-xs text-muted">{status}</div>
        </div>
        <div className="ml-auto flex flex-wrap items-center gap-2">
          <Tabs label="Engineer's voice" value={settings.mode} options={VOICE_MODES}
            onChange={(mode) => { update({ mode }); if (mode === "off") engine.stop(); }} />
          <button className="btn btn-ghost !px-3 !py-1.5 text-xs" aria-expanded={open} onClick={() => setOpen((o) => !o)}>Voice settings</button>
        </div>
      </div>
      {settings.mode !== "off" && engine.supported && !unlocked && (
        <button className="block w-full border-b border-edge bg-amber-500/10 px-4 py-2 text-left text-sm text-amber-200" onClick={() => engine.test()}>
          <b>Click here (or anywhere on the page) to switch the voice on.</b> Browsers don't let a page make a sound until you've clicked on it once.
        </button>
      )}
      {open && <VoiceSettingsRow voice={voice} />}
      <div className="space-y-3 px-4 py-4">
        <div className={`rounded-xl px-4 py-3 ${urgent ? "bg-red-950/60 ring-1 ring-accent" : shown && isAnswer(shown) ? "bg-sky-500/10" : "bg-panel2"}`}>
          <div className="label flex flex-wrap items-center gap-2">
            <span className={speaking ? "text-white" : ""}>{speaking ? "On the radio" : shown?.kind === "answer" ? (isChat(shown) ? "Engineer" : "You asked") : "Last call"}</span>
            {shown?.lap != null && <span>· Lap {shown.lap}</span>}
            {shown?.clock && <span className="mono normal-case">{shown.clock}</span>}
            {shown && !speaking && engine.supported && (
              <button className="ml-auto rounded px-2 py-0.5 normal-case tracking-normal text-muted hover:bg-panel hover:text-white" onClick={() => engine.push(shown, true)}>Say again</button>
            )}
          </div>
          <p className={`mt-1 leading-snug text-white ${urgent ? "text-xl font-bold" : "text-lg font-semibold"}`}>
            {shown ? shown.text : "Quiet so far. The engineer calls in as you drive."}
          </p>
        </div>
        <TalkBox talk={talk} status={talkStatus} messages={messages} canTalk={canAsk} />
        <div className="flex flex-wrap items-center gap-2">
          <span className="label mr-1">Quick questions</span>
          {ASKS.map((a) => (
            <button key={a.topic} className="btn btn-ghost !px-3 !py-1.5 text-xs" title={canAsk ? a.title : "Once the game is sending data"}
              disabled={!canAsk || ask.isPending} onClick={() => ask.mutate(a.topic)}>
              {a.topic === "quiet" && settings.mode === "urgent" ? "Full radio" : a.label}
            </button>
          ))}
        </div>
        {ask.error ? <ErrorBox error={ask.error} /> : null}
        <details className="rounded-lg border border-edge px-3 py-2 text-xs">
          <summary className="cursor-pointer font-semibold text-white">Talk and ask from your wheel while you drive</summary>
          <p className="mt-2 leading-relaxed text-muted">In the game's controls settings, edit your wheel's (or pad's) button mapping and give spare buttons the
            actions <b className="text-white">UDP Action 1</b>, <b className="text-white">UDP Action 2</b> and so on. The game sends those presses with the
            telemetry and does nothing else with them, so they're free for the engineer. <b className="text-white">UDP Action 10</b> is push to talk: press
            it, say what you want, and the engineer answers on the radio. Allow the microphone on this page once first (press Talk).</p>
          <ol className="mt-2 grid gap-x-4 gap-y-1 sm:grid-cols-2 lg:grid-cols-3">
            {WHEEL_ACTIONS.map((label, i) => <li key={label}><span className="mono text-white">UDP Action {i + 1}</span> <span className="text-muted">· {label}</span></li>)}
          </ol>
        </details>
      </div>
    </section>
  );
}

function MicIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" aria-hidden>
      <rect x="9" y="3" width="6" height="11" rx="3" /><path d="M5 11a7 7 0 0 0 14 0M12 18v3" />
    </svg>
  );
}

function TalkBox({ talk, status, messages, canTalk }: { talk: Talk; status?: TalkStatus; messages: Message[]; canTalk: boolean }) {
  const { mic, openMic, setOpenMic, say, send } = talk;
  const [typed, setTyped] = useState("");
  const chat = messages.filter(isChat).slice(-6);
  const listening = mic.state === "push";
  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    const t = typed.trim();
    if (t) { send(t); setTyped(""); }
  };
  const how = !mic.supported ? "This browser can't hear you: open the page in Chrome or Edge to talk, or type below."
    : !canTalk ? "Once the game is sending data you can talk to the engineer."
      : mic.state === "open" ? "Open mic: just talk. What it hears while the engineer speaks is ignored."
        : "Press Talk (or hold T on this page, or a wheel button: see below), say it, and the engineer answers on the radio.";
  return (
    <div className="space-y-3 rounded-xl border border-edge px-4 py-3" aria-label="Talk to the engineer">
      <div className="flex flex-wrap items-center gap-2">
        <button className={`btn !px-4 !py-2 ${listening ? "animate-pulse !bg-accent" : ""}`} aria-pressed={listening}
          disabled={!mic.supported || !canTalk || mic.state === "open"} onClick={() => (listening ? mic.release() : mic.push())}
          title="Or hold T on this page, or press a wheel button mapped to UDP Action 10">
          <MicIcon /> {listening ? "Listening… click when you're done" : "Talk"}
        </button>
        <label className="flex items-center gap-2 text-sm" title="Always listening: no button to press. Best with headphones.">
          <input type="checkbox" checked={openMic} disabled={!mic.supported} onChange={(e) => setOpenMic(e.target.checked)} /> Open mic
        </label>
        <form className="flex min-w-[220px] flex-1 gap-2" onSubmit={submit}>
          <input className="input !py-1.5" value={typed} onChange={(e) => setTyped(e.target.value)} maxLength={500} disabled={!canTalk}
            placeholder="…or type: box this lap for softs" aria-label="Type to your engineer" />
          <button className="btn btn-ghost !px-3 !py-1.5 text-xs" disabled={!canTalk || !typed.trim()}>Send</button>
        </form>
      </div>
      <p className="text-xs text-muted">{how}</p>
      {mic.error && <p className="text-xs text-amber-300">{mic.error}</p>}
      {say.error ? <ErrorBox error={say.error} /> : null}
      {(chat.length > 0 || mic.interim || say.isPending) && (
        <ol className="space-y-1.5" aria-label="Your conversation with the engineer" aria-live="polite">
          {chat.map((m) => (
            <li key={m.id} className={`flex ${m.kind === "driver" ? "justify-end" : ""}`}>
              <span className={`max-w-[85%] rounded-xl px-3 py-1.5 text-sm ${m.kind === "driver" ? "bg-white/10 text-white" : "bg-sky-500/10 text-white"}`}>
                <span className="mr-2 text-[11px] uppercase tracking-wide text-muted">{m.kind === "driver" ? "You" : "Engineer"}</span>{m.text}
              </span>
            </li>
          ))}
          {mic.interim && <li className="flex justify-end"><span className="max-w-[85%] rounded-xl bg-white/5 px-3 py-1.5 text-sm italic text-muted">{mic.interim}…</span></li>}
          {say.isPending && <li className="flex items-center gap-2 text-xs text-muted"><span className="text-sky-300"><Bars on /></span> The engineer is answering…</li>}
        </ol>
      )}
      <EngineerKind status={status} />
    </div>
  );
}

/** Who answers: the AI engineer, or the basic one (and how to switch the AI on). */
function EngineerKind({ status }: { status?: TalkStatus }) {
  if (!status) return null;
  if (status.ai) {
    return (
      <p className="text-xs text-muted">
        <b className="text-sky-300">AI engineer</b> ({status.model}): talk about anything, the plan, your driving, the car, the title fight. It knows the whole
        race as the pit wall sees it, remembers the conversation, and can change the plan and the radio for you.
        {status.error && <span className="text-amber-300"> It couldn't answer just now, so the basic engineer did ({status.error}).</span>}
      </p>
    );
  }
  return (
    <details className="text-xs text-muted">
      <summary className="cursor-pointer"><b className="text-white">Basic engineer</b>: plan changes (box this lap, softs next, go long, to the end, stay out,
        back to the plan), questions (gap, tyres, pace, fuel, weather, team) and the radio (quiet please, no coaching). Want one you can talk to about anything?</summary>
      <p className="mt-1.5 leading-relaxed">{status.why_not} The AI engineer is Claude, Anthropic's AI model, with the race state sent along with each thing you
        say. Get an API key at console.anthropic.com (paid per use: a race of talking usually costs well under a dollar), then in PowerShell
        run <span className="mono text-white">setx ANTHROPIC_API_KEY "your-key"</span>, open a new PowerShell window and start PitWall AI again.</p>
    </details>
  );
}

function VoiceSettingsRow({ voice }: { voice: Voice }) {
  const { settings, update, voices, engine } = voice;
  const natural = voices.some((v) => /natural|neural/i.test(v.name));
  return (
    <div className="space-y-2 border-b border-edge bg-ink/40 px-4 py-3">
      <div className="grid items-end gap-3 sm:grid-cols-2 lg:grid-cols-[minmax(0,2fr)_1fr_1fr_auto_auto]">
        <Field label="Voice">
          <select className="input !py-1" value={settings.voice ?? ""} onChange={(e) => update({ voice: e.target.value || null })}>
            <option value="">Best available{voices[0] ? ` (${voices[0].name})` : ""}</option>
            {voices.map((v) => <option key={v.voiceURI} value={v.voiceURI}>{v.name} · {v.lang}</option>)}
          </select>
        </Field>
        <Field label={`Speed ${settings.rate.toFixed(2)}×`}>
          <input type="range" min={0.8} max={1.5} step={0.05} value={settings.rate} onChange={(e) => update({ rate: +e.target.value })} />
        </Field>
        <Field label={`Volume ${Math.round(settings.volume * 100)}%`}>
          <input type="range" min={0.1} max={1} step={0.05} value={settings.volume} onChange={(e) => update({ volume: +e.target.value })} />
        </Field>
        <label className="flex items-center gap-2 pb-1.5 text-sm"><input type="checkbox" checked={settings.beeps} onChange={(e) => update({ beeps: e.target.checked })} /> Radio beeps</label>
        <button className="btn !px-3 !py-1.5 text-xs" onClick={() => engine.test()}>Radio check</button>
      </div>
      <p className="text-xs text-muted">
        {natural ? "Voices marked “Natural” sound the most human." : "For a more human voice, open this page in Microsoft Edge: its “Natural” voices sound far better than the standard ones."}
        {" "}Urgent calls (box, safety car, damage, penalties) cut in; routine ones are skipped when the radio is busy.
      </p>
    </div>
  );
}

function StatusBar({ st, port, setPort, onStart, onStop, startError, busy }: {
  st: Status; port: number; setPort: (p: number) => void; onStart: () => void; onStop: () => void; startError: unknown; busy: boolean;
}) {
  const tone = st.receiving ? "bg-good" : st.listening ? "bg-amber-400" : "bg-bad";
  const text = st.receiving ? `Receiving from the game · ${st.packets_per_s} packets/s`
    : st.listening ? `Listening on UDP port ${st.port}: waiting for the game` : "Not listening";
  return (
    <div className="panel flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3 text-sm">
      <span className="flex items-center gap-2"><span className={`h-2.5 w-2.5 rounded-full ${tone} ${st.receiving ? "animate-pulse" : ""}`} />
        <b className="text-white">{text}</b></span>
      <span className="text-xs text-muted">Laps saved to <span className="mono">{st.folder}</span></span>
      <span className="ml-auto flex items-center gap-2">
        <label className="flex items-center gap-1.5 text-xs text-muted">UDP port
          <input className="input !w-24 !py-1" type="number" value={port} onChange={(e) => setPort(+e.target.value)} /></label>
        {st.listening
          ? <button className="btn btn-ghost !px-3 !py-1.5 text-xs" onClick={onStop}>Stop</button>
          : <button className="btn !px-3 !py-1.5 text-xs" onClick={onStart} disabled={busy}>Start listening</button>}
        {st.listening && port !== st.port && <button className="btn !px-3 !py-1.5 text-xs" onClick={onStart}>Switch port</button>}
      </span>
      {(st.error || startError) ? <div className="w-full"><ErrorBox error={st.error ?? startError} /></div> : null}
    </div>
  );
}

function Setup({ port }: { port: number }) {
  return (
    <Card title="Connect the game" subtitle="In the game: Settings → Telemetry Settings. Then just drive: the engineer comes on the radio by itself.">
      <div className="grid gap-4 md:grid-cols-2">
        <table className="data">
          <tbody>
            {[["UDP Telemetry", "On"], ["UDP Broadcast Mode", "Off"], ["UDP IP Address", "127.0.0.1 (game on this PC) or this PC's IP (console)"],
              ["UDP Port", String(port)], ["UDP Send Rate", "60 Hz (20 is fine too)"], ["UDP Format", "The newest it offers (2025 on F1 25)"]]
              .map(([k, v]) => <tr key={k}><td className="text-muted">{k}</td><td className="text-white">{v}</td></tr>)}
          </tbody>
        </table>
        <ul className="space-y-2 text-sm text-muted">
          <li>Works with F1 23, F1 24 and F1 25. If Windows asks, allow Python through the firewall.</li>
          <li>Only one program can use the port: close SimHub or other telemetry apps (or <span className="mono">record_game.py</span>), or pick another port here and in the game.</li>
          <li>Every lap is saved as a CSV with all of the game's channels, so you can upload it on the other pages later.</li>
          <li>No game to hand? <span className="mono text-white">python -m scripts.fake_game --speed 8</span> (in <span className="mono">backend</span>) sends a made-up race.</li>
        </ul>
      </div>
    </Card>
  );
}

/** The cars either side of you in the running order. */
function neighbours(snap: Snapshot) {
  const me = snap.cars.find((c) => c.index === snap.player);
  const byPos = new Map(snap.cars.filter((c) => !c.retired).map((c) => [c.position, c]));
  return { me, ahead: me ? byPos.get(me.position - 1) : undefined, behind: me ? byPos.get(me.position + 1) : undefined };
}

function TopTiles({ state }: { state: LiveState }) {
  const snap = state.snapshot!, car = snap.car!, ctx = snap.context;
  const last = [...state.laps].reverse().find((l) => l.complete);
  const d = state.delta;
  const { me, ahead, behind } = neighbours(snap);
  const tag = (c?: CarView) => (c ? `${c.name}${c.index === snap.teammate ? " (teammate)" : ""}${c.compound ? ` · ${c.compound[0]}${c.tyre_age ?? ""}` : ""}` : undefined);
  return (
    <div className={`grid grid-cols-2 gap-3 sm:grid-cols-4 ${ctx.is_race ? "lg:grid-cols-7" : "lg:grid-cols-5"}`}>
      <Stat label={ctx.session} value={ctx.is_race && ctx.total_laps ? `Lap ${car.lap ?? "–"}/${ctx.total_laps}` : `Lap ${car.lap ?? "–"}`}
        hint={`${ctx.track ?? "…"}${ctx.safety_car ? ` · ${ctx.safety_car}` : ""}`} />
      <Stat label="Position" value={car.position ? `P${car.position}` : "–"} hint={car.in_pit ? "in the pit lane" : car.lap_invalid ? "lap invalid" : undefined} tone={car.lap_invalid ? "bad" : undefined} />
      {ctx.is_race && <Stat label="Car ahead" value={me?.position === 1 ? "Leader" : me?.gap_ahead != null ? `${me.gap_ahead.toFixed(1)}s` : "–"}
        tone={me?.gap_ahead != null && me.position > 1 && me.gap_ahead < 1 ? "good" : undefined} hint={me?.position === 1 ? undefined : tag(ahead)} />}
      {ctx.is_race && <Stat label="Car behind" value={behind?.gap_ahead != null ? `${behind.gap_ahead.toFixed(1)}s` : "–"}
        tone={behind?.gap_ahead != null && behind.gap_ahead < 1 && behind.index !== snap.teammate ? "bad" : undefined} hint={tag(behind) ?? "nobody"} />}
      <Stat label="This lap" value={fmtLap(car.lap_time)} hint={d ? `predicted ${fmtLap(d.predicted)}` : undefined} />
      <Stat label="To your best" value={d ? `${signed(d.delta, 2)}s` : "–"} tone={d ? (d.delta > 0.05 ? "bad" : d.delta < -0.05 ? "good" : undefined) : undefined} hint={d ? `vs lap ${d.best_lap}` : "after your first full lap"} />
      <Stat label="Last lap" value={fmtLap(last?.time)}
        hint={[state.best && `best ${fmtLap(state.best.time)}`, state.ideal && `ideal ${fmtLap(state.ideal)}`].filter(Boolean).join(" · ") || undefined} />
    </div>
  );
}

const PRIORITY_STYLE: Record<Message["priority"], string> = {
  urgent: "border-l-4 border-accent bg-red-950/40", advice: "border-l-4 border-amber-400/80 bg-amber-500/5", info: "border-l-4 border-edge",
};
const ANSWER_STYLE = "border-l-4 border-sky-400/80 bg-sky-500/5";
const DRIVER_STYLE = "border-l-4 border-white/40 bg-white/5";
const radioLabel = (m: Message) => m.kind === "driver" ? "you said" : m.kind !== "answer" ? m.kind : isChat(m) ? "engineer" : `you asked: ${m.topic}`;

function Radio({ messages, onReplay }: { messages: Message[]; onReplay?: (m: Message) => void }) {
  const [filter, setFilter] = useState<"all" | "key">("all");
  const shown = messages.filter((m) => filter === "all" || m.priority !== "info" || isAnswer(m) || m.kind === "driver").slice().reverse();
  return (
    <Card title="Team radio" subtitle="Newest first. Red: act now. Amber: worth doing. Blue: the engineer answering you. Grey edge: what you said."
      right={<Tabs label="Show" value={filter} onChange={setFilter} options={[{ value: "all", label: "All" }, { value: "key", label: "Key calls" }]} />}>
      {shown.length === 0 && <p className="text-sm text-muted">Quiet so far. Calls appear here as you drive.</p>}
      <ol className="max-h-[420px] space-y-1.5 overflow-y-auto pr-1" aria-live="polite">
        {shown.map((m) => (
          <li key={m.id} className={`group rounded-md px-3 py-2 text-sm ${m.kind === "driver" ? DRIVER_STYLE : isAnswer(m) ? ANSWER_STYLE : PRIORITY_STYLE[m.priority]}`}>
            <div className="mb-0.5 flex items-center gap-2 text-[11px] text-muted">
              <span className="mono">{m.clock}</span>{m.lap != null && <span>Lap {m.lap}</span>}
              <span className="uppercase tracking-wide">{radioLabel(m)}</span>
              {onReplay && m.say && <button className="ml-auto rounded px-1.5 opacity-60 hover:bg-panel2 hover:text-white group-hover:opacity-100" onClick={() => onReplay(m)}
                aria-label="Say this again" title="Say this again">▶ say</button>}
            </div>
            <div className={m.priority === "urgent" ? "font-semibold text-white" : ""}>{m.text}</div>
          </li>
        ))}
      </ol>
    </Card>
  );
}

function CurrentLap({ enabled }: { enabled: boolean }) {
  const q = useQuery({ queryKey: ["live-trace"], queryFn: () => getJSON<Trace>("/live/trace"), refetchInterval: enabled ? 1000 : false, staleTime: 0 });
  const t = q.data;
  if (!t?.current && !t?.best) return null;
  const data: Plotly.Data[] = [];
  if (t.best) data.push({ x: t.best.distance, y: t.best.speed, name: `Best (lap ${t.best_lap})`, line: { color: "#7dd3fc", width: 1.4 }, yaxis: "y2" });
  if (t.current) {
    data.push({ x: t.current.distance, y: t.current.speed, name: "This lap", line: { color: "#e10600", width: 1.8 }, yaxis: "y2" });
    if (t.current.delta) data.push({ x: t.current.distance, y: t.current.delta, name: "Gap to best (s)", line: { color: "#fbbf24", width: 2 }, yaxis: "y" });
    data.push({ x: t.current.distance, y: t.current.brake, name: "Brake %", line: { color: "#e10600", width: 1 }, fill: "tozeroy", yaxis: "y3", showlegend: false });
  }
  if (t.best) data.push({ x: t.best.distance, y: t.best.brake.map((b) => -b), name: "Brake best", line: { color: "#7dd3fc", width: 1 }, fill: "tozeroy", yaxis: "y3", showlegend: false });
  return (
    <Card title="This lap vs your best" subtitle="Speed, the gap as it builds (above zero: slower than your best) and brake pressure (yours up, best lap down).">
      <Chart height={380} data={data} layout={{
        xaxis: { title: { text: "Distance (m)" }, range: t.length ? [0, t.length] : undefined, anchor: "y3" },
        yaxis: { domain: [0.72, 1], title: { text: "Gap s" }, zeroline: true },
        yaxis2: { domain: [0.26, 0.68], title: { text: "km/h" } },
        yaxis3: { domain: [0, 0.2], title: { text: "Brk" }, range: [-105, 105], showticklabels: false },
        margin: { l: 56, r: 16, t: 36, b: 40 },
      }} />
    </Card>
  );
}

function LapsTable({ laps, selected, onPick }: { laps: LapRow[]; selected: number | null; onPick: (n: number) => void }) {
  if (!laps.length) return null;
  const note = (l: LapRow) => [l.is_best && "best", l.invalid && "deleted", l.pit && "pit", l.neutralised && "SC/VSC", !l.complete && "partial"].filter(Boolean).join(" · ");
  return (
    <Card title="Laps" subtitle="Click a lap to see it against your best, corner by corner (with what the game's wheel slip, brake and temperature data show).">
      <div className="max-h-[420px] overflow-auto">
        <table className="data">
          <thead><tr><th>Lap</th><th>Time</th><th>To best</th><th>Tyre</th><th>Wear</th><th>Notes</th><th>Biggest loss</th></tr></thead>
          <tbody>
            {[...laps].reverse().map((l) => (
              <tr key={l.lap} onClick={() => l.analysable && onPick(l.lap)} className={`${l.analysable ? "cursor-pointer hover:bg-panel2" : "opacity-70"} ${selected === l.lap ? "bg-panel2" : ""}`}>
                <td className="mono font-semibold text-white">{l.lap}</td>
                <td className={`mono ${l.is_best ? "text-good" : ""}`}>{fmtLap(l.time)}</td>
                <td className={`mono ${l.delta && l.delta > 0 ? "text-bad" : ""}`}>{l.delta != null ? signed(l.delta) : "–"}</td>
                <td className="whitespace-nowrap"><CompoundDot compound={l.compound} /> <span className="mono text-xs">{l.tyre_life ?? ""}</span></td>
                <td className="mono">{l.wear != null ? `${l.wear.toFixed(0)}%` : "–"}</td>
                <td className="text-xs text-muted">{note(l)}{l.events.length ? `${note(l) ? " · " : ""}${l.events.map((e) => `${e.kind === "lockup" ? "lock-up" : e.kind === "off" ? "off" : "spin"} ${e.corner ?? ""}`).join(", ")}` : ""}</td>
                <td className="min-w-[220px] text-xs">{l.tip ?? ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function LapAnalysis({ lap, best }: { lap: number; best: number | null }) {
  const q = useQuery({ queryKey: ["live-lap", lap, best], queryFn: () => getJSON<Compare>(`/live/laps/${lap}`), staleTime: Infinity });
  return (
    <section className="space-y-3">
      <h2 className="text-lg font-semibold text-white">Lap {lap}, corner by corner</h2>
      <p className="text-xs text-muted">Corners are your lap's slow points, numbered C1, C2… in lap order (they can differ from the circuit's official turn numbers). Causes marked "game data" come from wheel slip, brake pressure and the surface under the wheels.</p>
      <ErrorBox error={q.error} />
      {q.isPending && <Loading text="Comparing with your best lap…" />}
      {q.data && <Result c={q.data} shareable={false} />}
    </section>
  );
}

/** The driver's plan wishes in words (see Engineer.wants_text in backend/app/live/engineer.py). */
function describeWants(w: Record<string, string | number>) {
  const parts: string[] = [];
  if (w.box_lap) parts.push(`box on lap ${w.box_lap}`);
  if (w.not_before) parts.push(`no stop before lap ${w.not_before}`);
  if (w.compound) parts.push(`${plural(String(w.compound))} next`);
  if (w.stops_left !== undefined) parts.push(w.stops_left === 0 ? "no more stops" : `${w.stops_left} more stop${Number(w.stops_left) > 1 ? "s" : ""}`);
  if (w.timing) parts.push(w.timing === "early" ? "box early in the window" : "go long");
  return parts.join(", ");
}

function StrategyCard({ s, totalLaps }: { s: StrategyState | null; totalLaps: number }) {
  if (!s) return <Card title="Strategy"><p className="text-sm text-muted">The plan comes after the first lap data.</p></Card>;
  if (!s.call) return <Card title="Strategy"><p className="text-sm text-muted">{s.reason}</p></Card>;
  const c = s.call;
  const to = c.compound ? ` → ${c.compound}` : "";
  const banner = c.kind === "box"
    ? <div className="rounded-lg bg-accent px-4 py-3 text-center text-lg font-bold tracking-wide text-white">BOX THIS LAP{to}</div>
    : c.kind === "stay"
      ? <div className="rounded-lg bg-panel2 px-4 py-3 text-center"><div className="text-lg font-bold text-white">Stay out · box lap {c.lap}{to}</div>
          <div className="text-xs text-muted">{c.laps_to_go} lap{c.laps_to_go === 1 ? "" : "s"} to go{c.window ? ` · window laps ${c.window[0]}–${c.window[1]}` : ""}</div></div>
      : <div className="rounded-lg bg-panel2 px-4 py-3 text-center text-lg font-bold text-white">Stay out to the flag on {plural(c.compound ?? "tyre")}</div>;
  const w = s.wear;
  const yours = c.driver && (
    <div className="rounded-lg border border-sky-400/40 bg-sky-500/10 px-3 py-2 text-xs text-sky-100">
      <b>Your call.</b> The plan follows what you asked for on the radio{s.wants ? `: ${describeWants(s.wants)}` : ""}. It lasts until your next stop; say “back
      to the plan” for the model's own.
      {[...(s.driver_notes ?? []), ...(s.driver_warnings ?? [])].map((n) => <div key={n} className="mt-1 text-amber-200">{n}</div>)}
    </div>
  );
  if (s.status !== "ok") {   // the driver's own box call, when the model can't plan (wet tyres, say)
    return <Card title="Strategy"><div className="space-y-3">{banner}{yours}<p className="text-sm text-muted">{s.reason}</p></div></Card>;
  }
  return (
    <Card title="Strategy" subtitle={`Re-planned every lap from your tyres, laps and the safety car. Pit loss ${s.pit_loss}s${s.sc_pit_loss ? ` (${s.sc_pit_loss}s under SC)` : ""}.`}>
      <div className="space-y-3">
        {banner}
        {yours}
        {s.best && <div><div className="label mb-1">Plan from here</div><StintBar stints={s.best.stints} totalLaps={totalLaps} /></div>}
        {s.alternatives?.map((a) => <div key={a.stops} className="text-xs text-muted">Alternative: {a.stops ? `${a.stops}-stop` : "no stop"} {a.sequence.join(" → ")}, +{a.gap_to_best.toFixed(1)} s</div>)}
        <ul className="space-y-1 text-xs text-muted">
          {s.deg?.map((d, i) => d.ratio != null && <li key={i}>Your {plural(d.compound)}: degrading {d.ratio >= 1 ? `${Math.round((d.ratio - 1) * 100)}% faster` : `${Math.round((1 - d.ratio) * 100)}% slower`} than typical ({d.laps} laps measured).</li>)}
          {w?.now_pct != null && <li>Tyre wear {w.now_pct.toFixed(0)}%{w.per_lap ? `, ${w.per_lap.toFixed(1)}% a lap` : ""}{w.laps_left != null ? `: about ${w.laps_left} more lap${w.laps_left === 1 ? "" : "s"} to ${w.limit_pct}%` : ""}.</li>}
          {s.game_window && <li>The game's own pit window: ideal lap {s.game_window.ideal}, latest {s.game_window.latest}.</li>}
          {s.circuit_known === false && <li className="text-amber-300">This circuit isn't in the training data: the model uses an average circuit.</li>}
        </ul>
      </div>
    </Card>
  );
}

function TeamCard({ state, me, mate, cars }: { state: LiveState; me: CarView | null; mate: CarView | null; cars: CarView[] }) {
  const [team, setTeam] = useState<Team>(() => readStore(TEAM_KEY, DEFAULT_TEAM));
  const save = useMutation({ mutationFn: (t: Team) => putJSON<Team>("/live/team", t) });
  const [openAtStart] = useState(team.my_points === null);   // open until filled in once; then the user decides
  const first = useRef(true);
  useEffect(() => {   // keep the server in step (it forgets on restart, the browser doesn't)
    localStorage.setItem(TEAM_KEY, JSON.stringify(team));
    const id = window.setTimeout(() => save.mutate(team), first.current ? 0 : 400);
    first.current = false;
    return () => window.clearTimeout(id);
  }, [team]);   // eslint-disable-line react-hooks/exhaustive-deps
  const serverPriority = state.team.priority;
  useEffect(() => { if (serverPriority !== team.priority && !save.isPending) save.mutate(team); }, [serverPriority]);   // eslint-disable-line react-hooks/exhaustive-deps
  const c = state.championship;
  const num = (k: keyof Team) => (
    <input className="input !py-1" type="number" min={0} value={(team[k] as number | null) ?? ""} placeholder="pts"
      onChange={(e) => setTeam({ ...team, [k]: e.target.value === "" ? null : +e.target.value })} />
  );
  const rivals = cars.filter((x) => x.index !== me?.index && x.index !== mate?.index);
  const teams = Array.from(new Set(cars.map((x) => x.team).filter((t): t is string => !!t && t !== me?.team)));
  const gap = (g?: number) => g === undefined ? null : <b className={g >= 0 ? "text-good" : "text-bad"}>{g >= 0 ? "+" : ""}{g}</b>;
  return (
    <Card title="Team" subtitle="The pit wall races both cars: team orders, no double-stacking, covering undercuts and the title fight. The game doesn't send standings: type them in once.">
      <div className="space-y-3 text-sm">
        <div className="grid grid-cols-2 gap-2">
          <div className="rounded-lg bg-panel2 px-3 py-2"><div className="label">You</div><div className="text-white">{me ? `P${me.position}` : "–"} <span className="text-muted">· {c?.me ?? 0} pts</span></div></div>
          <div className="rounded-lg bg-panel2 px-3 py-2"><div className="label">Teammate</div><div className="text-white">{mate ? `${mate.name} P${mate.position}` : "none"} {mate && <span className="text-muted">· {c?.teammate ?? 0} pts</span>}</div>
            {mate && <div className="text-xs text-muted">{mate.compound ? <><CompoundDot compound={mate.compound} size={8} /> {mate.tyre_age} laps · </> : null}{mate.stops} stop{mate.stops === 1 ? "" : "s"}{mate.pace && me?.pace ? ` · ${signed(mate.pace - me.pace, 2)} s/lap vs you` : ""}</div>}
          </div>
        </div>
        {c && (c.wdc_gap !== undefined || c.wcc_gap !== undefined || c.teammate_wdc_gap !== undefined) && (
          <div className="rounded-lg border border-edge px-3 py-2 text-xs">
            <div className="label mb-1">As it stands</div>
            {c.wdc_gap !== undefined && <div>Drivers': {gap(c.wdc_gap)} on {c.rival_driver?.name} (P{c.rival_driver?.position})</div>}
            {c.teammate_wdc_gap !== undefined && team.priority === "teammate" && <div>{mate?.name}'s title: {gap(c.teammate_wdc_gap)} on {c.rival_driver?.name}</div>}
            {c.wcc_gap !== undefined && <div>Constructors': {gap(c.wcc_gap)} on {c.rival_team?.name} ({c.rival_team?.points} pts this race)</div>}
          </div>
        )}
        <Field label="The team races for">
          <Tabs label="Team priority" value={team.priority} onChange={(v) => setTeam({ ...team, priority: v })}
            options={[{ value: "team", label: "Constructors'" }, { value: "me", label: "My title" }, { value: "teammate", label: "Teammate's title" }, { value: "off", label: "No team calls" }]} />
        </Field>
        <details className="rounded-lg border border-edge px-3 py-2" open={openAtStart}>
          <summary className="cursor-pointer text-xs font-semibold text-white">Championship before this race</summary>
          <div className="mt-2 grid grid-cols-2 gap-2 text-xs">
            <Field label="Your points">{num("my_points")}</Field>
            <Field label="Teammate's points">{num("teammate_points")}</Field>
            <Field label="Title rival">
              <select className="input !py-1" value={team.rival_driver ?? ""} onChange={(e) => setTeam({ ...team, rival_driver: e.target.value || null })}>
                <option value="">–</option>
                {[...new Set([...(team.rival_driver ? [team.rival_driver] : []), ...rivals.map((r) => r.name)])].map((n) => <option key={n}>{n}</option>)}
              </select>
            </Field>
            <Field label="Their points">{num("rival_driver_points")}</Field>
            <Field label="Team points">{num("team_points")}</Field>
            <Field label="Rival team">
              <select className="input !py-1" value={team.rival_team ?? ""} onChange={(e) => setTeam({ ...team, rival_team: e.target.value || null })}>
                <option value="">–</option>
                {[...new Set([...(team.rival_team ? [team.rival_team] : []), ...teams])].map((n) => <option key={n}>{n}</option>)}
              </select>
            </Field>
            <Field label="Their points">{num("rival_team_points")}</Field>
            <label className="flex items-center gap-2 pt-5"><input type="checkbox" checked={team.sprint} onChange={(e) => setTeam({ ...team, sprint: e.target.checked })} /> Sprint points</label>
          </div>
        </details>
      </div>
    </Card>
  );
}

const wearTone = (v: number) => (v >= 65 ? "text-bad" : v >= 50 ? "text-amber-300" : "text-white");
const coreTone = (v: number) => (v > 105 ? "text-bad" : v < 80 ? "text-sky-300" : "text-good");
/** Hue for a temperature: blue when cold, green in the working range, red when hot. */
const heat = (t: number, cold: number, ok: number, hot: number) =>
  t <= cold ? 205 : t >= hot ? 0 : t < ok ? 205 - ((t - cold) / (ok - cold)) * 75 : 130 - ((t - ok) / (hot - ok)) * 130;
const tyreHue = (core: number) => heat(core, 70, 93, 118);
const brakeHue = (t: number) => heat(t, 150, 600, 1100);

function Tyre({ wear, core }: { wear: number | null; core: number | null }) {
  const left = wear != null ? Math.max(0, 100 - wear) : 100;
  const hue = core != null ? tyreHue(core) : null;
  return (
    <div className="relative h-16 w-8 overflow-hidden rounded-md ring-1 ring-black/60" style={{ background: hue != null ? `hsl(${hue} 45% 16%)` : "#20252d" }}>
      <div className="absolute inset-x-0 bottom-0 transition-[height] duration-700" style={{ height: `${left}%`, background: hue != null ? `hsl(${hue} 70% 45%)` : "#4b5563" }} />
      <div className="absolute inset-0 bg-[repeating-linear-gradient(0deg,transparent_0_5px,rgba(0,0,0,.18)_5px_6px)]" />
    </div>
  );
}

function CarOutline({ wings }: { wings: { front_left: number; front_right: number; rear: number } | null }) {
  const dmg = (v = 0) => (v >= 50 ? "#ef4444" : v >= 20 ? "#f59e0b" : "#3b4452");
  return (
    <svg viewBox="0 0 60 150" className="h-[150px] w-[60px]" aria-label={wings ? `Wing damage: front ${wings.front_left}% / ${wings.front_right}%, rear ${wings.rear}%` : "Car"}>
      <rect x="2" y="2" width="27" height="8" rx="2" fill={dmg(wings?.front_left)} />
      <rect x="31" y="2" width="27" height="8" rx="2" fill={dmg(wings?.front_right)} />
      <path d="M26 10 h8 l3 34 h-14 z" fill="#2a313c" />
      <path d="M18 44 h24 q6 2 6 14 v46 q0 12 -8 18 h-20 q-8 -6 -8 -18 v-46 q0 -12 6 -14 z" fill="#2a313c" stroke="#3b4452" />
      <ellipse cx="30" cy="66" rx="5" ry="8" fill="#13171d" />
      <rect x="6" y="134" width="48" height="10" rx="2" fill={dmg(wings?.rear)} />
    </svg>
  );
}

function TyresCard({ car }: { car: NonNullable<Snapshot["car"]> }) {
  const has = car.tyre_wear || car.tyre_inner;
  const cell = (w: Wheel, side: "left" | "right") => (
    <div className={`space-y-0.5 ${side === "left" ? "text-right" : ""}`}>
      <div className="label">{w}</div>
      {car.tyre_wear && <div className={`mono text-xl font-semibold leading-none ${wearTone(car.tyre_wear[w])}`}>{car.tyre_wear[w].toFixed(0)}%</div>}
      <div className="mono text-[11px]">
        {car.tyre_inner && <span className={coreTone(car.tyre_inner[w])}>{car.tyre_inner[w]}°</span>}
        {car.tyre_surface && <span className="text-muted"> / {car.tyre_surface[w]}°</span>}
      </div>
      {car.tyre_pressure && <div className="mono text-[11px] text-muted">{car.tyre_pressure[w].toFixed(1)} psi</div>}
      {car.brake_temp && (
        <div className="mono text-[11px]" title="Brake temperature">
          <span style={{ color: `hsl(${brakeHue(car.brake_temp[w])} 85% 60%)` }}>●</span> <span className={car.brake_temp[w] > 1000 ? "text-bad" : "text-muted"}>brake {car.brake_temp[w]}°</span>
        </div>
      )}
    </div>
  );
  const tyre = (w: Wheel) => <Tyre wear={car.tyre_wear?.[w] ?? null} core={car.tyre_inner?.[w] ?? null} />;
  return (
    <Card title="Tyres and brakes" right={car.compound ? <span className="flex items-center gap-1.5 whitespace-nowrap text-xs"><CompoundDot compound={car.compound} /> {car.compound} · {car.tyre_age ?? 0} laps</span> : undefined}>
      {!has && <p className="text-sm text-muted">Waiting for tyre data from the game.</p>}
      {has && (
        <>
          <div className="grid grid-cols-[1fr_auto_auto_auto_1fr] grid-rows-2 items-center gap-x-3 gap-y-4">
            {cell("FL", "left")}{tyre("FL")}
            <div className="row-span-2 flex justify-center"><CarOutline wings={car.wings} /></div>
            {tyre("FR")}{cell("FR", "right")}
            {cell("RL", "left")}{tyre("RL")}
            {tyre("RR")}{cell("RR", "right")}
          </div>
          <p className="mt-3 text-xs text-muted">Each tyre's fill is the tread left; its colour is the core temperature (blue cold, green in the 80–105 °C window, red hot).
            Figures: wear, core / surface temperature, pressure and brake temperature. The wings turn amber or red when damaged.</p>
        </>
      )}
    </Card>
  );
}

function Meter({ pct, tone }: { pct: number; tone: string }) {
  return <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-panel2"><div className={`h-full rounded-full ${tone}`} style={{ width: `${Math.max(0, Math.min(100, pct))}%` }} /></div>;
}

function CarCard({ car, snap }: { car: NonNullable<Snapshot["car"]>; snap: Snapshot }) {
  const ctx = snap.context, info = snap.info;
  const rain = info.forecast?.find((f) => f.minutes > 0 && (f.rain >= 40 || /rain|storm/i.test(f.weather)));
  const wing = car.wings ? Math.max(car.wings.front_left, car.wings.front_right) : 0;
  const fuelShort = car.fuel_laps != null && car.fuel_laps < -0.2;
  return (
    <Card title="Car and conditions">
      <div className="mb-4 grid grid-cols-2 gap-4">
        <div>
          <div className="label">Battery</div>
          <div className="mono text-lg font-semibold text-white">{car.ers_pct != null ? `${car.ers_pct.toFixed(0)}%` : "–"} <span className="text-xs font-normal text-muted">{car.ers_mode ?? ""}</span></div>
          {car.ers_pct != null && <Meter pct={car.ers_pct} tone={car.ers_pct < 15 ? "bg-bad" : "bg-sky-400"} />}
        </div>
        <div>
          <div className="label">Fuel</div>
          <div className={`mono text-lg font-semibold ${fuelShort ? "text-bad" : "text-white"}`}>{car.fuel_laps != null ? `${signed(car.fuel_laps, 1)} laps` : "–"}
            <span className="text-xs font-normal text-muted"> {car.fuel_kg != null ? `${car.fuel_kg.toFixed(1)} kg` : ""}</span></div>
          {car.fuel_laps != null && <Meter pct={50 + car.fuel_laps * 25} tone={fuelShort ? "bg-bad" : "bg-good"} />}
        </div>
      </div>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-sm">
        <dt className="text-muted">Front wing</dt><dd className={`mono ${wing >= 20 ? "text-bad" : "text-white"}`}>{car.wings ? `${car.wings.front_left}% / ${car.wings.front_right}%` : "–"}</dd>
        <dt className="text-muted">Penalties</dt><dd className="mono text-white">{car.penalties_s ? `${car.penalties_s} s` : "none"}{car.cc_warnings ? ` · ${car.cc_warnings} track-limit warnings` : ""}</dd>
        <dt className="text-muted">Weather</dt><dd className="text-white">{info.weather ?? "–"}{ctx.track_temp != null ? ` · track ${ctx.track_temp}°C, air ${ctx.air_temp}°C` : ""}</dd>
        <dt className="text-muted">Forecast</dt><dd className={rain ? "text-amber-300" : "text-white"}>{rain ? `${rain.weather} in ${rain.minutes} min (${rain.rain}%)` : "dry"}</dd>
        <dt className="text-muted">Speed</dt><dd className="mono text-white">{car.speed ?? "–"} km/h · gear {car.gear ?? "–"}{car.drs ? " · DRS" : ""}</dd>
      </dl>
    </Card>
  );
}

function RunningOrder({ cars, player, teammate }: { cars: CarView[]; player: number | null; teammate: number | null }) {
  if (!cars.length) return null;
  return (
    <Card title="Running order" subtitle="Gap to the car ahead, tyres and stops. You in red, your teammate in amber.">
      <div className="max-h-[360px] overflow-auto">
        <table className="data">
          <thead><tr><th>P</th><th>Driver</th><th>Gap</th><th>Tyre</th><th>Stops</th><th>Last</th></tr></thead>
          <tbody>
            {cars.map((c) => (
              <tr key={c.index} className={c.index === player ? "bg-red-950/40" : c.index === teammate ? "bg-amber-500/10" : ""}>
                <td className="mono">{c.position}</td>
                <td className="whitespace-nowrap"><span className="text-white">{c.name}</span> <span className="text-[11px] text-muted">{c.team}</span>{c.in_pit && <span className="chip ml-1 !text-amber-300">PIT</span>}</td>
                <td className="mono text-xs">{c.position === 1 ? "leader" : c.gap_ahead != null ? `+${c.gap_ahead.toFixed(1)}` : "–"}</td>
                <td className="whitespace-nowrap">{c.compound && <CompoundDot compound={c.compound} size={8} />} <span className="mono text-xs">{c.tyre_age ?? ""}</span></td>
                <td className="mono text-xs">{c.stops}</td>
                <td className="mono text-xs">{fmtLap(c.last_lap)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

// ---------------------------------------------------------------- pit board: big numbers for a second screen
function BoardTile({ label, value, tone, sub }: { label: string; value: string; tone?: "good" | "bad"; sub?: string }) {
  const color = tone === "good" ? "text-good" : tone === "bad" ? "text-bad" : "text-white";
  return (
    <div className="flex min-h-0 flex-col justify-center rounded-2xl bg-neutral-900 px-[2.5vh] py-[1.5vh]">
      <div className="truncate text-[2vh] uppercase tracking-[.2em] text-neutral-400">{label}</div>
      <div className={`mono truncate font-bold leading-none text-[clamp(2rem,min(9vh,5.4vw),8rem)] ${color}`}>{value}</div>
      {sub && <div className="truncate text-[2vh] text-neutral-400">{sub}</div>}
    </div>
  );
}

function PitBoard({ state, call, speaking, onClose }: { state: LiveState; call: RadioMessage | null; speaking: boolean; onClose: () => void }) {
  const close = useRef(onClose);
  close.current = onClose;
  useEffect(() => {
    document.documentElement.requestFullscreen?.().catch(() => {});
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") close.current(); };
    const left = () => { if (!document.fullscreenElement) close.current(); };   // Esc in full screen leaves full screen first
    window.addEventListener("keydown", key);
    document.addEventListener("fullscreenchange", left);
    return () => {
      window.removeEventListener("keydown", key);
      document.removeEventListener("fullscreenchange", left);
      if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    };
  }, []);
  const snap = state.snapshot!, car = snap.car!, ctx = snap.context;
  const { me, ahead, behind } = neighbours(snap);
  const d = state.delta;
  const last = [...state.laps].reverse().find((l) => l.complete);
  const c = state.strategy?.status === "ok" ? state.strategy.call : undefined;
  const wear = car.tyre_wear;
  return (
    <div className="fixed inset-0 z-[100] flex flex-col gap-[2vh] bg-black p-[2.5vh] text-white" role="dialog" aria-label="Pit board">
      <div className="flex items-center gap-3 text-[2.2vh] text-neutral-400">
        <span>{ctx.track} · {ctx.session}</span>
        {ctx.safety_car && <b className="rounded bg-amber-400 px-2 text-black">{ctx.safety_car}</b>}
        {car.in_pit && <b className="rounded bg-sky-400 px-2 text-black">PIT LANE</b>}
        <button className="btn btn-ghost ml-auto !px-3 !py-1 text-xs" onClick={onClose}>Close (Esc)</button>
      </div>
      <div className="grid min-h-0 flex-1 grid-cols-3 grid-rows-2 gap-[2vh]">
        <BoardTile label="Lap" value={ctx.is_race && ctx.total_laps ? `${car.lap ?? "–"}/${ctx.total_laps}` : String(car.lap ?? "–")} />
        <BoardTile label="Position" value={car.position ? `P${car.position}` : "–"} />
        <BoardTile label="To your best" value={d ? signed(d.delta, 2) : "–"} tone={d ? (d.delta > 0.05 ? "bad" : d.delta < -0.05 ? "good" : undefined) : undefined}
          sub={d ? `predicted ${fmtLap(d.predicted)}` : undefined} />
        {ctx.is_race ? (
          <>
            <BoardTile label={me?.position === 1 ? "Ahead" : `Ahead · ${ahead?.name ?? ""}`} value={me?.position === 1 ? "LEAD" : me?.gap_ahead != null ? me.gap_ahead.toFixed(1) : "–"}
              tone={me?.gap_ahead != null && me.position > 1 && me.gap_ahead < 1 ? "good" : undefined} />
            <BoardTile label={`Behind · ${behind?.name ?? ""}`} value={behind?.gap_ahead != null ? behind.gap_ahead.toFixed(1) : "–"}
              tone={behind?.gap_ahead != null && behind.gap_ahead < 1 && behind.index !== snap.teammate ? "bad" : undefined} />
          </>
        ) : (
          <>
            <BoardTile label="Best" value={fmtLap(state.best?.time)} />
            <BoardTile label="Ideal" value={fmtLap(state.ideal)} />
          </>
        )}
        <BoardTile label="Last lap" value={fmtLap(last?.time)} sub={last?.delta != null ? `${signed(last.delta)} to best` : undefined} />
      </div>
      {ctx.is_race && c && (
        <div className={`rounded-2xl px-[2.5vh] py-[1.5vh] text-center font-bold text-[clamp(1.5rem,5vh,4rem)] ${c.kind === "box" ? "bg-accent ring-4 ring-red-400/40" : "bg-neutral-900"}`}>
          {c.kind === "box" ? `BOX THIS LAP → ${c.compound}` : c.kind === "stay" ? `BOX LAP ${c.lap} → ${c.compound} · ${c.laps_to_go} TO GO` : `TO THE FLAG · ${c.compound}`}
        </div>
      )}
      <div className={`flex items-center gap-[2vh] rounded-2xl px-[2.5vh] py-[1.5vh] ${call?.priority === "urgent" ? "bg-red-950" : "bg-neutral-900"}`}>
        <span className={speaking ? "text-accent" : "text-neutral-500"}><Bars on={speaking} /></span>
        <p className="line-clamp-2 text-[clamp(1.1rem,3.4vh,2.6rem)] font-semibold leading-tight">{call?.text ?? "Quiet so far."}</p>
      </div>
      {wear && (
        <div className="grid grid-cols-4 gap-[2vh]">
          {WHEELS.map((w) => (
            <div key={w} className="rounded-2xl bg-neutral-900 px-[2vh] py-[1vh] text-center">
              <span className="text-[2vh] text-neutral-400">{w} </span>
              <span className={`mono font-bold text-[clamp(1.2rem,4.5vh,3.5rem)] ${wearTone(wear[w])}`}>{wear[w].toFixed(0)}%</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
