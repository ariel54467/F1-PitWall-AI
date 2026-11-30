// The engineer's voice on the Live page: radio messages read out with the browser's speech
// synthesis, between radio beeps, one at a time and by priority.
//
// Things browsers do that this works around:
// * A page can't make a sound until it has been clicked once (unlock() runs on the first click).
// * Behind a full-screen game the tab is hidden, and a hidden tab's timers can be slowed to once a
//   minute. So messages arrive from a worker (radioWorker.ts), and the beeps are timed with
//   Web Audio's own `ended` events, not with timers.
// * Voices load late (the `voiceschanged` event), and `end` sometimes never fires for an
//   utterance (a timeout covers it; a reference to the utterance keeps it alive meanwhile).

export type VoiceMode = "off" | "urgent" | "key" | "all";
/** A radio message. kind "driver" is what you said (never read out); "answer" is the engineer's reply
 *  (topic "chat" when you talked, otherwise the button you pressed); "radio" switches the radio:
 *  voice "toggle" is "quiet please" from the wheel, "urgent" / "key" / "all" set the mode (you asked
 *  the engineer), "listen" opens the microphone (push to talk from the wheel). */
export interface RadioMessage {
  id: number; kind: string; priority: "urgent" | "advice" | "info"; text: string; say: string;
  lap?: number | null; clock?: string; topic?: string; voice?: "toggle" | "urgent" | "key" | "all" | "listen";
  reply_to?: number; source?: "voice" | "typed" | "open_mic";
}
export interface VoiceSettings { mode: VoiceMode; voice: string | null; rate: number; volume: number; beeps: boolean }
export const DEFAULT_VOICE: VoiceSettings = { mode: "key", voice: null, rate: 1.05, volume: 1, beeps: true };

export const VOICE_MODES: { value: VoiceMode; label: string; title: string }[] = [
  { value: "off", label: "Voice off", title: "The engineer only writes" },
  { value: "urgent", label: "Urgent only", title: "Box calls, safety cars, penalties, damage, and answers to your questions" },
  { value: "key", label: "Key calls", title: "Everything red or amber: strategy, team orders, coaching, and your answers" },
  { value: "all", label: "Everything", title: "Every message, lap times included" },
];

/** Whether a voice mode reads a message out. Answers to the driver's questions always are. */
export function wants(mode: VoiceMode, m: RadioMessage): boolean {
  if (mode === "off" || !m.say || m.kind === "driver") return false;
  if (m.kind === "answer" || m.kind === "radio") return true;
  if (mode === "urgent") return m.priority === "urgent";
  return mode === "all" || m.priority !== "info";
}

// ---------------------------------------------------------------- voices
const speech = (): SpeechSynthesis | null => (typeof window !== "undefined" && "speechSynthesis" in window ? window.speechSynthesis : null);

function score(v: SpeechSynthesisVoice): number {
  const lang = v.lang.replace("_", "-").toLowerCase();
  let s = lang === "en-gb" ? 40 : /^en-(au|ie|nz)/.test(lang) ? 22 : lang === "en-us" ? 15 : 5;
  if (/natural|neural/i.test(v.name)) s += 30;          // Edge's neural voices sound by far the most human
  else if (/online|google/i.test(v.name)) s += 12;
  return s;
}

/** English voices, the most natural-sounding British ones first. */
export function englishVoices(): SpeechSynthesisVoice[] {
  const all = speech()?.getVoices() ?? [];
  return all.filter((v) => /^en[-_]/i.test(v.lang)).sort((a, b) => score(b) - score(a) || a.name.localeCompare(b.name));
}

export function onVoicesChanged(fn: () => void): () => void {
  const s = speech();
  if (!s) return () => {};
  s.addEventListener("voiceschanged", fn);
  return () => s.removeEventListener("voiceschanged", fn);
}

// ---------------------------------------------------------------- radio beeps
class Beeps {
  ctx: AudioContext | null = null;
  private noiseBuf: AudioBuffer | null = null;

  unlock() {
    try {
      this.ctx ??= new AudioContext();
      void this.ctx.resume();
    } catch { /* no Web Audio: no beeps */ }
  }

  get ready() { return this.ctx?.state === "running"; }

  private noise(at: number, dur: number, level: number, out: AudioNode): AudioScheduledSourceNode {
    const ctx = this.ctx!;
    if (!this.noiseBuf) {
      this.noiseBuf = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
      const d = this.noiseBuf.getChannelData(0);
      for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    }
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuf;
    const band = ctx.createBiquadFilter();
    band.type = "bandpass"; band.frequency.value = 1900; band.Q.value = 0.8;
    const g = ctx.createGain();
    g.gain.setValueAtTime(level, at);
    g.gain.exponentialRampToValueAtTime(0.0005, at + dur);
    src.connect(band).connect(g).connect(out);
    src.start(at, Math.random() * 0.5, dur);
    return src;
  }

  private tone(at: number, freq: number, dur: number, level: number, out: AudioNode): AudioScheduledSourceNode {
    const ctx = this.ctx!;
    const o = ctx.createOscillator();
    o.type = "square"; o.frequency.value = freq;
    const lp = ctx.createBiquadFilter();
    lp.type = "lowpass"; lp.frequency.value = 2600;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0, at);
    g.gain.linearRampToValueAtTime(level, at + 0.005);
    g.gain.setValueAtTime(level, at + dur - 0.01);
    g.gain.linearRampToValueAtTime(0, at + dur);
    o.connect(lp).connect(g).connect(out);
    o.start(at); o.stop(at + dur);
    return o;
  }

  /** Plays a radio sound and resolves when it has finished (at once if sound is locked). */
  private play(build: (t: number, out: AudioNode) => AudioScheduledSourceNode, volume: number): Promise<void> {
    if (!this.ready || volume <= 0) return Promise.resolve();
    const ctx = this.ctx!;
    const out = ctx.createGain();
    out.gain.value = 0.22 * volume;
    out.connect(ctx.destination);
    const last = build(ctx.currentTime + 0.02, out);
    return new Promise((resolve) => { last.onended = () => { out.disconnect(); resolve(); }; });
  }

  /** The key-up: a crackle and two beeps (three higher ones for an urgent call). */
  open(volume: number, urgent: boolean) {
    return this.play((t, out) => {
      this.noise(t, 0.09, 0.5, out);
      const f = urgent ? 1560 : 1250;
      const beeps = urgent ? 3 : 2;
      let last!: AudioScheduledSourceNode;
      for (let i = 0; i < beeps; i++) last = this.tone(t + 0.06 + i * 0.09, f, 0.06, 0.35, out);
      return last;
    }, volume);
  }

  /** The key-down: a lower beep and the squelch tail. */
  close(volume: number) {
    return this.play((t, out) => {
      this.tone(t, 880, 0.07, 0.3, out);
      return this.noise(t + 0.05, 0.16, 0.45, out);
    }, volume);
  }

  /** The driver keys the radio: a short rising pair, so you know the microphone is open. */
  talk(volume: number) {
    return this.play((t, out) => {
      this.tone(t, 990, 0.05, 0.3, out);
      return this.tone(t + 0.07, 1480, 0.07, 0.3, out);
    }, volume);
  }
}

// ---------------------------------------------------------------- the voice
interface Item { m: RadioMessage; at: number }
const MAX_AGE_S = { urgent: 20, advice: 30, info: 12 };   // older than this when its turn comes: not worth saying
const isAnswer = (m: RadioMessage) => m.kind === "answer" || m.kind === "radio";

export class EngineerVoice {
  settings: VoiceSettings;
  readonly supported = speech() !== null;
  private queue: Item[] = [];
  private current: Item | null = null;
  private listening = false;              // the driver has the radio: wait
  private token = 0;
  private utterance: SpeechSynthesisUtterance | null = null;
  private beeps = new Beeps();
  private listeners = new Set<(m: RadioMessage | null) => void>();

  constructor(settings: VoiceSettings) { this.settings = settings; }

  /** Call from a click: browsers only let a page make sound after one. */
  unlock() {
    this.beeps.unlock();
    const s = speech();
    if (s && !this.current) s.cancel();      // clears a speech queue stuck from before
  }

  /** What is being said right now, for the page. */
  subscribe(fn: (m: RadioMessage | null) => void): () => void {
    this.listeners.add(fn);
    return () => { this.listeners.delete(fn); };
  }
  private emit() { for (const fn of this.listeners) fn(this.current?.m ?? null); }

  /** Queue a message. Urgent ones cut in; routine ones are dropped when the radio is busy.
   *  `force` reads it whatever the mode (the replay button). */
  push(m: RadioMessage, force = false) {
    if (!this.supported || (!force && !wants(this.settings.mode, m))) return;
    const item = { m, at: performance.now() };
    if (m.priority === "urgent") {
      this.queue = this.queue.filter((q) => q.m.priority === "urgent");
      this.queue.push(item);
      if (this.current && this.current.m.priority !== "urgent") this.interrupt();
    } else if (force || isAnswer(m)) {         // you asked: next, after anything urgent
      const i = this.queue.findIndex((q) => q.m.priority !== "urgent" && !isAnswer(q.m));
      if (i < 0) this.queue.push(item); else this.queue.splice(i, 0, item);
    } else if (m.priority === "advice") {
      this.queue = this.queue.filter((q) => q.m.priority !== "info");
      this.queue.push(item);
    } else if (this.queue.length === 0) {
      this.queue.push(item);
    }
    void this.next();
  }

  /** Stop talking and forget the queue. */
  stop() {
    this.queue = [];
    if (this.current) this.interrupt();
  }

  /** The driver is talking (push to talk): one radio channel, so the engineer stops and waits.
   *  An urgent call that was cut off is said again afterwards. */
  hold(on: boolean) {
    if (on === this.listening) return;
    this.listening = on;
    if (on) {
      const cut = this.current;
      if (cut) {
        this.interrupt();
        if (cut.m.priority === "urgent") this.queue.unshift({ ...cut, at: performance.now() });
      }
      if (this.settings.beeps) void this.beeps.talk(this.settings.volume);
    } else {
      void this.next();
    }
  }

  /** A sample of the voice as it is set up now. */
  test() {
    this.push({ id: -1, kind: "radio", priority: "advice", text: "Radio check.", say: "Radio check. Loud and clear." }, true);
  }

  private interrupt() {
    this.token++;
    this.current = null;
    speech()?.cancel();
    this.emit();
  }

  private async next(): Promise<void> {
    while (!this.current && this.queue.length && !this.listening) {
      const item = this.queue.shift()!;
      if (!item.m.say || (performance.now() - item.at) / 1000 > MAX_AGE_S[item.m.priority]) continue;
      this.current = item;
      const token = ++this.token;
      this.emit();
      const { beeps, volume } = this.settings;
      if (beeps) await this.beeps.open(volume, item.m.priority === "urgent");
      if (token !== this.token) return;
      await this.speak(item.m.say);
      if (token !== this.token) return;
      if (beeps) await this.beeps.close(volume);
      if (token !== this.token) return;
      this.current = null;
      this.emit();
    }
  }

  private voice(): SpeechSynthesisVoice | null {
    const voices = englishVoices();
    return voices.find((v) => v.voiceURI === this.settings.voice) ?? voices[0] ?? null;
  }

  private speak(text: string): Promise<void> {
    const s = speech();
    if (!s) return Promise.resolve();
    return new Promise((resolve) => {
      const u = new SpeechSynthesisUtterance(text);
      const v = this.voice();
      if (v) { u.voice = v; u.lang = v.lang; } else u.lang = "en-GB";
      u.rate = this.settings.rate;
      u.volume = this.settings.volume;
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        window.clearTimeout(timer);
        if (this.utterance === u) this.utterance = null;
        resolve();
      };
      u.onend = finish;
      u.onerror = finish;
      const timer = window.setTimeout(finish, (text.length / (13 * u.rate) + 6) * 1000);
      this.utterance = u;
      if (s.speaking || s.pending) s.cancel();
      s.speak(u);
    });
  }
}
