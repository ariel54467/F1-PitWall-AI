// The driver's side of the radio: the browser's speech recognition turns what you say into text,
// which the page sends to the engineer (POST /live/say).
//
// * Push to talk: one sentence per press (the Talk button, holding T on the page, or a wheel
//   button mapped to UDP Action 10). It stops by itself when you stop talking.
// * Open mic: always listening, started again whenever the browser stops it. A line that matches
//   what the engineer just said is dropped: that's its own voice coming out of the speakers.
//
// Chrome and Edge have speech recognition (they send the audio to Google's or Microsoft's speech
// service); Firefox doesn't, so the page takes typed lines too. The types below are the parts of
// the Web Speech API used here: TypeScript's DOM library doesn't include it.

interface SpeechAlternative { transcript: string }
interface SpeechResult { isFinal: boolean; length: number; [i: number]: SpeechAlternative }
interface SpeechResultEvent extends Event { resultIndex: number; results: { length: number; [i: number]: SpeechResult } }
interface SpeechErrorEvent extends Event { error: string }
interface Recognition extends EventTarget {
  lang: string; continuous: boolean; interimResults: boolean; maxAlternatives: number;
  start(): void; stop(): void; abort(): void;
  onresult: ((e: SpeechResultEvent) => void) | null;
  onerror: ((e: SpeechErrorEvent) => void) | null;
  onend: (() => void) | null;
}
type RecognitionClass = new () => Recognition;

function recognitionClass(): RecognitionClass | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as { SpeechRecognition?: RecognitionClass; webkitSpeechRecognition?: RecognitionClass };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

export type MicState = "off" | "push" | "open";
export interface Heard { text: string; alternatives: string[]; open: boolean }

const words = (text: string) => text.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
const ECHO_SHARE = 0.6;   // this share of a heard line's words in what the engineer said: it's the engineer

const FATAL: Record<string, string> = {   // errors that won't fix themselves by trying again
  "not-allowed": "The browser blocked the microphone. Allow it for this page (the icon in the address bar), then try again.",
  "service-not-allowed": "This browser's speech service isn't available. Use Chrome or Edge, or type to the engineer.",
  "audio-capture": "No microphone found.",
  "language-not-supported": "This browser can't recognise English speech here.",
};

export class Mic {
  readonly supported = recognitionClass() !== null;
  state: MicState = "off";
  interim = "";                 // what it's hearing right now, before the sentence is done
  error: string | null = null;
  private rec: Recognition | null = null;
  private want: MicState = "off";
  private recent: { words: Set<string>; until: number }[] = [];   // what the engineer said lately
  private listeners = new Set<() => void>();
  private onHeard: (h: Heard) => void;

  constructor(onHeard: (h: Heard) => void) { this.onHeard = onHeard; }

  subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => { this.listeners.delete(fn); };
  }
  private emit() { for (const fn of this.listeners) fn(); }

  /** Push to talk: listen for one sentence (not while an open mic is listening anyway). */
  push() {
    if (!this.supported || this.state !== "off") return;
    this.want = "push";
    this.restart();
  }

  /** Done talking: send what was said so far. */
  release() {
    if (this.state === "push") this.rec?.stop();
  }

  /** Open mic on or off. */
  open(on: boolean) {
    if (!this.supported) return;
    this.want = on ? "open" : "off";
    if (on) this.restart();
    else { this.halt(); this.set("off"); }
  }

  /** What the engineer is saying now: an open mic hears it too if it comes out of speakers. */
  speaking(text: string | null) {
    const now = performance.now();
    this.recent = this.recent.filter((r) => r.until > now);
    if (text) this.recent.push({ words: new Set(words(text)), until: now + 3000 + text.length * 90 });
  }

  private isEcho(text: string) {
    const heard = words(text);
    const now = performance.now();
    return heard.length > 0 && this.recent.some((r) => r.until > now && heard.filter((w) => r.words.has(w)).length / heard.length >= ECHO_SHARE);
  }

  dispose() { this.want = "off"; this.halt(); }

  private set(state: MicState) {
    this.state = state;
    this.emit();
  }

  private halt() {
    const rec = this.rec;
    this.rec = null;
    this.interim = "";
    rec?.abort();
  }

  private restart() {
    this.halt();
    const open = this.want === "open";
    const rec = new (recognitionClass()!)();
    const lang = navigator.language || "";
    rec.lang = /^en\b/i.test(lang) ? lang : "en-GB";
    rec.continuous = open;
    rec.interimResults = true;
    rec.maxAlternatives = 3;
    const said: string[][] = [];
    let failed = false;
    rec.onresult = (e) => {
      if (this.rec !== rec) return;
      let interim = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i];
        if (!r.isFinal) { interim += r[0]?.transcript ?? ""; continue; }
        const alts = Array.from({ length: r.length }, (_, k) => r[k].transcript.trim()).filter(Boolean);
        if (!alts.length) continue;
        if (!open) said.push(alts);
        else if (!this.isEcho(alts[0])) this.onHeard({ text: alts[0], alternatives: alts.slice(1), open: true });
      }
      this.interim = open && this.isEcho(interim) ? "" : interim.trim();
      this.emit();
    };
    rec.onerror = (e) => {
      if (this.rec !== rec || e.error === "no-speech" || e.error === "aborted") return;
      failed = true;
      this.error = FATAL[e.error] ?? (e.error === "network"
        ? "The speech service couldn't be reached: it needs the internet."
        : `Speech recognition stopped (${e.error}).`);
      if (e.error in FATAL) this.want = "off";
      this.emit();
    };
    rec.onend = () => {
      if (this.rec !== rec) return;
      this.rec = null;
      this.interim = "";
      if (said.length) {
        this.onHeard({ text: said.map((a) => a[0]).join(" "), alternatives: said.length === 1 ? said[0].slice(1) : [], open: false });
      }
      if (this.want === "open") {   // the browser stops listening now and then: carry on
        if (failed) window.setTimeout(() => { if (this.want === "open" && !this.rec) this.restart(); }, 2000);
        else this.restart();
        return;
      }
      this.want = "off";
      this.set("off");
    };
    this.rec = rec;
    try {
      rec.start();
      if (!failed) this.error = null;
      this.set(open ? "open" : "push");
    } catch (err) {
      this.rec = null;
      this.want = "off";
      this.error = `Couldn't start the microphone (${err instanceof Error ? err.message : String(err)}).`;
      this.set("off");
    }
  }
}
