// Polls the server's radio feed (/live/radio) for the engineer's voice, from a worker: while you
// drive, the game hides the browser tab, and browsers can slow a hidden tab's own timers to once a
// minute, but not a worker's. The page gets each new message as soon as it is said.

interface Start { type: "start"; base: string }
type Out = { type: "messages"; messages: unknown[] } | { type: "status"; ok: boolean };

const scope = self as unknown as { postMessage(m: Out): void; onmessage: ((e: MessageEvent<Start>) => void) | null };
const POLL_MS = 250;
let base = "/api";
let since: number | null = null;     // null: not yet asked where the feed is
let started = false;
let ok: boolean | null = null;

function status(now: boolean) {
  if (now !== ok) scope.postMessage({ type: "status", ok: (ok = now) });
}

async function poll() {
  try {
    const res = await fetch(`${base}/live/radio${since === null ? "" : `?since=${since}`}`, { cache: "no-store" });
    if (!res.ok) throw new Error(String(res.status));
    const d: { last_id: number; messages: { id: number }[] } = await res.json();
    if (since === null || d.last_id < since) since = d.last_id;   // just opened, or the server restarted
    else if (d.messages.length) {
      since = d.messages[d.messages.length - 1].id;
      scope.postMessage({ type: "messages", messages: d.messages });
    }
    status(true);
  } catch {
    status(false);
  }
  setTimeout(poll, POLL_MS);
}

scope.onmessage = (e) => {
  if (e.data.type === "start" && !started) {
    started = true;
    base = e.data.base;
    void poll();
  }
};
