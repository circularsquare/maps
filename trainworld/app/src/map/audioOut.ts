// The game's one audio context (T-686, T-1282), shared by the station sounds and the building sounds.
// Browsers keep audio silent until the page has had a click or a key, so nothing plays before one.

import { warmBells } from "./buildVoices";
import { effect } from "@preact/signals";
import { display } from "../game/ui";
import { live } from "./live";
import { decodeSamples, fetchSamples } from "./samples";

const idle = (f: () => void) => (typeof requestIdleCallback === "function" ? requestIdleCallback(f, { timeout: 3000 }) : setTimeout(f, 200));

let ctx: AudioContext | null = null;
let out: GainNode | null = null;
let failed = false;

export function soundOn() {
  return display.peek().soundVolume > 0;
}

/** Opening the audio device holds the page 60-210 ms (444 at 4x CPU throttling): not on the press
 * itself (T-1162), nor at the first sound, which came mid-drag (T-1207), but once the first click or
 * key is over, with no button held and the camera still, when the page is next idle. */
function open() {
  if (ctx || failed) return;
  try {
    const C = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!C) failed = true;
    else {
      // the smallest buffer the device allows: a sound starts as near the click as it can (T-1474)
      ctx = new C({ latencyHint: "interactive" });
      const compressor = ctx.createDynamicsCompressor();
      compressor.connect(ctx.destination);
      out = ctx.createGain();
      out.connect(compressor);
      void ctx.resume();
      const c = ctx, o = out;
      effect(() => { o.gain.value = display.value.soundVolume; });
      // the files decoded, then a silent buffer played through the graph, so the first real sound
      // does not meet a cold audio thread
      void decodeSamples(c).then(() => {
        const s = c.createBufferSource();
        s.buffer = c.createBuffer(1, 1, c.sampleRate);
        s.connect(o);
        s.start();
        warmBells(c, idle);
      });
    }
  } catch {
    ctx = null;
    failed = true;
  }
}

if (typeof window !== "undefined" && globalThis.document?.baseURI) {
  let held = 0, timer = 0;
  const later = () => {
    window.clearTimeout(timer);
    timer = window.setTimeout(() => idle(() => {
      if (ctx || failed || !soundOn()) return;
      // a drag or a camera move started meanwhile: wait for it to end
      if (held > 0 || live.map?.isMoving()) return later();
      open();
      if (ctx) for (const [type, f] of listeners) window.removeEventListener(type, f, true);
    }), 250);
  };
  const listeners: [string, (e: Event) => void][] = [
    ["pointerdown", () => { held++; window.clearTimeout(timer); }],
    ["pointerup", () => { held = Math.max(0, held - 1); later(); }],
    ["pointercancel", () => { held = Math.max(0, held - 1); later(); }],
    ["keyup", () => later()],
  ];
  for (const [type, f] of listeners) window.addEventListener(type, f, true);
  // the files are fetched once the page is idle, so they are in by the time the context opens
  if (soundOn()) idle(fetchSamples);
}

/** The context and its output (the master gain), running; null before it is opened (above), where audio
 * is missing, or while the context is still resuming. */
export function audioOut(): { ctx: AudioContext; out: AudioNode } | null {
  if (!ctx || !out || !soundOn()) return null;
  if (ctx.state === "suspended") void ctx.resume();
  return ctx.state === "running" ? { ctx, out } : null;
}
