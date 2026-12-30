import { sample } from "./samples";

/** A sine or triangle that jumps up and dies away exponentially, its pitch gliding down. */
function thunk(ctx: BaseAudioContext, dest: AudioNode, t: number, o: {
  type: OscillatorType; f: number; fTo: number; glide: number; peak: number; decay: number;
}) {
  const osc = ctx.createOscillator(), g = ctx.createGain();
  osc.type = o.type;
  osc.frequency.setValueAtTime(o.f, t);
  osc.frequency.exponentialRampToValueAtTime(o.fTo, t + o.glide);
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(o.peak, t + 0.002);
  g.gain.exponentialRampToValueAtTime(0.0001, t + o.decay);
  osc.connect(g).connect(dest);
  osc.start(t);
  osc.stop(t + o.decay + 0.02);
}

/** A recorded sound (samples.ts) from `t`, scaled so its loudest sample is `peak`. */
export function sampleVoice(ctx: BaseAudioContext, dest: AudioNode, t: number, s: { buf: AudioBuffer; peak: number }, peak: number, rate = 1) {
  const src = ctx.createBufferSource(), g = ctx.createGain();
  src.buffer = s.buf;
  src.playbackRate.value = rate;
  g.gain.value = peak / s.peak;
  src.connect(g).connect(dest);
  src.start(t);
}

/** T-1655: two soft sine notes, E5 then A5, 0.16 s apart, each fading in about 0.7 s. */
export function loadChime(ctx: BaseAudioContext, dest: AudioNode, t: number, level: number) {
  [659.25, 880].forEach((f, i) => {
    const at = t + i * 0.16, osc = ctx.createOscillator(), g = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(f, at);
    g.gain.setValueAtTime(0.0001, at);
    g.gain.exponentialRampToValueAtTime(0.5 * level, at + 0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, at + 0.7);
    osc.connect(g).connect(dest);
    osc.start(at);
    osc.stop(at + 0.75);
  });
}

/** The bung's string: Karplus-Strong at `f0`, a noise burst in a loop of one period that each pass
 * averages with its neighbour (so the highs die first), run to 0.4 s, under an envelope that is
 * silent by 0.38 s. Peak 1. */
function pluck(ctx: BaseAudioContext, f0: number): AudioBuffer {
  const sr = ctx.sampleRate, n = Math.round(sr * 0.4), p = Math.max(2, Math.round(sr / f0));
  const out = ctx.createBuffer(1, n, sr), y = out.getChannelData(0);
  const line = new Float32Array(p);
  let s = 777;
  for (let i = 0; i < p; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    line[i] = s / 2147483648 - 1;
  }
  // a softer pluck: the first pass of the excitation is smoothed twice
  for (let r = 0; r < 2; r++) { let prev = line[p - 1]; for (let i = 0; i < p; i++) { const c = line[i]; line[i] = 0.5 * (c + prev); prev = c; } }
  const decay = 0.995;
  let peak = 0;
  for (let i = 0; i < n; i++) {
    const j = i % p, nx = line[(j + 1) % p];
    y[i] = line[j];
    line[j] = decay * 0.5 * (line[j] + nx);
    const t = i / sr;
    y[i] *= Math.exp(-t / 0.11) * (t > 0.34 ? Math.max(0, (0.38 - t) / 0.04) : 1);
    peak = Math.max(peak, Math.abs(y[i]));
  }
  for (let i = 0; i < n; i++) y[i] /= peak;
  return out;
}

const pluckCache = new WeakMap<BaseAudioContext, AudioBuffer>();
/** The bung's pitch, A3. */
const BUNG_HZ = 220;

/** "bung", a station placed or an upgrade built: one plucked string at A3 (220 Hz, Karplus-Strong)
 * whose pitch starts 5% sharp and settles in 60 ms, through a 2.4 kHz low-pass for warmth, with a
 * sine body thump at 110 Hz that drops a few percent as it dies; the whole is gone by 0.4 s. */
export function bung(ctx: BaseAudioContext, dest: AudioNode, t: number, level: number) {
  let buf = pluckCache.get(ctx);
  if (!buf) pluckCache.set(ctx, buf = pluck(ctx, BUNG_HZ));
  const src = ctx.createBufferSource(), lp = ctx.createBiquadFilter(), g = ctx.createGain();
  src.buffer = buf;
  src.playbackRate.setValueAtTime(1.05, t);
  src.playbackRate.exponentialRampToValueAtTime(1, t + 0.06);
  lp.type = "lowpass";
  lp.frequency.value = 2400;
  lp.Q.value = 0.5;
  g.gain.value = 0.4 * level;
  src.connect(lp).connect(g).connect(dest);
  src.start(t);
  thunk(ctx, dest, t, { type: "sine", f: 115, fTo: 108, glide: 0.1, peak: 0.18 * level, decay: 0.16 });
}

export type ArrivalVoice = (dest: AudioNode, t: number, level: number, f: number, crowded: boolean, len: number) => boolean;

/** One soft sine note, the line's own. At a crowded platform it is a minor third lower, softer,
 * and sags a little as it fades. `len` scales how long it rings. */
export const chime: ArrivalVoice = (dest, t, level, f, crowded, len) => {
  const ctx = dest.context;
  const o = ctx.createOscillator(), g = ctx.createGain();
  const end = (crowded ? 0.9 : 0.7) * len;
  o.type = "sine";
  o.frequency.setValueAtTime(f, t);
  if (crowded) o.frequency.exponentialRampToValueAtTime(f * 0.96, t + end - 0.1);
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime((crowded ? 0.22 : 0.32) * level, t + 0.015);
  g.gain.exponentialRampToValueAtTime(0.0001, t + end);
  o.connect(g).connect(dest);
  o.start(t);
  o.stop(t + end + 0.05);
  return true;
};

export const mutedString: ArrivalVoice = (dest, t, level, f, crowded, len) => {
  const ctx = dest.context, end = (crowded ? 0.58 : 0.38) * len;
  // Upper harmonics die away first so overlapping notes keep a clear pitch.
  for (const [multiple, weight, life] of [[1, 1, 1], [3, 0.43, 0.42], [5, 0.17, 0.27]]) {
    const o = ctx.createOscillator(), g = ctx.createGain();
    const duration = end * life, top = 0.22465 * 0.35 * level * (crowded ? 0.22 / 0.32 : 1) * weight;
    o.frequency.setValueAtTime(f * multiple, t);
    if (crowded) o.frequency.exponentialRampToValueAtTime(f * multiple * 0.96, t + end - 0.1);
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(top, t + 0.009 * life);
    g.gain.linearRampToValueAtTime(top * 0.9, t + (0.009 + 0.006 * len) * life);
    g.gain.exponentialRampToValueAtTime(top * 0.0006, t + duration - 0.006);
    g.gain.linearRampToValueAtTime(0, t + duration);
    o.connect(g).connect(dest);
    o.start(t);
    o.stop(t + duration);
  }
  return true;
};

let tick: AudioBuffer | undefined;
export function tickVoice(ctx: BaseAudioContext, dest: AudioNode, t: number) {
  if (!tick) {
    const rate = ctx.sampleRate, hz = 1800 * 2 ** (4 / 12), peak = 0.026 * 10 ** (6.5 / 20);
    tick = ctx.createBuffer(1, Math.round(rate * 0.01), rate);
    const data = tick.getChannelData(0);
    // Three low passes soften the edge. Subtract the slow component to avoid a bass thump.
    const k = 1 - Math.exp(-2 * Math.PI * hz / rate), slow = 1 - Math.exp(-2 * Math.PI * hz * 0.38 / rate);
    let seed = 193, a = 0, b = 0, c = 0, low = 0, max = 0;
    for (let i = 0; i < data.length; i++) {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      a += k * (seed / 2147483648 - 1 - a);
      b += k * (a - b);
      c += k * (b - c);
      low += slow * (c - low);
      const x = i / (data.length - 1);
      data[i] = (c - low) * Math.min(1, x * 10) * (1 - x) ** 3;
      max = Math.max(max, Math.abs(data[i]));
    }
    for (let i = 0; i < data.length; i++) data[i] *= peak / max;
  }
  const src = ctx.createBufferSource();
  src.buffer = tick;
  src.connect(dest);
  src.start(t);
}

type Stroke = (seconds: number) => number;
type MakeTone = (rate: number, f: number, touch: number, stroke: Stroke) => (seconds: number, fraction: number) => number;

function renderTone(ctx: BaseAudioContext, make: MakeTone, seconds: number, f: number, v: number, crowded = false) {
  const rate = ctx.sampleRate;
  const buf = sample("marimba")?.buf;
  if (!buf) return null;
  const pcm = buf.getChannelData(0);
  const stroke = (s: number) => {
    const pos = s * buf.sampleRate, i = Math.floor(pos);
    return i + 1 < pcm.length ? pcm[i] + (pos - i) * (pcm[i + 1] - pcm[i]) : 0;
  };
  const tone = make(rate, f * 2 ** (0.024 * v / 12), v, stroke);
  const buffer = ctx.createBuffer(1, Math.round(rate * seconds), rate);
  const data = buffer.getChannelData(0), k = 1 - Math.exp(-2 * Math.PI * 1150 / rate);
  let sum = 0, low = 0;
  for (let i = 0; i < data.length; i++) {
    const s = i / rate, x = i / (data.length - 1), y = tone(s, x);
    low += k * (y - low);
    data[i] = (crowded ? low : y) * Math.min(1, s / 0.0015) * Math.min(1, (1 - x) * 5) ** 2;
    sum += data[i] ** 2;
  }
  // Match energy even when the decay changes with pitch.
  if (!sum) return null;
  return { buffer, scale: Math.sqrt(rate / sum) };
}

function strikes(): () => number {
  let last: number | undefined;
  return () => {
    last = last === undefined ? Math.floor(Math.random() * 3) : (last + 1 + Math.floor(Math.random() * 2)) % 3;
    return last - 1;
  };
}

const marimbaTone: MakeTone = (rate, f, v, stroke) => {
  let low = 0;
  const k = 1 - Math.exp(-2 * Math.PI * 5700 / rate);
  return (s, x) => {
    // The recorded E4 sounds an octave below the line's note.
    low += k * (stroke(s * f / (2 * 329.5)) - low);
    return low * Math.exp(-(1.8 + 0.09 * v) * x);
  };
};

const marimbaStrike = strikes();
export const dryMarimba: ArrivalVoice = (dest, t, level, f, crowded, len) => {
  const ctx = dest.context, v = marimbaStrike();
  const tone = renderTone(ctx, marimbaTone, 0.28 * len, f, v, crowded);
  if (!tone) return false;
  const gain = ctx.createGain(), source = ctx.createBufferSource();
  gain.gain.value = 0.03348 * 0.6 * level * (1 + 0.027 * v) * (crowded ? 0.69 : 1) * tone.scale * Math.sqrt(len);
  source.buffer = tone.buffer;
  source.connect(gain).connect(dest);
  source.start(t);
  return true;
};

const bellTone: MakeTone = (rate, f, v, stroke) => {
  const delay = new Float32Array(Math.round(rate * (0.018 + 0.0007 * v))), near = Math.round(rate * 0.0073);
  let phase = 0, i = 0, low = 0;
  return (s, x) => {
    const drift = 0.0018 * Math.sin(2 * Math.PI * (3.4 + 0.25 * v) * s) - 0.009 * Math.exp(-s * 41);
    phase += 2 * Math.PI * f * (1 + drift) / rate;
    const env = (1 - Math.exp(-s / (0.005 * (1 + 0.08 * v)))) * Math.exp(-5.8 * Math.max(0, x - 0.014));
    const y = env * (Math.sin(phase) + 0.28 * Math.sin(phase * (2.012 + 0.002 * v)) * Math.exp(-7 * s)
      + 0.13 * Math.sin(phase * 2.71) * Math.exp(-19 * s) + 1.7 * stroke(s) * Math.exp(-96 * s));
    const wet = 0.115 * delay[(i + near) % delay.length] + 0.067 * delay[i];
    low += 0.28 * (y - low);
    delay[i] = low;
    i = (i + 1) % delay.length;
    return y + wet;
  };
};

const BELL_SECONDS = 1.2;
export const arrivalHz = (note: number) => 523.25 * 2 ** (note / 12);
export const CROWDED_RATIO = 0.84;
const bells = new Map<number, NonNullable<ReturnType<typeof renderTone>>>();
const bellStrike = strikes();

export function warmBells(ctx: BaseAudioContext, idle: (f: () => void) => void) {
  if (!sample("marimba")) return;
  let note = 0;
  const next = () => {
    const f = arrivalHz(note++);
    const tone = renderTone(ctx, bellTone, BELL_SECONDS, f, 0);
    if (tone) bells.set(f, tone).set(f * CROWDED_RATIO, tone);
    if (note < 12) idle(next);
  };
  idle(next);
}

export const harborBell: ArrivalVoice = (dest, t, level, f, crowded, len) => {
  const tone = bells.get(f);
  if (!tone) return false;
  const ctx = dest.context, source = ctx.createBufferSource(), gain = ctx.createGain();
  const v = bellStrike(), end = t + BELL_SECONDS * len;
  source.buffer = tone.buffer;
  source.playbackRate.value = (crowded ? CROWDED_RATIO : 1) * 2 ** (0.024 * v / 12);
  const peak = 0.0526 * level * tone.scale * (1 + 0.027 * v) * (crowded ? 0.69 : 1);
  gain.gain.setValueAtTime(peak, t);
  if (peak > 0) gain.gain.exponentialRampToValueAtTime(peak * Math.exp(-5.8 * (1 - len)), end - 0.04);
  gain.gain.linearRampToValueAtTime(0, end);
  source.connect(gain).connect(dest);
  source.start(t);
  source.stop(end);
  return true;
};
