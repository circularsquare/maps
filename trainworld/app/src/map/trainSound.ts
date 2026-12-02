// Subtle train pass-by and acceleration sounds when zoomed in closely on trains (T-1776),
// synthesised with Web Audio (no files) on the game's shared AudioContext (audioOut.ts).
// Respects the same Sound switch, volume slider, pause and tab-hidden state as stationSound.ts
// and buildSound.ts, with slight pitch/level variation so consecutive sounds never repeat verbatim.

import { clock, SPEEDS } from "../game/clock";
import { display } from "../game/ui";
import { audioOut } from "./audioOut";
import { anchor, localToMercMatrix, mul4 } from "./geo";
import { clipToCss, type Camera } from "./gl";
import { arriveS, backSlotOf, lineAt, trainFrameInto } from "./networkEval";
import type { NetworkBuffers } from "./networkTypes";
import { profileLine } from "./profiles";
import type { DrawOptions, NetworkRenderer } from "./renderer";
import { STATION_BOX_ZOOM } from "./stationGeometry";
import { hidden } from "./visibility";

/** Zoom at which train sounds begin (same as detailed trains and station sounds), and full volume. */
export const TRAIN_SOUND_ZOOM = STATION_BOX_ZOOM;
const TRAIN_SOUND_FULL_ZOOM = 17;
/** Silent at or above this multiple of normal speed (16x, matching stationSound.ts). */
const MAX_SPEED_MULT = 16;
/** Master level at volume 1; kept well under station chimes and build sounds. */
const MASTER = 0.45;
/** Sampling interval while still (ms); doubled while the camera moves. */
const SAMPLE_MS = 80;
/** Game-time jump (s) treated as a seek/reload rather than continuous motion. */
const MAX_GAP_S = 150;
/** Concurrency window (s) and cap, matching stationSound.ts. */
const RECENT_S = 0.8;
const MAX_RECENT = 3;
/** Global minimum gap (s) between consecutive sounds of each kind. */
const PASS_GAP_S = 0.35;
const ACCEL_GAP_S = 0.45;
/** Per-trip cooldowns (ms wall time) so one train does not re-trigger rapidly. */
const TRIP_PASS_COOLDOWN_MS = 4000;
const TRIP_ACCEL_COOLDOWN_MS = 3500;
/** Thresholds for pass-by and acceleration detection. */
const PASS_MIN_V = 4; // m/s (~14 km/h)
const PASS_RADIUS = 0.78; // normalised distance from screen centre
const ACCEL_MIN = 0.15; // m/s^2

export type TrainSoundKind = "pass" | "accel";

/** Slight pitch and level variants, picked never twice in a row (same pattern as buildSound.ts). */
export const TRAIN_SOUND_VARIANTS: readonly { rate: number; gain: number }[] = [
  { rate: 0.94, gain: 0.94 },
  { rate: 0.98, gain: 1 },
  { rate: 1.02, gain: 0.88 },
  { rate: 1.06, gain: 0.92 },
];

const lastVariant: Record<TrainSoundKind, number> = { pass: -1, accel: -1 };

export function pickTrainVariant(kind: TrainSoundKind, r = Math.random()): number {
  const n = TRAIN_SOUND_VARIANTS.length;
  const prev = lastVariant[kind];
  let v = Math.floor(r * (prev < 0 ? n : n - 1));
  if (prev >= 0 && v >= prev) v++;
  return (lastVariant[kind] = v);
}

/** Zoom gain: silent below TRAIN_SOUND_ZOOM, very light at 14, ramping smoothly to 1 at 17+. */
export function trainZoomGain(zoom: number): number {
  if (zoom < TRAIN_SOUND_ZOOM) return 0;
  const t = Math.min(1, (zoom - TRAIN_SOUND_ZOOM) / (TRAIN_SOUND_FULL_ZOOM - TRAIN_SOUND_ZOOM));
  return 0.15 + 0.85 * t * t;
}

/** Playback-speed shaping for pitch, duration and level; null when too fast or stopped. */
export function speedParams(rate: number): { mult: number; pitch: number; dur: number; gain: number } | null {
  const mult = rate / SPEEDS[0];
  if (!(mult > 0) || mult >= MAX_SPEED_MULT) return null;
  const pitch = Math.max(0.78, Math.min(1.32, mult ** 0.16));
  const dur = Math.max(0.48, Math.min(2.0, mult ** -0.4));
  const gain = mult <= 4 ? 1 : Math.max(0, 1 - (mult - 4) / (MAX_SPEED_MULT - 4));
  return { mult, pitch, dur, gain };
}

/** Recent train sound events (for diagnostics/checks). */
export interface TrainSoundEvent {
  kind: TrainSoundKind;
  variant: number;
  pan: number;
  speedMult: number;
  v: number;
  a: number;
  zoom: number;
}
export const trainSoundLog: TrainSoundEvent[] = [];

// Cached pink-ish noise buffer per AudioContext (like pluckCache in buildVoices.ts).
const noiseCache = new WeakMap<BaseAudioContext, AudioBuffer>();
function noiseBuf(ctx: BaseAudioContext): AudioBuffer {
  let buf = noiseCache.get(ctx);
  if (buf) return buf;
  const sr = ctx.sampleRate, n = Math.round(sr * 1.5);
  buf = ctx.createBuffer(1, n, sr);
  const y = buf.getChannelData(0);
  let s = 1337, b0 = 0, b1 = 0, b2 = 0, peak = 0;
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const w = s / 2147483648 - 1;
    // 3-pole pinking filter so the air rush is warm, never harsh hiss
    b0 = 0.997 * b0 + w * 0.029;
    b1 = 0.985 * b1 + w * 0.032;
    b2 = 0.950 * b2 + w * 0.048;
    const v = b0 + b1 + b2 + w * 0.015;
    y[i] = v;
    if (Math.abs(v) > peak) peak = Math.abs(v);
  }
  if (peak > 0) for (let i = 0; i < n; i++) y[i] /= peak;
  noiseCache.set(ctx, buf);
  return buf;
}

interface PassVoiceParams {
  level: number;
  pan: number;
  panDir: number;
  vNorm: number;
  pitchScale: number;
  durScale: number;
  variant: { rate: number; gain: number };
}

/** Soft train pass-by: warm band-passed air/rail rush with subtle Doppler sweep and low rail hum. */
function playPassBy(ctx: BaseAudioContext, out: AudioNode, t: number, p: PassVoiceParams) {
  const dur = Math.max(0.28, Math.min(1.4, (0.62 - 0.14 * Math.min(1, p.vNorm)) * p.durScale));
  const mid = t + dur * 0.42;
  const lvl = p.level * p.variant.gain;
  const pitch = p.pitchScale * p.variant.rate;

  const pan = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
  if (pan) {
    const p0 = Math.max(-0.7, Math.min(0.7, p.pan - p.panDir * 0.12));
    const p1 = Math.max(-0.7, Math.min(0.7, p.pan + p.panDir * 0.12));
    pan.pan.setValueAtTime(p0, t);
    pan.pan.linearRampToValueAtTime(p1, t + dur);
    pan.connect(out);
  }
  const dest: AudioNode = pan ?? out;

  // Filtered air/rail whoosh
  const src = ctx.createBufferSource();
  src.buffer = noiseBuf(ctx);
  src.loop = true;
  const bp = ctx.createBiquadFilter();
  bp.type = "bandpass";
  bp.Q.value = 1.1;
  const fBase = (320 + 460 * p.vNorm) * pitch;
  bp.frequency.setValueAtTime(fBase * 1.18, t);
  bp.frequency.exponentialRampToValueAtTime(Math.max(80, fBase * 0.78), t + dur);
  const ng = ctx.createGain();
  ng.gain.setValueAtTime(0.0001, t);
  ng.gain.exponentialRampToValueAtTime(Math.max(0.0002, 0.075 * lvl), mid);
  ng.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  src.connect(bp).connect(ng).connect(dest);
  src.start(t, Math.random() * 0.8);
  src.stop(t + dur + 0.04);

  // Subtle low rail hum undertone
  const osc = ctx.createOscillator(), lp = ctx.createBiquadFilter(), og = ctx.createGain();
  osc.type = "triangle";
  const fHum = (95 + 85 * p.vNorm) * pitch;
  osc.frequency.setValueAtTime(fHum * 1.06, t);
  osc.frequency.exponentialRampToValueAtTime(Math.max(50, fHum * 0.94), t + dur);
  lp.type = "lowpass";
  lp.frequency.value = 420;
  og.gain.setValueAtTime(0.0001, t);
  og.gain.exponentialRampToValueAtTime(Math.max(0.0002, 0.028 * lvl), mid);
  og.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  osc.connect(lp).connect(og).connect(dest);
  osc.start(t);
  osc.stop(t + dur + 0.04);
}

interface AccelVoiceParams {
  level: number;
  pan: number;
  vNorm: number;
  aNorm: number;
  pitchScale: number;
  durScale: number;
  variant: { rate: number; gain: number };
}

/** Soft train acceleration: gentle rising electric traction hum with a light wheel/air swell. */
function playAccel(ctx: BaseAudioContext, out: AudioNode, t: number, p: AccelVoiceParams) {
  const dur = Math.max(0.35, Math.min(1.7, 0.85 * p.durScale));
  const lvl = p.level * p.variant.gain;
  const pitch = p.pitchScale * p.variant.rate;

  const pan = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
  if (pan) {
    pan.pan.value = Math.max(-0.7, Math.min(0.7, p.pan));
    pan.connect(out);
  }
  const dest: AudioNode = pan ?? out;

  const f0 = (125 + 35 * p.vNorm) * pitch;
  const f1 = f0 * (1.45 + 0.35 * Math.min(1.2, p.aNorm));

  // Primary warm rising hum
  const osc = ctx.createOscillator(), g = ctx.createGain();
  osc.type = "sine";
  osc.frequency.setValueAtTime(f0, t);
  osc.frequency.exponentialRampToValueAtTime(f1, t + dur * 0.85);
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(Math.max(0.0002, 0.048 * lvl), t + dur * 0.25);
  g.gain.exponentialRampToValueAtTime(Math.max(0.0002, 0.036 * lvl), t + dur * 0.7);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  osc.connect(g).connect(dest);
  osc.start(t);
  osc.stop(t + dur + 0.04);

  // Quiet second harmonic shimmer
  const osc2 = ctx.createOscillator(), g2 = ctx.createGain();
  osc2.type = "sine";
  osc2.frequency.setValueAtTime(f0 * 2, t);
  osc2.frequency.exponentialRampToValueAtTime(f1 * 2, t + dur * 0.85);
  g2.gain.setValueAtTime(0.0001, t);
  g2.gain.exponentialRampToValueAtTime(Math.max(0.0002, 0.014 * lvl), t + dur * 0.35);
  g2.gain.exponentialRampToValueAtTime(0.0001, t + dur * 0.95);
  osc2.connect(g2).connect(dest);
  osc2.start(t);
  osc2.stop(t + dur + 0.04);

  // Soft rising wheel/air swell
  const src = ctx.createBufferSource();
  src.buffer = noiseBuf(ctx);
  src.loop = true;
  const bp = ctx.createBiquadFilter();
  bp.type = "bandpass";
  bp.Q.value = 1.4;
  bp.frequency.setValueAtTime(220 * pitch, t);
  bp.frequency.exponentialRampToValueAtTime(520 * pitch, t + dur);
  const ng = ctx.createGain();
  ng.gain.setValueAtTime(0.0001, t);
  ng.gain.exponentialRampToValueAtTime(Math.max(0.0002, 0.032 * lvl), t + dur * 0.55);
  ng.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  src.connect(bp).connect(ng).connect(dest);
  src.start(t, Math.random() * 0.8);
  src.stop(t + dur + 0.04);
}

// Per-network line bounding boxes (local units: x0, y0, x1, y1 per line), computed lazily once.
const boxCache = new WeakMap<NetworkBuffers, Float32Array>();
function lineBoxes(n: NetworkBuffers): Float32Array {
  let box = boxCache.get(n);
  if (box) return box;
  const lines = (n.lineTable.length / 4) | 0;
  box = new Float32Array(lines * 4);
  const S = n.samples;
  for (let l = 0; l < lines; l++) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    const scan = (row: number) => {
      const first = n.lineTable[row * 4], count = n.lineTable[row * 4 + 1];
      for (let k = first; k < first + count; k++) {
        const x = S[k * 2], y = S[k * 2 + 1];
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    };
    scan(l);
    const back = backSlotOf(n.lineTable, n.meta, l);
    if (back >= 0) scan(back);
    if (x0 <= x1) {
      box[l * 4] = x0;
      box[l * 4 + 1] = y0;
      box[l * 4 + 2] = x1;
      box[l * 4 + 3] = y1;
    } else {
      box[l * 4] = NaN;
    }
  }
  boxCache.set(n, box);
  return box;
}

// Motion at trip time `tau` (same piecewise quadratic phases as network.ts `profileS` / `profileV`).
interface Motion { s: number; v: number; a: number; }
function profileMotion(n: NetworkBuffers, profile: number, tau: number, out: Motion): boolean {
  const first = n.meta[profile * 4], count = n.meta[profile * 4 + 1], tripS = n.meta[profile * 4 + 2];
  if (!count || tau < 0 || tau > tripS) return false;
  let lo = first, hi = first + count - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (n.phases[mid * 4] <= tau) lo = mid;
    else hi = mid - 1;
  }
  const pt = n.phases[lo * 4], ps = n.phases[lo * 4 + 1], v = n.phases[lo * 4 + 2], a = n.phases[lo * 4 + 3];
  let dt = Math.max(0, tau - pt);
  if (a < 0) dt = Math.min(dt, v / -a);
  out.s = ps + v * dt + 0.5 * a * dt * dt;
  if (tau >= arriveS(n, profile)) {
    out.v = 0;
    out.a = 0;
  } else {
    const vel = Math.max(0, v + a * dt);
    out.v = vel;
    out.a = a < 0 && vel <= 0 ? 0 : a;
  }
  return true;
}

interface TripTrack {
  v: number;
  a: number;
  sx: number;
  sy: number;
  dist: number;
  approaching: boolean;
  lastPassWall: number;
  lastAccelWall: number;
  seenAt: number;
}

const seenTrips = new Map<number, TripTrack>();
const recentWall: number[] = [];
let lastSampleWall = 0;
let prevGameTime = NaN;
let prevNet: NetworkBuffers | null = null;
let lastPassWallGlobal = -1e9;
let lastAccelWallGlobal = -1e9;
let visLines = new Uint8Array(0);
const ptScratch: [number, number] = [0, 0];
const motionScratch: Motion = { s: 0, v: 0, a: 0 };
const frameScratch = { geo: 0, gr: 0, d: 0 };

function clearState() {
  if (seenTrips.size) seenTrips.clear();
  prevGameTime = NaN;
}

export function resetTrainSounds() {
  clearState();
  recentWall.length = 0;
  lastSampleWall = 0;
  prevNet = null;
  lastPassWallGlobal = -1e9;
  lastAccelWallGlobal = -1e9;
}

/** Called once per main-map frame from NetworkRenderer.draw (T-1776). */
export function updateTrainSounds(rnd: NetworkRenderer, cam: Camera, time: number, zoom: number, dpr: number, opt: DrawOptions) {
  if (zoom < TRAIN_SOUND_ZOOM || !opt.showTrains || rnd.trainsHidden || !rnd.tripCount || !rnd.net) {
    clearState();
    return;
  }
  if (!clock || !clock.ticking || clock.isHidden) {
    clearState();
    return;
  }
  const d = display.peek();
  if (!d.sound || d.soundVolume <= 0) {
    clearState();
    return;
  }
  const sp = speedParams(clock.rate());
  if (!sp || cam.globe) {
    clearState();
    return;
  }

  const wallNow = performance.now();
  const minGap = rnd.moving ? SAMPLE_MS * 2 : SAMPLE_MS;
  if (wallNow - lastSampleWall < minGap) return;
  lastSampleWall = wallNow;

  const n = rnd.net;
  if (n !== prevNet) {
    seenTrips.clear();
    prevNet = n;
    prevGameTime = time;
    return;
  }
  const dtGame = time - prevGameTime;
  prevGameTime = time;
  if (!(dtGame > 0) || dtGame > MAX_GAP_S) {
    seenTrips.clear();
    return;
  }
  if (!n.lineTable.length || !n.meta.length || !n.phases.length) return;

  const w = rnd.gl.canvas.width / Math.max(1, dpr);
  const h = rnd.gl.canvas.height / Math.max(1, dpr);
  if (w < 2 || h < 2) return;
  const cx = w * 0.5, cy = h * 0.5;
  const m = mul4(cam.merc, localToMercMatrix(n.anchor ?? anchor()));

  // Cull lines to those whose bounding box overlaps the viewport
  const lines = (n.lineTable.length / 4) | 0;
  if (visLines.length < lines) visLines = new Uint8Array(lines);
  const boxes = lineBoxes(n);
  let anyVis = false;
  const pad = 60;
  for (let l = 0; l < lines; l++) {
    visLines[l] = 0;
    if ((n.lineCars?.[l] ?? 8) < 1 || hidden.lines.has(l)) continue;
    const x0 = boxes[l * 4];
    if (!(x0 === x0)) continue; // NaN: no samples
    const y0 = boxes[l * 4 + 1], x1 = boxes[l * 4 + 2], y1 = boxes[l * 4 + 3];
    let sx0 = Infinity, sy0 = Infinity, sx1 = -Infinity, sy1 = -Infinity;
    for (let c = 0; c < 4; c++) {
      clipToCss(m, c & 1 ? x1 : x0, c & 2 ? y1 : y0, w, h, ptScratch);
      if (ptScratch[0] < sx0) sx0 = ptScratch[0];
      if (ptScratch[0] > sx1) sx1 = ptScratch[0];
      if (ptScratch[1] < sy0) sy0 = ptScratch[1];
      if (ptScratch[1] > sy1) sy1 = ptScratch[1];
    }
    if (sx1 >= -pad && sx0 <= w + pad && sy1 >= -pad && sy0 <= h + pad) {
      visLines[l] = 1;
      anyVis = true;
    }
  }
  if (!anyVis) {
    if (seenTrips.size) seenTrips.clear();
    return;
  }

  const zGain = trainZoomGain(zoom);
  const baseLevel = MASTER * d.soundVolume * zGain * sp.gain;
  if (baseLevel <= 0.002) return;

  const trips = rnd.trips, epoch = rnd.tripEpoch;
  const tripCount = Math.min(rnd.tripCount, trips.length >> 1);
  const outAudio = audioOut();

  const wallSec = wallNow / 1000;
  const fire = (kind: TrainSoundKind, pan: number, panDir: number, v: number, a: number, proximity: number) => {
    while (recentWall.length && wallSec - recentWall[0] >= RECENT_S) recentWall.shift();
    if (recentWall.length >= MAX_RECENT) return;
    if (kind === "pass") {
      if (wallSec - lastPassWallGlobal < PASS_GAP_S) return;
      lastPassWallGlobal = wallSec;
    } else {
      if (wallSec - lastAccelWallGlobal < ACCEL_GAP_S) return;
      lastAccelWallGlobal = wallSec;
    }
    const level = (baseLevel * proximity) / Math.sqrt(1 + recentWall.length);
    if (level <= 0.002) return;
    recentWall.push(wallSec);
    const variantIdx = pickTrainVariant(kind);
    trainSoundLog.push({ kind, variant: variantIdx, pan, speedMult: sp.mult, v, a, zoom });
    if (trainSoundLog.length > 50) trainSoundLog.shift();
    if (!outAudio) return;
    const { ctx, out } = outAudio;
    const now = ctx.currentTime;
    const variant = TRAIN_SOUND_VARIANTS[variantIdx];
    if (kind === "pass") {
      playPassBy(ctx, out, now, { level, pan, panDir, vNorm: Math.max(0.15, Math.min(1.3, v / 45)), pitchScale: sp.pitch, durScale: sp.dur, variant });
    } else {
      playAccel(ctx, out, now, { level, pan, vNorm: Math.max(0, Math.min(1, v / 35)), aNorm: Math.max(0.3, Math.min(1.4, a / 1.5)), pitchScale: sp.pitch, durScale: sp.dur, variant });
    }
  };

  for (let i = 0; i < tripCount; i++) {
    const profile = trips[i * 2];
    const line = profileLine(profile);
    if (line >= lines || !visLines[line]) continue;
    const depRel = trips[i * 2 + 1];
    const tau = time - (depRel + epoch) - rnd.tripLag(i);
    if (!profileMotion(n, profile, tau, motionScratch)) continue;

    trainFrameInto(n, profile, motionScratch.s, frameScratch);
    const [lx, ly] = lineAt(n, frameScratch.geo, frameScratch.d);
    clipToCss(m, lx, ly, w, h, ptScratch);
    const sx = ptScratch[0], sy = ptScratch[1];
    if (!Number.isFinite(sx) || !Number.isFinite(sy) || sx < -40 || sx > w + 40 || sy < -40 || sy > h + 40) continue;

    const dist = Math.hypot((sx - cx) / Math.max(1, cx), (sy - cy) / Math.max(1, cy));
    const key = profile * 1e7 + Math.round((depRel + 5e5) * 10);
    const st = seenTrips.get(key);
    if (!st) {
      seenTrips.set(key, { v: motionScratch.v, a: motionScratch.a, sx, sy, dist, approaching: false, lastPassWall: -1e9, lastAccelWall: -1e9, seenAt: wallNow });
      continue;
    }

    const v = motionScratch.v, a = motionScratch.a;
    const pan = Math.max(-0.7, Math.min(0.7, (sx / Math.max(1, w)) * 2 - 1));

    // Acceleration trigger: pulling away from a stop or beginning an acceleration phase in view
    const startingMove = st.v < 1.5 && v >= 0.6;
    const startingAccel = st.a < ACCEL_MIN && v < 18;
    if (a >= ACCEL_MIN && (startingMove || startingAccel) && dist <= 1.15 && wallNow - st.lastAccelWall >= TRIP_ACCEL_COOLDOWN_MS) {
      st.lastAccelWall = wallNow;
      fire("accel", pan, 0, v, a, Math.max(0.35, Math.min(1, 1.15 - dist * 0.45)));
    }

    // Pass-by trigger: moving train reaching closest approach to screen centre
    if (dist < st.dist - 0.002) st.approaching = true;
    const passedClosest = st.approaching && dist >= st.dist && Math.min(dist, st.dist) <= PASS_RADIUS;
    const enteredInner = st.dist > 0.45 && dist <= 0.45;
    if (v >= PASS_MIN_V && (passedClosest || enteredInner) && wallNow - st.lastPassWall >= TRIP_PASS_COOLDOWN_MS) {
      st.lastPassWall = wallNow;
      st.approaching = false;
      const panDir = Math.sign(sx - st.sx);
      fire("pass", pan, panDir, v, a, Math.max(0.35, Math.min(1, 1 - Math.min(dist, st.dist) * 0.6)));
    }

    st.v = v;
    st.a = a;
    st.sx = sx;
    st.sy = sy;
    st.dist = dist;
    st.seenAt = wallNow;
  }

  for (const [k, st] of seenTrips) if (st.seenAt !== wallNow) seenTrips.delete(k);
}
