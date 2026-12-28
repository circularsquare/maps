// T-4456: the places at the line ends (map/terminalBays.ts `assignBays`) of an hour's trips, kept by line, so an edit that
// moved a few lines picks the places again only at the line ends they share with the lines that moved. What the pick of a
// line's trips reads: its own trips (the model's per-line version, `TrackApi.trip_versions`), and every line ending at the
// same group of platforms with theirs, by arrival. A line's block is redone when any of those changed; `assignBays` runs
// on the trips of the lines that share a group with it, and what it gives for the lines that redo is kept.
import { adjacentRun, assignBays, BAY_SLOTS, BAY_STRIDE, type ProfileTimes, type TerminalEnd } from "../map/terminalBays";
import { profileLine, profileRun } from "../map/profiles";

type Ends = Map<number, [TerminalEnd | null, TerminalEnd | null]>;
type Times = (profile: number) => ProfileTimes | undefined;

const f64 = new Float64Array(1), u32 = new Uint32Array(f64.buffer);
/** two 32-bit hashes of the numbers put in, as one number under 2^53 */
class Mix {
  a = 0x811c9dc5 | 0;
  b = 0x9747b28c | 0;
  int(v: number) {
    this.a = Math.imul(this.a ^ v, 0x01000193);
    this.b = Math.imul(this.b ^ v, 0x85ebca6b);
    this.b ^= this.b >>> 13;
  }
  num(v: number) {
    f64[0] = v;
    this.int(u32[0]);
    this.int(u32[1]);
  }
  get value() {
    return (this.b & 0x1fffff) * 4294967296 + (this.a >>> 0);
  }
}

/** an end's look to the pick: not its group's number, which moves as lines come and go (a block keeps its places' group
 * as the end's own, `regroup`) */
function endLook(m: Mix, e: TerminalEnd | null) {
  if (!e) return m.int(-1);
  m.int(e.own);
  m.int(e.places.length);
  for (const k of e.places) m.int(k);
  m.num(e.p);
  m.num(e.throat);
  const mixWalks = (w: Record<number, number> | undefined) => {
    if (!w) return m.int(0);
    const keys = Object.keys(w).map(Number).sort((a, b) => a - b);
    m.int(keys.length);
    for (const k of keys) { m.int(k); m.num(w[k]); }
  };
  mixWalks(e.walkIn);
  mixWalks(e.walkOut);
  m.int((e.thru ? 1 : 0) | (e.runsOn ? 8 : 0) | (e.loop ? 16 : 0));
}

/** per line, what its places depend on: its own trips' version and ends, and each group it ends at: its lines, their ends and
 * versions */
function signatures(ends: Ends, versions: Uint32Array): Map<number, number> {
  const members = new Map<number, number[]>();
  for (const [l, pair] of ends) {
    for (let r = 0; r < 2; r++) {
      const e = pair[r];
      if (e && e.group >= 0) {
        let v = members.get(e.group);
        if (!v) members.set(e.group, (v = []));
        v.push(l * 2 + r);
      }
    }
  }
  const groupSig = new Map<number, number>();
  const sigOf = (g: number) => {
    let s = groupSig.get(g);
    if (s === undefined) {
      const m = new Mix();
      for (const x of members.get(g)!) {
        const l = x >> 1;
        m.int(x);
        m.int(versions[l] ?? 0);
        endLook(m, ends.get(l)![x & 1]);
      }
      groupSig.set(g, (s = m.value));
    }
    return s;
  };
  const out = new Map<number, number>();
  for (const [l, pair] of ends) {
    const m = new Mix();
    m.int(versions[l] ?? 0);
    for (const e of pair) {
      endLook(m, e);
      m.num(e && e.group >= 0 ? sigOf(e.group) : -1);
    }
    out.set(l, m.value);
  }
  return out;
}

interface HourBays {
  /** per line, what its block was made from (`signatures`) */
  sig: Map<number, number>;
  /** per line, BAY_STRIDE numbers a trip of it in the order of the hour's trips, its places' group as when made */
  blocks: Map<number, Float32Array>;
  used: number;
}
const KEEP_HOURS = 3;
const hours = new Map<number, HourBays>();
let owner: object | null = null;
let tick = 0;

/** forget everything kept (another model) */
export function forgetBays() {
  hours.clear();
  owner = null;
}

/**
 * `assignBays(cur, epoch, prev, ends, times)` of the hour `epoch`, to the bit, kept by line: `versions` is each line's
 * trips' version (`TrackApi.trip_versions`), `model` the model they are the numbers of, `times` asked only if some line's
 * places are worked out again.
 */
export function baysKept(model: object, epoch: number, cur: Float32Array, prev: Float32Array | null, ends: Ends, versions: Uint32Array, times: () => Times): Float32Array {
  if (model !== owner) {
    hours.clear();
    owner = model;
  }
  const n = cur.length / 4;
  const out = new Float32Array(n * BAY_STRIDE).fill(-1);
  for (let i = 0; i < n; i++) out[i * BAY_STRIDE + 1] = out[i * BAY_STRIDE + 3] = 0;
  if (!ends.size) return out;
  let nl = versions.length;
  for (const l of ends.keys()) nl = Math.max(nl, l + 1);
  let hour = hours.get(epoch);
  if (!hour) {
    if (hours.size >= KEEP_HOURS) {
      let old = 0, at = Infinity;
      for (const [e, h] of hours) if (h.used < at) [old, at] = [e, h.used];
      hours.delete(old);
    }
    hours.set(epoch, (hour = { sig: new Map(), blocks: new Map(), used: 0 }));
  }
  hour.used = ++tick;
  const rows = new Int32Array(nl);
  for (let i = 0; i < n; i++) {
    const l = profileLine(cur[i * 4]);
    if (l < nl) rows[l]++;
  }
  const sigs = signatures(ends, versions);
  const redo = new Uint8Array(nl);
  const redoLines: number[] = [];
  for (const [l, sg] of sigs) {
    if (hour.sig.get(l) !== sg || (hour.blocks.get(l)?.length ?? 0) !== rows[l] * BAY_STRIDE) {
      redo[l] = 1;
      redoLines.push(l);
    }
  }
  if (redoLines.length) {
    // the groups the redone lines end at, and every line ending at one: the trips the pick reads
    const need = new Set<number>();
    for (const l of redoLines) for (const e of ends.get(l)!) if (e && e.group >= 0) need.add(e.group);
    const read = new Uint8Array(nl);
    const ends2: Ends = new Map();
    for (const [l, pair] of ends) {
      if (redo[l] || pair.some((e) => e && need.has(e.group))) {
        read[l] = 1;
        ends2.set(l, pair);
      }
    }
    const take = (raw: Float32Array) => {
      const idx: number[] = [];
      for (let i = 0; i < raw.length; i += 4) {
        const l = profileLine(raw[i]);
        if (l < nl && read[l]) idx.push(i);
      }
      const o = new Float32Array(idx.length * 4);
      idx.forEach((i, k) => o.set(raw.subarray(i, i + 4), k * 4));
      return o;
    };
    const cur2 = take(cur);
    const got = assignBays(cur2, epoch, prev ? take(prev) : null, ends2, times());
    const fresh = new Map<number, Float32Array>(redoLines.map((l) => [l, new Float32Array(rows[l] * BAY_STRIDE)]));
    const at = new Int32Array(nl);
    for (let k = 0; k < cur2.length / 4; k++) {
      const l = profileLine(cur2[k * 4]);
      if (!redo[l]) continue;
      fresh.get(l)!.set(got.subarray(k * BAY_STRIDE, (k + 1) * BAY_STRIDE), at[l]++ * BAY_STRIDE);
    }
    for (const l of redoLines) {
      hour.blocks.set(l, fresh.get(l)!);
      hour.sig.set(l, sigs.get(l)!);
    }
  }
  for (const l of [...hour.sig.keys()]) {
    if (!ends.has(l)) {
      hour.sig.delete(l);
      hour.blocks.delete(l);
    }
  }
  const blocks: (Float32Array | undefined)[] = new Array(nl);
  for (const l of ends.keys()) blocks[l] = hour.blocks.get(l);
  const cursor = new Int32Array(nl);
  for (let i = 0; i < n; i++) {
    const p = cur[i * 4], l = profileLine(p);
    const b = l < nl ? blocks[l] : undefined;
    if (!b) continue;
    const pair = ends.get(l)!, run = profileRun(p), o = cursor[l]++ * BAY_STRIDE, q = i * BAY_STRIDE;
    // The starting bay belongs to the previous trip, which stays on the same lap for a loop.
    out[q] = b[o] >= BAY_SLOTS ? (b[o] % BAY_SLOTS) + BAY_SLOTS * (pair[adjacentRun(run, pair[run]?.loop)]!.group + 1) : b[o];
    out[q + 1] = b[o + 1];
    out[q + 2] = b[o + 2] >= BAY_SLOTS ? (b[o + 2] % BAY_SLOTS) + BAY_SLOTS * (pair[run]!.group + 1) : b[o + 2];
    out[q + 3] = b[o + 3];
  }
  return out;
}
