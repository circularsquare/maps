import { PLACE_COPY_SCALE, PLACE_TEXTURE_WIDTH } from "./linePlace";
// The renderer's stroke buffers and their level of detail, moved out of renderer.ts (T-2374).

import { viewPlanes, type LocalCamera } from "./gl";
import { F_HOLE, forPieces, planPatch, slotRanges, slotShare, wholeItems, wholeLayout } from "./strokeSlots";
import { pxPerUnitAt } from "./geo";
import { chunkBoxes, chunkBoxesLater, mergeRanges, patchSignificance, patchSimplified, significance, simplified, simplifiedLater, visibleRanges, type ChunkBoxes } from "./strokeLod";
import { StrokeGather, bindBands } from "./strokeGather";
import { LANE_ONE, type Strokes } from "./networkTypes";
import { BAND_STRIDE, BEND_ROW } from "./bandConstants";
import { shownSpeed, StrokeVao, plainWmul, fullAttr, STROKE_ATTRIBS, LOD_TOP_ZOOM, GATHER_MAX, GATHER_PAD_PX, cullLevel, StrokeLodState, StrokeBand, LOD_TOL_PX, CULL_ZOOM, CULL_MARGIN_PX, RANGE_GAP, type PickedStrokes } from "./rendererParts";
import type { NetworkRenderer } from "./renderer";
import { sameBytes } from "../same";

type TextureFormat = keyof typeof GL_FORMAT;
export type TexKind = Exclude<TextureFormat, "rgba16i">;
const compsOf = (kind: TextureFormat) => (kind === "r32f" ? 1 : kind === "rg32f" ? 2 : 4);
/** the rows a texture `width` wide needs for `length` values */
const rowsFor = (length: number, kind: TextureFormat, width: number) => Math.max(1, Math.ceil(length / compsOf(kind) / width));

export function texture(rnd: NetworkRenderer, data: ArrayBufferView, kind: TexKind, width: number, list = rnd.res): WebGLTexture {
  const gl = rnd.gl;
  const comps = compsOf(kind);
  const texels = Math.max(1, Math.ceil((data as Float32Array).length / comps));
  const height = Math.max(1, Math.ceil(texels / width));
  const [ifmt, fmt, type, Ctor] = GL_FORMAT[kind];
  const padded = new Ctor(width * height * comps);
  padded.set(data as any);
  const tex = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, width, height, 0, fmt, type, padded);
  list.push({ del: () => gl.deleteTexture(tex) });
  return tex;
}

/** T-4262: a network texture kept from one network to the next, with room for more rows than it holds, and the
 * array last put in it (never written after: a later put compares against it). Texels past that array are 0. */
export interface KeptTex { tex: WebGLTexture; kind: TextureFormat; width: number; rows: number; data: ArrayBufferView }

const GL_FORMAT = {
  r32f: [0x822e, 0x1903, 0x1406, Float32Array],
  rg32f: [0x8230, 0x8227, 0x1406, Float32Array],
  rgba32f: [0x8814, 0x1908, 0x1406, Float32Array],
  rgba8: [0x8058, 0x1908, 0x1401, Uint8Array],
  rgba16i: [0x8d88, 0x8d99, 0x1402, Int16Array],
} as const;

/** a view's 32-bit words, or null where its bytes do not line up with them */
const wordsOf = (v: ArrayBufferView) => (v.byteOffset % 4 === 0 && v.byteLength % 4 === 0 ? new Uint32Array(v.buffer, v.byteOffset, v.byteLength / 4) : null);

/**
 * T-4262: the rows (start, count pairs, of `rowWords` 32-bit words each) where `b` differs from `a`, a word past
 * either's end read as 0; every row of either when their words cannot be compared.
 */
export function changedRows(a: ArrayBufferView, b: ArrayBufferView, rowWords: number): number[] {
  const x = wordsOf(a), y = wordsOf(b), out: number[] = [];
  const rows = Math.ceil(Math.max(a.byteLength, b.byteLength) / 4 / rowWords);
  if (!x || !y) return rows ? [0, rows] : [];
  const nx = x.length, ny = y.length;
  for (let r = 0; r < rows; r++) {
    const s = r * rowWords, e = s + rowWords;
    let differs = false;
    const both = Math.min(e, nx, ny);
    for (let i = s; i < both; i++) if (x[i] !== y[i]) { differs = true; break; }
    if (!differs) for (let i = Math.max(s, both); i < Math.min(e, Math.max(nx, ny)); i++) if ((i < nx ? x[i] : 0) !== (i < ny ? y[i] : 0)) { differs = true; break; }
    if (!differs) continue;
    const k = out.length;
    if (k && out[k - 2] + out[k - 1] === r) out[k - 1]++;
    else out.push(r, 1);
  }
  return out;
}

/**
 * Put `data` in network texture `k` (null: none yet), returning the texture that holds it: `k` itself when its room
 * and layout fit, with only the rows that differ from what it held written (`rows`, start and count pairs, when
 * the caller knows them; `data` the same array as last time: nothing changed), else a new one with room to grow.
 */
export function keepTexture(rnd: NetworkRenderer, k: KeptTex | null, data: ArrayBufferView, kind: TextureFormat, width: number, rows?: readonly number[]): KeptTex {
  const gl = rnd.gl, comps = compsOf(kind), len = (data as Float32Array).length;
  const need = rowsFor(len, kind, width);
  const [ifmt, fmt, type, Ctor] = GL_FORMAT[kind];
  const rowBytes = width * comps * Ctor.BYTES_PER_ELEMENT;
  let spans: readonly number[];
  if (k && k.kind === kind && k.width === width && need <= k.rows) {
    if (data === k.data && !rows) return k;
    spans = rows ?? changedRows(k.data, data, rowBytes / 4);
  } else {
    const room = data === emptyPlace ? 1 : Math.max(need, Math.min(rnd.textureMax, need + Math.max(4, need >> 3)));
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, width, room, 0, fmt, type, null);
    rnd.gpuBytes.alloc += room * rowBytes;
    k = { tex, kind, width, rows: room, data };
    spans = [0, need];
  }
  const rowLen = width * comps;
  gl.bindTexture(gl.TEXTURE_2D, k.tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  for (let s = 0; s + 1 < spans.length; s += 2) {
    const r0 = spans[s], r1 = Math.min(k.rows, spans[s] + spans[s + 1]);
    // whole rows of `data`, then its last row and any rows past it padded with 0
    const whole = Math.max(r0, Math.min(r1, Math.floor(len / rowLen)));
    if (whole > r0) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, r0, width, whole - r0, fmt, type, data, r0 * rowLen);
    if (r1 > whole) {
      const pad = new Ctor((r1 - whole) * rowLen), from = whole * rowLen;
      if (from < len) pad.set((data as Float32Array).subarray(from, Math.min(len, r1 * rowLen)));
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, whole, width, r1 - whole, fmt, type, pad, 0);
    }
  }
  k.data = data;
  return k;
}

function appendedRows(old: KeptTex | undefined, data: Int16Array | Float32Array, width: number) {
  if (old?.width !== width || old.data.buffer !== data.buffer) return undefined;
  const before = old.data.byteLength;
  if (before === data.byteLength) return [];
  const rowBytes = width * compsOf(old.kind) * data.BYTES_PER_ELEMENT;
  const first = Math.floor(before / rowBytes);
  return [first, Math.ceil(data.byteLength / rowBytes) - first];
}

const emptyPlace = new Int16Array(4);
/** Whether `v` is drawn at its stored places. A table past the graphics card's largest texture is drawn from `emptyPlace`:
 * any row of it reads 0, a line at its full width on its own track. */
export const drawsPlaces = (v: StrokeVao | null) => v?.placeTex?.data !== emptyPlace;
/** Puts a line set's bend and place tables on the GPU. Its simplified and gathered draws read the same textures. */
export function strokeBends(rnd: NetworkRenderer, v: StrokeVao, { bends, places }: Strokes) {
  const drawn = v === rnd.lines ? undefined : rnd.net?.lines;
  const put = (tex: "bendTex" | "placeTex", data: Int16Array | Float32Array, net: ArrayBufferView | undefined, kind: TextureFormat, width: number) => {
    // A table's buffer is only added to, so the network's texture has the rows of every earlier view of it.
    if (data.buffer === net?.buffer) { v[tex] = rnd.lines![tex]; return; }
    const prev = v[tex], now = keepTexture(rnd, prev ?? null, data, kind, width, appendedRows(prev, data, width));
    v[tex] = now;
    if (!prev) v.res!.push({ del: () => rnd.gl.deleteTexture(v[tex]!.tex) });
    else if (prev !== now) rnd.gl.deleteTexture(prev.tex);
  };
  const fits = !places || rowsFor(places.length, "rgba16i", PLACE_TEXTURE_WIDTH) <= rnd.textureMax;
  if (places?.length && fits) put("placeTex", places, drawn?.places, "rgba16i", PLACE_TEXTURE_WIDTH);
  // WebGL validates the integer sampler even when the shader skips the read, so the network's lines always have one.
  else if (!drawn || !fits) put("placeTex", emptyPlace, undefined, "rgba16i", 1);
  if (bends?.length) put("bendTex", bends, drawn?.bends, "rgba32f", BEND_ROW);
}

export function buffer(rnd: NetworkRenderer, data: ArrayBufferView, list = rnd.res): WebGLBuffer {
  const gl = rnd.gl;
  const b = gl.createBuffer()!;
  gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  // left bound, WebGL refuses it as a transform feedback target (the probe)
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
  list.push({ del: () => gl.deleteBuffer(b) });
  return b;
}

export function attrib(rnd: NetworkRenderer, prog: WebGLProgram, name: string, buf: WebGLBuffer, size: number, type: number, divisor: number, integer = false) {
  const gl = rnd.gl;
  const loc = gl.getAttribLocation(prog, name);
  if (loc < 0) return;
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.enableVertexAttribArray(loc);
  if (integer) gl.vertexAttribIPointer(loc, size, type, 0, 0);
  else gl.vertexAttribPointer(loc, size, type, false, 0, 0);
  gl.vertexAttribDivisor(loc, divisor);
}

/** A stroke set's VAO. `from` (a network's strokes, T-1028): the strokes drawn before and the runs
 * (start, count, old start or -1, `NetPatch`) that make these from them. `more`: the `a_wmul` values when worked
 * out already, and the `a_full` values, or "later" for an `a_full` written by its caller (T-2403); `fullKept`: the
 * old buffers' `a_full` holds these values on the runs kept; `room` (a network's set, T-4262): its segments laid
 * out in slots with room between them (strokeSlots.ts; a number: that share of room, else `slotShare.room`), an edit's
 * written into the set's own buffers where it changed them, the set returned (new buffers only when the set outgrows
 * them). Without `room`: new buffers, the unchanged runs copied on the GPU from the old ones and only the new segments
 * uploaded. */
export function strokes(rnd: NetworkRenderer, s: Strokes, list = rnd.res, from?: { old: StrokeVao; runs: Int32Array } | null, more?: { wmul?: Float32Array | null; full?: Float32Array | "later"; fullKept?: boolean; room?: boolean | number }): StrokeVao {
  if (more?.room && more.full !== "later") return slotted(rnd, s, list, from ?? null, more);
  const gl = rnd.gl;
  const n = s.count;
  const patch = from && n && from.old.attribs?.length === STROKE_ATTRIBS.length && !from.old.layout ? from : null;
  const valuesOf = valuesFor(s, more);
  const given = more?.full instanceof Float32Array ? more.full : null;
  /** the old `a_full` holds the values of the runs copied: the track's (geometry only) or a given one's that says so */
  const fullCopies = !more?.full || (!!given && !!more.fullKept);
  /** buffer `i`: unchanged runs copied from the old set's on the GPU, the rest uploaded; `whole` all uploaded */
  const make = (i: number, whole = false): WebGLBuffer => {
    const [get, bytes] = valuesOf[i];
    if (!n) return buffer(rnd, EMPTY[i](), list);
    if (!patch || whole) return buffer(rnd, get(0, n), list);
    const buf = gl.createBuffer()!;
    list.push({ del: () => gl.deleteBuffer(buf) });
    gl.bindBuffer(gl.COPY_WRITE_BUFFER, buf);
    gl.bufferData(gl.COPY_WRITE_BUFFER, n * bytes, gl.STATIC_DRAW);
    gl.bindBuffer(gl.COPY_READ_BUFFER, bufOf(patch.old, i));
    const r = patch.runs;
    for (let k = 0; k < r.length; k += 3) {
      if (r[k + 2] >= 0) gl.copyBufferSubData(gl.COPY_READ_BUFFER, gl.COPY_WRITE_BUFFER, r[k + 2] * bytes, r[k] * bytes, r[k + 1] * bytes);
      else gl.bufferSubData(gl.COPY_WRITE_BUFFER, r[k] * bytes, get(r[k], r[k + 1]));
    }
    gl.bindBuffer(gl.COPY_READ_BUFFER, null);
    gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
    return buf;
  };
  const bufs: WebGLBuffer[] = [];
  for (let i = 0; i < WMUL; i++) bufs.push(make(i));
  bufs.push(make(WMUL, true));
  if (more?.full === "later") {
    const fullBuf = gl.createBuffer()!;
    list.push({ del: () => gl.deleteBuffer(fullBuf) });
    gl.bindBuffer(gl.ARRAY_BUFFER, fullBuf);
    gl.bufferData(gl.ARRAY_BUFFER, Math.max(1, n) * 8, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    bufs.push(fullBuf);
  } else bufs.push(make(FULL, !fullCopies));
  return { ...vaoOf(rnd, bufs, list), count: n, wmulPlain: !more?.wmul, wmulHeld: null };
}

/** per buffer of a stroke set: its values for segments (start, count) of `s` and its bytes a segment, the attributes
 * in `STROKE_ATTRIBS` order, then `a_wmul` (WMUL) and `a_full` (FULL); `held`: the demand widths in place of the
 * plain ones, when the set holds some */
function valuesFor(s: Strokes, more?: { wmul?: Float32Array | null; full?: Float32Array | "later" }, held?: Float32Array | null): [(start: number, count: number) => ArrayBufferView, number][] {
  const sub = <T extends Float32Array | Uint32Array | Uint8Array | Int16Array>(a: T, per: number) => (start: number, count: number) => a.subarray(start * per, (start + count) * per);
  const speed = s.speed, lane = s.lane, band = s.band;
  const speedOf = speed ? (start: number, count: number) => shownSpeed(speed.subarray(start, start + count), s.trainSpeed?.length === speed.length ? s.trainSpeed.subarray(start, start + count) : undefined) : (_: number, count: number) => new Float32Array(count).fill(160);
  const given = more?.full instanceof Float32Array ? more.full : null, wm = more?.wmul ?? held;
  return [
    [sub(s.seg, 4), 16], [sub(s.colour, 1), 4], [sub(s.edge, 1), 4], [sub(s.level, 1), 4], [sub(s.flags, 1), 4], [speedOf, 4],
    [lane ? sub(lane, 2) : (_, count) => new Uint8Array(count * 2).fill(LANE_ONE), 2],
    [band ? sub(band, BAND_STRIDE) : (_, count) => new Int16Array(count * BAND_STRIDE), BAND_STRIDE * 2],
    [wm ? sub(wm, 3) : (_, count) => plainWmul(count), 12],
    [given ? sub(given, 2) : (start, count) => fullFrom(s, start, count), 8],
  ];
}

/** `a_full` (geometry only) of segments `start` to `start + count`, its run's distances from where the run begins
 * (before `start` where a slot block begins inside one), as a whole set's */
function fullFrom(s: Strokes, start: number, count: number): Float32Array {
  const g = s.seg;
  let r = start;
  while (r > 0 && s.colour[r] === s.colour[r - 1] && s.edge[r] === s.edge[r - 1] && g[r * 4] === g[r * 4 - 2] && g[r * 4 + 1] === g[r * 4 - 1]) r--;
  const out = fullAttr(s, start - r + count, undefined, r);
  return r === start ? out : out.subarray((start - r) * 2, (start - r + count) * 2);
}

/** a stroke set's VAO over its ten buffers (`STROKE_ATTRIBS`, then `a_wmul`, `a_full`) */
function vaoOf(rnd: NetworkRenderer, bufs: WebGLBuffer[], list: { del: () => void }[]): Omit<StrokeVao, "count"> {
  const gl = rnd.gl, p = rnd.strokeProg;
  const vao = gl.createVertexArray()!;
  list.push({ del: () => gl.deleteVertexArray(vao) });
  gl.bindVertexArray(vao);
  attrib(rnd, p, "a_seg", bufs[0], 4, gl.FLOAT, 1);
  attrib(rnd, p, "a_colour", bufs[1], 1, gl.UNSIGNED_INT, 1, true);
  attrib(rnd, p, "a_edge", bufs[2], 1, gl.UNSIGNED_INT, 1, true);
  attrib(rnd, p, "a_level", bufs[3], 1, gl.FLOAT, 1);
  attrib(rnd, p, "a_flags", bufs[4], 1, gl.FLOAT, 1);
  attrib(rnd, p, "a_speed", bufs[5], 1, gl.FLOAT, 1);
  attrib(rnd, p, "a_wmul", bufs[WMUL], 3, gl.FLOAT, 1);
  attrib(rnd, p, "a_full", bufs[FULL], 2, gl.FLOAT, 1);
  const loc = gl.getAttribLocation(p, "a_lane");
  if (loc >= 0) {
    gl.bindBuffer(gl.ARRAY_BUFFER, bufs[6]);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.vertexAttribDivisor(loc, 1);
  }
  bindBands(gl, bufs[7], name => rnd.strokeLoc[name]);
  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
  return { vao, wmulBuf: bufs[WMUL], fullBuf: bufs[FULL], attribs: bufs.slice(0, WMUL).map((buf, i) => ({ buf, bytes: BYTES[i] })), res: list };
}

/** per buffer: the typed array its values are and how many a segment */
const KINDS: [new (n: number) => Float32Array | Uint32Array | Uint8Array | Int16Array, number][] = [[Float32Array, 4], [Uint32Array, 1], [Uint32Array, 1], [Float32Array, 1], [Float32Array, 1], [Float32Array, 1], [Uint8Array, 2], [Int16Array, BAND_STRIDE], [Float32Array, 3], [Float32Array, 2]];
const BYTES = [16, 4, 4, 4, 4, 4, 2, BAND_STRIDE * 2, 12, 8];
/** the `a_flags` buffer */
const FLAGS = 4;
const bufOf = (v: StrokeVao, i: number) => (i < WMUL ? v.attribs![i].buf : i === WMUL ? v.wmulBuf : v.fullBuf);

/** T-4262 stage 2: a network's stroke set in slots (strokeSlots.ts): an edit's segments written into the last set's
 * buffers where `planPatch` puts them, the slots they free marked as holes; laid out afresh in new buffers when
 * there is no last set or it has too little room. */
function slotted(rnd: NetworkRenderer, s: Strokes, list: { del: () => void }[], from: { old: StrokeVao; runs: Int32Array } | null, more: { full?: Float32Array | "later"; fullKept?: boolean; room?: boolean | number }): StrokeVao {
  const gl = rnd.gl, n = s.count, share = typeof more.room === "number" ? more.room : slotShare.room;
  const old = from?.old.layout && from.old.attribs?.length === STROKE_ATTRIBS.length ? from.old : null;
  const plan = old ? planPatch(old.layout!, from!.runs, n) : null;
  const given = more.full instanceof Float32Array ? more.full : null;
  // the demand widths the runs kept had, the new segments' plain, until `setLayers` (`wmulHeld`)
  let held: Float32Array | null = null;
  if (old && !old.wmulPlain && old.wmulHeld) {
    const was = old.wmulHeld, r = from!.runs;
    held = new Float32Array(n * 3);
    for (let k = 0; k < r.length; k += 3) held.set(r[k + 2] >= 0 ? was.subarray(r[k + 2] * 3, (r[k + 2] + r[k + 1]) * 3) : plainWmul(r[k + 1]), r[k] * 3);
  }
  const valuesOf = valuesFor(s, more, held);
  if (!plan) {
    // laid out afresh: in the last set's buffers while they have room for it, else in new ones with room
    const reuse = old && old.layout!.cap >= n + Math.floor((n * share) / 2) ? old : null;
    const layout = wholeLayout(n, reuse ? reuse.layout!.cap : n + Math.max(Math.floor(n * share), slotShare.min)), items = wholeItems(layout);
    const bufs: WebGLBuffer[] = [];
    for (let i = 0; i <= FULL; i++) {
      const buf = reuse ? bufOf(reuse, i) : gl.createBuffer()!;
      gl.bindBuffer(gl.COPY_WRITE_BUFFER, buf);
      if (reuse) gl.bufferSubData(gl.COPY_WRITE_BUFFER, 0, staged(i, valuesOf[i][0], 0, layout.cap, items));
      else {
        list.push({ del: () => gl.deleteBuffer(buf) });
        gl.bufferData(gl.COPY_WRITE_BUFFER, staged(i, valuesOf[i][0], 0, layout.cap, items), gl.STATIC_DRAW);
      }
      bufs.push(buf);
    }
    gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
    rnd.slotLayouts++;
    rnd.laidOutAt = performance.now();
    if (reuse) return Object.assign(reuse, { count: n, drawn: layout.end, layout, wmulPlain: !held, wmulHeld: held });
    return { ...vaoOf(rnd, bufs, list), count: n, drawn: layout.end, layout, wmulPlain: !held, wmulHeld: held };
  }
  const v = old!;
  for (let i = 0; i <= FULL; i++) {
    gl.bindBuffer(gl.COPY_WRITE_BUFFER, bufOf(v, i));
    for (let k = 0, q = 0; k + 1 < plan.spans.length; k += 2) {
      const g0 = plan.spans[k], g1 = plan.spans[k + 1], q0 = q;
      while (q < plan.items.length && plan.items[q] < g1) q += 3;
      if (g1 > g0) gl.bufferSubData(gl.COPY_WRITE_BUFFER, g0 * BYTES[i], staged(i, valuesOf[i][0], g0, g1, plan.items, q0, q));
    }
    if (i === FLAGS) for (let k = 0; k + 1 < plan.holes.length; k += 2) gl.bufferSubData(gl.COPY_WRITE_BUFFER, plan.holes[k] * 4, new Float32Array(plan.holes[k + 1]).fill(F_HOLE));
  }
  gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
  v.count = n;
  v.layout = plan.layout;
  v.drawn = plan.layout.end;
  v.wmulHeld = held;
  v.wmulPlain = v.wmulPlain || !held;
  if (!v.wmulPlain && !held) {
    writeSegs(rnd, v, v.wmulBuf, plainWmul(n), 3);
    v.wmulPlain = true;
  }
  // (traffic marks made from other inputs than the last set's: all written)
  if (given && !more.fullKept) writeSegs(rnd, v, v.fullBuf, given.subarray(0, n * 2), 2);
  return v;
}

/** buffer `i`'s values for slots `g0` to `g1`: items `q0` to `q1` of `items` (slot, first segment, count) from
 * `get`, every other slot a hole (`F_HOLE` in `a_flags`, the rest 0) */
function staged(i: number, get: (start: number, count: number) => ArrayBufferView, g0: number, g1: number, items: number[], q0 = 0, q1 = items.length): ArrayBufferView {
  const [Ctor, per] = KINDS[i];
  // (one item filling the slots: its values as they are)
  if (q1 - q0 === 3 && items[q0] === g0 && items[q0 + 2] === g1 - g0) return get(items[q0 + 1], items[q0 + 2]);
  const out = new Ctor((g1 - g0) * per);
  if (i === FLAGS) out.fill(F_HOLE);
  for (let q = q0; q < q1; q += 3) out.set(get(items[q + 1], items[q + 2]) as Float32Array, (items[q] - g0) * per);
  return out;
}

/** T-4262: per-segment values (`per` floats a segment, in segment order) written whole into buffer `buf` of set `v`,
 * through its slots when it has them (holes between written with whatever: only `a_flags` marks them) */
export function writeSegs(rnd: NetworkRenderer, v: StrokeVao, buf: WebGLBuffer, data: Float32Array, per: number) {
  const gl = rnd.gl, L = v.layout;
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  if (!L) gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
  else if (L.end) {
    const out = new Float32Array(L.end * per);
    forPieces(L, 0, L.count, (g, x, c) => out.set(data.subarray(x * per, (x + c) * per), g * per));
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, out);
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
}

/** T-4262: segments `a` to `a + c` of per-segment values `data` written into buffer `buf` of set `v` (bound to ARRAY_BUFFER by the caller) */
export function writeSegRange(rnd: NetworkRenderer, v: StrokeVao, data: Float32Array, per: number, a: number, c: number) {
  const gl = rnd.gl, L = v.layout;
  if (!L) gl.bufferSubData(gl.ARRAY_BUFFER, a * per * 4, data.subarray(a * per, (a + c) * per));
  else forPieces(L, a, c, (g, x, m) => gl.bufferSubData(gl.ARRAY_BUFFER, g * per * 4, data.subarray(x * per, (x + m) * per)));
}

/** `?patch=check`: buffer `buf` of set `v` read back, `bytes` a segment, in segment order (through its slots) */
function readSegs(rnd: NetworkRenderer, v: StrokeVao, buf: WebGLBuffer, bytes: number): Uint8Array {
  const gl = rnd.gl, L = v.layout, out = new Uint8Array(v.count * bytes);
  gl.bindBuffer(gl.COPY_READ_BUFFER, buf);
  if (!L) gl.getBufferSubData(gl.COPY_READ_BUFFER, 0, out);
  else if (L.end) {
    const all = new Uint8Array(L.end * bytes);
    gl.getBufferSubData(gl.COPY_READ_BUFFER, 0, all);
    forPieces(L, 0, L.count, (g, x, c) => out.set(all.subarray(g * bytes, (g + c) * bytes), x * bytes));
  }
  gl.bindBuffer(gl.COPY_READ_BUFFER, null);
  return out;
}

/** two sets of culling boxes alike, bit for bit */
function sameBoxes(a: ChunkBoxes, b: ChunkBoxes): boolean {
  if (a.length !== b.length) return false;
  for (let l = 0; l < a.length; l++) {
    const x = new Uint32Array(a[l].buffer, a[l].byteOffset, a[l].length), y = new Uint32Array(b[l].buffer, b[l].byteOffset, b[l].length);
    if (x.length !== y.length) return false;
    for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  }
  return true;
}

/** a stroke set's buffers after its attributes: `a_wmul`'s and `a_full`'s (`StrokeVao.caps`) */
const WMUL = STROKE_ATTRIBS.length, FULL = WMUL + 1;
/** each buffer of a set of no segments */
const EMPTY: (() => ArrayBufferView)[] = [() => new Float32Array(4), () => new Uint32Array(1), () => new Uint32Array(1), () => new Float32Array(1), () => new Float32Array(1), () => new Float32Array(1).fill(160), () => new Uint8Array(2).fill(LANE_ONE), () => new Int16Array(BAND_STRIDE), () => plainWmul(1), () => new Float32Array(2)];

/** T-4262: whether a patch's runs make every segment of the old set (`was` of them) again, where it was; a set cut
 * short at its end keeps the rest where it was, so is not (T-4508: its zoomed-out copies still held what was cut) */
export function unchangedRuns(runs: Int32Array, count: number, was: number): boolean {
  return count === was && (count === 0 ? runs.length === 0 : runs.length === 3 && runs[0] === 0 && runs[1] === count && runs[2] === 0);
}

export function checkStrokes(rnd: NetworkRenderer, name: string, v: StrokeVao | null, s: Strokes) {
  if (!v?.attribs || !s.count) return;
  const gl = rnd.gl, n = s.count;
  const want: ArrayBufferView[] = [s.seg, s.colour, s.edge, s.level, s.flags, s.speed ? shownSpeed(s.speed, s.trainSpeed) : new Float32Array(n).fill(160), s.lane ?? new Uint8Array(n * 2).fill(LANE_ONE), s.band ?? new Int16Array(n * BAND_STRIDE)];
  const bad: string[] = [];
  v.attribs.forEach(({ buf, bytes }, i) => {
    const got = readSegs(rnd, v, buf, bytes), w = want[i];
    const x = new Uint8Array(w.buffer, w.byteOffset, w.byteLength);
    if (x.length !== got.length || x.some((b, k) => b !== got[k])) bad.push(STROKE_ATTRIBS[i]);
  });
  // T-4262: every slot drawn that holds no segment marked as a hole
  const L = v.layout;
  if (L && L.end) {
    const flags = new Float32Array(L.end), held = new Uint8Array(L.end);
    gl.bindBuffer(gl.COPY_READ_BUFFER, v.attribs[FLAGS].buf);
    gl.getBufferSubData(gl.COPY_READ_BUFFER, 0, flags);
    gl.bindBuffer(gl.COPY_READ_BUFFER, null);
    forPieces(L, 0, L.count, (g, _, c) => held.fill(1, g, g + c));
    let open = 0;
    for (let g = 0; g < L.end; g++) if (!held[g] && flags[g] !== F_HOLE) open++;
    if (open) bad.push(`${open} slots holding no segment not marked as holes`); // i18n-ignore: diagnostics, not shown to players
  }
  if (bad.length) console.error(`T-1028 check: the ${name} strokes patched on the GPU differ from the network's in ${bad.join(", ")}`);
}

/** `?patch=check` (T-2403): a set's `a_full` patched by runs against one worked out whole (the track's), or against
 * `want` (T-4262: the lines', with their `a_wmul` against `wmul`) */
export function checkFull(rnd: NetworkRenderer, v: StrokeVao | null, s: Strokes, want = fullAttr(s, s.count), wmul?: Float32Array) {
  if (!v || !s.count) return;
  const differs = (buf: WebGLBuffer, w: Float32Array) => {
    const per = Math.round(w.length / Math.max(1, s.count)), got = readSegs(rnd, v, buf, per * 4);
    const x = new Uint32Array(w.buffer, w.byteOffset, s.count * per), y = new Uint32Array(got.buffer);
    return x.some((b, k) => b !== y[k]);
  };
  if (differs(v.fullBuf, want.subarray(0, s.count * 2))) console.error(`T-2403 check: the ${wmul ? "lines'" : "track's"} a_full patched by runs differs from a whole one`); // i18n-ignore: diagnostics, not shown to players
  if (wmul && differs(v.wmulBuf, wmul.subarray(0, s.count * 3))) console.error("T-4262 check: the lines' a_wmul after a network differs from the plain widths");
}

/** `?patch=check` (T-4262): each network texture kept from one network to the next read back and compared with the
 * array last put in it (0 past its end). Needs float colour buffers to read the float ones. */
export function checkTextures(rnd: NetworkRenderer): number {
  const gl = rnd.gl;
  const floats = !!gl.getExtension("EXT_color_buffer_float");
  const fb = gl.createFramebuffer(), prev = gl.getParameter(gl.READ_FRAMEBUFFER_BINDING);
  const bad: string[] = [];
  let read = 0;
  for (const [name, k] of Object.entries(rnd.keptTex)) {
    if (!k) continue;
    if (k.kind !== "rgba8" && !floats) { bad.push(`${name} (no float colour buffers to read it)`); continue; } // i18n-ignore: diagnostics, not shown to players
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, k.tex, 0);
    if (gl.checkFramebufferStatus(gl.READ_FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) { bad.push(`${name} (not readable)`); continue; } // i18n-ignore: diagnostics, not shown to players
    read++;
    const comps = compsOf(k.kind), data = k.data as Float32Array, len = data.length;
    const rows = Math.min(k.rows, Math.ceil(Math.max(1, Math.ceil(len / comps)) / k.width) + 1);
    const byte = k.kind === "rgba8";
    const got = byte ? new Uint8Array(k.width * rows * 4) : new Float32Array(k.width * rows * 4);
    gl.readPixels(0, 0, k.width, rows, gl.RGBA, byte ? gl.UNSIGNED_BYTE : gl.FLOAT, got);
    // (floats compared bit for bit)
    const want = new Float32Array(1), w = new Uint32Array(want.buffer), g = byte ? got : new Uint32Array(got.buffer);
    let off = -1;
    for (let t = 0; t < k.width * rows && off < 0; t++) for (let c = 0; c < comps; c++) {
      const i = t * comps + c, v = i < len ? data[i] : 0;
      want[0] = v;
      if ((byte ? v : w[0]) !== g[t * 4 + c]) { off = i; break; }
    }
    if (off >= 0) bad.push(`${name} (from value ${off})`); // i18n-ignore: diagnostics, not shown to players
  }
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, prev);
  gl.deleteFramebuffer(fb);
  if (bad.length) console.error(`T-4262 check: the kept textures differ from what was put in them: ${bad.join(", ")}`);
  return read;
}

/** T-1639: what to draw of network stroke set `s` (made from `src`) this frame: its simplified copy
 * for the zoom band when that has fewer segments, and the instance ranges near the view (null: all).
 * T-7650: a small network, or any with `whole`, only from its own buffers. */
export function pickStrokes(rnd: NetworkRenderer, s: StrokeVao | null, src: Strokes, lines: boolean, whole: boolean, zoom: number, dpr: number, grow: number, lc: LocalCamera, w: number, h: number): PickedStrokes | null {
  if (!s || !s.count) return null;
  if ((rnd.track?.count ?? 0) + (rnd.lines?.count ?? 0) <= rnd.wholeMax) {
    // (left from when it was bigger)
    dropLodOf(rnd, s);
    s.boxesFrom = undefined;
    return { vao: s, ranges: null, from: "whole" };
  }
  let st = rnd.lodOf.get(s);
  // (never drawn from again: only the culling boxes stay, and with no significance an edit carries nothing, `carryLod`)
  if (st && rnd.strokeCheck.wholeOnly && (st.working || st.sig || st.trackFullWorking || st.trackFull || rnd.gathers.has(s))) {
    const { boxes } = st;
    dropLodOf(rnd, s);
    rnd.lodOf.set(s, (st = { boxes, speed: undefined, sig: null, sigAt: 0, working: false, bands: new Map(), making: null }));
  }
  if (!st) rnd.lodOf.set(s, (st = { boxes: null, speed: undefined, sig: null, sigAt: 0, working: false, bands: new Map(), making: null }));
  if (!st.boxes && !st.boxesWorking) workBoxes(rnd, s, st, src);
  if (!whole && !lines && !st.trackFull && !st.trackFullWorking) workTrackFull(rnd, s, st, src);
  let vao = s, boxes = st.boxes, used: StrokeBand | null = null;
  const bz = Math.ceil(zoom + Math.log2(dpr) - 1e-6);
  const copies = !lines || !rnd.place || rnd.placeScale <= PLACE_COPY_SCALE;
  if (!whole && grow === 0 && bz < LOD_TOP_ZOOM && copies && (st.sig && st.sigAt >= src.count || workLod(rnd, s, st, src))) {
    // the full set is drawn until the band is made (T-2403)
    const band = st.bands.get(bz) ?? workBand(rnd, s, st, src, bz, lines);
    if (band && band.vao.count < s.count) {
      st.drawn = bz;
      st.drawnAt = rnd.strokeRedraws;
      if (lines && band.v !== rnd.perSegV && band.refreshV !== rnd.perSegV) workBandRefresh(rnd, s, st, band);
      vao = band.vao;
      boxes = band.boxes;
      used = band;
    }
  }
  const from = used ? "copy" : "whole";
  if (zoom < CULL_ZOOM || !boxes) return { vao, ranges: null, from };
  const cull = (margin: number) => visibleRanges(boxes, vao.count, viewPlanes(lc, w, h, margin), cullLevel(zoom));
  const near = CULL_MARGIN_PX + (lines ? rnd.placeReach * rnd.bandPx : 0);
  const ranges = cull(near);
  if (!ranges) return { vao, ranges: null, from };
  const total = rangeTotal(ranges);
  if (!total) return { vao, ranges, from };
  const full = lines ? (used ? used.fu : rnd.linesFull) : (used ? used.fu : st.trackFull ?? null);
  // (the full set's segments as the slots they are in, T-4262; the gathered instances are read from the arrays)
  if (whole || total > GATHER_MAX || (!lines && !full)) return { vao, ranges: mergeRanges(vao.layout ? slotRanges(vao.layout, ranges) : ranges, RANGE_GAP), from };
  let g = rnd.gathers.get(s);
  if (!g) rnd.gathers.set(s, (g = new StrokeGather(rnd.gl, (name) => rnd.strokeLoc[name])));
  const b = used?.strokes ?? src;
  const cpu = {
    seg: b.seg, colour: b.colour, edge: b.edge, level: b.level, flags: b.flags, speed: shownOf(rnd, b), lane: b.lane, band: b.band,
    wmul: lines ? (used ? used.wm : rnd.linesWmul) : null, full,
  };
  const { uploads, perSegV } = rnd;
  if (!g.covers(cpu, ranges, uploads, perSegV)) {
    const padded = cull(near + GATHER_PAD_PX) ?? [0, vao.count];
    const n = rangeTotal(padded);
    if (n <= GATHER_MAX) g.fill(cpu, padded, n, uploads, perSegV);
    else g.fill(cpu, ranges, total, uploads, perSegV);
  }
  return { vao: g, ranges: null, from: "gathered" };
}

function rangeTotal(ranges: number[]) {
  let total = 0;
  for (let i = 1; i < ranges.length; i += 2) total += ranges[i];
  return total;
}

const BAND_SLICE = 16384;

/** where a run of `b` starts (`fullAttr`): slices of `a_full` end only there */
function runEnd(b: Strokes, k: number): number {
  const m = b.count;
  while (k < m && k > 0 && b.colour[k] === b.colour[k - 1] && b.edge[k] === b.edge[k - 1] && b.seg[k * 4] === b.seg[k * 4 - 2] && b.seg[k * 4 + 1] === b.seg[k * 4 - 1]) k++;
  return Math.min(k, m);
}

/** build the full set's culling boxes in 8 ms slices; drawn unculled meanwhile */
function workBoxes(rnd: NetworkRenderer, s: StrokeVao, st: StrokeLodState, src: Strokes) {
  if (st.boxesWorking || st.boxes) return;
  st.boxesWorking = true;
  const from = s.boxesFrom;
  const job = chunkBoxesLater(src.seg, src.count, from);
  const run = () => {
    if (rnd.lodOf.get(s) !== st) return;
    const t0 = performance.now();
    const done = job.step(t0 + 8);
    rnd.lodMs += performance.now() - t0;
    if (!done) { setTimeout(run, 0); return; }
    st.boxes = job.boxes;
    st.boxesWorking = false;
    if (from && rnd.checkPatch && !sameBoxes(st.boxes, chunkBoxes(src.seg, src.count))) console.error("T-4262 check: the culling boxes kept from the last set differ from whole ones");
    if (s.boxesFrom === from) s.boxesFrom = undefined;
  };
  setTimeout(run, 0);
}

/** build a track set's `a_full` in 8 ms slices for `StrokeGather`; drawn by ranges meanwhile */
function workTrackFull(rnd: NetworkRenderer, s: StrokeVao, st: StrokeLodState, src: Strokes) {
  if (st.trackFullWorking || st.trackFull) return;
  st.trackFullWorking = true;
  const n = src.count, out = new Float32Array(Math.max(1, n) * 2);
  let at = 0;
  const run = () => {
    if (rnd.lodOf.get(s) !== st) return;
    const t0 = performance.now();
    while (at < n && performance.now() - t0 < 8) {
      const to = runEnd(src, Math.min(n, at + BAND_SLICE));
      out.set(fullAttr(src, to - at, undefined, at).subarray(0, (to - at) * 2), at * 2);
      at = to;
    }
    rnd.lodMs += performance.now() - t0;
    if (at < n) { setTimeout(run, 0); return; }
    st.trackFull = out;
    st.trackFullWorking = false;
  };
  setTimeout(run, 0);
}

/** a stroke set's speeds as its buffer holds them, kept per set */
export function shownOf(rnd: NetworkRenderer, s: Strokes): Float32Array {
  let v = rnd.speedShown.get(s);
  if (!v) rnd.speedShown.set(s, (v = s.speed ? shownSpeed(s.speed, s.trainSpeed?.length === s.speed.length ? s.trainSpeed : undefined) : new Float32Array(s.count).fill(160)));
  return v;
}

/** A line band's `a_wmul`: a merged segment's width and shift at its start are its first segment's,
 * at its end its last's; null for plain widths. */
export function bandWmul(rnd: NetworkRenderer, f: Uint32Array): Float32Array | null {
  const wm = rnd.linesWmul;
  if (!wm) return null;
  const out = new Float32Array(f.length * 3);
  bandWmulRange(wm, f, 0, f.length, out);
  return out;
}

function bandWmulRange(wm: Float32Array, f: Uint32Array, from: number, to: number, out: Float32Array) {
  const m = f.length, all = wm.length / 3;
  for (let k = from; k < Math.min(to, m); k++) {
    const i = f[k], last = (k + 1 < m ? f[k + 1] : all) - 1;
    out[k * 3] = wm[i * 3];
    out[k * 3 + 1] = wm[i * 3 + 1];
    out[k * 3 + 2] = wm[last * 3 + 2];
  }
}

/** A band's `a_full` for merged segments `from` to `to` into `out`, the traffic marks from `fu`
 * (the full set's) when given; `out` made when absent. */
export function bandFull(_rnd: NetworkRenderer, b: Strokes, f: Uint32Array, from: number, to: number, fu: Float32Array | null, out?: Float32Array): Float32Array {
  const part = fullAttr(b, to - from, fu ? (k) => fu[f[k] * 2] : undefined, from);
  if (!out) {
    if (from === 0 && to === f.length) return part;
    out = new Float32Array(Math.max(1, f.length) * 2);
  }
  out.set(part.subarray(0, (to - from) * 2), from * 2);
  return out;
}

/** refresh a lines band's `a_wmul` and `a_full` in 8 ms slices when `perSegV` moves; the old arrays are drawn meanwhile */
function workBandRefresh(rnd: NetworkRenderer, s: StrokeVao, st: StrokeLodState, band: StrokeBand) {
  const targetV = rnd.perSegV, wmSrc = rnd.linesWmul, fuSrc = rnd.linesFull;
  band.refreshV = targetV;
  const b = band.strokes, f = band.first, m = f.length;
  const wm = wmSrc ? new Float32Array(m * 3) : null;
  const fu = new Float32Array(Math.max(1, m) * 2);
  let phase = wm ? 0 : 1, at = 0;
  const step = (): boolean => {
    if (phase === 0) {
      const to = Math.min(m, at + BAND_SLICE);
      bandWmulRange(wmSrc!, f, at, to, wm!);
      at = to;
      if (at >= m) phase = 1, at = 0;
    } else if (phase === 1) {
      const to = runEnd(b, Math.min(m, at + BAND_SLICE));
      bandFull(rnd, b, f, at, to, fuSrc, fu);
      at = to;
      if (at >= m) phase = 2;
    } else if (phase === 2) {
      writeSegs(rnd, band.vao, band.vao.wmulBuf, wm ?? plainWmul(m), 3);
      phase = 3;
    } else {
      writeSegs(rnd, band.vao, band.vao.fullBuf, fu, 2);
      band.wm = wm;
      band.fu = fu;
      band.v = targetV;
      band.refreshV = undefined;
      rnd.onDirty?.();
      return true;
    }
    return false;
  };
  const run = () => {
    if (rnd.lodOf.get(s) !== st || band.refreshV !== targetV) return;
    // bail without stamping `band.v` if `perSegV` moved again while this ran
    if (rnd.perSegV !== targetV) {
      band.refreshV = undefined;
      return;
    }
    const t0 = performance.now();
    let done = false;
    while (!done && performance.now() - t0 < 8) done = step();
    rnd.lodMs += performance.now() - t0;
    if (!done) setTimeout(run, 0);
  };
  setTimeout(run, 0);
}

/** upload a new band's buffers in slices until `deadline`; returns the finished VAO or null while more slices remain */
function strokesLater(rnd: NetworkRenderer, s: Strokes, list: { del: () => void }[], more: { wmul?: Float32Array | null; full: Float32Array; room: number }): (deadline: number) => StrokeVao | null {
  const gl = rnd.gl, n = s.count, valuesOf = valuesFor(s, more);
  const bufs: WebGLBuffer[] = [];
  let bufIdx = 0;
  const layout = wholeLayout(n, n + Math.max(Math.floor(n * more.room), slotShare.min));
  const items = wholeItems(layout);
  let g0 = 0, q0 = 0;
  return (deadline: number) => {
    while (bufIdx <= FULL) {
      if (bufIdx >= bufs.length) {
        const buf = gl.createBuffer()!;
        list.push({ del: () => gl.deleteBuffer(buf) });
        gl.bindBuffer(gl.COPY_WRITE_BUFFER, buf);
        gl.bufferData(gl.COPY_WRITE_BUFFER, Math.max(1, layout.cap) * BYTES[bufIdx], gl.STATIC_DRAW);
        bufs.push(buf);
        g0 = 0;
        q0 = 0;
      } else gl.bindBuffer(gl.COPY_WRITE_BUFFER, bufs[bufIdx]);
      const get = valuesOf[bufIdx][0];
      while (g0 < layout.cap) {
        let q = q0;
        const limit = g0 + BAND_SLICE;
        while (q < items.length && items[q] < limit) q += 3;
        const g1 = q < items.length ? items[q] : layout.cap;
        gl.bufferSubData(gl.COPY_WRITE_BUFFER, g0 * BYTES[bufIdx], staged(bufIdx, get, g0, g1, items, q0, q));
        g0 = g1;
        q0 = q;
        if (g0 < layout.cap && performance.now() > deadline) {
          gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
          return null;
        }
      }
      bufIdx++;
      if (bufIdx <= FULL && performance.now() > deadline) {
        gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
        return null;
      }
    }
    gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
    rnd.slotLayouts++;
    return { ...vaoOf(rnd, bufs, list), count: n, drawn: layout.end, layout, wmulPlain: !more.wmul, wmulHeld: null };
  };
}

/** T-2403: a zoom band's simplified copy made in 8 ms slices between frames after the significance
 * (`workLod`), one band at a time a set; null until it is made. `fullAttr` starts a run at each
 * slice, so the slices of `a_full` end only where a run of the band starts. */
export function workBand(rnd: NetworkRenderer, s: StrokeVao, st: StrokeLodState, src: Strokes, bz: number, lines: boolean): StrokeBand | null {
  if (st.making !== null) return null;
  st.making = bz;
  const t0 = performance.now();
  const job = simplifiedLater(src, st.sig!, LOD_TOL_PX / pxPerUnitAt(bz), st.speed ?? null);
  const m = job.strokes.count, b = job.strokes, f = job.first;
  const res: { del: () => void }[] = [];
  let phase = 0, at = 0, boxesJob: ReturnType<typeof chunkBoxesLater> | null = null, boxes: ChunkBoxes | null = null;
  let v = -1, wmSrc: Float32Array | null = null, wm: Float32Array | null = null, fuSrc: Float32Array | null = null, full: Float32Array | null = null;
  let upload: ((deadline: number) => StrokeVao | null) | null = null;
  const step = (deadline: number): boolean => {
    if (phase === 0) {
      job.fill(at, at + BAND_SLICE);
      at += BAND_SLICE;
      if (at >= m) { phase = 1; at = 0; boxesJob = chunkBoxesLater(b.seg, m); }
    } else if (phase === 1) {
      if (boxesJob!.step(deadline)) {
        boxes = boxesJob!.boxes;
        if (lines) { v = rnd.perSegV; wmSrc = rnd.linesWmul; wm = wmSrc ? new Float32Array(m * 3) : null; fuSrc = rnd.linesFull; }
        full = new Float32Array(Math.max(1, m) * 2);
        phase = wm ? 2 : 3;
        at = 0;
      }
    } else if (phase === 2) {
      const to = Math.min(m, at + BAND_SLICE);
      bandWmulRange(wmSrc!, f, at, to, wm!);
      at = to;
      if (at >= m) phase = 3, at = 0;
    } else if (phase === 3) {
      const to = runEnd(b, Math.min(m, at + BAND_SLICE));
      bandFull(rnd, b, f, at, to, lines ? fuSrc : null, full!);
      at = to;
      if (at >= m) { phase = 4; upload = strokesLater(rnd, b, res, { wmul: wm, full: full!, room: BAND_ROOM }); }
    } else {
      const vao = upload!(deadline);
      if (vao) {
        st.bands.set(bz, { vao, strokes: b, first: f, boxes: boxes!, v, res, wm: lines ? wm : null, fu: full });
        st.making = null;
        return true;
      }
    }
    return false;
  };
  const run = () => {
    if (rnd.lodOf.get(s) !== st) {
      for (const r of res) r.del();
      res.length = 0;
      return;
    }
    const t1 = performance.now(), deadline = t1 + 8;
    let done = false;
    while (!done && performance.now() < deadline) done = step(deadline);
    rnd.lodMs += performance.now() - t1;
    if (!done) setTimeout(run, 0);
  };
  rnd.lodMs += performance.now() - t0;
  setTimeout(run, 0);
  return null;
}

/** T-1639: the runs' significance worked out in 8 ms slices between frames, so an edit's first
 * draw (the full set, as before) is not held up by it (~80 ms a set on the all-Japan save); false
 * until it is done. */
export function workLod(rnd: NetworkRenderer, s: StrokeVao, st: StrokeLodState, src: Strokes): false {
  if (st.working) return false;
  st.working = true;
  const step = () => {
    if (rnd.lodOf.get(s) !== st) return;
    const t0 = performance.now();
    if (st.speed === undefined) st.speed = src.speed ? shownSpeed(src.speed, src.trainSpeed) : null;
    st.sig ??= new Float32Array(src.count);
    st.sigAt = significance(src, st.speed, st.sig, st.sigAt, t0 + 8);
    rnd.lodMs += performance.now() - t0;
    // the picture drawn meanwhile is the same, so nothing is redrawn when done: the next
    // stroke redraw takes the copy
    if (st.sigAt < src.count) setTimeout(step, 0);
    else st.working = false;
  };
  setTimeout(step, 0);
  return false;
}

/** Point stroke set `v`'s attributes (its VAO bound) at instance `start`: WebGL2 draws have no
 * first instance. */
export function bindAt(rnd: NetworkRenderer, v: StrokeVao, start: number) {
  const gl = rnd.gl, a = v.attribs!;
  const set = (name: string, buf: WebGLBuffer, size: number, type: number, bytes: number, int = false, norm = false) => {
    const loc = rnd.strokeLoc[name];
    if (loc < 0) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    if (int) gl.vertexAttribIPointer(loc, size, type, 0, start * bytes);
    else gl.vertexAttribPointer(loc, size, type, norm, 0, start * bytes);
  };
  set("a_seg", a[0].buf, 4, gl.FLOAT, 16);
  set("a_colour", a[1].buf, 1, gl.UNSIGNED_INT, 4, true);
  set("a_edge", a[2].buf, 1, gl.UNSIGNED_INT, 4, true);
  set("a_level", a[3].buf, 1, gl.FLOAT, 4);
  set("a_flags", a[4].buf, 1, gl.FLOAT, 4);
  set("a_speed", a[5].buf, 1, gl.FLOAT, 4);
  set("a_lane", a[6].buf, 2, gl.UNSIGNED_BYTE, 2, false, true);
  bindBands(gl, a[7].buf, name => rnd.strokeLoc[name], start);
  set("a_wmul", v.wmulBuf, 3, gl.FLOAT, 12);
  set("a_full", v.fullBuf, 2, gl.FLOAT, 8);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
}

/** T-4262: the culling boxes stroke set `now`, made from `old` by a patch's `runs` (none: uploaded whole), may keep
 * (`StrokeVao.boxesFrom`): `old`'s own (`boxes`, its LOD state's), else what `old` was itself still to keep, up to
 * the first segment either edit changed. Set at every network: since a set keeps its object through an edit (stage 2),
 * one left over from an earlier edit would give the chunks this edit changed an older network's boxes (T-4508). */
export function keptBoxes(old: StrokeVao, boxes: ChunkBoxes | null | undefined, runs: Int32Array | null | undefined): StrokeVao["boxesFrom"] {
  const upTo = runs && runs.length >= 3 && runs[0] === 0 && runs[2] === 0 ? runs[1] : 0;
  if (!upTo) return undefined;
  if (boxes) return { boxes, upTo };
  const was = old.boxesFrom;
  return was ? { boxes: was.boxes, upTo: Math.min(was.upTo, upTo) } : undefined;
}

/** T-4262: stroke set `v`'s simplified copies, culling boxes and gathered instances dropped */
export function dropLodOf(rnd: NetworkRenderer, v: StrokeVao) {
  const st = rnd.lodOf.get(v);
  if (st) for (const b of st.bands.values()) for (const r of b.res) r.del();
  rnd.lodOf.delete(v);
  rnd.gathers.get(v)?.dispose();
  rnd.gathers.delete(v);
}

/**
 * T-4274: an edit's set `now`'s significance and simplified copies carried from `old`'s (the set before it, its
 * significance complete) through the patch's `runs`, so only the runs the edit made are worked out and written
 * (`patchSignificance`, `patchSimplified`); the copies' culling boxes kept up to their first change. The copies
 * carried, or null, with nothing carried, when there is nothing to carry or the edit made more than a quarter of the
 * set (and `CARRY_MIN` segments): that is worked out whole between frames, as a new set's.
 * Called once the network's traffic marks and widths are set (`linesFull`, `linesWmul`).
 */
export function carryLod(rnd: NetworkRenderer, old: StrokeVao, now: StrokeVao, src: Strokes, runs: Int32Array, lines: boolean): StrokeBand[] | null {
  const st = rnd.lodOf.get(old);
  if (!st?.sig || st.working || st.sigAt < st.sig.length || st.making !== null) return null;
  let made = 0;
  for (let k = 0; k < runs.length; k += 3) if (runs[k + 2] < 0) made += runs[k + 1];
  if (made > Math.max(src.count / 4, CARRY_MIN)) return null;
  const t0 = performance.now();
  const speed = src.speed ? shownSpeed(src.speed, src.trainSpeed?.length === src.speed.length ? src.trainSpeed : undefined) : null;
  if (!speed !== !st.speed) return null;
  const { sig, copied, worked } = patchSignificance(src, speed, runs, st.sig);
  const next: StrokeLodState = { boxes: null, speed, sig, sigAt: src.count, working: false, bands: new Map(), making: null, drawn: st.drawn, drawnAt: st.drawnAt };
  // (only the copy the view shows now: the others are made again from the significance when drawn, as before)
  const shown = st.drawnAt === rnd.strokeRedraws ? st.drawn : undefined;
  const carried: StrokeBand[] = [];
  let wrote = 0;
  for (const [bz, band] of st.bands) {
    const p = band.vao.layout && bz === shown ? patchSimplified(src, sig, LOD_TOL_PX / pxPerUnitAt(bz), speed, band, copied) : null;
    if (!p) { for (const r of band.res) r.del(); continue; }
    const b = p.strokes, f = p.first, m = b.count, runsB = madeAgain(b, p.runs);
    const wm = lines ? bandWmul(rnd, f) : null, fu = bandFull(rnd, b, f, 0, m, lines ? rnd.linesFull : null);
    const list: { del: () => void }[] = [];
    const vao = strokes(rnd, b, list, { old: band.vao, runs: runsB }, { wmul: wm, full: fu, fullKept: true, room: BAND_ROOM });
    let res = band.res;
    if (vao !== band.vao) { for (const r of band.res) r.del(); res = list; }
    let upTo = m;
    for (let k = 0; k < runsB.length; k += 3) if (runsB[k + 2] !== runsB[k]) { upTo = runsB[k]; break; }
    for (let k = 0; k < runsB.length; k += 3) if (runsB[k + 2] < 0) wrote += runsB[k + 1];
    // (v -2: its widths and marks were current, so this network's are once the marks are kept and the widths plain)
    const nb: StrokeBand = { vao, strokes: b, first: f, boxes: chunkBoxes(b.seg, m, { boxes: band.boxes, upTo }), v: lines && band.v === rnd.perSegV ? -2 : -1, res, wm: lines ? wm : null, fu };
    next.bands.set(bz, nb);
    carried.push(nb);
  }
  rnd.lodOf.delete(old);
  rnd.gathers.get(old)?.dispose();
  rnd.gathers.delete(old);
  rnd.lodOf.set(now, next);
  rnd.lodMs += performance.now() - t0;
  rnd.lodCarried = { worked, of: src.count, wrote, bands: carried.length, ms: performance.now() - t0 };
  if (rnd.checkPatch) {
    const whole = new Float32Array(src.count);
    significance(src, speed, whole);
    if (!sameBytes(whole, sig)) console.error("T-4274 check: the significance carried through the edit differs from a whole one");
    for (const [bz, nb] of next.bands) {
      const w = simplified(src, whole, LOD_TOL_PX / pxPerUnitAt(bz), speed);
      const keys = ["seg", "colour", "edge", "level", "flags", "speed", "stretch", "lane", "band"] as const;
      const off = keys.filter((k) => !sameBytes(w.strokes[k] as ArrayBufferView | undefined, nb.strokes[k] as ArrayBufferView | undefined));
      if (!sameBytes(w.first, nb.first)) off.push("first" as never);
      if (off.length) console.error(`T-4274 check: the simplified copy for zoom ${bz} carried through the edit differs from a whole one in ${off.join(", ")}`);
      checkStrokes(rnd, `zoom ${bz} copy`, nb.vao, nb.strokes); // i18n-ignore: diagnostics, not shown to players
      // (a lines copy's widths and marks are checked once the network's are set, `setNetwork`: kept from before, they are
      // its network's only once current, else written whole before it is drawn)
      if (!lines) checkFull(rnd, nb.vao, nb.strokes, nb.fu ?? bandFull(rnd, nb.strokes, nb.first, 0, nb.first.length, null));
    }
  }
  return carried;
}

/** segments an edit may make and still have its set's copies carried (`carryLod`) */
const CARRY_MIN = 20000;
/** the room a simplified copy keeps in its slots: a sixteenth (a quarter on her Asia save was 5.7 MB for two zoom
 * bands), so an edit lays out again a stretch of a few blocks around its merged segments */
const BAND_ROOM = 1 / 16;

/** a carried copy's runs with the start of each kept one that carries on a run of `a_full` from before it (its
 * distances along that run may differ) made again */
function madeAgain(b: Strokes, runs: Int32Array): Int32Array {
  const out: number[] = [], g = b.seg;
  const joined = (i: number) => b.colour[i] === b.colour[i - 1] && b.edge[i] === b.edge[i - 1] && g[i * 4] === g[i * 4 - 2] && g[i * 4 + 1] === g[i * 4 - 1];
  for (let r = 0; r < runs.length; r += 3) {
    let k = runs[r], c = runs[r + 1], a = runs[r + 2];
    if (a >= 0) {
      let t = 0;
      while (t < c && k + t > 0 && joined(k + t)) t++;
      if (t) out.push(k, t, -1), (k += t), (c -= t), (a += t);
    }
    if (c > 0) out.push(k, c, a);
  }
  return Int32Array.from(out);
}

/** Rewrite a dynamic buffer in place (sizes never change between `setNetwork`s). */
export function rewrite(rnd: NetworkRenderer, buf: WebGLBuffer, data: Float32Array) {
  const gl = rnd.gl;
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
}
