// A stroke set's visible instances gathered into one small buffer set (T-1644, notes/T-1644.md). Drawing
// a set by ranges (strokeLod.ts) rebinds its ten attribute buffers for every range, in every pass, and
// zoomed in that is hundreds of ranges a pass. Gathered, a pass is one draw of a few thousand instances.

import { F_BLUEPRINT, LANE_ONE } from "./networkTypes";
import { BAND_ATTRS, BAND_STRIDE } from "./bandConstants";

export function bindBands(gl: WebGL2RenderingContext, buf: WebGLBuffer, loc: (name: string) => number, start?: number) {
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  BAND_ATTRS.forEach(({ name, offset, size }) => {
    const l = loc(name);
    if (l < 0) return;
    if (start === undefined) {
      gl.enableVertexAttribArray(l);
      gl.vertexAttribDivisor(l, 1);
    }
    gl.vertexAttribPointer(l, size, gl.SHORT, true, BAND_STRIDE * 2, ((start ?? 0) * BAND_STRIDE + offset) * 2);
  });
}

/** one stroke set's per-instance values, as its attribute buffers hold them; `wmul` and `full` null: all 1 and all 0 */
export interface StrokeCpu {
  seg: Float32Array;
  colour: Uint32Array;
  edge: Uint32Array;
  level: Float32Array;
  flags: Float32Array;
  speed: Float32Array;
  lane: Uint8Array | undefined;
  /** T-1799: `Strokes.band`, BAND_STRIDE an instance; absent, all 0 */
  band: Int16Array | undefined;
  /** 3 an instance (width, the Traffic view's band shift at its start and end); null: 1, 0, 0 */
  wmul: Float32Array | null;
  /** 2 an instance (the traffic mark, where along its run it starts, T-2184); null: 0, 0 */
  full: Float32Array | null;
}

const MIN_CAP = 4096;

export class StrokeGather implements StrokeCpu {
  readonly vao: WebGLVertexArrayObject;
  /** instances in the buffers now */
  count = 0;
  /** the blueprint strokes among them, in the same order, for the blueprint round; null until one has been in view */
  planned: StrokeGather | null = null;
  readonly wmulBuf: WebGLBuffer;
  readonly fullBuf: WebGLBuffer;
  private bufs: WebGLBuffer[] = [];
  private cap = 0;
  private held?: { cpu: StrokeCpu; ranges: number[]; uploads: number; perSegV: number };
  seg = new Float32Array(0);
  colour = new Uint32Array(0);
  edge = new Uint32Array(0);
  level = new Float32Array(0);
  flags = new Float32Array(0);
  speed = new Float32Array(0);
  lane = new Uint8Array(0);
  wmul = new Float32Array(0);
  full = new Float32Array(0);
  band = new Int16Array(0);

  /** `loc`: the stroke program's attribute location by name (negative: unused) */
  constructor(private gl: WebGL2RenderingContext, private loc: (name: string) => number) {
    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    const attrib = (name: string, size: number, type: number, integer = false, norm = false, stride = 0) => {
      const l = loc(name), b = gl.createBuffer()!;
      this.bufs.push(b);
      if (l < 0) return b;
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.enableVertexAttribArray(l);
      if (integer) gl.vertexAttribIPointer(l, size, type, stride, 0);
      else gl.vertexAttribPointer(l, size, type, norm, stride, 0);
      gl.vertexAttribDivisor(l, 1);
      return b;
    };
    attrib("a_seg", 4, gl.FLOAT);
    attrib("a_colour", 1, gl.UNSIGNED_INT, true);
    attrib("a_edge", 1, gl.UNSIGNED_INT, true);
    attrib("a_level", 1, gl.FLOAT);
    attrib("a_flags", 1, gl.FLOAT);
    attrib("a_speed", 1, gl.FLOAT);
    attrib("a_lane", 2, gl.UNSIGNED_BYTE, false, true);
    this.wmulBuf = attrib("a_wmul", 3, gl.FLOAT);
    this.fullBuf = attrib("a_full", 2, gl.FLOAT);
    const bb = gl.createBuffer()!;
    this.bufs.push(bb);
    bindBands(gl, bb, loc);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  private grow(n: number) {
    const gl = this.gl;
    let cap = Math.max(MIN_CAP, this.cap);
    while (cap < n) cap *= 2;
    this.cap = cap;
    this.seg = new Float32Array(cap * 4);
    this.colour = new Uint32Array(cap);
    this.edge = new Uint32Array(cap);
    this.level = new Float32Array(cap);
    this.flags = new Float32Array(cap);
    this.speed = new Float32Array(cap);
    this.lane = new Uint8Array(cap * 2);
    this.wmul = new Float32Array(cap * 3);
    this.full = new Float32Array(cap * 2);
    this.band = new Int16Array(cap * BAND_STRIDE);
    const bytes = [16, 4, 4, 4, 4, 4, 2, 12, 8, BAND_STRIDE * 2];
    this.bufs.forEach((b, i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, cap * bytes[i], gl.DYNAMIC_DRAW);
    });
  }

  covers(cpu: StrokeCpu, ranges: number[], uploads: number, perSegV: number) {
    const held = this.held;
    if (!held || held.uploads !== uploads || held.perSegV !== perSegV) return false;
    const { cpu: src, ranges: have } = held;
    if (src.seg !== cpu.seg || src.wmul !== cpu.wmul || src.full !== cpu.full || src.speed !== cpu.speed) return false;
    // visibleRanges coalesces adjacent chunks, so each requested run must fit in a single held run.
    let j = 0;
    for (let i = 0; i < ranges.length; i += 2) {
      const start = ranges[i];
      while (j < have.length && have[j] + have[j + 1] <= start) j += 2;
      if (j === have.length || have[j] > start || have[j] + have[j + 1] < start + ranges[i + 1]) return false;
    }
    return true;
  }

  fill(cpu: StrokeCpu, ranges: number[], total: number, uploads: number, perSegV: number) {
    this.put(cpu, ranges, total);
    this.held = { cpu, ranges, uploads, perSegV };
    const runs: number[] = [];
    let planned = 0;
    for (let i = 0; i < total; i++) {
      if (!(this.flags[i] & F_BLUEPRINT)) continue;
      if (runs.length && runs[runs.length - 2] + runs[runs.length - 1] === i) runs[runs.length - 1]++;
      else runs.push(i, 1);
      planned++;
    }
    if (planned) this.planned ??= new StrokeGather(this.gl, this.loc);
    this.planned?.put(this, runs, planned);
  }

  private put(cpu: StrokeCpu, ranges: number[], total: number) {
    const gl = this.gl;
    this.count = total;
    // (WebGL 2 reads an upload length of 0 as the whole array)
    if (!total) return;
    if (total > this.cap) this.grow(total);
    const { seg, colour, edge, level, flags, speed, lane, wmul, full, band } = this;
    let at = 0;
    for (let r = 0; r < ranges.length; r += 2) {
      const start = ranges[r], n = ranges[r + 1];
      copy(seg, at * 4, cpu.seg, start * 4, n * 4);
      copy(colour, at, cpu.colour, start, n);
      copy(edge, at, cpu.edge, start, n);
      copy(level, at, cpu.level, start, n);
      copy(flags, at, cpu.flags, start, n);
      copy(speed, at, cpu.speed, start, n);
      if (cpu.lane) copy(lane, at * 2, cpu.lane, start * 2, n * 2);
      if (cpu.wmul) copy(wmul, at * 3, cpu.wmul, start * 3, n * 3);
      if (cpu.full) copy(full, at * 2, cpu.full, start * 2, n * 2);
      if (cpu.band) copy(band, at * BAND_STRIDE, cpu.band, start * BAND_STRIDE, n * BAND_STRIDE);
      at += n;
    }
    if (!cpu.lane) lane.fill(LANE_ONE, 0, total * 2);
    if (!cpu.wmul) {
      wmul.fill(0, 0, total * 3);
      for (let i = 0; i < total; i++) wmul[i * 3] = 1;
    }
    if (!cpu.full) full.fill(0, 0, total * 2);
    if (!cpu.band) band.fill(0, 0, total * BAND_STRIDE);
    const data: ArrayBufferView[] = [seg, colour, edge, level, flags, speed, lane, wmul, full, band];
    const per = [4, 1, 1, 1, 1, 1, 2, 3, 2, BAND_STRIDE];
    this.bufs.forEach((b, i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, data[i], 0, total * per[i]);
    });
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  dispose() {
    const gl = this.gl;
    this.planned?.dispose();
    this.planned = null;
    gl.deleteVertexArray(this.vao);
    for (const b of this.bufs) gl.deleteBuffer(b);
    this.bufs = [];
    this.held = undefined;
    this.count = 0;
  }
}

type Typed = Float32Array | Uint32Array | Uint8Array | Int16Array;

/** `n` elements from `src` at `from` to `dst` at `at`; short runs by hand, since a subarray costs more than they do */
function copy(dst: Typed, at: number, src: Typed, from: number, n: number) {
  if (n > 48) (dst as Float32Array).set((src as Float32Array).subarray(from, from + n), at);
  else for (let i = 0; i < n; i++) dst[at + i] = src[from + i];
}
