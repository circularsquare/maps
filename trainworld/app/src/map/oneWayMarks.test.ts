// T-6069: Direction view chevron look (headings from toLocal points, two-way, set bit) and peer clearance isolation.
import { HOME_ANCHOR, toLocal } from "./geo";
import { assignPeerClearance, CHEVRON_LOOK, CHEVRON_PEER, CHEVRON_SEP, CHEVRON_STRIDE, chevronLook, OneWayChevrons, sampleOneWayTracks, stopGridFlat, trainChevrons, type OneWayTrack } from "./oneWayMarks";
import { aheadChevrons, joinStrokes } from "./lineAhead";
import { placeAt, placeScale } from "./linePlace";
import type { LocalCamera } from "./gl";
import { lineRampPx } from "./strokeWidth";
import { F_BLUEPRINT, F_OFF, type LineStrokes, type NetworkBuffers } from "./networkTypes";
import { hidden } from "./visibility";
import { placeRows, placeShader } from "./testPlaces";
import { ghostChevrons, StrokeBuilder } from "./trackStrokes";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const emptyStops = stopGridFlat([]);
const [cx, cy] = toLocal(HOME_ANCHOR.lng, HOME_ANCHOR.lat, HOME_ANCHOR);

function trackBetween(lng0: number, lat0: number, lng1: number, lat1: number, way: 1 | 2 | 3, set: boolean, sepM = 1e9): OneWayTrack {
  const [x0, y0] = toLocal(lng0, lat0, HOME_ANCHOR);
  const [x1, y1] = toLocal(lng1, lat1, HOME_ANCHOR);
  return { pts: new Float32Array([x0, y0, 0, x1, y1, 0]), way, set, sepM, bpCode: 0, edgeId: 1, speed: 100 };
}

{
  const { lng, lat } = HOME_ANCHOR;
  const track = trackBetween(lng, lat, lng + 0.02, lat, 2, true);
  const plain: number[] = [];
  sampleOneWayTracks([track], emptyStops, plain);
  for (const against of [[0, 0.5], [0.01, 0.02]]) {
    const marked: number[] = [];
    sampleOneWayTracks([{ ...track, against }], emptyStops, marked);
    let hit = false;
    for (let i = 0; i < plain.length; i += CHEVRON_STRIDE) {
      const f = (plain[i] - track.pts[0]) / (track.pts[3] - track.pts[0]);
      const inside = f >= against[0] && f <= against[1];
      hit ||= inside;
      for (let j = 0; j < CHEVRON_STRIDE; j++) {
        assert(marked[i + j] === plain[i + j] + (inside && j === CHEVRON_LOOK ? 8 : 0), "only the second head changes");
      }
    }
    assert(marked.length === plain.length + (hit ? 0 : CHEVRON_STRIDE), "one extra arrow only when missed");
    if (!hit) {
      assert(marked[plain.length + CHEVRON_LOOK] === (5 | 8 | 16), "Direction only, both heads, track colour");
      const f = (marked[plain.length] - track.pts[0]) / (track.pts[3] - track.pts[0]);
      assert(Math.abs(f - 0.015) < 1e-8, "extra arrow in the middle");
    }
  }
}

// 1. Sampled chevron directions (local x east, local y south) and chevronLook (1 one-way, 3 two-way, +4 set).
{
  const { lng, lat } = HOME_ANCHOR;
  const cases: [string, OneWayTrack, number, (dx: number, dy: number) => boolean][] = [
    ["east auto", trackBetween(lng, lat, lng + 0.004, lat, 1, false), 1, (dx, dy) => dx > 0 && Math.abs(dx) > Math.abs(dy)],
    ["east set", trackBetween(lng, lat, lng + 0.004, lat, 1, true), 1 | 4, (dx, dy) => dx > 0 && Math.abs(dx) > Math.abs(dy)],
    ["west via way=2", trackBetween(lng, lat, lng + 0.004, lat, 2, false), 1, (dx, dy) => dx < 0 && Math.abs(dx) > Math.abs(dy)],
    ["north auto", trackBetween(lng, lat, lng, lat + 0.004, 1, false), 1, (dx, dy) => dy < 0 && Math.abs(dy) > Math.abs(dx)],
    ["north set", trackBetween(lng, lat, lng, lat + 0.004, 1, true), 1 | 4, (dx, dy) => dy < 0 && Math.abs(dy) > Math.abs(dx)],
    ["south auto", trackBetween(lng, lat, lng, lat - 0.004, 1, false), 1, (dx, dy) => dy > 0 && Math.abs(dy) > Math.abs(dx)],
    ["south via way=2", trackBetween(lng, lat, lng, lat + 0.004, 2, true), 1 | 4, (dx, dy) => dy > 0 && Math.abs(dy) > Math.abs(dx)],
    ["two-way auto", trackBetween(lng, lat, lng + 0.004, lat, 3, false), 3, (dx, dy) => dx > 0 && Math.abs(dx) > Math.abs(dy)],
    ["two-way set", trackBetween(lng, lat, lng + 0.004, lat, 3, true), 3 | 4, (dx, dy) => dx > 0 && Math.abs(dx) > Math.abs(dy)],
  ];
  for (const [name, tr, expected, dirOk] of cases) {
    const out: number[] = [];
    sampleOneWayTracks([tr], emptyStops, out);
    assert(out.length >= CHEVRON_STRIDE, `${name}: expected at least 1 chevron`);
    const look = out[CHEVRON_LOOK];
    assert(look === expected, `${name}: expected look ${expected}, got ${look}`);
    assert(dirOk(out[2], out[3]), `${name}: unexpected direction (${out[2]}, ${out[3]})`);
  }
  // Direct unit-vector check confirming local y runs south and chevronLook bit layout.
  const [, ny] = toLocal(lng, lat + 0.01, HOME_ANCHOR);
  assert(ny < cy, `expected north to have smaller local y (${ny} < ${cy})`);
  assert(chevronLook(1, false) === 1 && chevronLook(2, true) === 5 && chevronLook(3, false) === 3 && chevronLook(3, true) === 7, "chevronLook bit layout");
}

// 2. Two-way track chevrons must not change any one-way chevron's peerM.
{
  const makeOneWay = (dy: number): OneWayTrack => ({
    pts: new Float32Array([cx, cy + dy, 0, cx + 600, cy + dy, 0]),
    way: 1, set: false, sepM: 1e9, bpCode: 0, edgeId: 1, speed: 100,
  });
  const oneWayOnly = [makeOneWay(0), makeOneWay(30), makeOneWay(60)];
  const a: number[] = [];
  sampleOneWayTracks(oneWayOnly, emptyStops, a);
  assignPeerClearance(a, 0);

  const twoWayOverlap: OneWayTrack = {
    pts: new Float32Array([cx, cy + 5, 0, cx + 600, cy + 5, 0]),
    way: 3, set: false, sepM: 1e9, bpCode: 0, edgeId: 2, speed: 100,
  };
  const b: number[] = [];
  sampleOneWayTracks([twoWayOverlap, ...oneWayOnly], emptyStops, b);
  assignPeerClearance(b, 0);

  const peerMs = (buf: number[]) => {
    const res: number[] = [];
    for (let o = 0; o < buf.length; o += CHEVRON_STRIDE) if ((buf[o + CHEVRON_LOOK] & 3) !== 3) res.push(buf[o + CHEVRON_PEER]);
    return res;
  };
  const pa = peerMs(a), pb = peerMs(b);
  assert(pa.length === pb.length && pa.every((v, i) => v === pb[i]), `two-way moved one-way peerM: ${pa} vs ${pb}`);
}

// 3. Bundle two-way chevrons must not change a single two-way chevron's peerM.
{
  const singleBoth: OneWayTrack = {
    pts: new Float32Array([cx, cy, 0, cx + 600, cy, 0]),
    way: 3, set: false, sepM: 1e9, bpCode: 0, edgeId: 1, speed: 100,
  };
  const a: number[] = [];
  sampleOneWayTracks([singleBoth], emptyStops, a);
  assignPeerClearance(a, 0);

  const bundleBoth: OneWayTrack = {
    pts: new Float32Array([cx, cy + 2, 0, cx + 600, cy + 2, 0]),
    way: 3, set: false, sepM: 4, bpCode: 0, edgeId: 2, speed: 100,
  };
  const b: number[] = [];
  sampleOneWayTracks([bundleBoth, singleBoth], emptyStops, b);
  assignPeerClearance(b, 0);

  const singlePeerMs = (buf: number[]) => {
    const res: number[] = [];
    for (let o = 0; o < buf.length; o += CHEVRON_STRIDE) if (buf[o + CHEVRON_SEP] >= 1e6) res.push(buf[o + CHEVRON_PEER]);
    return res;
  };
  const pa = singlePeerMs(a), pb = singlePeerMs(b);
  assert(pa.length === pb.length && pa.every((v, i) => v === pb[i]), `bundle two-way moved single two-way peerM: ${pa} vs ${pb}`);
}

// 4. docs/code-map.md "Map, rendering and strokes": a one-way line's arrow sits on its stroke as drawn at the line's
// stored places (linePlace.ts), whichever way the stroke runs. What the arrows upload is caught by a stand-in WebGL and
// put through the shader's own place functions.
{
  const standIn = () => {
    const uniforms = new Map<unknown, number>(), names: string[] = [], attrs = new Map<string, { size: number; stride: number; at: number }>();
    const got: { source: string; data: Float32Array } = { source: "", data: new Float32Array(0) };
    const calls: Record<string, (...a: any[]) => unknown> = {
      isContextLost: () => false,
      shaderSource: (_: unknown, src: string) => (got.source += src),
      getUniformLocation: (_: unknown, name: string) => name,
      uniform1f: (name: unknown, v: number) => uniforms.set(name, v),
      uniform1i: (name: unknown, v: number) => uniforms.set(name, v),
      getAttribLocation: (_: unknown, name: string) => names.push(name) - 1,
      bufferData: (_: unknown, data: Float32Array) => (got.data = data),
      vertexAttribPointer: (loc: number, size: number, _t: unknown, _n: unknown, stride: number, at: number) => attrs.set(names[loc], { size, stride: stride / 4, at: at / 4 }),
    };
    const gl = new Proxy(calls, { get: (t, k: string) => t[k] ?? (() => ({})) }) as unknown as WebGL2RenderingContext;
    const read = (name: string, i: number) => {
      const a = attrs.get(name);
      assert(a, `${name} uploaded`);
      return got.data.subarray(i * a.stride + a.at, i * a.stride + a.at + a.size);
    };
    return { gl, got, read, uniforms };
  };

  {
    const { gl, got, read, uniforms } = standIn(), arrows = new OneWayChevrons();
    arrows.init(gl);
    const saved = hidden.blueprints;
    try {
      for (const off of [true, false]) {
        hidden.blueprints = off;
        for (const length of [1, 500]) {
          const b = new StrokeBuilder();
          const pts = Float32Array.of(0, 0, 0, length, 0, 0);
          b.add(pts, 0, 0, F_BLUEPRINT | F_OFF);
          const track = b.build(), preview = ghostChevrons(track, [1])!;
          const net = { track, edgePts: new Map([[0, pts]]), stationCount: 0, junctions: new Float32Array() } as NetworkBuffers;
          const edited = aheadChevrons(net, new Map([[0, { oneWay: 1, ends: [0, 1] }]]))!;
          const next = preview.length / CHEVRON_STRIDE;
          arrows.setNetwork(Float32Array.of(...preview, ...edited));
          arrows.draw({} as LocalCamera, [800, 600], 16, 1, {
            wLine: 5, band: 0, places: {}, mPx: 1, sel: -1,
            track: { bpRgb: [], darken: 0, apartPx: 0, paint: {
              mode: 0, reachOffsets: [], levelColours: new Float32Array(), headingColours: new Float32Array(),
              casingRgb: [], profitTex: null, profitN: 0, trackRgb: [], bpOffRail: [], bpOffFade: [], levelHide: 0,
            } },
          });
          assert(uniforms.get("u_no_bp") === Number(off), "track arrows follow blueprint visibility");
          assert(next > 0 && next < arrows.size, "both preview and edited track have arrows");
          assert(read("a_band", 0)[3] === -2 && read("a_more", 0)[0] === -1, "preview keeps its negative edge id");
          assert(read("a_band", next)[3] === -3 && read("a_more", next)[0] === 0, "switched-off blueprint keeps edge zero");
          assert(got.source.includes("u_no_bp && bp && a_more.x >= 0.0"), "only the preview escapes blueprint culling");
        }
      }
    } finally {
      hidden.blueprints = saved;
    }
  }

  const points = 25, turn = (2 * Math.PI) / points;
  for (const size of [1, 2]) for (const reverse of [false, true]) {
    const scale = placeScale(14.6, size), width = lineRampPx(14.6, 1, size);
    const track = Array.from({ length: points }, (_, i) => [900 * Math.cos(i * turn), 900 * Math.sin(i * turn)]);
    const rows = placeRows(points, (i) => [2 + 0.5 * Math.sin(i * turn), -1 + 0.3 * Math.cos(i * turn), 0.5 + 0.02 * i]);
    const strokes = (line: number, places: Int16Array) => {
      const b = new StrokeBuilder(true);
      b.add(track.flatMap(([x, y]) => [x, y, 0]), line, 1, 0, reverse, 0, 0, 0, undefined, undefined, places);
      return b.build();
    };
    const own = strokes(1, rows), lines = joinStrokes([strokes(0, placeRows(points, () => [-4, 4, 1])), own]), base = lines.count - own.count;
    const marks: number[] = [];
    trainChevrons(own as unknown as LineStrokes, 1, new Map([[1, 1]]), [], 1, 0, marks, base);
    const { gl, got, read, uniforms } = standIn(), chevrons = new OneWayChevrons();
    chevrons.init(gl);
    chevrons.setNetwork(Float32Array.from(marks), lines);
    assert(chevrons.size > 3, `arrows on the loop: ${chevrons.size}`);
    assert(got.source.includes("off += placeOffset(place.xy, a_mark.zw, dir, nrm, u_band * u_line)"), "the arrow shader moves an arrow by its place");
    chevrons.draw({} as LocalCamera, [800, 600], 14.6, 1, { wLine: width, band: 1, places: {}, placeScale: scale, mPx: 1, sel: -1 });
    assert(uniforms.get("u_places") === 1 && uniforms.get("u_place_scale") === scale, "arrows read places at the lines' scale");
    const glsl = placeShader(lines.places!);
    for (let m = 0; m < chevrons.size; m++) {
      const [x, y, ux, uy] = read("a_mark", m), [r0, r1, t] = read("a_place", m);
      const [mx, my, share] = glsl.placeBetween({ x: r0, y: r1, z: t }, scale);
      // a camera looking straight down: x right, y up
      const dir = [ux, -uy], nrm = [uy, ux];
      const [ox, oy] = dir.map((d, c) => glsl.placeOffset({ x: mx, y: my }, { x: ux, y: uy }, d, nrm[c], width));
      // where its stroke is drawn: straight between its segment's two points as drawn
      const seg = marks[m * CHEVRON_STRIDE + CHEVRON_STRIDE - 1] - base;
      const ends = [seg, seg + 1].map((k) => {
        const i = reverse ? points - 1 - k : k, [px, py, s] = placeAt(rows, i, scale);
        return [track[i][0] + px * width, track[i][1] + py * width, s];
      });
      const [wx, wy, ws] = ends[0].map((v, k) => v + (ends[1][k] - v) * t), off = Math.hypot(x + ox - wx, y - oy - wy);
      assert(off < 1e-3, `arrow ${m} (reverse ${reverse}) is ${off} off its stroke`);
      assert(Math.abs(share - ws) < 1e-6, `arrow ${m} is as wide as its stroke`);
    }
  }
}

console.log("oneWayMarks.test.ts: all assertions passed");
