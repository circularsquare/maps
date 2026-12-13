// T-6069: Direction view chevron look (headings from toLocal points, two-way, set bit) and peer clearance isolation.
import { HOME_ANCHOR, toLocal } from "./geo";
import { assignPeerClearance, CHEVRON_LOOK, CHEVRON_PEER, CHEVRON_SEP, CHEVRON_STRIDE, chevronLook, sampleOneWayTracks, stopGridFlat, type OneWayTrack } from "./oneWayMarks";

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

console.log("oneWayMarks.test.ts: all assertions passed");
