import { placeRow, writePlace } from "./bandConstants";
import { setPlaces, PLACE_STRIDE } from "./linePlace";
import { bandAt, BEND_FLOATS, bendWriter, KNOT, newBand, profileWithBends, sameBands, writeBandEnd } from "./bandConstants";
import { joinStrokes } from "./lineAhead";
import type { Strokes } from "./networkTypes";
import { planStrokes, StrokeSender, strokesOfPieces } from "./strokePost";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

function line(delta: number, count = 1, perKnot = 1): Strokes {
  const head = new Float32Array(3 + count * KNOT);
  head.set([1, 0, count]);
  const profile = profileWithBends(head, Array.from({ length: count }, () => [
    { weight: 1, bends: Array.from({ length: perKnot }, (_, i) => ({ at: 12 + i, delta, count: 2 * Math.abs(delta) })) },
  ]));
  const table: number[] = [], band = newBand(count);
  const write = bendWriter(table, { profile, first: 3, count, base: 0 });
  for (let i = 0; i < count; i++) for (const side of [0, 1] as const) writeBandEnd(band, i, side, 0, 0, 0, write, i);
  return {
    count, band, bends: Float32Array.from(table), seg: new Float32Array(count * 4),
    colour: new Uint32Array(count), edge: new Uint32Array(count), level: new Float32Array(count),
    flags: new Float32Array(count), dist: new Float32Array(count),
  };
}

{
  setPlaces(true);
  const pieces = [1, 2].map(id => {
    const strokes = line(0);
    strokes.band = newBand(1);
    strokes.bends = new Float32Array();
    strokes.places = new Int16Array(2 * PLACE_STRIDE);
    for (const side of [0, 1]) {
      writePlace(strokes.band, 0, side, side);
      strokes.places[side * PLACE_STRIDE] = 10 * id + side;
    }
    return { strokes };
  });
  const sender = new StrokeSender();
  sender.post("lines", pieces, 2, null, 0);
  const { mode, strokes } = sender.post("lines", pieces, 2, Int32Array.of(0, 2, 0), 2);
  assert(mode === "whole", "places always travel with their strokes");
  for (const i of [0, 1]) for (const side of [0, 1]) {
    const row = placeRow(strokes.band!, i, side);
    assert(strokes.places![row * PLACE_STRIDE] === 10 * (i + 1) + side, "posted place row");
  }
  setPlaces(false);
}

// At the reference pitch all these lines coincide. Crossing their contact exposes stale starts.
function check(s: Strokes, i: number, delta: number) {
  for (const side of [0, 1]) {
    const got = bandAt(s.band!, i, side, s.bends, 13);
    assert(got.metres === -12 * delta, `segment ${i} end ${side} read ${got.metres} m for slope change ${delta}`);
  }
}

const a = line(1), b = line(2), c = line(3);
const joined = joinStrokes([a, b, a, b]);
assert(joined.bends?.length === 2 * BEND_FLOATS, "mixed ahead parts copy each distinct table once");
[1, 2, 1, 2].forEach((d, i) => check(joined, i, d));
const shared = joinStrokes([a, { ...a }]);
assert(shared.bends === a.bends, "subsets borrow their source table");
check(shared, 1, 1);

const sender = new StrokeSender();
const whole = sender.post("lines", [{ strokes: a }, { strokes: b }], 2, null, 0);
const old = whole.strokes;
assert(whole.mode === "whole" && old.bends?.length === 2 * BEND_FLOATS && old.bendGeneration !== undefined, "initial arena");
check(old, 0, 1);
check(old, 1, 2);
const kept = old.band!.slice();
const patch = sender.post("lines", [{ strokes: c }, { strokes: b }], 2, Int32Array.of(0, 1, -1, 1, 1, 1), 2);
const range = patch.bendRange;
assert(patch.mode === "patch" && range?.start === 2 && range.generation === old.bendGeneration, "append after both original bends");
assert(patch.strokes.bends?.length === BEND_FLOATS && patch.strokes.bends[1] === 3 && patch.strokes.bends[2] === 6, "only the replacement travels");
const plan = (start: number, generation: number) =>
  planStrokes("lines", old, patch.strokes, patch.mode, patch.ranges, patch.moves, { start, generation });
assert(!plan(1, range.generation) && !plan(3, range.generation) && !plan(2, range.generation + 1), "reject overlap, gap and another generation");
const merge = plan(range.start, range.generation);
assert(merge, "the append fits");
check(old, 0, 1);
merge.write();
const now = merge.strokes;
assert(now.bends?.buffer === old.bends.buffer && now.bends?.length === 3 * BEND_FLOATS, "append in the page's arena");
assert(sameBands(kept, 1, now.band!, 1, 1), "the kept line retains its original start");
check(now, 0, 3);
check(now, 1, 2);
const fresh = strokesOfPieces("lines", [{ strokes: c }, { strokes: b }]);
assert(sameBands(now.band!, 0, fresh.band!, 0, 2, now.bends, fresh.bends), "different starts compare by referenced values");

const remaining = (now.bends.buffer.byteLength - now.bends.byteLength) / (BEND_FLOATS * 4);
const big = line(4, Math.floor(remaining / 64) + 1, 64);
assert((big.count + 1) * 16 <= now.seg.buffer.byteLength, "only the bends outgrow their room");
const compact = sender.post("lines", [{ strokes: big }, { strokes: b }], big.count + 1, Int32Array.of(0, big.count, -1, big.count, 1, 1), 2);
assert(compact.mode === "whole" && compact.strokes.bendGeneration === range.generation + 1, "compaction changes generation");
assert(compact.strokes.bends?.length === big.bends!.length + b.bends!.length, "compaction drops replaced bends");
check(compact.strokes, big.count - 1, 4);
check(compact.strokes, big.count, 2);
console.log("ok: stroke joins, shared tables, append and compaction");
