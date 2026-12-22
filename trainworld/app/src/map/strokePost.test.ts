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
  const [p, q] = pieces.map((x) => x.strokes), ahead = joinStrokes([p, q, p]);
  assert(ahead.places?.length === 4 * PLACE_STRIDE && !ahead.bends, "strokes shown ahead copy each distinct place table once");
  [10, 20, 10].forEach((at, i) => [0, 1].forEach((side) =>
    assert(ahead.places![placeRow(ahead.band!, i, side) * PLACE_STRIDE] === at + side, "joined strokes keep their places")));
  assert(joinStrokes([p, { ...p }]).places === p.places, "subsets borrow their source places");
  const sender = new StrokeSender();
  const { strokes } = sender.post("lines", pieces, 2, null, 0);
  assert(strokes.bends?.buffer.byteLength === 0, "places reserve no bends");
  const { mode } = sender.post("lines", pieces, 2, Int32Array.of(0, 2, 0), 2);
  assert(mode === "same", "unchanged places stay on the page");
  for (const i of [0, 1]) for (const side of [0, 1]) {
    const row = placeRow(strokes.band!, i, side);
    assert(strokes.places![row * PLACE_STRIDE] === 10 * (i + 1) + side, "posted place row");
  }
  const runs = Int32Array.of(0, 1, -1, 1, 1, 1);
  pieces[0].strokes.places![0] = 30;
  const patch = sender.post("lines", pieces, 2, runs, 2);
  assert(patch.mode === "patch" && patch.bendRange?.start === 4, "append after the first four places");
  const merge = planStrokes("lines", strokes, patch.strokes, patch.mode, patch.ranges, patch.moves, patch.bendRange);
  assert(merge && merge.strokes.places!.buffer === strokes.places!.buffer, "reuse place room");
  assert(placeRow(strokes.band!, 0, 0) === 0, "defer the write");
  merge.write();
  const now = merge.strokes;
  assert(placeRow(now.band!, 0, 0) === 4 && placeRow(now.band!, 1, 0) === 2, "rebase only the replacement");
  assert(now.places![4 * PLACE_STRIDE] === 30 && now.places![2 * PLACE_STRIDE] === 20, "new and kept places");
  pieces[0].strokes.places = new Int16Array(now.places!.buffer.byteLength / 2);
  const compact = sender.post("lines", pieces, 2, runs, 2);
  assert(compact.mode === "whole" && compact.strokes.bendGeneration === patch.bendRange.generation + 1, "place compaction");

  // Traffic's places join Line view's: every line's pieces are new, and each point has two rows.
  const laid = (id: number, looks: number) => {
    const strokes = { ...line(0), band: newBand(1), bends: new Float32Array(), places: new Int16Array(2 * looks * PLACE_STRIDE) };
    for (const side of [0, 1]) {
      writePlace(strokes.band, 0, side, side * looks, looks);
      for (let look = 0; look < looks; look++) strokes.places[(side * looks + look) * PLACE_STRIDE] = 100 * look + 10 * id + side;
    }
    return { strokes };
  };
  const ids = Array.from({ length: 1500 }, (_, i) => i + 1), after = new StrokeSender();
  const before = after.post("lines", ids.map((id) => laid(id, 1)), ids.length, null, 0).strokes;
  const two = after.post("lines", ids.map((id) => laid(id, 2)), ids.length, Int32Array.of(0, ids.length, -1), ids.length);
  assert(two.mode === "whole", "all lines new is a whole post");
  for (const [strokes, looks] of [[before, 1], [two.strokes, 2]] as const) for (const i of [0, 700, 1499]) for (const side of [0, 1]) {
    const row = placeRow(strokes.band!, i, side);
    for (let look = 0; look < looks; look++)
      assert(strokes.places![(row + look) * PLACE_STRIDE] === 100 * look + 10 * (i + 1) + side, "every row is kept in each view");
  }
  assert(!sameBands(before.band!, 0, two.strokes.band!, 0, 1, before.places, two.strokes.places), "one view's places are not two's");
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
