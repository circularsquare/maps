import { PLACE_STRIDE } from "./linePlace";
import { newBand, placeRow, sameBands, writePlace } from "./bandConstants";
import { joinStrokes } from "./lineAhead";
import type { Strokes } from "./networkTypes";
import { planStrokes, StrokeSender, strokesOfPieces } from "./strokePost";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

/** One segment, its ends the first and second point of `looks` rows each. */
function line(looks: number): Strokes & Required<Pick<Strokes, "band" | "places">> {
  const band = newBand(1);
  for (const side of [0, 1]) writePlace(band, 0, side, side * looks, looks);
  return {
    count: 1, band, places: new Int16Array(2 * looks * PLACE_STRIDE), seg: new Float32Array(4),
    colour: new Uint32Array(1), edge: new Uint32Array(1), level: new Float32Array(1),
    flags: new Float32Array(1), dist: new Float32Array(1),
  };
}

{
  const pieces = [1, 2].map(id => {
    const strokes = line(1);
    for (const side of [0, 1]) strokes.places[side * PLACE_STRIDE] = 10 * id + side;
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
  assert(patch.strokes.places?.length === 2 * PLACE_STRIDE && patch.strokes.places[0] === 30, "only the replacement travels");
  const { generation } = patch.bendRange;
  const plan = (start: number, generation: number) =>
    planStrokes("lines", strokes, patch.strokes, patch.mode, patch.ranges, patch.moves, { start, generation });
  assert(!plan(3, generation) && !plan(5, generation) && !plan(4, generation + 1), "reject overlap, gap and another generation");
  const kept = strokes.band!.slice(), merge = plan(4, generation);
  assert(merge && merge.strokes.places!.buffer === strokes.places!.buffer, "reuse place room");
  assert(placeRow(strokes.band!, 0, 0) === 0, "defer the write");
  merge.write();
  const now = merge.strokes;
  assert(placeRow(now.band!, 0, 0) === 4 && placeRow(now.band!, 1, 0) === 2, "rebase only the replacement");
  assert(now.places![4 * PLACE_STRIDE] === 30 && now.places![2 * PLACE_STRIDE] === 20, "new and kept places");
  assert(sameBands(kept, 1, now.band!, 1, 1), "the kept line retains its original start");
  const fresh = strokesOfPieces("lines", pieces);
  assert(sameBands(now.band!, 0, fresh.band!, 0, 2, now.places, fresh.places), "different starts compare by referenced values");
  pieces[0].strokes.places = new Int16Array(now.places!.buffer.byteLength / 2);
  const compact = sender.post("lines", pieces, 2, runs, 2);
  assert(compact.mode === "whole" && compact.strokes.bendGeneration === generation + 1, "place compaction");

  // Traffic's places join Line view's: every line's pieces are new, and each point has two rows.
  const laid = (id: number, looks: number) => {
    const strokes = line(looks);
    for (const side of [0, 1]) for (let look = 0; look < looks; look++) strokes.places[(side * looks + look) * PLACE_STRIDE] = 100 * look + 10 * id + side;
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
}
console.log("ok: stroke joins, shared tables, append and compaction");
