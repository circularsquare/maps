// docs/architecture.md "Frame loop and the draw caches": a view whose second buffers painted nothing where the network's own
// did keeps to its own, and the page does once a second view failed (T-7650).
// Run with: npm run test:ts --prefix trainworld/app src/map/strokeCheck.test.ts
import { ANSWER_WAIT_MS, StrokeCheck, type StrokeSet } from "./strokeCheck";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

/** a card whose queries come out as `painted` says when they are made; `ready`: its answers are in */
function card() {
  const c = { painted: true, ready: true, lost: false, open: 0, live: 0 };
  const gl = {
    ANY_SAMPLES_PASSED_CONSERVATIVE: 1, QUERY_RESULT_AVAILABLE: 2, QUERY_RESULT: 3,
    createQuery: () => (c.lost ? null : (c.live++, { painted: c.painted })),
    deleteQuery: () => c.live--,
    beginQuery: () => c.open++,
    endQuery: () => c.open--,
    isContextLost: () => c.lost,
    getQueryParameter: (q: { painted: boolean }, what: number) => (c.lost ? null : what === 2 ? c.ready : q.painted),
  } as unknown as WebGL2RenderingContext;
  const check = new StrokeCheck(gl);
  /** a redraw asking about `sets`, each drawn once and painting as told */
  const redraw = (sets: Partial<Record<StrokeSet, boolean>>, whole = false, view = "a") => {
    const around = check.ask(Object.keys(sets) as StrokeSet[], whole, view, 0);
    for (const set of ["track", "lines"] as const) {
      c.painted = !!sets[set];
      around(set, () => {});
    }
  };
  return { c, gl, check, redraw };
}

{
  const { c, check, redraw } = card();
  redraw({ track: true, lines: true });
  assert(check.waiting && check.answer(false, 1) === null && !check.waiting && !check.wholeOnly && c.live === 0, "painted: nothing more happens, no query is kept");
}
{
  const { check, redraw } = card();
  redraw({ track: true, lines: false });
  assert(check.answer(false, 1)?.join() === "lines", "only the lines gone: they are drawn again though the track painted");
  redraw({ lines: true }, true);
  assert(check.answer(false, 2) === null && check.fails("lines", "a") && !check.fails("track", "a"), "the whole buffers painted them: this view keeps to those for the lines");
  assert(!check.fails("lines", "b") && !check.wholeOnly, "another view does not, after one failure");
  redraw({ track: true }, true);
  assert(check.answer(false, 3) === null && check.fails("track", "a") && check.fails("lines", "a") && !check.wholeOnly, "the track failing in the same view is no second view");
  redraw({ lines: false }, false, "b");
  assert(check.answer(false, 4)?.join() === "lines", "the second view is repaired as the first");
  redraw({ lines: true }, true, "b");
  assert(check.answer(false, 5) === null && check.wholeOnly && check.fails("track", "c"), "and the page keeps to the whole buffers from then on");
}
{
  const { check, redraw } = card();
  redraw({ track: false, lines: false });
  assert(check.answer(false, 1)?.length === 2, "both gone: both are drawn again");
  redraw({ track: false, lines: false }, true);
  assert(check.answer(false, 2) === null && !check.wholeOnly && !check.waiting, "nothing in view either way: nothing changes, no third redraw");
}
{
  const { c, check, redraw } = card();
  redraw({ track: false });
  assert(check.answer(true, 1) === null && !check.waiting && c.live === 0, "the view moved: the answer is thrown away");
  redraw({ track: true }, true);
  assert(check.answer(true, 2) === null && !check.wholeOnly, "nor does a second redraw count once the view moved");
}
{
  const { c, check, redraw } = card();
  redraw({ track: false });
  c.ready = false;
  assert(check.answer(false, ANSWER_WAIT_MS) === null && check.waiting, "no answer yet: still waiting");
  assert(check.answer(false, ANSWER_WAIT_MS + 1) === null && !check.waiting, "given up after a while");
  redraw({ track: false });
  c.ready = true;
  assert(check.answer(false, 60000)?.join() === "track", "an answer that is in counts however late it is read (a hidden page)");
}
{
  const { c, gl, check, redraw } = card();
  redraw({ track: false });
  c.lost = true;
  assert(check.answer(false, 1) === null && !check.waiting && !check.wholeOnly, "a lost context answers nothing");
  redraw({ track: false });
  assert(!check.waiting, "and takes no query");
  assert(!new StrokeCheck(gl, true).waiting && new StrokeCheck(gl, true).wholeOnly, "the page's finding outlasts it");
}
{
  const { c, check } = card();
  const around = check.ask(["track"], false, "a", 0);
  try { around("track", () => { throw new Error("draw"); }); } catch { /* the frame's own to handle */ }
  assert(c.open === 0 && c.live === 0 && !check.waiting, "a draw that throws leaves no query");
}

console.log("strokeCheck.test.ts: all assertions passed");
