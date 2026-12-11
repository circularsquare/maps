# T-6163 design round (12-11): one model for "ease apart together" and "join right beside at every zoom"

For Anita: the builder found that T-6163, built as planned, can't make lines of a group agree where tracks splay, and that
its rule for the length of a shared curve breaks the "short single track keeps its place" rule from the Kaubamaja loop.
Both come from one thing: today a line's curve in and out of a group is worked out per line, in metres on the ground, with
its end values guessed past where its group exists. The simpler model: at every place, every line's position is worked out
from the real tracks there and the line width at the zoom you're looking at, in one go for all lines. Lines are packed
side by side only where they would overlap at that zoom, and spread back onto their own tracks as the tracks part. What
you'd see: at Times Square red and yellow part smoothly with one gap and no yellow swing; the purple LIRR N stays on its
track until it would touch the bundle, zoomed in or out; no brief swap-backs. The plan changes: T-6163 and T-6166 become
one task in two landings (about 3.5-4.5 h of one Opus agent), and the builder's current tree is dropped.

## The two stops have one cause
- A line's drawn place is its own track + slot x line width + metres to its ribbon's middle (`rendererShaders.ts`
  STROKE_VS). Inside a ribbon the middle is one value per place (T-6147, `ribbonSlots.ts#placeAt` from the walk's
  `depPool` offsets). In an ease, a line mixes two ribbons' values, and the ease sits on the narrower side
  (`easeChain`), where the wider ribbon no longer exists. Its middle there is a guess: `metresAt` holds it past the
  piece's end as metres from the line's own track, so it follows that track's splay (shape 16: 3-4 m spread; Times Sq).
- Every other guess fails too. Held gap between middles: inherits the per-sample mismatch (1-2.5 m at a splay). Fixed
  ground point: chord error. **The builder's ground line (a place and a direction per ribbon end) has the same chord
  error** (d^2/2R, about 40 m at 200 m into a 500 m curve; windows run to 800 m). So: not that model, in either file.
- Shape 7 likewise: one window length from every line's room (`straight`) either cuts T-5464's cancel-out or overruns a joint.

## The simplest model: pack per place, at the zoom in view
- **Invariant:** at each place, the lines in the walk (`lineBands.ts#ribbonAt`: every track beside, offsets in one
  frame) are laid out in the ribbon's network order, as close to their own tracks as possible with neighbours at least
  one pitch apart. That is a pool-adjacent merge: tracks whose lines would overlap pool, and a pool is drawn round the
  mean of its lines' tracks plus its slots. `fitGroups` already is this merge, but at fixed zoom 15 (FIT_ZOOM) and by
  ground order; the change is to pool in network order and to keep the pooling as a function of pitch.
- Why it is continuous with no ease: when two pools just touch, packed and apart give the same positions, at the pitch
  pooled at. Evaluated at the pitch in view, a splay parts lines smoothly at every zoom. At a fixed pitch it jumps by
  n2/2 x (fit pitch - view pitch) (about 3.6 m for the Times Sq 6+2 split at z15.5), so the zoom part is not optional.
- Stored once, read by all: the pooling per place is one computation in lineBands, written to every member's sample
  (as `put` does now). Nothing is guessed past a ribbon's end and nothing is negotiated between lines.
- **Eases left:** only where no geometry carries the change: a line starting or ending among others (its share of the
  pack fades from 0 to 1 over SMOOTH_M on its own stroke, stored on that line end), and a walk break or order change
  (one step, owned by that place). Every line reads them through the same pack, so they agree by construction.
- **Shape 16, no hold:** before 500 m the four lines are one pool at the four-line mean (passes as written). Lines 5 and 6
  start at 550 m, so the six-line mean arrives over their fade after 550 m, not at 550; the assert moves by the fade.
- **Shape 7, which rule wins:** her 12-11 rule ("a line sits off its track only where other lines need the room").
  T-5464's hold falls out of the geometry where it matters: the 45 m bow is under 1.5 pitches at z14 (33 m pitch), so
  7, 22 and 1 stay one pack; zoomed in they follow the bow onto their own track and back, smoothly. No window length rule
  is left; the test asserts that instead.

## Landings (Opus; from T-6077 at 109 min for +861/-509 and T-6147's sessions)
1. **lineBands pack (75-90 min).** Order the whole walk once, pool in that order, store per place and member its pooling
   levels: (pitch from, metres to pool mean, slot). `fitGroups` and FIT_ZOOM go. ribbonSlots reads the level at today's
   fit pitch, so the drawing stays close to today's. Review: shapes 7, 16 and a Times Sq north shape as layout tests at
   two pitches (neighbours a pitch apart, continuous in pitch, every line's place from one computation), t4153-net, and
   the band bytes per 25 m sample on the real save against today's thinned knots (the one open cost).
2. **Zoom in view (150-180 min).** A band format carrying the levels (or knots per zoom band, mixed by zoom; the builder
   picks by band bytes on the real save) and one evaluator shared by STROKE_VS, the train shader, `pick.ts`,
   `oneWayMarks.ts` and `bandShiftAt`. ribbonSlots' geometric steps, windows, rooms, pins and SMOOTH_* constants go;
   line-end fades stay. Docs (ui-map side-by-side), DECISIONS (T-5464's hold and T-6147's z15 fit retired), changelog.
   Review: Times Sq sheet at z14/15.5/17, LIRR N, t2222 jumps under master's 108 and 71.

## The builder's tree (.tw-trees/t6163)
Drop it. Its proposals, change keys (CHANGE_M), windows and SlotState.eases are the derived state this model removes,
and the sweep hunk it would keep (metres mixed by the step's weights) is a few lines to redo. Its diff also carries
unrelated market-rows.json and registry.json changes (-2414 lines) that must not land. Copy its untracked
notes/T-6163.md to master notes/ first: it holds the failed alternatives and their numbers.
