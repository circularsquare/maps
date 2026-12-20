# T-7183 plan: drawn-gap banners on five held saves (and T-7156's Tashkent rest)

**Call made mid-build, 12-19 19:43 (orchestrator, to t7183):** Your build failed its Opus review (artifacts/trainworld/claude-reviews/t7183-review.md): the plan's L1 was redone as a design round and checked (trainworld/notes/T-7183-plan.md L1 section on master, notes/T-7183-check2.md). Rebuild L1 to it: every row end is anchored at the row's own end and fades over min(30 m, row length); the end's delta is the pair's middle when it meets its line's pair, else has_end_fade's value only when that row end is the piece end, else 0; delete other_w and the piece-end anchors; one #[test] per new case plus the stop-near-a-joint test. Stop rule: no worse than your build's 134 -> 22 on the held saves, nothing new against master (rerun your probe). Then agent_cargo.py test --full, the gates, and report. Class B (T-7188) and class C (T-7189) places are other tasks: report Fate: done when L1 is complete.

**Call made mid-build, 12-19 19:45 (orchestrator, answering t7183's question 1):** (B): keep the new cases folded into existing R38-named #[test] functions as helpers, one clearly named helper per case, so gates.mjs passes and docs/track-rules.md stays untouched. That overrides the plan's 'one #[test] per case' line; I'm recording it at the top of the plan. Question: "The revised plan asks for one standalone #[test] per new case in polylines_tests.rs (3 new #[test] functions), but gates.mjs refuses any new #[test] in sim/src/track/ not named in a docs/track-rules.md row Check cell (max 5 per row). R38 already has 5 tests in docs/track-rules.md (and other agents are editing track-rules.md). Options: (A) make 3 standalone #[test] functions and expect you to override/handle the track-rules gate at landing, (B) keep them folded into existing R38-named #[test] functions so gates.mjs passes, or (C) replace/update R38 Check cell in docs/track-rules.md. I would pic"

**Call made mid-build, 12-19 21:22 (orchestrator, to t7188):** review findings: artifacts/trainworld/gemini/t7188-review.md (Neon, no plan change): delete the K===1 pinFor zeroing in ribbonSlots.ts, add the pair-end ribbonSlots test (and update the existing one the plan names), guard x.drawn in covers. Fix them, then finish what your report left: the remaining TypeScript tests, the held-save comparisons and the game check with screenshots (zoom sweep every 0.2 from 14 to 18 at her Tashkent cuts, to artifacts/trainworld/review/t7188-*.png). t7162 has landed: run agent-tree.mjs rebase t7188 first. A failing test: fix your own code and keep going; ask (question.py) only before changing an expected result, loosening or skipping a check, or changing a rule.

**Call made mid-build, 12-19 21:28 (orchestrator, answering t7188's question 1):** Investigate and fix: the 8 new single-to-single gaps on line 29 (days 99, 121, pieces 568/570) come from your change, so fix them within the plan's model (no new special case; if the model can't cover them, stop and report the shape). Leave the 3 old line 0 pair cuts: T-7189 covers pair strokes meeting pair strokes; name them in your report. Then finish the tests and the zoom-sweep screenshots and report. Question: "T-7188 plan L2 stop rule hit after review fixes. Packed 22 to 0 and Tashkent 5 to 0, unpacked Tashkent 23 to 0, held 140 to 11 with 8 NEW unpacked line 29 single-to-single gaps day 99 and 121 around pieces 570 and 568, and 3 old line 0 pair cuts remaining. Your resume says fix failing tests and keep going. Should I investigate and fix unpacked gaps within the model and finish screenshots/tests (recommended), or stop here for review per original plan? Results in scratch/t7188/gaps.json."

**Call made mid-build, 12-19 21:29 (orchestrator, answering t7188's question 2):** Approved: the skip may drop a profile only when it truly has no effect, and a ribbon member's count is an effect, so add that to the existing no-effect test. On line 0's 520/518 cuts: if they are row-to-pair and fall under your invariant (each member's place holds its pull once), fix them within the model if it's cheap; if not, leave them and describe the shape in your report so I can move them into T-7189's scope. Question: "Line 29 has two coincident ends, both railOff -2 and ribbon metres 0. lineSlots drops a whole zero-shift profile on 570 so it becomes n=0 (pull -2), while 583 has a profile for bends elsewhere and stays n=1 at its end (pull 0). I propose keeping the profile when its count matters: add !(strokes[k].mid && ribbonMember(c.n)) to the existing rows.every no-effect test. This keeps the cheap skip for rows with no pull and no shift, with no special cases. Approve? Separate observation: unpacked line 0 old 520/518 cuts are row-to-pair, not pair-to-pair, in parts probe. Still leave them for T-7189?"

Planner p7183, 12-19, against master 743e10aed (no map, worker or sim drawing change since 39abcc373, where the probe ran).
Paths under `trainworld/` unless they say otherwise. Probe: `artifacts/trainworld/scratch/plan-T-7183/parts-probe.mjs`
(copied from plan-T-7149's; prints both stroke ends' parts at the worst view, `--pack` opens saves the way 8800 does,
`--fade`/`--once`/`--inr1`/`--inrn` emulate fixes); outputs `out-v-*.txt` beside it. No build, no game run.

## For the orchestrator first
- **The check is right; the drawing is wrong.** Every place is a real sideways jog where a line's one-track row meets
  the same line's pair stroke, and its size is exactly the row's pull toward its double's middle at the fold view
  (2.00 px = half a 4 m double, 3.50 px = half a 7 m cut). The 2.00 px ones sit 0.005 px over the tram's quarter width
  (1.995 px) only because both are fixed shares of the same view; loosening the threshold would hide 98 real jogs.
- **Same cause as T-7156's Fault 2** (notes/T-7156-rest-plan.md). Its mechanism is wrong: the band count there is 1,
  not more than 1 (out-tash*.txt). Tashkent's 8 places on 8800 go to 0 under this plan's two fixes, emulated. Close
  T-7156's rest with L2 (or fold it into this task) and drop its {after:T-7174}.
- **T-7174 would not fix them.** Its landing 1 (T-7179, 4cd443df5) landed with no change in the counts; its landing 2
  changes only packed ribbon places, while 110 of the 134 come from the sim's row ends, and the published path (no
  packing) has the double count too. But L2 edits `ribbonSlots.ts#members#valAt`, which T-7174 landing 2 rewrites:
  land L2 first, and T-7174's units then take their rail places as L2 leaves them.
- **T-7149's 222 was the published path.** Its Node bundle has no DEV and no port 8800, so `localExtras()` is false and
  lines are not packed. The 8800 banner packs: **134 places** (day-5 20, day-77 24, boblovespi-489 12, day-99 37,
  day-121 41), Tashkent 8. T-7182's runner must open saves as 8800 does (port 8800), or it counts another set.
- Two landings: L1 sim (Neon), L2 app (Astra). Goals: none less true; Lines 2 ("no gaps at joins") gets truer.
  Track rules: 0 rows added, 0 removed, 0 rewritten. This does what the task asks; nothing looks different beyond the
  jogs going away.

## What the probe found (8800's way, packing on; master)
| Class | Places | Parts at the fold view (z15.3 Tallinn, z15.8 Tashkent) | Owner |
|---|---|---|---|
| A. Row meets its line's pair at a joint where the pair's two rails meet (lane 0, tram stops) | 98 + 6 partial | row keeps a 2 m `shared_mid` pull; the pair is drawn on the row's own rail | sim: `drawn.rs` `has_end_fade` fades a two-track rail only toward 3+ track pieces |
| A'. Row cut from its pair on a 3+ track piece, or pulled past it | 1 + Tashkent 3 | `shared_mid` 0 (3+ track pieces send none) or 8.15 m for a 3.08 m step | sim, same |
| B. Lone line's row at a 7 m cut (E19, T-7156) | 18 + Tashkent 5 | row gets its ribbon metres (3.5-4.4 m, R39: the line's mean of rails) **and** its rail offset (3.5 m, R38): pulled twice; the pair gets neither twice | app: `lineShiftPx`'s `inRibbon` is `n > 1`, so a line alone in its ribbon (n = 1) keeps the full R38 pull on top of its place |
| C. Pair meets pair 4 m apart (line 20, day-77/99/121, pieces 469->482) | 6 | one pair in no ribbon (n 0), the next in one; metres 0 both | not this task (see L2 stop rule) |
- Packing off (published): 222 + Tashkent 22, all of classes A and B (B is larger: the centre-line fold already holds
  the pull to a double's middle, and R38 adds it again). T-7025's third check warned of exactly this ("without
  double-shifting at bandOn = 1"); the gate landed as `n > 1` in three readers and `loss > 0` in the chevrons.
- Emulated (my probe, at the joins only): A's fix alone 134 -> 24; with B's fix 134 -> 6 (class C), Tashkent 8 -> 0.
  Packing off: B's handover alone 222 -> 0, Tashkent 22 -> 0. A handover for every stroke with a band, without B's
  place change, makes 8800 worse (134 -> 192): a lone row on one track of a double then loses its pull.

## Simplest model and invariant
**Invariant: where one line's strokes meet, both ends are drawn at one point at every zoom. A row's pull toward its
double's middle (the sim's `shared_mid`, R38) is stored once: at its ends it aims where the stroke it meets is drawn,
and every ribbon place already contains it, so bandOn hands a ribbon member from that pull to its place and never adds
the two.**
- L1 makes the stored pull right at the ends; L2 makes the app count it once. Each alone lowers 8800's count.
- **Why nothing simpler:** a looser threshold hides jogs she can see (T-7156's p15_z15.8.png). Handing every banded
  stroke over (one predicate, no place change) is right with packing off but breaks packed lone rows (above). Zeroing
  `shared_mid` at every joint undoes T-7025/T-7147's singles meeting doubles. Repairing positions in the check (the
  allowance route) leaves the drawing wrong.

## L1 (sim, Neon): a row's pull at its ends aims at the pair it meets
- **Rule:** every row's end fade is anchored at the row's own end (`lo` or `hi` of the sampled window) and eases over
  `SHARED_MID_FADE_M.min(hi - lo)`. Each end's delta is one of three things:
  - If the end meets its own line's pair stroke (at a pair cut, `cut_rows`, or across a joint), the delta takes it to
    that pair's drawn middle: the point `sample_mid` writes there.
  - Otherwise, if that row end is the piece end (`lo == 0` / `hi == len`), it is `has_end_fade`'s delta, as today.
  - Otherwise it is 0.
  So two rows that meet inside a piece both have delta 0 there and meet on `base`, and each end lands exactly on its
  own value, because the far end's weight is 0 at the near end whenever fade ≤ span.
- **Revised 12-19 after the landing 1 code review** (artifacts/trainworld/claude-reviews/t7183-review.md), which
  holds against the code. The build anchored targeted ends at the row's end but kept untargeted ends at the piece
  ends, so every row on the rail carried the piece-end fade:
  - A row `[0, c]` targeted at 0 with `c` < 30 m reached `base` at `c`.
  - The next row `[c, len]` kept `(1 - c/30) x d0` there: a new jog of up to `d0` (about 2 m in class A, a tram stop
    near a passing loop).
  - The `other_w` correction existed only to patch the two anchors.
  The one-anchor model removes both. Pair members are still sampled untargeted, so `check_strokes` compares the same
  knots as `mid_chainages`. The only look change: a row under 30 m that ends at a piece end fades over its own length
  instead of across into the next row.
- **Changes** (Neon check 12-19, notes/T-7183-check.md, folded in; then the review's model):
  - `sim/src/track/drawn.rs` `Rail::shared_mid_ctx` takes the sampled window `[lo, hi]` and optional per-end targets
    (a point). It returns anchors `[lo, hi]`, one fade `SHARED_MID_FADE_M.min(hi - lo)` and the per-end deltas by the
    rule above (`has_end_fade`'s delta only where `lo == 0` / `hi == len`). `shared_mid_with` weights each end by its
    distance from its anchor over that fade. A row of zero length keeps today's average.
  - `Rail::line_chainages(lo, hi, …)` adds the fade knot `lo + fade` / `hi - fade` exactly where that end's delta can
    be non-zero: targeted, or a piece end with `has_end_fade`. It uses the same test as `shared_mid_ctx`, so a straight
    row never interpolates the pull across its whole length. `mid_chainages` and `frame_chainages` call it untargeted.
  - `Rail::sample_into` passes targets and window through.
  - `wasm/polylines.rs` `line_polylines_by` (which `line_polylines_in` and `rows_after` wrap) passes the targets at
    **both** `sample_into::<LINE_PT_STRIDE>` calls. These are the per-row loop over `routed`, and the non-pair group
    branch beside `sample_mid`. Lone rows (`drawn_by == -1`; `rejoin_lone` drops one-member groups) are sampled only in
    the first loop, and the app draws them from `routed` (networkLines.ts:1270). They are the main class A/A' case.
  - A row's target, per end: if its neighbour in its chain (the row before or after it in `routed`, same run and
    branch, which `cut_rows` and `rejoin_lone` keep in travel order) is a member of a pair group, the target is that
    pair's middle point at the shared end, the point `sample_mid` writes there. The group is looked up through
    `drawn_by`. `stroke_groups` stays the one owner of what pairs.
- **Tests** (`wasm/polylines_tests.rs`; fixtures copied from `t7156_double_fades_to_zero_at_multi_track_joint`,
  `t7147_pushed_apart_double_pairs_only_where_one_stroke_covers`, `t7147_station_single_pulls_to_the_double_it_meets`):
  a row meeting its line's pair whose rails meet at the joint sends `shared_mid` 0 at that end; a row cut from its
  pair on a 4-track piece at the 7 m point (more than 30 m from either piece end) sends half the pair's gap toward it
  at the cut and its plain value 30 m along, read from `routed` rows as the existing tests at :1217 and :1276 do; a
  row meeting a plain double keeps today's value. New, from the review: a single meeting its line's pair at piece end
  0, cut by a stop at `c` < 30 m, has its two rows meet on one value at `c`. Each new case is its own `#[test]`, not
  appended to an existing one. Existing T-7025/T-7087/T-7147/T-7156 middle tests pass unchanged.
- **Deletes (L1):** the `other_w` correction, its "untargeted first" ordering in `shared_mid_ctx`, and the piece-end
  anchors (`0.0` / `len`) and per-end fade spans in `SharedMid`.
- **Stop rule (L1):** the probe on the five saves plus Tashkent, packing on, beside master's run in the same run. The
  build's figure was 134 -> 22 (classes A and A' gone); the rewrite must reach the same or fewer, with no place that is
  new against master.

## L2 (app, Astra): the ribbon place holds the pull, counted once
- **Rule:** a stroke is a ribbon member when its band count is above 0. A member's place contains R38's pull: packed,
  R39's mean counts each occupied rail where R38 draws it (its track offset plus that row's `shared_mid`); unpacked,
  the centre-line fold of a single-track piece includes the single's `shared_mid`. `lineShiftPx` weights the R38 pull
  `1 - bandOn` for every member, in full for a non-member. Metres stay measured from the stroke's own rail.
- **Changes:**
  - `app/src/map/bandConstants.ts`: one exported predicate for membership and its GLSL twin beside `LINE_SHIFT_GLSL`;
    `lineShiftPx` takes the count (or the predicate's value), not a caller-made flag.
  - Callers: `rendererShaders.ts` STROKE_VS (`n > 1.0 ? 1.0 : 0.0`), `drawnJoins.ts#drawnEnd`, `pick.ts` (both ends),
    `oneWayMarks.ts` (`loss > 0.0`). The chevrons already have the count (`trainChevrons` reads `bandAt`, and
    `setNetwork` gets `bands`), so pass `n`. Falling back to `loss` would leave lone one-way loop chevrons
    double-shifted against their stroke. TRAIN_VS and `networkEval.ts` pass growth 1, so no R38 term: unchanged.
  - `app/src/map/networkLines.ts#planOf`: each `SlotStroke` carries its row's `mid`. This is a reference to the array
    `addAlong` already gets, not a copy.
  - `app/src/map/ribbonSlots.ts`:
    - `SlotStroke` gains `mid`.
    - `shapeOf` and `sameStrokes` include `mid` (`sameBytes`, as for `drawn`). Otherwise an edit that changes only a
      row's `shared_mid` reuses stale `LineSlots` (T-7188 check).
    - Only the **place side** adds `mid`: `context#covers` / `#members` count a covered track at its R38 place (packed),
      by adding that stroke's `mid` to the `railMean` sum in `members`. `railMean` itself stays the raw track offset,
      because `valAt` calls it to subtract the stroke's own rail. If `railMean` added `mid`, `valAt` would take it back
      out (T-7188 check). `valAt` unchanged.
    - The unpacked fold (`members`' `off: 0`, and wherever `lineSlots` subtracts the own track) adds a single-track
      stroke's `mid` on the place side the same way.
- **Tests:** `bandConstants.test.ts` asserts at :183-191 pin today's `inRibbon` behaviour; with `n` in place of the
  flag they keep their expected values (a count of 2 for the ribbon cases, 0 for the "Traffic pick" one). Any expected
  value that must change: ask with question.py (test, expected, got). New: `drawnJoins.test.ts`, a lone line's row
  continuing its pair at a 7 m cut (shape of Tashkent piece 23: pair 1.75 lane, rows 3.5 m off, n 1) reads no gap at
  the fold views; `ribbonSlots.test.ts`, packed, a lone line on one track of a double has its place at the double's
  middle, and one on both tracks the same.
  - `strokeWidth.test.ts` changes setup only. Its verbatim STROKE_VS call string (`LINE_SHIFT_CALL`, :151-152) follows
    the new last argument. Its `new Function(...)` compile of `LINE_SHIFT_GLSL` (:1042-1047) follows the renamed
    parameter, and any new GLSL helper the body calls is passed in as `lineSpreadPx` is. The T-7025 outline cases'
    expected values stay; their ribbon case passes a count of 2 where it passed 1. `bandConstants.test.ts`:199-208,
    with the same verbatim call strings, follows the same way.
- **Stop rules:** after L1 and L2, the copied probe on the five saves plus Tashkent, `--pack` and without, run on master
  and on the tree in the same run: every class A/A'/B place gone. Class C (6, packed) is expected to stay: name its
  pieces in the report as a new task. Any place that is new on the tree and not on master: stop and report it.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `shared_mid` (row point col 6) | drawn.rs `Rail::shared_mid_with` :388 | polylines.rs:55 (writes); railPolylines.ts:216-217 (`row.mid`); networkLines.ts:513, :557, :1166-1168, :1262, :1265, :1300; trackStrokes.ts:136-139 (`writeRailOff`) |
| `has_end_fade` / `shared_mid_ctx` | drawn.rs:301 / :331 | drawn.rs:119, :123, :361; polylines.rs:48 |
| `sample_mid` (pair middle) | polylines.rs:69 | polylines.rs:1133 |
| `readRailOff` (R38 pull in px) | bandConstants.ts:109 | drawnJoins.ts:83; pick.ts:217; oneWayMarks.ts:84; STROKE_VS via `a_rail_off` |
| `lineShiftPx` last argument | bandConstants.ts:468, GLSL :484 | rendererShaders.ts:354, :1561; drawnJoins.ts:84; pick.ts:218-219; oneWayMarks.ts:475; networkEval.ts:351; tests bandConstants.test.ts:177-256 (verbatim calls :199-208), strokeWidth.test.ts:151-152 (verbatim call), :1042-1047 (GLSL compiled by name), :1068, :1097, drawnJoins.test.ts:28 |
| `railMean` / `covers` / `members` | ribbonSlots.ts:294 / :305 / :317 | ribbonSlots.ts:331, :335, :431 |
| `SlotStroke` | ribbonSlots.ts:33 | ribbonSlots.ts:100 (`shapeOf`), :102-104 (`sameStrokes`); networkLines.ts:990 (`NO_STROKE`), :1176-1185 (`planOf`), :1213, :1222; network.ts:109 |

## Deletes
- The four caller-made gates: `n > 1.0 ? 1.0 : 0.0` (STROKE_VS), `band.n > 1 ? 1 : 0` (drawnJoins), `start.n > 1`,
  `finish.n > 1` (pick), and `loss > 0.0 ? 1.0 : 0.0` (chevrons).
- The `inRibbon` parameter name and its doc line in bandConstants.ts:466 (rewritten to the member rule).

## What the player will see
At zoom 15-16, where lines fold into bands, a line no longer jogs 2-4 px sideways where its single stroke meets its
per-track strokes: at tram stops, at stations where each direction has its own track, and where a double parts past
7 m. Published builds too (their double count is the same). Packed builds (8800): a ribbon member on one track of a
double sits on the double's middle zoomed out, as a lone line already does. One changelog fix item (map), at L2.

## Not asked for
- None to build. Idea: class C (a pair in no ribbon next to one in a ribbon) looks like the same "every stroke of a
  line is a member" rule applied to packed pairs; worth a look when T-7174's units land?

## Edit time
None added. L1 looks up a row's chain neighbours among the stroke groups already built for that line (per row, no
scan). L2 reads one `mid` value per covered track where `railMean` already reads its offset.

## Derived state
None new. `shared_mid` stays the one source of R38's pull; ribbon places read it instead of keeping their own copy.

## Production files
- L1: `sim/src/track/drawn.rs#shared_mid_ctx#shared_mid_with#line_chainages#sample_into#SharedMid`, `sim/src/track/wasm/polylines.rs#line_polylines_by`,
  `sim/src/track/wasm/polylines_tests.rs#*`
- L2: `app/src/map/bandConstants.ts#lineShiftPx#LINE_SHIFT_GLSL`, `app/src/map/rendererShaders.ts#STROKE_VS`,
  `app/src/map/drawnJoins.ts#drawnEnd`, `app/src/map/pick.ts#topSeg`, `app/src/map/oneWayMarks.ts#*`,
  `app/src/map/networkLines.ts#planOf`, `app/src/map/ribbonSlots.ts#SlotStroke#shapeOf#sameStrokes#context#lineSlots`,
  `app/src/map/bandConstants.test.ts#*`, `app/src/map/strokeWidth.test.ts#*`, `app/src/map/drawnJoins.test.ts#*`,
  `app/src/map/ribbonSlots.test.ts#*`
- Read only: networkTypes.ts, strokeWidth.ts, railPolylines.ts. Overlap: T-7174 landing 2 (ribbonSlots.ts).

## Done command and tests
- L1: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `agent_cargo.py wasm`; the copied probe (`TW`
  pointed at the tree) `--pack` on the five saves plus Tashkent beside master's run: class A/A' places gone, nothing new.
  `node trainworld/checks/gates.mjs --change fix`. Budget: sim, no `--full` (no routes or capacity move).
- L2: `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/bandConstants.test.ts`,
  the same for `strokeWidth`, `drawnJoins`, `ribbonSlots`, `strokePost`; the probe with and without `--pack` beside
  master's; one game run on own Vite: Tashkent (`artifacts/trainworld/scratch/d-tash/trainsworld-tashkent-day-1.save`)
  at piece 23's cut and day-77 (`artifacts/trainworld/held-saves/saves/trainsworld-helsinki-day-77.save`) at
  `[24.8014, 59.4347]`, z15.3 and z15.8, beside master's, `tw.invariants()` read. `gates.mjs --change fix`.
- Fixtures: saves above (held saves and her Tashkent from docs/test-scenes.md); test shapes as named per landing.

## Estimate and builder
- Similar: T-7147 (sim rows and middles, +177 -54), T-7156 L2 (+233 -117, 102 min), T-7148 (+59 -27, about 32 min),
  T-7025 (+263 -98, 115 min with reviews).
- **L1 about 60 lines plus tests: 50-70 min, Gemini Neon. L2 about 80 lines plus tests: 80-95 min, Astra.** If L2
  runs long, split the unpacked fold out (the probe then shows which saves still need it) and land the rest.

VERDICT: simplest
