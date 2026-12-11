# T-6181 plan: tracks within 70 m count as beside each other (landing 2 of notes/T-6163-design.md)

Written 12-11 against master 92b79f415 (T-6163 landing 1, 6d61bddc4, behind `PACK_LINES`). Read-only; nothing here was
run. Paths are under `trainworld/app/src/map/` unless they start with `trainworld/`. One landing, one Opus run.
Revised 12-11 after Neon's check (notes/T-6181-check.md, PASS WITH FIXES): all three gaps taken, marked "(check)".

## Simplest model and invariant
- **Invariant (I-hold):** with the pack on, two tracks that are beside each other (a raw record within 20 m, the same way,
  kept by the 200 m graze rule) stay beside, both ways along either track through plain joints, at every sample that is
  within 70 m (`SPAN_M`) of the other track's pieces and within 25 degrees of its way (`COS_MIN`), up to 2 km
  (`HOLD_RUN_M`), until the first sample that isn't; both tracks see it at the same places. With the pack off, nothing
  changes.
- **Stored once, nothing to repair.** `steadyBeside` (T-6079) already owns "beside" once per pair, for every drawing
  reader. A held sample is one more of its fills (`Own.fills`), written and mirrored onto the partner exactly as a held
  gap's are, and kept current by the same dirty sets (`consultedBy`, `fillTo`, the `HOLD_RUN_M` window). No new state.
- **Why 70 m:** a pack never spans more than `SPAN_M` (ribbonSlots.ts `placeAt`), so a link held further could change
  nothing drawn. That is the reason, so the hold reads `SPAN_M`; no new constant.
- **Why not the design's literal "HOLD 1.5 to 3.5" in `recordsOf`** (the design names steadyBeside's hold as the model):
  - `recordsOf`'s hold runs inside one edge (its `held` block), so it resets at every joint. With a 20-70 m band, joints
    inside a splay are common (her Times Sq pieces end at stations and switches); carrying it needs the track walk
    only `steadyBeside` has.
  - The schematic reads the raw records unsteadied (clockPost.ts `besideSamples` into `diagramGraph`, ui-map.md); a 70 m
    raw hold changes the schematic.
  - The pack-off path must draw exactly as master (her 12-11 switch); raw records are shared by both paths.
  - It widens the raw search on every edit 2.3x (reach 30 to 70 m; `recordsOf`'s grid cells and the `redo` boxes grow).
- **Why nothing simpler:** raising `CORRIDOR_M` to 70 links tracks on parallel streets that never came close. Not
  holding leaves her Times Sq N/R link ending at 30 m while its pack is still merged, which is the swing.

## Changes
- **corridors.ts `steadyBeside`**
  - New last argument: the hold reach in metres, default 0 (off: today's result bit for bit).
  - `Steady` records the reach it was made with; a call with another reach works out whole (as `!old` does now).
  - `nearest` takes its reach (m) and a least cosine. The gap fill passes `HOLD_M` and none (as today); the hold passes
    the reach and `COS_MIN`.
  - `ownOf`, in the per-partner-track loop after the gap scan: from each end of a run of window samples that see the
    track (`at`), step outward along the window, each way, while `nearest` finds the track within the reach and the
    angle, stopping at the first sample that fails, at a sample that sees the track again, or at the window's end. Each
    such sample inside e's own range (e0..e1) gets a fill, as a gap's does. A graze's records never start a hold
    (`sees` holds only stretches `settle` kept).
  - (check) The walk sums `wLen` and stops past `HOLD_RUN_M`, as the gap scan does: the window alone would let a hold
    run past 2 km, depend on where pieces are cut, and outrun `R`'s `HOLD_RUN_M` reach.
  - (check) Per track, the window samples the gap scan already filled are marked; a hold stops at one (the gap's fill
    stands), so no sample is probed or filled twice, a 50-70 m gap reached from both ends included.
  - (check) The track's pieces go into `consulted` when a hold walk starts, before its first `nearest` (as the gap scan
    does): a failed probe must still dirty e when the partner later bends in.
  - A track that ends: its lines' strokes end there too, so `placeAt` never packs them past it; no end test.
- **lineBands.ts `bands`:** the `steadyBeside` call passes `pack ? SPAN_M : 0`. `PACK_LINES` stays read in one place;
  the band memo's mode string already carries `pack`.
- **ribbonSlots.test.ts shape 19:** see Tests. **corridors.test.ts:** new cases 7-9.
- **trainworld/docs/ui-map.md** "Tracks side by side": one sentence in the dev/8800 part: with the pack on, a pair once
  beside stays beside through plain joints out to 70 m and 25 degrees, up to 2 km, so a group opens up as its tracks
  part. Track rule row R39 (docs/track-rules.md) is the one enforced; its text is unchanged.

## Readers, from a search (each with its one owner)
- **`steadyBeside` (owner: corridors.ts):** lineBands.ts:801 (the only app caller); corridors.test.ts:47, :76, :77, :95,
  :96 (default reach 0: cases 1-6 test the off path unchanged).
- **Its output `Beside.edges` / `.pair` (owner: `steadyBeside`):** lineBands.ts:802 `samples` into `RibbonRead.samples`
  (lineBands.ts:1221), read at ribbonSlots.ts:118, :123, :273, :361; lineBands.ts:824 and :1186 (`beside.pair`: the
  T-2058 pair order sums offsets over every beside place, held places included).
- **Raw `besideSamples` (owner: corridors.ts `besideSamples`, unchanged):** clockPost.ts:91 and checks/diagram-saves.mjs:78
  (the schematic, `diagramGraph` at diagram/graph.ts:203-246 with `NEAR_M` 35 m); corridors.test.ts:45, :76-96.
- **`nearest` (owner: `steadyBeside`'s `ownOf`):** corridors.ts:993 (gap fill), plus the new hold.
- **`SPAN_M` (owner: bandConstants.ts:41):** lineBands.ts:15, :1049; ribbonSlots.ts:9, :282; now also the hold reach.
- **`COS_MIN` (owner: corridors.ts:17):** corridors.ts:546 (`recordsOf`), now also the hold.
- **`PACK_LINES` (owner: lineBands.ts:25):** lineBands.ts:68, then `pack` at :518, :1042, :1049, :1221, and the new call.
- **`BesideState.steady` (owner: corridors.ts:173-175):** corridors.ts:729-731 only.

## Deletes
- ribbonSlots.test.ts shape 19: the pack-moves-only filter (`A.before === B.after && A.after === B.before`) and the
  comment's "(Where a walk ends with its lines still packed ... a line still eases on its own ...)".
- No production code goes. `recordsOf`'s 30 m `HOLD` stays: the schematic and the pack-off path read it. Once her word
  retires the switch (design landing 4), the drawing's only hold is this one and `HOLD` is the schematic's alone; name
  that in the report for the code health review.

## What the player will see
In dev builds and on 8800 only: at Times Square's north end the yellow N/R pair no longer swings out and back where its
tracks part from the 1/2/3 tracks; the eight lines open up together as the tracks spread. Elsewhere, lines whose tracks
once ran within 20 m stay one group while the tracks are within 70 m, so they part with their tracks instead of
stepping. In a published build nothing changes. No new player text; no changelog item (behind the switch; the design's
landing 4 writes it).

## Edit time
- No whole-world scan in a loop. The hold walks e's own `HOLD_RUN_M` window, which `ownOf` already builds for gaps, and
  calls `nearest` once per held sample against one partner track's pieces (box-filtered). No cache skipped; the dirty
  set `R` is unchanged, since its `HOLD_RUN_M` reach along plain joints already covers every window, and `consulted`
  covers the partner's geometry.
- Costs that do grow: more fills (5 numbers per held sample, and a new samples copy for an edge that gets one), and wider
  walks, so `lineBands` orders and `ribbonSlots` see more lines per place (the design's accepted "likely slows edits").
  The whole build at load pays the same per run end.
- **edit_bench (orchestrator's Sonnet builder, under `bench_hold.ps1`):** NYC on this tree and on master in the same
  session, both dev Vites (pack on; edit_bench starts its own). Compare each action's shows and built medians. Her rule:
  a figure at least twice master's goes to her at once; anything smaller is noted.

## Derived state
None new. The held samples are `steadyBeside`'s fills, kept in sync where gap fills are (`ownOf` for edges in `R`,
mirrored by `outOf`, indexed in `fillTo` and `consultedBy`). `Steady` gains the reach it was made with, so a different
reach is a whole call.

## Tests (each test-first where it can fail on master)
- **ribbonSlots.test.ts shape 19, "no swing" on every step:** join each line's strokes into its chain in travel order
  (1/1X's two pieces, joint at 178 m, are one chain). For every run of eased knots between two clear knots, the drawn
  place at line widths 11 and 27 m stays between the two clear knots' places within 1 m; at least one step is checked
  per line that steps. Write it first and run it on master's corridors: it must fail at N/R's link-end step (T-6163.md
  measured up to 8 m). If it passes on master, stop: it doesn't see the swing.
- **corridors.test.ts** (its `edge` helper, new rows; reach `SPAN_M` passed to `steadyBeside`):
  - 7: two tracks 12 m apart for 600 m, then one splays 0.25 m a metre (14 degrees) to 100 m, cut into a new piece
    where they are 40 m apart (a plain joint). With the reach, both tracks see each other to within one sample of
    where they are 70 m apart, the new piece included; past it, not. With reach 0, the new piece sees nothing.
  - 8: the same splay at 0.6 m a metre (31 degrees): nothing held past the raw records.
  - 9: case 7's new piece bent out to 80 m earlier: the call with `changes` equals a whole pass, samples and pairs, as
    case 5 checks. (check) Then bent back in to 60 m, then deleted: each call equals a whole pass too. t4153-net runs
    the pack off, so these are the only kept-vs-whole checks of the hold besides the game run below.
- Unchanged: shapes 1-18 and 20 pass (dev default, pack on); corridors cases 1-6 pass (reach 0).

## Done command
- `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts`
- `npx vite-node src/map/corridors.test.ts` (from `trainworld/app`)
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/t4153-net.mjs 2 12 artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save --traffic`
  (a production build, pack off: proves the off path unchanged; kept-vs-whole with the pack on is the unit tests' `check`)
- One game run (budget "App logic", no benchmark in the tree): her day-506 save on the tree's Vite, Times Sq north at
  z15, as `artifacts/trainworld/review/t6181-tsq.png`. (check) Opened with `?patch=check` (pack on in dev), with one
  track edit near Times Sq: no patch-check difference in the console.
- `node trainworld/checks/gates.mjs --change feature`
- Stop rules: shape 19's new assertion failing on master then passing; any other shape or corridors case failing (stop
  and report it, per CLAUDE.md); t4153-net differing from master's pass; edit_bench as above.

## Production files (`--files`)
- trainworld/app/src/map/corridors.ts#steadyBeside#Steady
- trainworld/app/src/map/lineBands.ts#bands
- trainworld/app/src/map/ribbonSlots.test.ts#* (one script; only shape 19's block)
- trainworld/app/src/map/corridors.test.ts#* (one script; cases 7-9 appended)
- trainworld/docs/ui-map.md
- Overlap: no open tree (fd6150a, t5900, t6179, t6183, t6191) touches these files.

## Estimate and builder
- Similar: T-6079 (`steadyBeside` itself, +392 lines) took 33 min over two Opus runs; T-6163 landing 1 (+98/-39) took
  26 min. This is about 40 production lines and 80 test lines, plus a test-first run.
- **45-60 min, Opus** (as the task says), plus the orchestrator's edit_bench builder.

VERDICT: simplest (simpler than the design's literal reading: the hold joins `steadyBeside`'s existing fills instead of
widening the raw records, so the schematic, the pack-off path and the raw search stay as they are)
