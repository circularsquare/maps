# T-7054 design: station direction on big track bundles is right (redo after the failed review)

Read-only design round, 12-19, against master 72e3cc8b7. Inputs: the tree t7054's diff, the review
`artifacts/trainworld/claude-reviews/t7054-code.md` (FAIL), and docs/track-rules.md R17. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/` or `app/`. Nothing here was run.

**Differs from the task text (9c):** the task says platform_one_way is wrong on "odd bundles of 3 or more". For 3
tracks the only slot that differs is the middle, which is laid two-way, and this plan keeps its direction as today
(no change on any save). The real fault is narrower: a held track (an old track running both ways until Construct
while its piece is widened) gets its platform direction from a half-split guess instead of the way it is laid.

## Simplest model and invariant
- **Invariant: a single by-track platform serves the way its track is laid (the record's way, else
  `default_way`), held or not. Only a track laid two-way falls back to today's pick.**
- One owner for "the way a slot is laid": a new `Tracks::way(slot, right_hand)` (record way, else `default_way`).
  `Tracks::ways` and `Tracks::run_ways` map over it; `Network::laid_way(e, slot)` is `slot_way` without the held
  branch (single track still from `edge_way`), and `Network::slot_way` becomes "held: both, else `laid_way`".
- `platform_one_way` reads `laid_way` instead of `slot_way`. That is the whole fix: the `default_way` fallback the
  tree added is not needed, because it only rebuilt the laid way after reading the running way.
- Fixes both review findings at once: held slots whose bundle-half guess differs from their laid way (finding 1's
  intended part), and a held slot with its own way (finding 2), where the old code ignored `rec.way`. In play both
  come from one shape: a held loop track (`loop_tracks`) widened to 3+ tracks, which writes the old track's own way.
- **Two-way laid track** (middle of an odd bundle, or a widened single that stayed two-way): keeps the existing line
  `(2 * slot >= k) == right_hand ? along : 3 - along`, unchanged. `station_one` cannot say "serves both", and any
  other single pick changes saved stations, since `station_one` is re-derived on every load (decode.rs:610).
- Nothing simpler: reading `Tracks::ways` directly in platform_one_way needs a second single-track branch beside
  `slot_way`'s; splitting `slot_way` keeps one.
- Track rules: rows added 0, removed 0. R17's tests column gains the new test name. R17 ("serves one direction only
  when every track it touches runs one way") is already not met for the two-way case; that goes to Anita below, not
  into the row.

## What survives from the tree
| Hunk | Keep? | Why |
|---|---|---|
| `net/stations.rs` platform_one_way, `default_way` fallback | **Drop** | replaced by the `laid_way` read; the fallback changed the 3-track middle on saves |
| `tracks.rs` `Tracks::new` partners via `t.pairs(t.ways(true))` | **Keep** | review PASS, identical partners n = 1-16 both sides |
| `wasm/bundle_ways_tests.rs` first hunk (Tracks::new partners, pinned p(1)..p(6)) | **Keep** | pins explicit values |
| `wasm/bundle_ways_tests.rs` second hunk (platform on a laid two-way bundle, expected from `default_way`) | **Drop** | tests the dropped fallback with the code's own function |
| `wasm/oneway.rs` `default_track_way` export | **Keep** | the parity test needs it |
| `app/src/game/trackShare.test.ts` (untracked) | **Keep**, once it runs | must compare `defaultWayFor` with `default_track_way` for n 1-16, every slot, both sides; needs the tree's WASM rebuilt |
| everything else in `git diff master` (SPEC, attractions, handoff...) | not the tree's | master moved on; bring the tree up to master through `checks/agent-tree.mjs` first |

## Readers (grep on master)
Owner of the laid way: `Tracks::way` (new). Owner of the running way: `Network::slot_way`.
- `Network::slot_way` (compile.rs:328), stays the running way: net/stations.rs:216 (moves to `laid_way`),
  stubturn.rs:98, stubturn.rs:101, tracks.rs:523.
- record-else-default copies folded into `Tracks::way`: tracks.rs:228 (`ways`), tracks.rs:238 (`run_ways`),
  compile.rs:346 (`slot_way`), net/conns.rs:1598 (`partner_way`, 2+ branch only; optional, same rule).
- `default_way` other readers, untouched: tracks.rs:261, :334, :537; save/decode.rs:538; wasm/crossings.rs:374;
  wasm/crossovers.rs:941; ways.rs:342.
- `platform_one_way` (net/stations.rs:200) is read only through `one_way_of` -> `station_one` / `station_one_built`:
  net/stations.rs:286, :307 (`anchor_followed`, station price), :341, :441, :820 (`one_side`); net/store.rs:799;
  net/xo_room.rs:71; save/encode.rs:184, :275, :283; save/decode.rs:610; wasm/joins.rs:47; wasm/links.rs:1432;
  wasm/onetrack.rs:89.
- `one_side` (which trains stop): perdir.rs:35, :82, :147, :204; runs.rs:850; net/validate.rs:608;
  save/migrate_runs.rs:64, :80; service/build.rs:126, :143; wasm/flip.rs:29; wasm/kept.rs:377; wasm/lines.rs:1739;
  wasm/onetrack.rs:66, :91, :98, :212, :245; wasm/platforms.rs:46; world/load.rs:762.
- `defaultWayFor` (TS copy, kept, parity-tested): app/src/game/trackShare.ts:12, :31; app/src/game/oneTrack.ts:29;
  app/src/ui/ToolBar.tsx:105.
- `Tracks::new` partners (unchanged values): save/decode.rs:290, :522, :575; net/store.rs:480; net/edit.rs:377;
  tracks.rs:179; wasm.rs:671; wasm/crossings.rs:835; wasm/draw.rs:635, :760.
- Where held tracks come from (check 12-19, verified): only `loop_tracks` (loops.rs:352, the station tool's passing
  loop on built single: old track held two-way, new one planned) and old saves (`legacy_held_single` in tests);
  `add_track` keeps the flag through `widening_recs` (tracks.rs:520), which also writes each old track's laid way.
  Saves keep it: encode.rs:332/343 writes `holds(s)`, decode.rs:542-550 restores it while a planned track is beside.

## Deletes
- The `default_way` fallback block and the `default_way` import in net/stations.rs (tree only).
- The tree's second test hunk in wasm/bundle_ways_tests.rs.
- The three inline "record way, else default_way" expressions (tracks.rs `ways`, `run_ways`; compile.rs
  `slot_way`), and conns.rs `partner_way`'s 2+ branch, each replaced by `Tracks::way`.

## What the player will see
Only one shape changes: an unbuilt passing loop at a station on built single track (the old track held two-way
until Construct), then widened to 3 or more tracks with Add a track before Construct, with a one-platform station on
the old track. Today that station serves the direction of the bundle half its track is in, which can be the
opposite of the way the track runs after Construct, so it flips at the widening and again at Construct. After this
it serves its track's laid way from the start; nothing flips. On a 2-track loop (no widening) both give the same
answer. Held flags are saved, so a save holding that shape loads with the corrected direction; that counts as
plainly wrong today (the platform serves the way its own track won't run), so the build fixes it rather than keeping
it. `held-saves.mjs` shows whether any of her saves hold the shape; if one changes, that goes to Anita before
landing. No new strings, no changelog item (too rare and fiddly to describe).

## Not asked for
- Ask Anita: a single platform on a track that runs both ways (the middle track of a 3-track bundle) serves only one
  direction today, picked by which half of the bundle it is in. The track rules say it should serve both. Should it
  serve both (existing saves with such a station would gain stops in the other direction), or stay as it is?
  This plan keeps it as it is; a yes is its own task.

## Edit time
No new scans. `Tracks::way` is one record read; platform_one_way drops the `holds` call (`any_planned`, a walk over
the piece's tracks). `Tracks::new` gains two small allocations per call (review: doesn't matter).

## Derived state
None new. `station_one` stays derived on read.

## Production files
- `trainworld/sim/src/track/tracks.rs#Tracks::new#Tracks::way#Tracks::ways#Tracks::run_ways`
- `trainworld/sim/src/track/compile.rs#Network::slot_way#Network::laid_way`
- `trainworld/sim/src/track/net/stations.rs#platform_one_way`
- `trainworld/sim/src/track/net/conns.rs#partner_way`
- `trainworld/sim/src/track/wasm/oneway.rs#default_track_way`
- `trainworld/sim/src/track/wasm/bundle_ways_tests.rs#t6108_wide_track_keeps_its_way_after_edits#t7054_held_track_platform_keeps_its_way`
- `trainworld/app/src/game/trackShare.test.ts#*`
- `trainworld/docs/track-rules.md` (R17 tests column only)

## Tests
- **New `t7054_held_track_platform_keeps_its_way`** (bundle_ways_tests.rs). `add_track` alone never sets `held`
  (t4520 asserts `!holds`), so the fixture is passloop_tests.rs `on_built_track_the_loop_waits_for_construct`:
  built single, the station tool's loop makes the old track held. Widen that piece with `add_track` to 3 and to 6
  tracks and assert `edge_recs[e].holds(slot)` for the old track before anything else. Then place one platform by
  pointer on the held track, away from the loop station (`add_station_as`, as
  `t4980_one_platform_pick_on_quad_reads_slot_way` does). Must show, both running sides: `station_one` in the
  blueprint equals `station_one` after a save and load (still held), equals `station_one` after `construct_all`,
  and matches that slot's `slot_ways` after Construct. Expected values never come from `default_way`.
- Same test, the held track given its own way before widening (`set_tracks_way` on the existing piece, not
  `set_route_ways`, which only sets up the next `add_route`): the blueprint direction follows that way (finding 2).
- Same test, the 3-track middle (laid two-way), both sides, drawn east and drawn west: `station_one` equals
  master's four values. Stop rule: read them on master in the same run first and pin those numbers; if the tree
  differs, the fix is wrong.
- `trackShare.test.ts`: load the track WASM as `app/src/map/ghostLocal.test.ts` does, then `defaultWayFor` equals
  `default_track_way` for n 1-16, every slot, both sides.

## Done command
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `agent_cargo.py wasm`, then
`npm run test:ts --prefix trainworld/app src/game/trackShare.test.ts`, `npm run check --prefix trainworld/app`,
`node trainworld/checks/track-rules.mjs`, `node trainworld/checks/held-saves.mjs` (held flags are saved, so a
saved blueprint loop widened to 3+ tracks loads with the corrected direction; stop rule: any route change against
its pins goes in the report for Anita, never re-pinned), `node trainworld/checks/gates.mjs --change fix`. No
benchmarks.

## Estimate and builder
About 55 minutes, Gemini Neon: three small Rust folds, one test on an existing fixture, one WASM build, the TS
test already written, and one held-saves run. The tree's first run lost its time on a test laying track the wrong
way; the fixture above makes a held track the game's way.

VERDICT: simplest
