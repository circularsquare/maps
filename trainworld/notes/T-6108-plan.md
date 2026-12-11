# T-6108 plan: three-or-more track keeps the direction it was laid with

Written 12-10 against master 34cef941e plus tree t6080's uncommitted diff (T-6080 landing 2, under review). Read only,
nothing run. Paths under `trainworld/sim/src/track/` unless they start with `app/`. Her 12-10 yes (on
artifacts/trainworld/review/track-direction-by-count-2026-12-10.md): 3+ moves onto the double's rule, with a load step so
her saves run as now; single track keeps working its way out after edits. Rules: docs/track-rules.md R55, R12.

## Simplest model and invariant
- **Store once.** Every 2+ track holds its way in its record, laid (player arrow, else copied from the one track it
  carries on from, else the count's default) and changed after that only by a player act (direction setters, exact-stop
  flip, Add/Remove a track, running-side switch) or the load step. `set` says whose it is. Nothing is derived for 2+:
  `Network::bundle_ways`, Pass 2 and Pass 3 go.
- **Invariant (R55 for 2+):** no edit but a player act changes a 2+ track's way; a 2+ piece's `slot_ways` is its
  records' ways (held tracks both ways), always.
- **Load invariant:** a save below the new body level loads with every 3+ track and every single running what it ran
  (one corner, in Gaps).
- **Why nothing simpler.** No load step moves 3+ tracks in her saves; the vote behind a flag is a second rule. So the vote
  tracer stays only as the load step's reader, run once per old save, which is then written at the new level.
- **Why landing 1 first.** With votes gone, the lay-time copy is the only way a new 3+ track gets the ways of what it
  continues. T-6080's copy (`end_copied_ways`, a geometric re-guess of `bundle_pick`) misses two shapes the vote covers:
  a quad drawn from where two doubles meet side by side (t5186 part 2: W E W E; the default W W E E makes a flat
  crossing), and 3+ drawn off a reversed double's end (her 11-29 sentence, T-4758). Her rule (design2 pass 3) is "copy
  the track your end leads onto alone". The route op already writes those connections (`bundle_ends`,
  `pair_route_ends`), so the copy reads them instead of guessing.

**Update after Neon's check (notes/T-6108-check.md):** L1 is folded into T-6080 as `Network::carried_ways`
(notes/T-6080-design3.md), which tree t6080 now builds, including shape 2 (3+ off a reversed double's end). The L1
sections below are kept for the record. T-6108 is L2 alone, {after:T-6080}.

## Two landings (about 135 min, so split); Gemini Neon builds both
- **L1, new task "Laid track copies the tracks its ends are joined to" {after:T-6080}, about 50 min.** Fold it into
  T-6080's review round if that is still open. Votes stay on; nothing after laying changes.
- **L2, T-6108 {after:L1}, about 85 min.** Votes and Pass 3 go; the load step; tests and docs.

## L1 changes
- **wasm/route.rs#bundle_ends, #pair_route_ends** also report, per route end and drawn slot, the tracks that drawn end
  is paired with and each one's way in the drawn piece's a-to-b sense: `bundle_ends` from its `BundlePick::slots` /
  `BundleWiden::pairs`; `pair_route_ends` from `at` and its final `pairs`, inside the sketch it already makes.
- **wasm/route.rs#route_op_placed:** after `pair_route_ends`, one pass sets each untouched slot (`route_laid_ways` 0) of
  every drawn piece's `Op::Edge` record to the way of the one track its drawn-from end is paired with, else its
  drawn-to end's, else leaves the default, then `repair`. A bare end of a piece with as many tracks (no pairs; Auto's
  plain-joint rule, slot i onto slot i) counts as paired one to one. Single track copies nothing.
- **wasm/draw.rs:** `route_copied_ways`, `end_copied_ways` deleted; `laid_tracks` and `push_pieces` lose `copied`.
  `split_orig`, `shifted_orig` (route.rs) back to private. `route_slot_ways` reads the trial, which now holds the copy.
- **Tests** (bundle_ways_tests.rs; each asserts the drawn piece's record ways, which votes never touch, and no slot set):
  - `t6108_side_by_side_merge_copies_both_doubles`: t5186 part 2's shape lays W E W E.
  - `t6108_wider_track_off_a_reversed_double_copies_it`: t4993's bare-end shape with the double reversed by
    `set_tracks_way`; each quad slot holds the way of the double track `bundle_widen` pairs it with.
  - T-6080's two `t6080_*route_ways*`/`copied_ways*` tests pass unchanged (the pairs read equals the old copy there).

## L2 changes
- **bundle_ways.rs** keeps only the tracer (`node_at`, `through`, `says`, `node_says`, `unit`), `released` gone and
  "takes its way" read as membership of the load step's set. Deleted: `takes_way`, `auto_way_of`,
  `derive_bundle_ways`, `pin_old_bundle_ways`. New `Network::store_old_votes()`:
  1. A = every unset 3+ track; none: return. Touch all and derive (as `pin_old_bundle_ways` does).
  2. Old Pass 1: `derive_ways` over every run with `ignore` = A (A says nothing at Link ends). Keep each run's P1.
  3. Each unit through A (`unit`): its way, else as laid. That is what it ran (V).
  4. V written into A's records (`way`; `set` stays false; held tracks too, so after Construct they run V as they
     would have). A piece with no own ways first loses its partners so `repair` pairs by the bracket rule, as the
     compile did for voted ways (T-5186); then `repair`.
  5. `derive_ways` again (A read by V). Judged per `run_group`, as old Pass 3 did: a group whose old way was P1 (any
     run in it one-way after P1, or no run end Link-joined to an A track) and now runs otherwise is pinned to P1 (record
     way 1, 2 or 3, as `pin_station_runs` does). Returns tracks stored and runs pinned.
- **ways.rs:** `derive_linked_ways`, `single_way_ignoring` and every `infer_from_bundle` line deleted; `read_bundles`
  leaves `end_vote`, `link_vote`, `run_way`, `end_joined_away`, `merged_leg`, `group_ways`; `link_vote` reads every 2+
  track by `slot_ways`. `ignore` stays (only the load step passes a non-empty set); `derive_ways` takes it.
- **net/derive.rs#derive:** the Pass 2 and Pass 3 calls and their merge go. **net.rs, net/store.rs:** fields
  `bundle_ways`, `infer_from_bundle` go.
- **compile.rs:** `voted_ways` and `run_ways_of` deleted (readers call `tracks.ways(rh)`); `laid_ways` folded into
  `slot_ways` (now the same); `slot_way`, `piece_own_ways`, `compile_piece`'s pairs lose their voted branches.
- **tracks.rs:** `TrackRec::set` doc (unset 2+ runs its way as laid); `Tracks::pairs` doc drops T-4775's line;
  `Tracks::bracket_pairs` deleted (its one caller, compile.rs:499, is in the voted branch that goes; `store_old_votes`
  step 4 gets the bracket rule by clearing partners before `repair`).
- **save.rs, save/decode.rs:** `LAID_BODY_LEVEL = 14` ("below it a load stores what 3+ tracks ran",
  `store_old_votes`), `BODY_LEVEL` follows; no byte change. Below `SET_BODY_LEVEL` nothing (master's pin left every unset
  3+ track running as laid, now the rule); 11 to 13 run `store_old_votes()`. `sim/save-levels/T-6108.level`;
  `encode_level13` beside `encode_level12`.
- **app, comments only:** blueprintPick.ts#setTracks#autoTracks, stateRowsParts.ts:430, protocolState.ts:218.
- **Docs:** track-rules R55 row (automatic 2+ runs as laid, copied from what it continues; code `TrackRec::set` and the
  route.rs copy pass). track-and-service.md 6.1's "3+ tracks from what they connect to" paragraph: the one rule plus the
  load step. wiki/read/tracks.md: one sentence, only you change a double or wider track's direction after laying.
  DECISIONS: T-4758's line "at laying (copied); then only the player (T-6108, her 12-10)"; T-4775's marked superseded.
  code-map.md:23.
- **New tests:**
  - `t6108_a_level13_save_runs_as_it_did`: `quad(rh)` built in the tree runs default; `encode_level13` and a load give
    `[default(4,0), wx[0], wx[1], default(4,3)]`, no slot set, partners 0-1 and 2-3, a line W to E runs, then
    `same_after_load`. Part 2, `scene(rh)` + `connect` (T-4775's linked single): after the load the fed track runs east,
    unset, on both pieces, and the single's `edge_way` is its literal.
  - `t6108_wide_track_keeps_its_way_after_edits`: on `quad(rh)`, a single linked into a track, a double at its end
    reversed, then deleted: no quad way changes.
- **Expected rewrites (any other failure: stop and ask):** bundle_ways_tests.rs's five `t4775_*` (body 9 now loads as
  laid with nothing set; the linked single folds into part 2), `t4980_use_automatic_way...` loses its `auto_way_of`
  lines, `t4980_one_platform_pick...` renamed off "voted"; branch_tests.rs `t5121_pass3_way_inheritance...` (the single
  takes slot 1's way; a reversed double drawn on later changes neither; reload equal). conns_tests.rs t5186 and t4993
  pass through L1's copy.

## Readers (master grep, 12-10; owner in brackets)
- `takes_way` [goes]: bundle_ways.rs:51, :73, :214, :223; ways.rs:212, :218, :434.
- `bundle_ways`/`voted_ways` [`derive_bundle_ways`, goes]: compile.rs:221, :252, :278, :284, :292, :498; net.rs:1222;
  store.rs:93; bundle_ways.rs:208-250, :285; bundle_ways_tests.rs:95, :128, :134.
- `infer_from_bundle` [ways.rs, goes]: bundle_ways.rs:78; ways.rs:345, :376, :427, :430, :452, :454; net.rs:1218; store.rs:92.
- Pass calls: derive.rs:161, :163. `pin_old_bundle_ways`: decode.rs:1375. `auto_way_of`: snapshot.rs:433 (t6080 drops
  it; then tests only).
- `run_ways_of` [compile.rs]: compile.rs:309, :968; net/stations.rs:620; passing.rs:130; wasm/crossings.rs:242.
  `piece_own_ways`: snapshot.rs:414, bundle_ways_tests.rs:86, :135. `piece_shares_a_way`: validate.rs:305.
  `laid_ways` [folds into `slot_ways`]: compile.rs:220, :358; ways.rs:71, :102, :221; bundle_ways.rs:86;
  bundle_ways_tests.rs:213, :220; conns_tests.rs:253; oneleg_tests.rs:776.
- L1: `route_copied_ways` one call (route.rs, t6080); `laid_tracks`: draw.rs#push_pieces, stroke.rs:836.

## Deletes
- L1: `route_copied_ways`, `end_copied_ways`, `copied` params, `pub(super)` on `split_orig`/`shifted_orig`.
- L2: Pass 2 (`derive_bundle_ways`, `takes_way`, `released`, `auto_way_of`), Pass 3 (`derive_linked_ways`,
  `infer_from_bundle`, `read_bundles`), `Network::bundle_ways`, `voted_ways`, `run_ways_of`, `single_way_ignoring`,
  `laid_ways`, `pin_old_bundle_ways`, `Tracks::bracket_pairs`, three voted branches. About 350 lines out, 80 in.

## What the player will see
Track of three or more tracks behaves like double track: it starts with the directions of the tracks it carries on from
(the arrows under Advanced show them before you place it), and after that only you change them. Drawing a single into
one of its tracks, or reversing a double at its end, no longer turns its tracks around. A quad drawn from where two
doubles meet side by side starts with each double's directions, with no flat crossing. Shift-right-click on a wide
track's arrow gives the count's usual pattern, not what it joins. Single track still works its direction out after
every edit. Saves load running exactly as now. Changelog, L2 only: "Track of three or more tracks keeps the directions
it was laid with; joining track to it later no longer turns them." L1 is part of T-6080's unreleased arrows. No new
player text. Her 12-10 yes is the ack.

## Edit time and derived state
- L2 removes per-edit work (no unit tracing, no Pass 3); L1 adds none (pairs read in `pair_route_ends`' own sketch).
  Load: a body 11-13 save with an unset 3+ track pays one extra full derive and two single-way passes, once. **perf_bench's
  NYC save is probably below 14, so every bench load pays it** until re-saved: know this before reading a load figure.
- Derived state: none added; `bundle_ways`, `infer_from_bundle` removed. An unset 2+ track's way is stored, owner
  `Tracks` (`laid_tracks`, the L1 copy pass, `set_slot_way`, Add/Remove, `mirror_ways`, `store_old_votes`).

## Production files
- **L1:** trainworld/sim/src/track/wasm/route.rs#route_op_placed#bundle_ends#pair_route_ends#split_orig#shifted_orig,
  trainworld/sim/src/track/wasm/draw.rs#push_pieces#laid_tracks#route_copied_ways#end_copied_ways,
  trainworld/sim/src/track/wasm/stroke.rs#ghost_tangent, trainworld/sim/src/track/wasm/bundle_ways_tests.rs#*
- **L2:** trainworld/sim/src/track/bundle_ways.rs#*, trainworld/sim/src/track/ways.rs#*,
  trainworld/sim/src/track/compile.rs#slot_ways#slot_way#laid_ways#voted_ways#piece_own_ways#run_ways_of#piece_shares_a_way#built_share#compile_piece,
  trainworld/sim/src/track/net/derive.rs#derive, trainworld/sim/src/track/net.rs#Network, trainworld/sim/src/track/net/store.rs#*,
  trainworld/sim/src/track/net/stations.rs#*, trainworld/sim/src/track/passing.rs#passing_tracks,
  trainworld/sim/src/track/wasm/crossings.rs#*, trainworld/sim/src/track/wasm/snapshot.rs#*,
  trainworld/sim/src/track/tracks.rs#TrackRec#pairs#bracket_pairs, trainworld/sim/src/track/save.rs#*, trainworld/sim/src/track/save/decode.rs#*,
  trainworld/sim/src/track/save/encode.rs#encode_level13, trainworld/sim/save-levels/T-6108.level,
  trainworld/sim/src/track/wasm/bundle_ways_tests.rs#*, trainworld/sim/src/track/wasm/branch_tests.rs#t5121_pass3_way_inheritance_is_order_independent,
  trainworld/sim/src/track/wasm/conns_tests.rs#*, trainworld/sim/src/track/wasm/oneleg_tests.rs#*,
  trainworld/app/src/game/blueprintPick.ts#setTracks#autoTracks, trainworld/app/src/workers/stateRowsParts.ts#*,
  trainworld/app/src/workers/protocolState.ts#*; docs/track-rules.md, docs/track-and-service.md, docs/code-map.md,
  wiki/read/tracks.md, DECISIONS.md
- **Overlap:** t5862 (save.rs, decode.rs, net.rs, store.rs, stations.rs, validate.rs): L2 after it lands; whoever lands
  second renumbers the body level. t6081 (route.rs): L1 after it or rebase. t5900 (stations.rs): one reader line.

## Done command, fixtures, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (L1: plain `test`), `npm run check --prefix
  trainworld/app`, `agent_cargo.py wasm` then `node trainworld/checks/boot-smoke.mjs --city nyc`, `node
  trainworld/checks/gates.mjs --change feature`. L2 also the save checks and `agent_cargo.py test
  t5531_real_saves_hold_invariants -- --ignored --nocapture`, printing `store_old_votes`' counts per real save.
- **Stop rule (L2):** the orchestrator's landing figure diff on the real NYC save against master in the same run: total
  rail trips and every line's riders identical. Any difference is a load-step miss: stop and report the lines.
- Fixtures: `quad(rh)`, `same_after_load` (bundle_ways_tests.rs); `scene(rh)`/`connect` (connect_tests.rs); the t5186
  merge and t4993 shapes (conns_tests.rs). A shape that doesn't reproduce in 2 runs: stop and report it.
- Budget: "Trip figures, sim". No edit_bench (L2 only removes work).

## Estimate
- Similar: T-4775 built the vote in 87 + 38 min; T-6082 (+44/-53) about 30 min of runs; T-5687 deleted 1230 lines in
  one run. **L1 about 50 min** (+60/-90, two tests). **L2 about 85 min** (+80/-350, three tests, eight rewrites, docs).

## Gaps and unsure
- Load corner: a single that took its way from an unset 3+ track (old Pass 3) and also has a Left/Right join to another
  whose vote differed from its laid way now reads the vote there. Not pinned; the printed counts and the NYC diff show a miss.
- Assumed `nearest_pairs` pairs each quad track one to one in t5186 part 2 (the vote can only give W E W E that way);
  if L1's test shows otherwise, stop and report the pairs.
- T-6069 no longer needs `auto_way_of`: pale is `!set`, the arrow is `slot_ways`. T-6081's whole-unit fallback question
  goes away.

VERDICT: simplest (each 2+ track stores its way once, copied at laying from the connections the route itself writes;
the vote survives only as a one-time load reader)
