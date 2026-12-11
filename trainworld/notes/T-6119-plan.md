# T-6119 plan: an exact-stop click doesn't set a track's direction

**Call mid-build (12-11 ~08:30, orchestrator 6, from artifacts/trainworld/claude-reviews/t6119-stub-leg.md, Opus):** a line
"uses" an opening only if its path would stop running once the opening is closed, checked with `Network::path_runs`
(net/validate.rs), never a second copy of the stub-turn rule. In `close_ops`: clear every bit no pinned exact stop
needs and apply that batch; for each line whose path or back path ran a cleared bit, check `path_runs`; re-open the bits
under any path that fails, as a second batch in the same undo record. `is_stub_leg_without_open` and its change to
`used_openings` go. This covers stub turns and shunt reversals alike; `t6119_rider_keeps_it_open` still holds.

**Call mid-build (12-11 ~09:15, orchestrator 8, from the code-written review artifacts/trainworld/claude-reviews/t6119b-code-written.md
finding 3, Opus):** a single linked to an opened slot takes its way from it, so a line can depend on an opening without
running the cleared bits. The re-check covers every passing run that touches any piece the clear changed, and a run
that fails without touching a cleared bit re-opens every corridor cleared in that edit (errs on keeping openings).
Finding 4 (that re-open is coarse) is accepted.

Written 12-11 against master 522372a2e (T-6080 landing A). Read only, nothing run. Paths under `trainworld/sim/src/track/`.
Rules: docs/track-rules.md R55, D5 (her 12-10: "it should only really be 'set' if you clicked an arrow").

## Simplest model and invariant
- **Two facts, each stored once.** `TrackRec::way` is the way a 2+ track was laid (arrow, copy or default; after T-6108
  every 2+ track runs it as laid) and only laying or a player act writes it. A new `TrackRec::opened: u8` holds the
  directions an exact-stop click opened on an automatic track (WAY bits beyond its laid way). `set` is written only by
  player direction acts, which clear `opened`.
- **Invariant (R55 + D5):** a 2+ track runs `way | opened` (held tracks both ways); `opened` is 0 on single and set
  tracks; after every forward edit, every bit of `opened` is *used* somewhere on that track's corridor as it is now
  (the stretch `corridor_trace` walks, the unit a click opens). Used: a live rail line's path or back path runs it, or
  an exact line's pinned stop has its place there needing it (a line with one stop, or broken, has no path yet). Only a
  stop click sets bits; one step clears them.
- **Honestly, this is stored state with a repair step** (the check's point 3): `opened` mirrors line use, and
  `close_ops` keeps it in step. It is chosen over deriving because deriving breaks a case (next section).
- **Why it can't fall out of R55.** R55 re-derives only singles (from their ends). A double, and after T-6108 any 2+
  track, keeps its stored way until a player act, by T-6080's and T-6108's invariant. So "goes back once no line uses
  it" needs either a derived layer or a step that clears it. The single beyond (her 859-861) does fall out: it follows
  the double's slot once that runs one way again.
- **Why not derive from routes.** Routes are checked against track ways, so a way derived from routes lets any stale
  route hold its own direction open, and the router needs the opening before the route exists (the click's sketch).

## Why not derive openings from exact lines' pinned stops (the check's "simpler, on the edge")
It would drop the field, the save level, the struct-literal edits and `close_ops`, and handle one-stop lines and cut
corridors by recomputing. It fails one case her rule covers:
- **Another line rides the opening.** Exact line A clicks slot 0 against its way; the corridor opens. Line B (any
  line, exact or not, with no stop there) is later drawn or rerouted and takes slot 0 the opened way, because it is
  shorter. A moves its stop to the right platform. Derived from picks, the opening vanishes inside `derive()` with no
  op: B's stored route now runs against slot 0, B breaks, and no edit touched B (`affected_lines` reads the op's
  pieces, which were A's line only). Her rule is "goes back once **no line uses it**": B uses it, so it must stay, and
  rule precedence 2 (other lines' routes stay put) says the same. Patching that means deriving from picks or routes,
  and routes are the circular case above.
- Lesser costs, not deciding: it re-adds a per-piece derived map (the `bundle_ways` shape T-6108 deletes), it needs
  every exact line's pinned stops checked on each derive, and the click must still store its pairs (`way_conns`).
So storing `opened` stays; the use test counts pinned stops too, which keeps the one gain the derived model had (a
one-stop or broken exact line holds its opening).
- **Why not reuse `way` with `set` off (no new field).** The click overwrites the laid way, so nothing knows what to go
  back to: after T-6080 B an A A double opened and then unused can't be told from a default one, and a copy (B) of an
  opened track would copy the opening onto new track where no step ever clears it.

## Changes
- **tracks.rs**
  - `TrackRec::opened` (doc: WAY bits an exact stop opened, cleared once no line runs them; 0 on single and set tracks).
    `TrackRec::set` doc: drop "an exact-stop flip".
  - New `Tracks::run_ways(rh)`: `ways` with `opened` OR'd in and held tracks both ways: the one owner of what a 2+ track
    runs. `Tracks::ways` stays the laid way, so every caller that writes ways back (`repair`, `set_slot_way`,
    `widened`, `without`, `passing_tracks`, `segment_ops`, `file_tracks`) keeps laid ways and never bakes in an opening.
  - `set_slot_way` clears the slot's `opened` (a player act decides). `repair` clears it where `n < 2` and on set
    tracks. `reversed` and `mirror_ways` turn `opened` as they turn `way`. `keep_one` clears it (single track). `own_ways`
    counts a track with `opened` (it draws track by track, as today's flip did).
- **compile.rs, written against master after T-6108 L2** (which folds `laid_ways` into `slot_ways` and deletes
  `run_ways_of`, its readers calling `tracks.ways(rh)`): `slot_ways` and `slot_way` read `run_ways`; the readers that
  T-6108 moves off `run_ways_of` and that mean "what trains run" call `run_ways` instead of `ways` (compile.rs
  `piece_shares_a_way` and the one at :968, net/stations.rs:620, passing.rs:130, wasm/crossings.rs:242; T-6108's
  reader list). `compile_piece` pairs an opened two-way track with itself, as it does a held one; the others keep
  their record partners. Prices stay on laid ways: `edge_share` already reads `recs.ways`, and `built_share` (today
  `self.laid_ways(e)`, :358) must read `recs.ways(rh)` too, so a stop click never moves a built value.
- **net/corridor.rs:** `corridor_trace` moves here from platforms.rs as `Network::corridor_trace` (one owner; the click
  and the clearing step walk the same unit). One helper beside it, `Network::used_openings(want) -> set`: given the
  (piece, key, dir) entries to judge, one pass over live rail lines marks those that a path or back path runs
  (`lines_on_edge` indexes run 0 only, derive.rs:459, so the pass reads `line_path` and `line_back` itself) or that an
  exact line's pinned stop needs (`place_track` of each pinned `RunStop` with a place, turned to an entry). It runs
  only when `close_ops` has a candidate with `opened`, so its cost is paid on rare edits.
- **wasm/platforms.rs `flex_way_ops_for`:** for each corridor track not already running the clicked way, OR it into
  `opened` (turned per walked sense); no `set`, never removes a direction. `place_flexible` unchanged (a corridor
  holding a set track still refuses).
- **wasm/oneway.rs `way_conns`:** "was" and "now" compare `run_ways`, so an opening still adds the pairs it needs.
- **world/reroute.rs:** new `TrackWorld::close_ops(&inv) -> Vec<Op>`, run in `apply_rerouted_inner` after the line
  passes (after `via_ops`, before the T-4048 apart step), applied like the other follow-up batches so undo carries it.
  Candidates: pieces named in the edit's inverse (each `Op::Line`'s old path and back path, each `Op::Edge` id), plus
  every live 2+ piece at the end nodes of those `Op::Edge` pieces, old ends (from the inverse's data) and new. For each
  candidate track with `opened`, walk its corridor as it is now; a bit used nowhere on it (`used_openings`, turned per
  walked sense) is cleared on every corridor piece. Pairs added by the opening stay (as "Use automatic way" leaves
  them today).
  - **A cut corridor** (a piece deleted or split mid-corridor, a branch added): the pieces on both sides of the cut
    sit at the end nodes of an edited piece, so each side is judged on its own, shorter corridor; a side with no user
    closes, the other keeps its opening. The far end of a long corridor needs no visit: it is on the same side as the
    cut's neighbour.
  - **A one-stop or broken exact line** keeps its opening: its pinned stop counts as use, so the click's own edit
    (which names the corridor pieces in its inverse) never closes what it just opened.
- **Saves.** save.rs: `OPEN_BODY_LEVEL` = the next free body level (14 after T-6108 L2; whoever lands second
  renumbers), `OPEN_BIT = SET_BIT + 1` (two bits in a track's joins word), `BODY_LEVEL` follows, level doc line.
  save/encode.rs `body_at`: `joined` also when a track has `opened`; write its bits. save/decode.rs `read_body`: read
  them from that level (below it 0), count them unread on single track, apply them to the records after `tracks_in`'s
  partner check (file partners are the laid ones `repair` keeps); the unread-bits check moves past the two bits.
  sim/save-levels/T-6119.level.
- **Struct literals** gain `opened: 0` (the compiler lists them): tracks.rs `new`, `single`, `widened`, the test at
  :646; loops.rs `extend_tracks` (:404); passing.rs `passing_tracks`; wasm/crossings.rs `segment_ops`; save.rs
  `tracks_in`; and test literals in capacity/tests.rs, overtake/tests.rs, wasm/anchor_tests.rs, platpic_tests.rs,
  plats_tests.rs, rebuild_tests.rs, tests/platform_tests.rs, trackdraw_tests.rs, trackflip_tests.rs,
  trackpaths_tests.rs, trackplat_tests.rs (about 20 sites, mechanical). loops.rs:403 spreads `..r` (the single), so it
  sets `opened: to.opened` beside `set: to.set`. `..*t` copies keep it (`widened`, `without`, `segment_ops`) except
  `keep_one` (cleared).
- **Docs:** track-rules R55 adds "an exact stop can open the other direction on an automatic 2+ track while a line runs
  it (D5)"; D5 loses "(target: T-6119)", code column adds `TrackRec::opened`, `close_ops`, test column the new tests.
  track-and-service.md 6.1's exact-flip sentence, if any, the same. DECISIONS: T-6082's "exact flip is set" line
  superseded (her 12-10). notes/T-6080-plan.md's flip line gets a pointer here.
- **Order:** {after:T-6080 (landing B), T-6108}. The compile edits above assume T-6108 L2's shape; landing earlier
  would mean editing `laid_ways`, `run_ways_of` and the three voted branches instead, so don't.

## Readers, from a search (owner in brackets)
- `corridor_trace` [moves to Network]: wasm/platforms.rs:76 (`place_flexible`), :89 (def), :1157 (`flex_way_ops_for`).
- `Tracks::ways` stays laid [tracks.rs]; switched to `run_ways` (master lines; T-6108 moves some): compile.rs:256
  (`slot_way`'s record read), :272 (`laid_ways`, into `slot_ways`), :291 (`run_ways_of`'s readers :309, :968,
  net/stations.rs:620, passing.rs:130, wasm/crossings.rs:242); wasm/oneway.rs:322, :340. Left on laid: tracks.rs:194,
  :253, :273, :286, :444, :572; save.rs:475; passing.rs:131, :176; compile.rs:317, :358 (`built_share`, moved off
  `laid_ways`); net/corridor.rs:355; wasm/crossings.rs:240;
  wasm/crossovers.rs:1525, :1581, :1683, :1697, :1705, :1716 (turnback stubs keep their own `way`); wasm/flyover.rs:278,
  :307; wasm/route.rs:2350; bundle_ways.rs:228, :244, :286 (gone with T-6108).
- Records' `way` written back from `ways()`: tracks.rs:198, :275, :446, :584; passing.rs:149; wasm/crossings.rs:277;
  wasm/draw.rs:591 (new tracks, `opened` 0). All keep laid ways by the rule above.
- `set` readers (stop clicks no longer reach them): wasm/platforms.rs:75, :78; wasm/snapshot.rs:432 (pale arrows: an
  opened track stays pale); wasm/crossovers.rs:1528, :1553, :1568-1569, :1717, :1723; save/encode.rs:1450;
  save/decode.rs:1708; wasm/draw.rs:592; tracks.rs:190, :279; loops.rs:403-404; net/corridor.rs:354; compile.rs:224,
  :251, :295 and bundle_ways.rs (gone with T-6108).
- Line use: `line_path`/`back_path` as platforms.rs:1171-1177 (that scan moves into `used_openings`);
  `lines_on_edge` net/store.rs:970 is not used (run 0 only, derive.rs:459); `back_over` paths.rs:317 scans every line
  the same way. Pinned stops: `line_runs` net/store.rs:958, `place_track`.

## Deletes
- platforms.rs `flex_way_ops_for`: the `opp_used` scan over every line, `other_has_opp`, the turn-or-two-way choice
  and its `set_slot_way` call; the free fn `corridor_trace` (moved).
- exact_tests.rs `t6080_exact_flip_sets_the_track` (rewritten as below).
- `TrackRec::set` doc's "an exact-stop flip"; D5's target tag.

## What the player will see
In Exact stops, clicking a platform against an automatic track's direction still opens that direction along the
stretch, and its arrow stays pale. Once no line runs that way any more (the stop moved to the right platform, removed,
or the line deleted), the track goes back to the way it was laid, and single track beyond it follows. Only the arrows
and the direction tools set a track. Where another track already ran the old way, a click now opens the track both ways
instead of turning it around (D5's "opens"). A stop click no longer changes a piece's built value. Saves load as
before. A track an old stop click marked set stays set: it can't be told from a track set two-way in the track panel
(oneTrack.ts sets 3), so no load step. In her day-106 Tallinn save that is the double at node 987 (piece 862, slot 0):
shift-right-click its arrow, or Use automatic way, puts it back. Not worth a load step: one track, one click, and
T-6118 already removes its capacity cost. Changelog (fix, track): "A platform picked against a track's direction no
longer fixes that direction; it goes back once no line uses it." No new player text.

## Edit time and derived state
- **Edit time ok.** `close_ops` walks the inverse each forward edit already builds and reads the candidates' records.
  Only an edit touching a track with `opened` (rare: a few corridors in a save) traces those corridors and makes one
  pass over the rail lines' paths and pinned stops: once per such edit, never inside a loop over stops, pairs or lines.
  Today's click does that pass once per corridor piece; now it does none. Nothing per save, no skipped cache.
- **Derived state: one, kept in one place.** `opened` is stored and saved, but it mirrors line use, so it is a cache
  kept in step by `close_ops` (the check's point 3). One writer adds (the click), one step clears (`close_ops`, in the
  forward-edit path every edit takes, trials included), player direction acts and reshapes go through `Tracks`. Undo
  and redo carry it in ops. Why stored over derived: the section above.

## Production files
trainworld/sim/src/track/tracks.rs#TrackRec#new#single#run_ways#repair#set_slot_way#mirror_ways#reversed#keep_one#widened#own_ways,
trainworld/sim/src/track/compile.rs#slot_ways#slot_way#piece_shares_a_way#built_share#compile_piece,
trainworld/sim/src/track/net/stations.rs (the one `run_ways` reader T-6108 leaves at :620),
trainworld/sim/src/track/net/corridor.rs#corridor_trace#used_openings,
trainworld/sim/src/track/wasm/platforms.rs#flex_way_ops_for#corridor_trace,
trainworld/sim/src/track/wasm/oneway.rs#way_conns,
trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner#close_ops,
trainworld/sim/src/track/loops.rs#extend_tracks, trainworld/sim/src/track/passing.rs#passing_tracks,
trainworld/sim/src/track/wasm/crossings.rs#segment_ops,
trainworld/sim/src/track/save.rs#tracks_in, trainworld/sim/src/track/save/encode.rs#body_at,
trainworld/sim/src/track/save/decode.rs#read_body, trainworld/sim/save-levels/T-6119.level,
trainworld/sim/src/track/wasm/exact_tests.rs#t6080_exact_flip_sets_the_track#t5140_flexible_2n_exact_buttons_and_occupied_hints,
trainworld/sim/src/track/save/tests.rs (the unknown-joins-bit case), plus the test literal files listed above,
trainworld/sim/src/track/wasm/bundle_ways_tests.rs#same_after_load (read only);
docs/track-rules.md, docs/track-and-service.md, DECISIONS.md.
- **Overlap:** t5881 (drawn.rs, polylines.rs, draw.rs#preview_route_pieces) none. t6111 (conns.rs, wasm/saves.rs,
  bundle_ways.rs#through): none by file, but a load step there may take a body level (renumber). t6118 (throat.rs,
  capacity.rs) none. T-6108 L2 edits tracks.rs, compile.rs, save.rs, decode.rs: hence after it.

## Tests (wasm/exact_tests.rs, fixture `scenes::double_line()` as the t6080 tests use; both running sides)
- `t6119_exact_stop_opens_without_setting`: an exact click against slot 0's way: slot 0 runs both ways, its record is
  unset, its `way` is the laid one, `opened` the clicked bit; slot 1 unchanged.
- `t6119_corrected_stop_closes_it` (her lines 49 and 50): two exact lines each click slot 0 against its way, then each
  moves its stop to slot 1. After the first move slot 0 stays open (the other line runs it); after the second it runs
  its laid way, unset, `opened` 0. Undo reopens it, redo closes it. Deleting a line that alone used an opening closes it.
- `t6119_one_stop_line_keeps_its_opening`: a fresh exact line's first click (no route yet, as t5140 and the t6080
  test do) leaves slot 0 opened after its own edit.
- `t6119_rider_keeps_it_open`: line B's back path (or path) runs slot 0 the opened way; A moves its stop; slot 0 stays
  open. This is the case that rules out deriving from pinned stops.
- `t6119_cut_corridor_closes_the_unused_side`: an opened corridor of three doubles, the opening's only user on the
  first; delete the middle piece: the far piece's `opened` is 0, the first keeps it.
- `t6119_opened_track_saves_and_loads`: an open track round-trips (`same_after_load`), laid way and `opened` kept; a
  save at the level below loads with `opened` 0.
- Unchanged and must pass: `t6080_reversed_double_keeps_its_way`, `t6080_exact_flip_does_not_cross_into_set_track`.
- Expected rewrites: a test asserting a turned or `set` track after a stop click (t5140, exact_tests.rs:340, asserts
  `.set` at :402-407) now sees it opened both ways and unset; save/tests.rs:351 asserts `1 << (SET_BIT + 1)` is an
  unread joins bit, which moves to `SET_BIT + 3`. List each. Any other failure: stop and ask.
- Her day-106 save (docs/test-scenes.md) is for the orchestrator's look only: it loads unchanged (slot 0 stays set).

## Done command and budget
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes can move), the save checks,
`npm run check --prefix trainworld/app`, `agent_cargo.py wasm` then `node trainworld/checks/boot-smoke.mjs --city nyc`,
`node trainworld/checks/gates.mjs --change fix`. Budget row "Trip figures, sim"; the orchestrator's NYC figure diff at
landing should show no change (no NYC track is opened unless a stop click made it).

## Estimate and builder
About +230/-70 lines with the check's fixes (two more tests, about 20 mechanical literal edits). Similar: T-6082
(+44/-53, flip marking, about 30 min of runs); T-6080 A (+326/-88, planned about 60 min); a save level with one load
test (T-6070's plan, about 40 min). **About 100 min, Gemini Neon** (track work): over the 90 guide. No clean split: a
landing without the save bits would write laid ways only, and a reload would leave the opening's riders running
against the track.

## Neon check (notes/T-6119-check.md), point by point
1. Simpler by deriving from pinned stops: rejected, with the breaking case (a line riding the opening) above; its one
   gain (one-stop lines) folded in by counting pinned stops as use. 2. Edit time: no `lines_on_edge` (it misses back
   paths); one pass only on edits touching an opening. 3. Derived state: agreed, stated; cut corridors handled by
   judging both sides. 5: all folded in: one-stop lines, back paths, `built_share`, T-6108's shape, the save test bit,
   t5140's `.set`, the test literals, loops.rs:403.

VERDICT: simplest that keeps her rule (the laid way and the stop's opening are two stored facts; one step clears an
opening nothing uses; deriving from pinned stops is smaller but breaks a line riding the opening)
