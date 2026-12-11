# T-6080 plan: one set-or-automatic mark for every track, then pick directions when placing

**Her 12-10 yes (orchestrator 18) to pass 3 of notes/T-6080-design2.md, which replaces the vote design below:** landing 1 (T-6082) is pass 2's option B: the set-or-automatic mark on every track; an automatic double runs its laid way and never takes a way from connections; singles and 3+ keep master's rules; no whole-unit fallback, no old_run pin. Landing 2 (T-6080) adds copying when track is laid: new track takes the way of the track it carries on from (an end leading onto two or more tracks takes nothing). 3+ track moving onto the double's rule is T-6108, after T-6080.

**Design round after T-6082's review (12-10):** (review: artifacts/trainworld/claude-reviews/t6082-code-written.md.
This section wins over the lines below that give a single track a `set` flag: "Simplest model" on `Tracks::repair`,
L1's `Tracks::repair` "for n == 1, `set = way != 0`", "Derived state" on a single's `set`, and `pin_old_ways` "Both
steps stay as they are".)
- **Model.** `TrackRec::set` is stored on tracks of 2+ pieces only. A single track holds no set flag, as on master: its
  stored `way != 0` already is its mark (its save format), read in one place once a per-track row needs it (T-6069).
  The load pin has one rule: every 2+ track of a save below body level 13 runs what its save's rules ran, checked track
  by track against a snapshot of those ways (`old_run`), not against "its way as laid" with exceptions by count.
- **Invariants.**
  - I-R55: `set` is false on every single track. `Tracks::repair` is the one place (master's clearing, now `n < 2`
    instead of `n < 3`), so no builder of a 2+ piece from a single's record (add a track, `loop_tracks`, `widened`)
    can carry a stale mark. On 2+, `set` is the mark, and only a player act or the load pin changes a set track's way.
  - Load: after `pin_old_ways`, every 2+ track's `slot_ways` equals its `old_run`, and every single runs what it ran.
- **Stays from tree t6082:** the 2+ gates (`takes_way`, `derive_bundle_ways` `many`, `voted_ways`,
  `set_way_tracks`, `place_flexible`); the unvoted fallback in `unit` (orchestrator 18's order); `auto_way_of`'s
  n == 1 branch; `set_slot_way_auto` and the `pin` line deleted, the exact flip through `set_slot_way`; level 13
  (`WAYS_BODY_LEVEL`), the encode gate and `encode_level12`; decode's rule that a level-11/12 double track whose way
  is not `default_way` loads as set (that is her Reverse or an exact click, a meaning, not a pin); the
  t4775/t5140 test updates; `t6080_double_takes_its_way_from_connections`; `t6080_exact_flip_sets_the_track`; the
  doc comments in compile.rs, ways.rs and the app.
- **Goes:**
  - `tracks.rs:190` (`t.set = t.way != 0` in `repair`): becomes `t.set = false` in the `n < 2` branch.
  - `widened`'s special case (`tracks.rs:446-451`): back to master's one line.
  - In `pin_old_ways`: the `pin_wide` / `all_bundles` split and the compare against laid ways.
- **Changes:**
  - `TrackRec::set` doc: "on 2+ tracks; a single track holds none, its mark is `way != 0`".
  - `bundle_ways.rs#unit` says whether its way came from votes: its way becomes `Voted(bool)`, `Fallback(bool)` or
    `Split` (or a `voted` bool beside the `Option`). `derive_bundle_ways` and `auto_way_of` read the direction as now.
  - save.rs's level-13 line: "below it a load pins any 2+ track the new rules move (`pin_old_ways`)".
- **Load pin rule, `bundle_ways.rs#pin_old_ways(body)`, saves below body 13:**
  1. `old_run` per 2+ track: `laid_ways` (held tracks both ways, so they never differ). Except in a body 11 or 12
     save, a 3+ track whose unit is voted while every double counts as set runs that vote. To get it: mark every unset
     double track set, `touch_all` and derive (singles then read doubles by their laid way too, as level 12 did),
     trace each automatic 3+ track's unit with fresh caches and keep `Voted(d)`, then clear the marks just added.
     Skip this when body < 11 or there is no 3+ piece.
  2. As in the tree: every double track (and below 11, every 3+ track) that a single is Link-joined to with an end id
     is set.
  3. Derive; then until none would: every unset 2+ track whose `slot_ways` differs from `old_run` is set with
     `way = old_run` (written on the record, then `repair`; not `set_slot_way`, which clears `held`); derive all 2+
     pieces again.
  - Why not the review's "pin a 3+ track whose unit fell to the fallback": a quad track joined one to one onto an
    automatic double falls to the fallback, which picks the double's laid way, the same vote level 12 gave it. A pin to
    its laid way would turn it around. Also, under R55 an automatic double beside a 3+ unit (not through-joined) stops
    voting into it, which can move a 3+ track with no fallback involved. One compare against what ran covers all three.
  - Cost: one extra derive at load, only for level 11/12 saves that hold a 3+ piece, once per save (a save then
    writes level 13). The review's perf_bench NYC load run (finding 5) measures it.
- **The two tests, restated so each fails without its fix:**
  - `t6080_reversed_double_keeps_its_way` (exact_tests.rs), `double_line()`:
    - before any change, an exact line at Mid is offered the opposite circle on slot 0 of the automatic double (shows
      the scene can offer it);
    - reverse both tracks (`set_tracks_way(&[main, main], &[0, 1], ..)` with the two ways swapped), so Mid keeps a
      platform on each side and both tracks are set;
    - for the side slot 0 does not carry, no circle on slot 0; click that side's circle on slot 1; `slot_ways(main)`
      is still the swapped pair, both set.
    - Fails on master: `place_flexible` there is `n >= 2 && !(n >= 3 && set)`, so slot 0 is offered.
  - `t6080_a_level12_save_runs_as_it_did` (bundle_ways_tests.rs), both running sides. Expected ways are literals
    written from the level-12 rules, never the original network's own `all_ways`:
    - A. a default double; at one end a one-way single, set against slot 0's laid way, Auto-joined; at the other a
      single Link-joined with an end id. After `encode_level12` and a load: the double runs its laid ways, slot 0 is
      set, slot 1 is not, both singles' `edge_way` match their literals. Fails with the double pin removed.
    - B. two quads joined one to one, nothing else voting; the shorter one's track k has a non-default way and `set`
      false (written on the record, as an old exact click left it). After load both run their laid ways, that track
      is set, the longer quad's track k is not. Fails on the current tree (finding 2).
    - C. a quad joined one to one onto an automatic default double, the quad's joined track laid against the
      double's. After load the quad's track runs the double's way and is not set. Fails under the review's
      fallback-only pin.
    - `let _ = (s_link, s_side)` goes: each named single is asserted.
- **Readers of what moves (git grep on tree HEAD, 12-10):**
  - A single's `set` (false again, as on master; each reads false there today): tracks.rs#repair (owner), #widened,
    #keep_one, #set_slot_way (returns on n < 2); wasm/crossings.rs#segment_ops (:283, `..*r`); loops.rs#loop_tracks
    (:293), #extend_tracks (:403-404); net/corridor.rs#alike_across (:354); wasm/crossovers.rs
    #reconstruct_turnback_record (:1528-1569), #sketch_cleanup_turnbacks (:1717-1723); save/encode.rs#body_at
    (`player`), save/decode.rs#read_body; wasm/snapshot.rs#set_way_tracks and wasm/platforms.rs#place_flexible (both
    2+ only).
  - The unit's voted flag: bundle_ways.rs#unit (owner), #derive_bundle_ways, #auto_way_of, #pin_old_ways.
  - `pin_old_ways`: save/decode.rs#decode_read_at only.
  - T-6069 adds the one per-track read, `Tracks::is_set(slot)` (`n == 1` reads `way != 0`, else `set`); L1 adds none.
- **Worker, from its current tree:**
  - tracks.rs back to the model (2 spots, the doc) and `unit`'s voted flag: about 15 min;
  - `pin_old_ways` as above: about 25 min;
  - the two tests restated: about 20 min;
  - the docs this plan lists, none in the tree yet (track-rules R55 and its divergence row, R12, track-and-service.md
    6.1, wiki/read/tracks.md, DECISIONS under T-4758) and the two L1 changelog items: about 15 min;
  - `agent_cargo.py test --full`, the save checks, gates: about 15 min with the WASM queue.
  - **About 90 min.** Any test that fails unexpectedly: stop and ask (CLAUDE.md), never drop an assertion.

**Orchestrator 14, 12-10:** the Neon plan check passed with fixes (notes/T-6080-check.md, section 5). Its gaps are part of
this plan: landing 1 (T-6082) takes the t5140 exact test, the `>= 3` gate in `auto_way_of`, the level-12 encode gate and
`Tracks::widened` clearing `set` on a single track; landing 2 (T-6080) takes the two shift-right-click mismatches
(`set_way_tracks`, `oneWayPicked`) and the quad `side` sign in route.rs.

**T-6081's check, 12-10 (L1 takes it):** an automatic unit nothing votes for runs the laid way of its longest track (ties: the lower piece id) along the whole unit, not each piece its own laid way (`bundle_ways.rs` `unit` returns that fallback, `derive_bundle_ways` uses it in place of `laid[q]`), so pieces joined one to one never run head on; `pin_old_ways` then sets any old track this moves. Test: t5186 part 2 still gives W E W E.

**Orchestrator 18, 12-10 18:12 (t6082's question):** "longest track" alone flips t5186 part 2 (the 2500 m quad outranks both doubles, giving W W / E E). The fallback order is: the track on the piece with the fewest tracks first (a double's laid way is the only one it has up to mirroring; a wider piece's pattern is a layout choice), then the longest, then the lower piece id. t5186 part 2's setup stays as is (W E W E); part 3 still W W E E.

Written 12-10 against master 81799a195, from reading only (nothing run). Paths are under `trainworld/sim/src/track/`
unless they start with `app/`. Background: artifacts/trainworld/review/track-direction-explainer-2026-12-10.md.
Rule: docs/track-rules.md "R53" (directions). **That number is taken twice**: the waypoint row (T-5877, older) is R53
too. The direction row becomes **R55** (highest today R54); T-6069's Context says "(R53)" and moves with it.

## Simplest model and invariant
- **Store once:** `TrackRec::set` is the one mark, at every track count. Set: `way` is what the track runs, and only a
  player act changes it. Not set (automatic): the track runs what its connections agree on, else its way as laid
  (two-way on single track, which lays no way of its own).
- **Invariant (I-R55):** no edit except a player act (direction setters, the exact-stop flip, the placing arrows, a
  removal) changes a set track's way; every automatic track of 2+ is read through `bundle_ways` exactly as 3+ is now.
- **What goes:** the double's own rule ("running side, never from connections"). Doubles join the 3+ rule by dropping
  the `>= 3` gates; nothing new is written for them. The three count rules become one.
- **Why nothing simpler:** a mark on doubles alone (no inference) fixes the exact-click bug but keeps three rules,
  which is what she asked to remove. One tracer for singles and bundles too (merging `ways.rs` runs into
  `bundle_ways.rs` units) is the same rule but different reads: single track's legacy Left/Right/Loose joins, merged
  legs and single-junction groups have no 2+ counterpart, and changing them moves single-track ways in her saves for no
  visible gain. Both tracers state R55; neither has a count rule of its own after L1.
- **Count conditions left, each with its reason:**
  - The exact flip stays on 2+ (`place_flexible`, `corridor_trace`): a one-way single runs one way because its joins
    say so, and there is no other track to carry the old way.
  - `Tracks::repair` keeps a single's `set` equal to `way != 0`, because single track stores a way only when set (its
    save format). This is the one place that rule lives.
- **Placing (L2):** arrows the player touched lay set tracks; untouched ones lay automatic.
  - Reason: an untouched arrow is the game's guess, and only her act outranks connections (precedence 1, DECISIONS
    T-4758's "a drawn bundle takes its directions from what connects to it").

## Two landings (about 160 min of one Neon builder in all, so split)
- **L1, new task "One set-or-automatic mark for every track" (about 85 min).** Master works after it with no new
  control.
- **L2, T-6080 "Choose each track's direction when placing track" {after:L1} (about 75 min).** Pure addition.
- Neon builds both (track rework). Neither needs vite-node.

## L1 changes
- **tracks.rs**
  - `TrackRec::set` doc: every count.
  - `Tracks::repair`: the `n < 3` clearing goes; for n == 1, `set = way != 0`.
  - `set_slot_way`: `t.set = way != 0` (the `&& n >= 3` goes).
  - `set_slot_way_auto` deleted.
  - `keep_one` keeps `set: false` (repair sets it from its way).
- **bundle_ways.rs**
  - `takes_way`: `n() >= 2`.
  - `derive_bundle_ways`'s `many`: `>= 2`.
  - `auto_way_of`: the `n < 3` branch becomes n == 1 → `edge_infer` as `WAY_*`; 2+ by unit.
  - `pin_old_bundle_ways` → `pin_old_ways(body)`, run for saves below the new body level. It acts on doubles always,
    and on 3+ only below `SET_BODY_LEVEL`. Both steps stay as they are (mates linked to a single are set; then any
    track whose vote differs from its laid way is set).
  - Module doc: "2+".
- **compile.rs:** `voted_ways` `v.len() >= 2`. Docs of `slot_ways`, `laid_ways` and `default_way` say "automatic,
  nothing voted".
- **ways.rs:** `link_vote` needs no code change (it already skips `takes_way`, read in Pass 3). Its doc and
  `derive_linked_ways`'s doc say 2+.
  - Leave `join_away` and `join_for_end` reading `laid_ways`: legacy Left/Right joins read an automatic double as
    laid, the same gap 3+ has today.
- **wasm/platforms.rs**
  - `place_flexible`: `n >= 2 && !rec.set`.
  - `flex_way_ops_for`: the `pin` line goes, and the flip calls `set_slot_way`. The flipped track is set: a picked
    platform is a player act, and it closes explainer bug 4 (a flip voted back by a later edit). *(Superseded by T-6119 /
    D5: an exact-stop click opens the direction in `TrackRec::opened` without setting the track, see `notes/T-6119-plan.md`.)*
- **wasm/snapshot.rs:** `set_way_tracks` filters `n() >= 2`.
- **save.rs + save/encode.rs + save/decode.rs**
  - New `WAYS_BODY_LEVEL = 13`; `BODY_LEVEL` follows.
  - Encode: `player` writes `SET_BIT` for `recs.len() >= 2`.
  - Decode: `t.set = st && n >= 2`. Below 13, a double's track whose way is not `default_way` is set: only her
    Reverse or an exact click made those.
  - After decode, `pin_old_ways(body)` replaces the `pin_old_bundle_ways` call (decode.rs:1361-1364).
  - Add `sim/save-levels/T-6080.level` ("TWT7 body level 13: a double's tracks carry the set bit").
  - Test helper `encode_level12` beside `encode_level9`.
- **app:** comments only.
  - protocolState.ts:218 and types.ts:163: "2+".
  - blueprintPick.ts `setTracks` and `autoTracks` have no caller today (the "Use automatic way" button is gone). L2
    gives `autoTracks` its caller; L1 leaves both.
- **Docs**
  - track-rules.md: the direction row becomes R55 with code (`tracks.rs` `TrackRec::set`, `bundle_ways.rs`
    `takes_way`) and check (the tests below).
  - R12 reads "Setting a track's direction never re-lays any track."
  - Add a divergence row: an exact-stop click on an automatic 2+ track's opposite circle sets that track, out to the
    next junction (explainer gap 3).
  - track-and-service.md 6.1 "Track settings".
  - wiki/read/tracks.md.
  - DECISIONS.md: under T-4758, add "doubles too; an explicit pick wins (R55)".

## L1 tests (what each must show)
- **`t6080_reversed_double_keeps_its_way`** (`double_line()`, wasm/tests/scenes.rs:111):
  - reverse one track with `set_tracks_way`;
  - an exact line there is offered no opposite circle on it (`exact_places_for_side`);
  - the way is unchanged after a click on the other circle.
- **`t6080_exact_flip_sets_the_track`:**
  - an exact click flips an automatic double track, and the track is `set`;
  - a single then linked to its end leaves its way.
- **`t6080_double_takes_its_way_from_connections`** (bundle_ways_tests.rs helpers `piece`, `all_ways`,
  `same_after_load`):
  - a double drawn on from a double set A A runs A A and is not set;
  - with the A A double deleted, it runs the running side's default.
- **`t6080_a_level12_save_runs_as_it_did`:**
  - a scene with a reversed double and a single Link-joined at one end and Left/Right-joined at the other;
  - after `encode_level12` and a load, `all_ways` and every single's `edge_way` match the original;
  - the reversed track is set.
- **Expected change, not a surprise failure:** `t4775_setting_every_track_clears_the_entry_and_a_double_holds_no_flag`
  (bundle_ways_tests.rs:125) now holds the flag on the double. Rename it and assert the flag. The save is then no
  longer byte-equal (:144).
  - Any other existing test that fails: stop and ask (CLAUDE.md).

## L2 changes (placing arrows)
- **sim**
  - `TrackApi::set_route_ways(ways: &[u8])`, beside `set_track_spacing` (wasm/draw.rs): 0 automatic, 1 forward, 2
    back, 3 two-way, each non-zero one set. Held as `route_laid_ways` on `TrackApi` (wasm.rs). Note: `route_ways` is
    already taken by an output.
  - `tracks_spaced(n, pitch)` → `laid_tracks(n, pitch, ways)` (draw.rs#tracks_spaced). Each slot with a non-zero way
    gets that way and `set`. Callers:
    - draw.rs#push_pieces;
    - stroke.rs:836, which passes `&[]` (geometry only).
  - `push_pieces` takes a `ways` slice. route.rs:1423 passes the whole list; the two-pair quad call (route.rs:1520)
    passes the right pair's half, and the first call the left half when `quad`.
  - Builder: confirm a laid piece runs a to b in drawing order (`push_pieces` lays `a` to `b`), else flip the ways.
  - Price follows by itself: `cost::tracks_share` reads the laid records.
- **app**
  - `buildWays` signal in game/ui.ts, length = count, all 0. `setTrackCount` resets it. Not saved.
  - Passed with every route ask beside `spacing`: protocolEdits.ts RouteAsk `ways?`; clockEdits.ts:836 calls
    `a.set_route_ways`; clock.worker.ts:464 `routeKey` includes it; trackDraw.ts:286, :315, :324, :374; tools.ts:249
    effect; realSnap.ts:377 and realRoute.worker.ts:39/:641 the same way.
  - Factor the arrow rows out of ui/TrackPicture.tsx into `TrackArrows` (rows, colours, heads, gestures as props).
    - Used by TrackPicture and by a new `WayPicker` in ToolBar.tsx#AdvancedSettings, inside the Tracks span after
      `TrackCountStepper`.
    - Top row is the left track looking the way you draw. Pointing right (red) is forward, left (blue) is back, grey
      is two-way.
    - Automatic rows are drawn at 0.55 and show the running side's default (`defaultWay` in the app; single:
      two-way).
  - Gestures on both:
    - right-click flips a one-way row;
    - shift-click toggles one-way/two-way;
    - shift-right-click makes the row automatic.
    - In the picker any change marks the row set. In TrackPicture shift-right-click calls `autoTracks` (or
      `oneWayPicked`'s dir-0 path on single track), offered where `setSlots` or `setWay` says the track is set.
- **Docs:** docs/ui-building.md (the track bar's Advanced row), wiki/read/tracks.md, track-rules R55's code column
  (`draw.rs` `laid_tracks`).

## What the player will see
- **L1**
  - On an exact-stops line, a double track she turned around herself is no longer flipped by clicking its
    opposite-direction circle: that circle isn't offered there, as on wider track already.
  - Where the game chose the direction, the click still flips it, and from then on it stays as clicked.
  - New double track takes its directions from the track it joins, as wider track already does. A double drawn on
    from one she made A A carries on A A; a lone double still lays one each way.
  - Her saves load running exactly as before.
- **L2**
  - Under Advanced, right of Tracks, there is one arrow per track: red points the way you draw, blue back, grey two-way.
  - The arrows start pale, meaning automatic. Right-click flips one, shift-click makes it one-way or two-way, and
    shift-right-click makes it automatic again.
  - Track laid with a changed arrow keeps that direction; pale ones follow what they join.
  - The price follows the arrows (a quad laid A B A B is a little cheaper than A A B B).
  - Changing the track count resets the arrows.
  - In the track picture, shift-right-click makes a set track automatic.

## Player strings (all L2; L1 has none)
- New:
  - `toolBar.trackWays` (group name): "Track directions"
  - `toolBar.trackWayRow` (row): "Track {num}, {way, select, ahead {runs the way you draw} back {runs back toward the
    start} other {two way}}"
  - `trackPicture.makeAuto`: "Shift-right-click to make automatic"
- Reused word for word: "Right-click to flip direction", "Shift-click to turn two-way", "Shift-click to turn one-way"
  (trackPicture.*), and "Set by the track it joins" (`trackInspector.oneWayAutoTip`, orphaned today) on automatic rows.
- Changelog:
  - L1: one `--fix` item (exact stops no longer flip double track you set) and one item (double track takes its
    directions from the track it joins).
  - L2: one item (pick each track's direction before placing, under Advanced).

## Readers, from a search (the owner of all of them is `TrackRec::set` / `Tracks::repair`)
- **`.set`:**
  - bundle_ways.rs:32, :226, :268, :281-282;
  - compile.rs:224, :251, :295;
  - tracks.rs:189, :283, :314;
  - wasm/platforms.rs:75;
  - wasm/snapshot.rs:433;
  - save/encode.rs:1423; save/decode.rs:1697;
  - loops.rs:403-404 (copies);
  - net/corridor.rs:354 (joins only like tracks: a set double and an automatic one now don't join, as on 3+);
  - wasm/crossovers.rs:1528, :1553, :1568-1569, :1717, :1723 (turnback cleanup, 3+-gated; left alone, see gaps).
- **`takes_way`:** bundle_ways.rs:51, :73, :207, :216; ways.rs:212, :218, :434.
- **`voted_ways`:** compile.rs:221, :252, :284, :292, :498; bundle_ways.rs:225, :278; platforms.rs:1157 (goes).
- **`set_slot_way_auto`:** platforms.rs:1166 only. **`set_way_tracks`:** app stateRowsParts.ts:431.
- **`pin_old_bundle_ways`:** save/decode.rs:1362. **`auto_way_of`:** snapshot.rs:433.

## Deletes
- `Tracks::set_slot_way_auto` and the `pin` computation in `flex_way_ops_for`.
- The `n < 3` set-clearing in `Tracks::repair`.
- The `n >= 3` / `>= 3` gates in:
  - `takes_way`, `derive_bundle_ways` (`many`), `voted_ways`, `auto_way_of`;
  - `place_flexible`, `set_slot_way`;
  - decode's set read, encode's `player`, snapshot `set_way_tracks`.
- The double-only rule in docs: "double keeps the running side's default" (track-and-service.md 6.1, wiki).
- `pin_old_bundle_ways` as a 3+-only step (renamed, widened).

## Edit time
- Pass 2 now walks automatic doubles: each touched double traces its unit along its corridor, with the per-derive
  node cache, so the work is linear in corridor length. It is not a whole-world scan per stop, pair or line, and
  there is no per-preview save work.
- Load runs it once over all pieces (the `seen` set).
- L1 asks the orchestrator for **1 edit_bench NYC run** against master in the same run.

## Derived state
- `Network::bundle_ways` now also holds doubles. Owner: `derive_bundle_ways`, as for 3+; not saved.
- A single's `set` mirrors `way != 0`. Owner: `Tracks::repair`, which runs on every `set_edge`.

## Production files
- **L1:**
  - tracks.rs, bundle_ways.rs, compile.rs, ways.rs (docs only);
  - wasm/platforms.rs, wasm/snapshot.rs;
  - save.rs, save/encode.rs, save/decode.rs, sim/save-levels/T-6080.level;
  - wasm/bundle_ways_tests.rs, wasm/exact_tests.rs;
  - app protocolState.ts and types.ts (comments);
  - docs/track-rules.md, docs/track-and-service.md, wiki/read/tracks.md, DECISIONS.md.
- **L2:**
  - wasm/draw.rs, wasm.rs, wasm/route.rs (two call sites), wasm/stroke.rs (one call);
  - a new test in wasm/offset_tests.rs or addtrack_tests.rs;
  - app game/ui.ts, ui/ToolBar.tsx, ui/TrackPicture.tsx, new ui/TrackArrows.tsx;
  - map/trackDraw.ts, map/tools.ts, map/realSnap.ts;
  - workers/protocolEdits.ts, clockEdits.ts, clock.worker.ts, realRoute.worker.ts;
  - i18n en.json + context.json (+ sources per the i18n rule);
  - docs/ui-building.md, wiki/read/tracks.md.

## Overlap with running trees (checked 12-10)
- **t6030:** save/decode.rs, wasm/platforms.rs. **t5861 (T-6062):** save.rs, save/decode.rs, net/derive.rs,
  world/load.rs, plus a save level. L1 launches after both land.
  - T-6070 also plans a save bump: whoever lands second renumbers `WAYS_BODY_LEVEL` (one line, as save.rs's level
    notes describe).
- **t5880:** wasm/draw.rs, wasm/route.rs (also spread.rs, ops.rs, reroute.rs, mend.rs, ends.rs: none of L1's).
  L2 launches after t5880 lands.
- **T-6081 (quad rejoin, diagnosis only):** likely route.rs `bundle_ends` and `pair_route_ends`. No L1 overlap. L2
  only touches the `push_pieces` calls; build them in either order, rebasing.
- **t5978:** wasm/oneway_tests.rs only (read, not edited here).

## Done command, fixture, budget
- **Commands**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`: L1 moves which way new doubles run.
  - `npm run check --prefix trainworld/app`
  - `agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc`
  - `node trainworld/checks/gates.mjs --change feature`
  - L1 also runs the save checks (a save-format change).
- **Fixtures:**
  - `double_line()` (wasm/tests/scenes.rs:111);
  - `quad(rh)`, `scene(rh)`, `same_after_load` (wasm/bundle_ways_tests.rs);
  - the T-5140 exact scene (wasm/exact_tests.rs:340).
- **Budget:**
  - L1: "Trip figures, sim" plus 1 edit_bench (orchestrator).
  - L2: "App logic": typecheck, 1 screenshot of the bar with 4 arrows after a right-click, and 1 game run laying an
    A A double that shows A A in the track picture.
- **Estimate:**
  - T-6029 took about 60 min (+126/-109); T-5891 about 38 min (+233/-242); T-4775 (this rule for 3+) 87 + 38 min.
  - L1 is about +130/-90 lines plus 4 tests: **85 min**.
  - L2 is about +200 lines across sim and app: **75 min**.

## Gaps (not this task)
- The turnback cleanup (`reconstruct_turnback_record`, `sketch_cleanup_turnbacks`) reads `set` with 3+ gates to
  restore two-way stubs that nothing makes now (explainer bug 5). Old saves only. Not worth a task until she meets it.
- Legacy Left/Right-joined singles read an automatic double's laid way, not its voted one (`join_away`). This is
  already true on 3+. Her saves are covered by the load pin.
- **T-6069 then reads:**
  - one per-track row of `set` for every count. It folds `set_way_tracks` and single track's
    `edge_oneway`/`edge_infer` (stateRowsParts.ts:491-494) into one export;
  - `auto_way_of` (any count after L1) for the pale look;
  - `set_tracks_way(.., 0)` for shift-right-click;
  - `TrackArrows`' gestures (L2).

VERDICT: simplest (one stored mark, doubles join the existing from-connections pass; the single-track tracer stays as
the same rule with its own joins, for the reasons above)
