# T-6821 plan: any narrower segment carrying on a wider one joins all its tracks (R105 for every count)

**Call made mid-build, 12-17 13:36 (orchestrator, answering t6821's question 1):** OK: keep the existing inclusive SPLIT_ROOM rule and use a 9 m double off a quad as the no-Y fixture. The plan's 10 m was a slip, not a rule change; note it in notes/T-6821.md. Question: "T-6821 plan says 10 m double off quad has no Y. SPLIT_ROOM is 5 m inclusive and y_length allows exactly half so 10 m appears to fit. I would test 9 m for no Y and preserve the existing inclusive rule. OK or use a different fixture?"

Read-only plan, 12-17, against master 3e3ec7333 (T-6820 landed as 56a647301). Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/` or `app/`. Nothing built or run. Her words (12-17): "in general we want same behavior
in all cases of more -> fewer tracks and fewer -> more tracks. not just double and single.", "i think it should be
symmetricc looking tho ideally"; 3 -> 2 lopsided with "the center line before and after" aligned (a-2026-12-17-12);
"when you start a brand new single at the end of a double it should pick the nearer track yes keep that as is"
(a-2026-12-17-40); and on the direct join: "that doesn't make a ton of sense to me actually".

**Settled by her (12-17), the build follows these:**
- No Y fits: "yes we shouldnot becrossing gaps at all! we can just join only the nearest track sure if no Y fits." So
  section 2; the direct join goes.
- R105 wording approved: "Fewer tracks continuing a wider segment without a track pick join all its tracks through a
  short Y of the wider count where one fits."
- The Y's kind: "i dont really care, jsut do whatever is simpler". It stays the wider piece's kind, as T-6820 lays it.

**Goals.** No new refusal, rollback or undone edit. Track 1 holds (the Y copies the wider tracks' places; no placed rail
moves). Track 8: 0 rows added, 0 removed, R105 reworded. Track 3 ("Trains run only on the track you can see") gets more
true: the single's 2 m direct-join gap goes.

## Landed (T-6820, 56a647301)
A single carrying on a double or quad's loose end with no track picked joins all its tracks through a real Y piece:
`carry_on` decides, `lay_y` lays it through `lay_runs` (the core shared with `part_route`), `y_length` sizes it, and
where no Y fits (too short, all slope, curve too tight for the wider kind) the single links every track directly.

## 1. Model and invariant
**Where k tracks carry on an n-track segment's loose end with no track picked (n > k), a piece of n tracks fans onto
the k: each wider track meets the narrower track `fan_pairs` gives it, and the narrower segment's centre line is the
wider one's.** Fewer -> more already has this shape (the drawn wider piece is that piece; `bundle_widen` pairs it,
`end_eases` eases it, the narrower stays put); more -> fewer gets it from the Y. One pairing, one node shape, both ways.

T-6820's code is already the n-track case except for four single-only spots: `carry_on`'s `k != 1` guard; `lay_y`'s
fan, every wider track onto narrow track 0; the Y's shift, half the wider span; and the no-Y branch of `lay_runs`,
which gives the narrow piece one end id. Each becomes its general form. Nothing new is stored.

**Why nothing simpler.** A second path for 2+ (Astra's stop: through `bundle_pick`, `store_joins`, `unmet_joins`) is
what this avoids: `carry_on` is reached before `end_pick`, so `bundle_pick`'s no-pick windows stay for the cases
`carry_on` leaves out (multi-port nodes, old two-pair quads); the Y's ends all have ids, so `store_joins` skips them;
the Y's joins meet after eases, so `unmet_joins` keeps them. A fixed "outer tracks pair outward" rule instead of
`fan_pairs` would be a second copy of R66's fan. Fresh clicks are untouched: they name a track (her a-2026-12-17-40).

**Rule rows (her yes, 12-17): +0, -0, one changed.** R105 now: "A single continuing a wider segment without a track
pick joins all its tracks through a short Y of the wider count, or directly when no Y fits." New: "Fewer tracks
continuing a wider segment without a track pick join all its tracks through a short Y of the wider count where one
fits." (25 words; where none fits, R66 applies as written, so the "or" clause goes.) Code cell adds `net/conns.rs`
`fan_pairs`; Check cell: `a_single_links_both_tracks_directly_when_no_y_fits` swapped for its renamed test, plus 9's.
R66 (master's, or T-6483's fold) is unchanged: its "more fan onto the outer ones" is the Y's far node, and R105 stays
named as its exception for "fewer leave the rest free".

## 2. When no Y fits (settled: one to one, her 12-17)
Today a single with no room for a Y (too short, all slope, curve too tight for the wider kind) links both tracks at
the node; it eases onto one, and trains reach the other across a 2 m gap drawn as a lead. For 2+ narrower tracks
those links would not even hold: `lay_joins` drops any pair still apart after eases (world/reroute.rs:80). Her pick:
**where no Y fits, the narrower tracks join the wider tracks nearest them one each** (`fan_pairs`' core: for a single,
the track on the side it bends to, else the running side); the rest stay loose ends, as after a click. That is R66's
ordinary rule, every count behaves alike, and no gap is crossed. Her answer authorises the two changed expectations in 9.
"Tracks already together" (every wider track already at its narrower track's place, as after deleting a Y's narrower
segment) is not this case: every fan pair meets there, so all are linked. The Y stays the wider piece's kind.

## 3. Changes
1. **net/conns.rs, new `fan_pairs`:** `bundle_widen`'s pairing moves here as a function of the wider tracks' places,
   the narrower tracks' places and the lean: the k wider tracks nearest the narrower centre carry on one to one (the
   core), each other wider track joins the narrower track nearest it by place, ties to the lean, else the running side
   (`preferred_side`). It answers, per wider track, its narrower track and whether it is in the core. `bundle_widen`
   calls it with the drawn and across places as now (same pairs).
2. **wasm/draw.rs `carry_on`:** the `k != 1` guard goes (n > k, a one-port loose end, no pick and not
   `bundle_end_beside` all stay).
3. **wasm/route.rs `bundle_ends`:** where it maps each end's `carry_on` answer to its shift, it also takes the fan:
   narrower places centred on the wider tracks' midpoint at `route_pitch`, lean from `leaving`; the shift is the
   largest gap between a wider track and its narrower track (for k = 1 that is today's half span). `both` and the
   shared length read the shift as now. `lay_y` takes the fan and passes it to `lay_runs`.
4. **wasm/draw.rs `lay_runs`:** (a) the no-Y branch gives each narrower track its own end id and links the core pairs
   plus any fan pair that already meets; the narrower ends ease onto the core (section 2). (b) With `wider` set, the
   narrower piece's end at the Y's far node is marked laid nowhere in `ops`: left out of `lay_runs`' own laid ends and
   removed from every earlier `Op::Laid` in `ops`. Drawing into a wider end (w == 1) the narrower piece is the stroke's
   own `piece`, whose end b `push_pieces` already marked laid (`LaidEnds::run`), and `marked` unions every `Op::Laid`.
   So only the Y eases there; otherwise at 3 -> 2 and 4 -> 3 the narrower track with one Y track on it can ease onto
   that track's place first (`end_target`'s one-candidate case) and the centre lines stop lining up. For k = 1 nothing
   changes: a single never eases there.
5. **Docs:** track-rules.md R105 as in 1. track-and-service.md, the paragraph "Without a pick, a single continuing a
   wider segment ...": "a single" becomes "fewer tracks", "the single" becomes "the narrower tracks", and its last two
   sentences become: "If the tracks already meet, they link at the node. Where no Y fits (a short segment, a slope with
   no legal cut, a curve too tight for the wider kind), the narrower tracks join the nearest wider tracks one each, as
   R66." ui-building.md: "A single continuing a wider segment without a pick joins all its tracks [R105]" becomes
   "Fewer tracks continuing ...". test-scenes.md: "A single continuing a double without a pick joins both tracks
   through a Y." becomes "Fewer tracks continuing a wider segment without a pick join all its tracks through a Y, so
   fixtures that want a subset click a track." wiki/tracks.md "Merges" (then `tools/wiki_build.py`): "If you switch to
   fewer tracks while continuing a wider segment without picking a track, all its tracks join yours. They come together
   on a short piece of the wider track where there's room. You can select, construct or delete that piece separately.
   Deleting your tracks leaves it in place. Where there's no room, yours join the tracks nearest them one each. Pick a
   track when drawing from or into the wider segment and yours join it and its neighbours one each." Changelog
   (track): "Switching to fewer tracks while continuing from quad or triple track now joins all its tracks through a
   short piece of that track, as switching to single track already does. Where there's no room for that piece, single
   track joins only the nearest track instead of both."

## 4. Readers (grep on 3e3ec7333, tests left out)
```
carry_on        wasm/draw.rs:935 (owner)  wasm/route.rs:1657 end_target_offs (midpoint aim, unchanged)  :1957 bundle_ends
lay_runs        wasm/draw.rs:573 (owner)  wasm/route.rs:2374 lay_y  :2391 part_route (fan None path, unchanged)
lay_y           wasm/route.rs:2368 (owner)  :2071 bundle_ends
y_length        wasm/draw.rs:949 (owner)  wasm/route.rs:2376 lay_y  (test trackedit_tests.rs:168)
carry shifts    wasm/route.rs:1959 bundle_ends (owner, only reader; becomes the fan's largest gap)
bundle_widen    net/conns.rs:1154 (owner)  wasm/draw.rs:1001 end_widen -> wasm/route.rs:2144 bundle_ends
BundleWiden     net/conns.rs:84 (owner)  wasm/route.rs:2174 :2187 (pairs, unchanged shape)
preferred_side  net/conns.rs:16 (owner; fan_pairs reuses it)
end_target      ends.rs:274 (owner, unchanged)  ends.rs:408 end_eases
unmet_joins     ends.rs:157 (owner, unchanged)  world/reroute.rs:67 :80 lay_joins
laid ends       written by lay_runs; read by end_eases ends.rs:360 through world/reroute.rs:421 end_ops
```

## 5. Deletes
- `bundle_widen`'s inline pairing (moved into `fan_pairs`).
- `carry_on`'s k == 1 guard; `lay_y`'s all-onto-track-0 fan; `bundle_ends`' half-span shift.
- The direct-join links for tracks not yet meeting (the single's second link).

## 6. What the player will see
Draw quad track, keep placing and switch to double: the ghost shows about 80 m more of quad past the quad's end, its
four tracks coming together two by two onto the double, mirrored. Place it: one short quad piece of its own, priced as
quad, selectable and deletable; the double runs one track each way. Triple to double and quad to triple look the same
but lopsided (the middle track joins one side), with the narrower centre line on the wider one's. Quad or triple to
single comes together onto the single as today. Fewer -> more works as now. A clicked track still joins just that
track and its neighbours. Placed track never moves. Things a player may notice:
- Zoomed out no click names a track, so this is the usual case there, too small to see except in the price: 80 m times
  the wider count.
- Before, a double continuing a quad took the middle two tracks for free; now it pays for a short quad piece.
- Where no Y fits (a first stretch under about 10 m, all slope, or a curve too tight for the wider kind), the narrower
  tracks join the nearest wider tracks one each and the rest stay loose ends; a single no longer reaches the second
  track across a gap.

### Not asked for
None (the Y's kind was put to her: it stays the wider piece's).

## 7. Edit time
No scan, cache skipped or whole-save work. Continuing with 2+ tracks now runs `lay_runs`' two sketches of the batch per
preview, as a single already does since T-6820 (NYC hover p50 277 ms in its game run, master not compared then).
The game run times one hover (double continuing a quad) on the real NYC save against master in the same run; a step
slowdown (about 2x) goes to her. `fan_pairs` is at most 4 by 3.

## 8. Derived state
None: the Y, its offsets and its joins are stored at laying, as in T-6820.

## 9. Production files, tests, done command
```
trainworld/sim/src/track/net/conns.rs#fan_pairs#bundle_widen
trainworld/sim/src/track/wasm/draw.rs#carry_on#lay_runs
trainworld/sim/src/track/wasm/route.rs#bundle_ends#lay_y
trainworld/sim/src/track/wasm/trackedit_tests.rs
trainworld/sim/src/track/wasm/tests/scenes.rs#chain_routes
trainworld/sim/src/track/wasm/conns_tests.rs#t6150_a_wider_end_meets_a_narrower_one_in_a_fan
trainworld/sim/src/track/wasm/join_tests.rs#three_to_two
trainworld/docs/track-rules.md  trainworld/docs/track-and-service.md  trainworld/docs/ui-building.md
trainworld/docs/test-scenes.md  trainworld/wiki/tracks.md  trainworld/wiki/read/tracks.md
```
New tests in wasm/trackedit_tests.rs, fixture `scenes::straight_on(api, n, ...)` (docs/test-scenes.md) and `check_y`:
- `a_double_carrying_on_a_quad_joins_all_four`: one 4-track Y at the quad's end; its tracks 0,1 linked to the double's
  left track and 2,3 to its right at the far node, all at the double's places there (pitch/2 either side of the quad's
  centre); the quad's rails exactly as before; the double runs one track each way; undo leaves the network as before.
- `a_double_carrying_on_a_triple_is_centred`, drawn both from and into the triple's end (w == 0 and w == 1): the
  double's two tracks at the far node sit pitch/2 either side of the triple's centre line, unmoved there; all three Y
  tracks linked; the pairs are the ones `bundle_widen` gives a triple drawn off a double (conns_tests.rs, the test
  around line 128): under right-hand running the middle track joins the left (non-running side) track.
- `a_double_redrawn_off_a_quads_y_adds_no_piece` (tracks already together): delete the double, draw it again from the
  Y's point: no new piece, all four Y tracks linked.
Changed expectations, authorised by her no-Y answer: `a_single_links_both_tracks_directly_when_no_y_fits` becomes
`a_single_joins_one_track_when_no_y_fits` (one link, the other track's end loose, rails unmoved), plus a double off a
quad on a 10 m stroke joining the middle two; `a_short_single_between_doubles_has_equal_ys_or_direct_links` keeps
its equal-Y case, and for the 12 m and 8 m gaps where no Y fits expects one link per end, not two.
Setup changes, expectations unchanged (they draw fewer tracks off a wider loose end with no pick and test something
else; the game would click a track there, a-2026-12-17-40): `chain_routes` in tests/scenes.rs (used by
`t6491_added_tracks_join_free_tracks_they_line_up_with`, `t6491_added_tracks_join_each_other_in_any_order`,
`t6769_added_track_closes_before_existing_rail`), `t6150_a_wider_end_meets_a_narrower_one_in_a_fan`, and
`three_to_two` in join_tests.rs (`t6726_an_unmarked_join_gets_its_ramp`): each names a middle track as its pick. Any
other test of that shape found by the suite: the same setup change if it tests something else, listed in the report.
Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `node trainworld/checks/gates.mjs
--change feature`. One game run after `agent_cargo.py wasm`: quad, switch to double while placing, bend it; ghost and
placed track show the Y; delete the Y piece; the hover timing in 7.
**Stop rules:** a placed rail moving in any test; the narrower track's end at the far node eased in the triple test;
any test outside those named here changing result in a way a pick in its setup doesn't restore: stop and report which
rule it states. T-6820's other R105 tests keep their results.

## 10. Order and estimate
**One landing, after T-6483** (Neon t6483 building now: it edits `carry_pick_across`, `drawn_tail_merge`,
`end_target_offs`, `link_pick`, comments near `nearest_pairs`, and rows R57, R66, R69; this plan edits other functions
and only row R105, so a rebase is mechanical; re-read R66's text after it). Nothing left to ask her. **About 80 min,
Astra** (fan move and core 15, `carry_on`/`bundle_ends`/`lay_runs` with the laid-ends strip 20, no-Y branch 5, new and
changed tests and the setup picks 20, docs, wiki, changelog 5, suite, game run and hover timing 15), about +140/-70.
Similar: T-6820 (+198/-117,
Astra, about 2 h with four mid-build calls), T-6491 (Astra, 25 min, +161/-55), T-6822 (Astra, 12 min, +36/-18).

VERDICT: simplest
