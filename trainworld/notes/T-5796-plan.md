# T-5796 plan: crossovers stay joined when a station spread moves their track (read-only, 2026-12-08)

Master 2d3cf66f2. Diagnosis: artifacts/trainworld/review/t5795-diagnosis-2026-12-08.md (Bob's NYC save, Redraw all, 10 I5
breaks at crossovers 3-8 m past platform ends). Nothing built or run. Lines are master's, paths under sim/src/track/ unless
they start with app/ or docs/. Advisor not called.

## 1. The rule after this landing, and the simplest model
**Invariant:** a single track's end linked onto a track of a wider piece (`Join::Link`, the link `linked_target` reads,
compile.rs:657) is drawn exactly where that track is drawn at the node, whatever moved it and in whatever order.

**Model (option B): store the link, derive the position.** The link is already stored once (the end's `Join::Link` and the
node's conns, read by `linked_ends`, net/conns.rs:482). Where the end is drawn is read from the linked track at draw time,
as `lead_ends` does for leads (wasm/polylines.rs:242). The single's stored ends (T-5474, ends.rs) stay as they are and still
shape its middle; at each linked end the drawn offset is moved from the stored end to the linked track's drawn offset by the
same end ramp `RailAt::off_at` already uses (polylines.rs:75-88: `ease_value(Shape::of(n), d, [0, len], taper_lens(n, d, len), s)`).
Covers crossover singles (both ends), the wide end of a tail-merge, and a branch single linked onto a double by exact pick.

**What was stored and went stale.** `end_off` (ends.rs:49-54) bakes the linked track's spread push into the single's stored
end when it is laid. Nothing re-stores it afterwards (`end_ops` runs only on `Op::Laid`, world/reroute.rs:96, and in
wasm/mend.rs:109). So every later change to the push at the crossover node leaves the single behind.

**Why not option A (copy the push onto the singles).** It repairs derived state after edits, and it still misses half
the cases:
- The other order stays broken: a crossover laid inside an existing spread stores ends that include the push
  (ends.rs:53). Deleting the station, changing its platforms, an undo (`Op::Spread` restore), or a neighbour's S refresh
  (`refresh_stored_spread_s`) removes or changes that push, and no spread op has a push to copy. Fixing that under A
  means either re-storing spreads when track is laid (against R8) or re-storing crossover ends after every spread op
  (a second repair).
- "Refuse where the host's tracks move by different amounts" refuses every island spread whose S runs past a crossover
  (the two tracks move opposite ways). That refuses a player act to keep an existing crossover put, against the
  precedence (player act above existing things staying put), and changes what players can build (her word).
- It adds priced pushes (`pushes_price`) and a save change (pushes on singles in LSS1), and old saves stay broken.

**Why not stopping the S at crossover nodes** (a crossover node as a Hard stop in `room_out`): it refuses or slows
stations near crossovers (her word), and it also misses the other order.

**Rows** (docs/track-rules.md):
- I5 is restored; I3 still holds (the host moves only by a player's act, E1/E2, and the single follows it).
- R3 still holds: laying track beside a crossover does not move the track its link reaches, so the single stays put too.
- R4 needs an exception. New row, after E3 in "Track placement, offsets and spread":
  | E16 | A single track's end linked onto a track of a wider piece is drawn where that track is drawn. | exception to R4 | `drawn.rs` `linked_end_offs`, `track_off_at` | `wasm/polylines_tests.rs` `t5796_*` |
  E14 and E15 are taken by t5793's notes.
- E1 is unchanged. spread_clear already treats the singles as moving with their host (net/spread.rs:1331 skips them).

**Placing a station or adding a platform next to an existing crossover breaks the same way today** (by reading, not
run). That path is `Op::Station` -> `apply_spread_updates` (world/ops.rs:283) -> `compute_station_spread_full` (ops.rs:493,
:503) -> `spread_groups_raw(.., clamp_room = false)` (net/spread.rs:614) -> `spread_group`. Its `way_out` takes
`Through::PastCrossover` once spreads are known (spread.rs:1448). `track_step` -> `track_on_past_crossover` (net/conns.rs:603)
carries the way past the crossover node; `room_out` has no stop there. The push is copied onto the host piece beyond
(spread.rs:1270-1285). Bob's legacy upgrade (`upgrade_legacy_station`, wasm/stations.rs:230, :247) is that same
`Op::Station` path. As shown above, deleting or editing a station, its undo, and a neighbour's S refresh break the
other order (crossover laid first inside the spread) too. The derived model fixes every one of these: none of them
changes the link.

## 2. Prerequisites
None. T-5474 (stored ends) and T-5473 (polylines, I5) are on master.

## 3. Census: every reader and writer of a single's stored ends (production, master)
| file:line | what | after |
|---|---|---|
| ends.rs:49-54 `end_off` | stored + push, for storing ends and for leads | unchanged (stores as today; see section 4) |
| ends.rs:107-152 `end_target` (:141-142 `stored`) | where a laid end eases to | unchanged |
| ends.rs:157-213 `end_eases`; :216-222 `store_all_ends` | writers (laying; pre-T-5474 saves on load, world/load.rs:78-79) | unchanged |
| ends.rs:230-266 `leads_at` (:256-257 from/to) | leads (a linked single draws none: `leads_off` needs a side join) | unchanged |
| world/reroute.rs:96, :357-365 `end_ops`; wasm/mend.rs:109 | writers on `Op::Laid` / mend | unchanged |
| world/ops.rs:900-916 (split), world/join.rs:186, wasm/draw.rs:112-113 (draw split), save/frame.rs:133-138 (rescale), save/encode.rs:1163 + decode | carry/scale/save the records | unchanged |
| drawn.rs:47 `track_ease_off` | stored profile, no spreads | unchanged |
| drawn.rs:52-58 `track_end_offs` | ends as drawn without spreads (feeds track_rows) | linked end = `linked_end_offs` |
| drawn.rs:73-79 `track_off_at` (so :82-87 `slot_offs_at`, :91-97 `track_pos_at`) | the one drawn offset | + the end ramp toward `linked_end_offs` |
| wasm/polylines.rs:45-51 `RailAt::new`, :55-59 `moved_to`, :75-88 `off_at` | rails and line entries (:201 rail_polylines_in, :274 line_entries, :383 platform_way_in) | `new` seeds `ends` from `linked_end_offs`; the ramp moves to drawn.rs, shared with `track_off_at` |
| wasm/polylines.rs:242-255 `lead_ends` | a line's lead-moved end | unchanged; still overrides per entry |
| invariants.rs:249-257 `rail_points` (`push`), :468-469 the E1 allowance | I3 | allowance = change in `track_moved_at` (push + linked-end ramp) |
| wasm/snapshot.rs:130 `track_rows` -> app/src/workers/stateRowsParts.ts:388 -> `ClockEdge.offsets` (app/src/map/trackStrokes.ts:407-411, trackSnap.ts:178, :615, movePlan.ts:109) | the app's per-track ends (picking, snapping) | gets the followed end through `track_end_offs`; no app change |
| wasm/draw.rs:707 `preview_route_pieces` | full-S test for a laid piece | through `track_end_offs`; a just-laid single follows by 0 |
| net/conns.rs:277, :377; wasm/crossovers.rs:441-442, :684, :751, :792, :981-987, :1142, :1274, :1826; wasm/route.rs, wedge.rs, across.rs, beside.rs | `track_off_at` on hosts (2+ tracks) | unchanged values |
| net/spread.rs:1331 `spread_clear`; net/corridor.rs:108 `track_step` | skip crossover singles | unchanged (now true by construction) |
New in drawn.rs: `linked_end_offs(t) -> [Option<f64>; 2]`. It is Some only on a 1-track piece, for an end whose record has a
`Join::Link` and whose `linked_ends(e << 1 | w, 0)` gives exactly one end, on a piece of 2+ tracks. The value is that
track's `track_ease_off` + `spread_push_at` at its end, with the sign flipped where the pieces run opposite ways at the node
(as `parallel_host_chain` does, compile.rs ~700). Reading the target without its own ramp, and only on wider pieces, means
it cannot chain or recurse.

## 4. Still derived or residual after this landing
- `end_off` still reads a linked single's stored end. A new track laid at a crossover node that meets the single's end
  (rare: across a crossover node lie the host's tracks) eases to the stored spot. Making `end_off` follow too would make a
  newly laid crossover store no ends (its own end would already "meet"), and a later split of it would lose its shape.
- A crossover stretched sideways by a later spread keeps the speed set when it was laid (docs/track-and-service.md:590-592,
  `s_cap`): its drawing is a little steeper than that speed's S. This was already true before this landing, with the rail
  drawn apart instead; it goes in DECISIONS.md as an approximation (orchestrator's call, below).
- A side-joined (`Join::Left/Right`, not linked) single at a turnout whose double is pushed: spreads stop at turnouts in normal
  play (`way_out` ends; `room_out` Hard), and legacy loads work out spreads before ends (world/load.rs:75-80). Not covered,
  not seen.
One landing: no intermediate state.

## 5. Files, minutes, routes, money, saves, tests
- Production (from trainworld/): sim/src/track/drawn.rs, sim/src/track/wasm/polylines.rs, sim/src/track/invariants.rs,
  docs/track-rules.md (E16 row), docs/track-and-service.md:870 (one clause: a crossover linked onto moved tracks is drawn on
  them, its ends following).
- Test file: sim/src/track/wasm/polylines_tests.rs (it has `check_i5`, `join_gaps` and the `drawn_crossover` setup).
- Minutes: about 55, one landing (`agent_tokens.py stats`: "Trip figures, sim" median 45 over 134; this is three small
  functions, a ramp moved, four test variants and two doc lines). Under 150: no split.
- Routes: none move. Moves, nodes and piece lengths are untouched, trains run at piece length (spread.rs header), and
  speed limits are untouched. No figure diff.
- Money: none. No new pushes, so `pushes_price` and station prices are unchanged.
- Saves: no format or level change, nothing stored changes, and old saves' stored ends are not rewritten on load. Because
  drawing reads the link, a save that already holds stale crossover ends (Bob's after Redraw all, if saved) draws joined
  on load. Saves written afterwards are the same bytes for the same network.
- Tests, new, in polylines_tests.rs. Each asserts its premise first: the host's drawn offset at the crossover node differs
  from the single's stored end (`track_ease_off` of the single at that end) by more than 0.5 m,
  and the single has no push of its own. Then `check_i5` (joins within 0.5 m, every rail through `track_pos_at`), and each
  linked end of each single within 0.5 m of its host track's `track_pos_at` at the node:
  1. `t5796_spread_over_an_earlier_crossover_keeps_it_joined`: a double 0..4000 with auto crossovers off. Draw the single
     north 1500 -> south 1700 as `drawn_crossover` does (middle one-way so the line takes it). Then add an island station
     (TEMPLATE_ISLAND) whose platform ends about 5 m before the node at 1500, so its S runs past the node. Line over it.
  2. `t5796_crossover_laid_in_a_spread_stays_joined_when_the_station_goes`: the island first (as branch_tests.rs t5168:
     platform 1400-1600), then the crossover at 1630 -> 1710 inside the S. Premise: its stored ends equal the pushed rails.
     Delete the station (premise: the host push at the node is now 0), check; undo, check again.
  3. Both run single and paired: the second single south 1500 -> north 1700 (a scissors), each single checked.
  Optional: the legacy path (spread_tests.rs has the legacy helpers): a legacy station plus `upgrade_legacy_station`.
- Must pass unchanged: polylines_tests.rs (all; `polylines_are_quick` guards the extra lookups), offset_tests.rs (crossover
  quarter-point, :590-605; `stored_ends` users), branch_tests.rs t5168 / t5173 (crossovers in a spread S; they follow by 0),
  crossover_tests.rs, spread_tests.rs, save/tests.rs, the I3 `assert_rails_kept` users.
- Proof: G (`agent_cargo.py test`, gates). One game run on Bob's save at the orchestrator's choice: the diagnosis's
  probe (artifacts/trainworld/scratch/boblovespi/work/) upgrading stations 248, 1529, 1531 gives 0 I5 (was 10), and
  Redraw all gives 767 / 210 as before.

## 6. Overlap with open work
- t5671 (T-5671, running; work uncommitted, `diff --stat master...HEAD` empty; working tree: net/paths.rs, net/validate.rs,
  perdir.rs, wasm/mend.rs, wasm/saves.rs, world/impact.rs, world/load.rs + tests): no shared file. **Can run beside.**
- t5793 (T-5793, running; committed: app station tools, docs/track-and-service.md (R42's string), docs/ui-building.md,
  her_cases_tests.rs, station_sweep_tests.rs): shares docs/track-and-service.md, different section (T-5796 edits :870).
  Its R43/E14/E15 rows go into track-rules.md by the orchestrator: T-5796 takes E16, in a different section. Textual only.
- t5797: tree empty. Stale trees with uncommitted edits and no agent: balloon-kind (touches wasm/polylines.rs and
  invariants.rs) and platform-seams-2 (docs/track-rules.md). Neither blocks.

## Question for the orchestrator (not Anita's)
- Record "a crossover moved sideways by a later spread keeps the speed it was laid with" in DECISIONS.md as an
  approximation, or file a follow-up that re-caps its speed from the drawn gap? My pick: record it. A player can't tell,
  and re-capping would change how fast trains go, which waits for her.

## Deletes
symbols: none (RailAt's end ramp moves to drawn.rs, shared)
net lines: about +40 production, +120 tests

## Brief decisions
1. Option B. A linked single end is drawn where the track its link reaches is drawn (`linked_end_offs`, drawn.rs). Nothing
   new is stored, no save change, and `end_off` / `end_eases` are untouched. Don't copy pushes onto singles, don't refuse
   spreads, and don't stop the S at crossover nodes.
2. One owner. `track_off_at` and `RailAt` use the same `linked_end_offs` and the same end ramp (moved out of
   `RailAt::off_at` into drawn.rs). `track_end_offs` returns the followed end, so `track_rows` and the app get it with no
   app change. `lead_ends` still overrides per line entry.
3. Scope: 1-track pieces only, ends with `Join::Link` whose link reaches exactly one track, on a piece of 2+ tracks. The
   target is read as stored + push, without its own ramp, so the lookup cannot recurse.
4. I3's allowance is the change in one `track_moved_at` (push + linked-end ramp), used in both `rail_points` and
   `rails_kept`.
5. Rows: add E16 (exception to R4) as written in section 1; one clause in docs/track-and-service.md:870. No wiki change.
6. Existing tests are the spec: don't edit their assertions. The new tests assert their premise first. If an existing
   test fails twice, stop and report the premise it tests.
7. No WASM interface change and no app change. A player can meet this, so it gets one changelog item: `--fix`, area
   schematic, "Crossovers stay joined to their tracks when a station beside them pushes the tracks apart".
