# T-6186 plan: two singles between the same tracks neither overlap nor cross

Written 12-11 against master 77233f364, read only (nothing built or run). Paths are under `trainworld/sim/src/track/`
unless they start with `app/`, `docs/` or `wiki/`. Rules: R6, R10, E16 (docs/track-rules.md); words: a single track is
the unit, it **carries on** from one track of the piece across a node.

## Her repro (12-11 ~16:55), the fixture and first test
"draw a quad track (AABB, default) and a double track (AA, intentionally set) and then try to connect the first A with
a single track (should go fine) in one segment. then try to connect the second A with the second A with another single
track in one segment and it should reject as being in the same place." Both singles run node Q (quad end) to node D
(double end), cornerless, so the stroke fit (`wasm/stroke.rs` `end_leads`, `tighten_leads`) gives them the same centre
line. Single 1 carries on quad A1 to double A1, single 2 quad A2 to double A2: the same left-to-right order at both
ends, one pitch apart at each.

## What goes wrong today (two faults, each enough to refuse her)
1. **The rails really do meet in the middle.** `ends.rs` `end_eases` stores each single's two end moves as one record
   whose ramps come from `lateral.rs` `taper_lens`: for a single, 80 m (`EASE_M`) from each end back to its own line,
   unless the ends lie either side of it (then the whole piece). With quad offsets +6 +2 and double +2 -2, single 1
   (+6 to +2, same side) is back on the centre line 80 m from each end; single 2 (+2 to -2) is a whole-piece S through
   the centre line at its middle. On any stroke over 160 m the two drawn rails touch there: a real overlap.
2. **Crossings are found on centre lines.** `net/derive.rs` `find_crossings` runs `cross::intersect_alignments` on
   the pieces' centre lines and stores `CrossKind::Overlap` wherever they run together more than `SHARED_NODE_CLEAR`
   (25 m) from a shared node; `net/validate.rs` turns that into the refusal. Two singles with one centre line are
   refused even where their rails are a pitch apart. Her double-to-double case: fits that differ slightly cross once
   at a shallow angle and store a `Flat` crossing that capacity holds trains at, though the rails never meet.

## Simplest model and invariant
- **Invariant: two tracks meet only where their drawn rails meet, and a single laid between two tracks is drawn from
  one to the other along its whole length.**
- Store once: the single's place is its stored profile (R4). Rule 1 makes that profile the line between the two
  tracks it carries on from (R6 already says "tapers between its two ends"), not a dip to a centre line that no rail
  sits on. Rule 2 reads crossings from that stored place (`Rail`) instead of the centre line.
- Then two singles in the same order at both ends stay at least one pitch apart all along: both profiles are the same
  smoothstep between their end offsets, so their gap is the end gaps blended, never less than the smaller.
- Why nothing simpler: rule 1 alone still refuses (the centre lines are one line, so the centre-line overlap stays);
  rule 2 alone still refuses strokes over 160 m (the rails really touch, fault 1). An exemption for "two singles
  sharing both nodes", the shape of `crossover_pair_exempt`, would also let through singles that swap sides and truly
  cross, and would be the third patch of this fault.
- `crossover_pair_exempt` and `capacity.rs` `crossover_diamonds` stay: a crossover or tail-merge single converges onto
  its host's rail like a turnout and crosses a quad's middle tracks, which are per-track diamonds capacity builds
  itself. Folding them into rule 2 needs a per-track crossing record: not this task.
- `wasm/route.rs` `drawn_tail_merge` (its CrossingOverlap at line 853) misses her shape (its tail must end on a single,
  and Q and D are wide); the first test confirms that on master.

## Changes
- **lateral.rs `taper_lens`:** a single with both ends eased runs both ramps over the whole piece, whichever sides the
  ends lie on (the opposite-sides condition goes). Doc comment and `lateral.rs` module text to match.
  - Stored records keep the lengths they were laid with, so no placed rail moves (R3).
  - `drawn.rs` `end_ramp` reads the same rule for E16 linked ends: a hand-linked single whose two linked ends lie on
    the same side (a quad crossover from +6 to +2) now draws as one S, which is what `crossover_diamonds` already
    assumes (its `inv_smooth_unit` over the whole length).
- **ends.rs:** `LEAD_M` becomes `pub(crate)` (the drawn tolerance a meeting uses; polylines_tests.rs `JOIN_M` is the
  same 0.5 m and may read it).
- **net/derive.rs, new `rails_meet(e, s1, f, s2)`:** whether a drawn rail of `e` and one of `f` meet near the
  centre-line hit (`s1`, `s2`).
  - Window: walk out from the hit along `e` both ways, sampling at a fixed step, projecting each point onto `f`
    (`geom::project`), while the centre lines lie within the two pieces' widest drawn offsets plus `LEAD_M` of each
    other, and inside both pieces. A steep crossing gives a few metres; a collinear stretch gives the stretch.
  - In it, sample every track's drawn rail of both pieces (`Network::rail(e, key).pos_at`, keys from
    `piece_tracks`; a piece with no compiled track is its centre line). They meet where two rail polylines intersect or
    come within `LEAD_M`, ignoring points within `SHARED_NODE_CLEAR` of a node both pieces share (the rule hits
    already follow).
- **net/derive.rs `find_crossings`:** for `e != f`, a hit that passes today's filters is stored only if `rails_meet`.
  Kind, place and chainages stay today's (centre-line place, Overlap when the centre lines run together, else Flat or
  Bad by level), so every crossing that really exists keeps the record capacity and prices already read.
- **net/derive.rs `derive_with`:** drawn rails now decide crossings, so the crossing pass also re-finds crossings of
  pieces whose rails an edit moves without touching them: `t.spread_edges` (station spreads) and `linked` (E16 singles
  at touched nodes, already listed above the crossing pass). Their old crossings are dropped and found again like a
  touched piece's.
- **Docs:** docs/track-rules.md R6 (check column adds the t6186 test), R10 (code adds `net/derive.rs`
  `find_crossings`, `rails_meet`; check adds the t6186 tests). docs/track-and-service.md 6.2 "Flat crossings are not
  nodes": crossings are found where two pieces' drawn tracks meet (within 0.5 m). wiki/tracks.md "Where track meets
  track": a single between two wider pieces runs from the track it leaves to the track it joins, not back to its own
  line over 80 m.

## Deletes
- The opposite-sides condition in `taper_lens` (one rule for every single with two eased ends).
- Stored false crossings: Overlap refusals and Flat crossings between pieces whose rails never meet (derived, gone on
  the next load or edit).
- Nothing else: the exemption and diamonds above stay, with `crossover_pair_exempt`'s doc saying why.

## Readers, from a search
- **`Network::crossings`** (one owner: `net/derive.rs` `find_crossings` writes; record format unchanged):
  refusals net/validate.rs:16-18, :67-69; capacity capacity.rs:852 (`build_crossings`), :1994; prices
  net/costs.rs:91, :172, :204, :235, :287, :323, :368, :409; net/stations.rs:1094, :1157; wasm/stations.rs:570;
  wasm/crossovers.rs:319; wasm/service.rs:614, :730; wasm/kept.rs:1346, :1390, :1412; wasm/snapshot.rs:224 (marks);
  wasm/money.rs:243; wasm/rebuild.rs:1202; world/history.rs:262 (`flat_crossings_of`), :736 (`moves_no_train`),
  :1498; ghost marks wasm/stroke.rs:957 (`trial_crossings`, through `dirty.crossings`); counts bin/realsave.rs:563,
  bench.rs:248. Tests: tests.rs:677-710, merc_tests.rs:115-117, :297, :311, capacity/tests.rs:1032,
  crossover_tests.rs:1030, flyover_tests.rs:151, ramp_tests.rs:19, tests/blueprint_tests.rs:225,
  tests/platform_tests.rs:99, tests/quad_tests.rs:403, tram_tests.rs:122.
- **`taper_lens`** (owner lateral.rs): drawn.rs:24 (`end_ramp`, every E16 drawn end), ends.rs:246 (`end_eases`);
  tests offset_tests.rs:567, :575, spread_tests.rs:3406, :3501, :3578-3579, :3586.
- **`crossover_pair_exempt`:** net/derive.rs:397 only. **`SHARED_NODE_CLEAR`** (params.rs:51): derive.rs:414,
  wasm/bridges.rs:233, wasm/flyover.rs:148, :177, :585, unchanged.
- **`LEAD_M`:** ends.rs:26 (private today); polylines_tests.rs `JOIN_M` is its copy.

## What the player will see
A second single drawn beside the first between the same two tracks builds, in one segment, from a quad to a double or
a double to a double, and no flat crossing shows between them in the blueprint. Lines on the two singles no longer wait
at a crossing that isn't there, and the edit isn't charged for one. A new single that carries on from tracks at both
ends now runs straight from one to the other instead of bending back to the middle in between; up close that looks
like real track, from afar nothing changes. Two singles that swap sides are still refused, since their rails really
cross. Singles laid before this keep their shape (R3), so a second single beside one of those can still meet it in the
middle; redrawing the old one fixes that.

## Edit time
- `rails_meet` runs once per centre-line hit that passes today's filters, with a window as short as the crossing is
  steep. No whole-world scan, no loop over stops, pairs or lines; `Rail` reads the cached spread index.
- Load re-finds every crossing, so every stored crossing pays one short walk; long walks only where centre lines run
  together. Ask for one `perf_bench` NYC load run at landing.

## Derived state
Crossings stay derived, now from drawn rails. They must be re-found when a piece's drawn rails move without its
centre line: its own records (`Op::Edge`, already touched), a station spread (`t.spread_edges`), an E16 neighbour
(`linked`). The `derive_with` change covers all three.

## Production files
- trainworld/sim/src/track/lateral.rs#taper_lens
- trainworld/sim/src/track/ends.rs#LEAD_M
- trainworld/sim/src/track/net/derive.rs#find_crossings#rails_meet#derive_with#crossover_pair_exempt (doc only)
- trainworld/sim/src/track/wasm/diamond_tests.rs#t6186_second_single_quad_to_double_builds#t6186_singles_double_to_double_store_no_crossing#t6186_singles_that_swap_sides_are_refused
- trainworld/sim/src/track/wasm/offset_tests.rs#t6186_a_single_between_two_tracks_holds_its_place
- docs/track-rules.md (R6, R10), docs/track-and-service.md (6.2 flat crossings), wiki/tracks.md
- Read only: drawn.rs, cross.rs, net/validate.rs, capacity.rs, wasm/route.rs, wasm/stroke.rs.
- **t6150** (net/conns.rs pairing): this plan does not touch conns.rs or any file it lists, but which quad track each
  single meets comes from that pairing (`end_target` reads `node_at`). Launch after t6150 lands so the fixture runs on
  the fan rule she will play. It also edits track-rules.md (R13) and track-and-service.md (the drawing paragraph):
  other sections, small rebase. Check open trees on drawn.rs and lateral.rs at launch.

## Tests and stop rules
- **Fixture, by the player's path** (as conns_tests.rs:324): `api()`; `add_route` a quad (4 tracks, default ways)
  and, a few hundred metres on, a double; `set_tracks_way` its two tracks one way (AA); `set_route_join` on quad A1 and
  double A1, cornerless `add_route` of 1 track node to node; then A2 to A2. Stroke over 160 m.
- **t6186_second_single_quad_to_double_builds** (diamond_tests.rs): single 1 builds; single 2 builds (0 issues); no
  crossing record between them; along both, the drawn rails stay at least a pitch apart less `LEAD_M`. Run it on
  master first: it must fail with `Issue::Crossing { overlap: true }`. If master refuses with anything else (from
  `drawn_tail_merge`, or another issue), stop and report.
- **t6186_singles_double_to_double_store_no_crossing:** the same between two doubles, the second single drawn the
  other way round (b to a); no Flat crossing between them.
- **t6186_singles_that_swap_sides_are_refused:** single 2 carries on from the other side (quad A2 to double A1's
  partner side, crossing single 1): still refused. Guards rule 2 against letting real crossings through.
- **t6186_a_single_between_two_tracks_holds_its_place** (offset_tests.rs): single 1's mid offset is between its two end
  offsets (not 0), and a single eased at one end only still returns to its line over `EASE_M`.
- **Stop:** an existing test that asserts a same-side single returning to its line between two eased ends is the old
  rule: update it and list it. Any existing test that loses a crossing it asserts (tests.rs:677-710, quad_tests.rs:403,
  platform_tests.rs:99, tram_tests.rs:122, diamond_tests.rs, flyover_tests.rs:151): stop and report, that is a real
  crossing missed.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6186`, then `diamond_tests`, `offset_tests`,
  `crossover_tests`, `quad_tests`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (crossings feed capacity)
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim": the full suite; the orchestrator's NYC figure diff at landing (it should move only
  where a false crossing held trains) plus one `perf_bench` NYC run for load time.

## Estimate and builder
- About 140 lines: `taper_lens` 3, `rails_meet` 60-80, the refresh set 10-15, tests 70, docs.
- Like T-6146 (232 added, 89 removed over two runs, landings.jsonl:564) and T-6114's rest (74/111,
  landings.jsonl:544): **85-100 min, Gemini Neon.**
- If it runs long, split by landing: (1) "A single between two tracks holds its place", `taper_lens` and its test,
  about 30 min; (2) "Crossings are found on drawn rails", the rest, about 60-70 min. Her repro passes only after (2).
- Player text: none. Changelog: one fix item (two singles side by side between the same tracks build, with no flat
  crossing between them). Ack for her: it changes what track can be laid (CLAUDE.md "big design").

VERDICT: simplest
