# T-6672 plan: the Passing tracks button is the station's Add a track

Written 12-15 against master 0458c96fa, on top of T-6579 (tree t6579, merge base 69d1ab497, not landed; read from its
diff). Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing here was run.
Her 12-15: keep the button, "close to a thin wrapper over just adding tracks more generally". Fable's review:
artifacts/trainworld/scratch/orchestrator/passing-tracks-question/answer.md.

## Simplest model and invariant
- **One function lays a track beside existing track: `Network::add_tracks_on`** (new `addtrack.rs`). It takes a run of
  pieces, the new tracks (a side and a way rule each) and how the run's ends join.
  - Add a track's bar: the picked segment, one track, "the other way from the track beside it", loose ends (as today).
  - **The station's Add a track:** the station's stretch cut out, one track per side asked, "the way of the track
    beside it", ends meeting the line (as passing tracks do today).
- **The station's stretch is Add a track's segment, clipped.** It walks the bar's own step (a plain joint into the same
  count and kind) out from each platform end, and stops at T-6579's reach or before anything in the way (T-6579's rule).
- **The button decides only which sides:** one per way run at the station (`passing_sides`, unchanged). Then it adds a
  platform on each new track and moves unpicked stopping lines out (`outer_plat_ops`, unchanged).
- **Invariant (I):** at a station, the tracks the button lays are exactly what the station's Add a track lays on the
  `passing_sides` sides. passing.rs holds no code that places or shapes track, except the frozen old-save stretch.
- **"Already has passing tracks"** (L3) reads the timetable's own check (`side_meet`, compile.rs), so "a stopped train
  can be passed here" has one definition.

Why nothing simpler:
- Dropping the button: her call keeps it.
- Renaming passing.rs's functions: leaves two copies of laying a track beside others (`passing_tracks` vs
  `widen_piece`, `beside_faced` vs `beside`, `carry_platform_strip_all` vs `carry_platform_strip`, no curve check on
  passing). T-6570, T-6571 and T-6579 were each a track rule landing a second time for passing tracks.
- Letting the bar's Add a track stop at stations: changes the bar, which she didn't ask for.
- Two separate one-side calls: the second would see a widened piece (pitch, keys), and the two new tracks would lose
  their partner link, which return routes read (`partner_entry`, perdir.rs:608). So one call lays a list of sides.

## Rows, code, honestly
- **Track rules rows removed: 0.** R97 (added by T-6579) and R82 are rewritten as Add a track's and the timetable's,
  not removed: a station stretch and an "already has" check stay. R8 drops "which passing tracks inherit" (shortened,
  which goal 8 still counts). The gain is code: about 150-200 lines out, about 450 moved from passing.rs to addtrack.rs,
  and the next track rule lands once.

## Three landings, in this order
1. **T-6672 "Add a track and passing tracks lay track with one function"**, after T-6579 lands. About 120 min, Astra.
2. **L2 (new task) "The Passing tracks button runs the station's Add a track"** {after:T-6672}. About 90 min, Astra.
   Closes T-6672's goal.
3. **L3 (new task) "Passing tracks show as there wherever a stopped train can be passed"** {after:L2}. About 60-90 min,
   Astra. Judge after L2: Fable called it on the edge (it rewords R82, deletes `fed_by`, ends the count's fix history:
   T-6418, T-6424, 0.5.0.2).

## L1 changes (T-6672)
- **addtrack.rs (new):**
  - `NewTrack { left, way: Other | Same }` and `Laying { Segment, Station(n) }`. `Laying` picks `beside_in`'s
    faced/`only_node` flags and the strip carry (pieces under `EASE_M`, or the whole run), the two forks today.
  - `Network::add_tracks_on(run, nodes, news, ends, laying, planned, check_tight)`: the per-piece body of `segment_ops`
    and `widen_piece` for several new tracks at once. First unused keys in `news` order; left at slot 0, right appended;
    two new tracks of opposite ways are partners (as `passing_tracks` sets); `ends` at the run's ends, Auto between;
    `beside_in`; strip carry; `tight_for` unless `check_tight` is false. Returns per piece the EdgeData, the new
    keys and slots, and the strip flags.
  - `Network::tight_for` (from `TrackApi::tight_for`, reading `edge_data` with `thru` as `TrackApi::editable` does),
    `kind_min_radius`, `Network::segment_step(node, from)` and `Network::track_segment(edge)` (from crossings.rs).
- **wasm/crossings.rs:** `segment_ops` keeps the single-made-double ways, `hold` and `clear_end` (single track only,
  which a station never takes) and calls `add_tracks_on`. `drawn_added_track` (R70) calls it with `Join::Link`.
  `widen_piece`, `tight_for`, `kind_min_radius`, `track_segment` move out; `segments_of` calls `net.track_segment`.
- **passing.rs:** `passing_parts` calls `add_tracks_on` (`Laying::Station(n)`, ends Auto, `check_tight = !free`).
  `passing_parting`, `passing_joint` and `passing_quote` read the new tracks from it, dry. Delete `passing_tracks`.
- **net/beside.rs:** `beside(e, old, tracks, laying)` and `carry_platform_strip(items, laying)`; delete `beside_faced`
  and `carry_platform_strip_all`. wasm/rebuild.rs:811 and :1081 pass `Laying::Segment` (no change there).
- **New test** `t6672_passing_refused_where_add_a_track_is_tight` (wasm/addtrack_tests.rs): on the curve of
  `t5240_add_track_beside_station_clears_platform_without_shifting`, Add a track on the inside is refused "Tight", and a
  station on that piece then has `passing_cost` NaN and `add_passing_tracks` refused with `AddTrack` "Tight".
- **Docs:** code columns of R8, R70, R89, R90, R97 in docs/track-rules.md; R8's clause. docs/code-map.md: addtrack.rs.
- **Stop rule:** held-saves.mjs passes against its pins with no re-pin. If a held save moves, stop and report the
  station and which field of the laid tracks differs from master's, in the same run.

## L2 changes
- **addtrack.rs:**
  - `Network::station_reach(n)`: T-6579's `passing_reach` with the spread lookup it moved in.
  - `Network::station_segment(n, reach)`: from each platform end, `segment_step` for the reach. One walk for anchored
    and node stations, replacing `passing_stretch` and the node branch of `station_passing_windows`. Past a joint, an
    obstacle shortens (T-6579's `crowded`, `split_plan` checks and whole-metre search); the fan trim of `passing_windows`.
  - `TrackWorld::station_add_ops(n, news, windows, free)`: `passing_ops`' cut and undo, `add_tracks_on`, and the end
    pairing from `passing_parts`, named `meet_across` (the new track meets the track across that its neighbour meets; a
    fresh cut pairs by key; skipped for `free && conns_old` as today).
  - `Network::station_add_quote(n, news)`: `passing_quote`'s pricing. Its push loop reads only stations on the widened
    pieces (`anchors_near` and their end nodes), not every station.
- **passing.rs keeps:** the module doc (rewritten to the model above), `passing_sides`, `passing_ops(n, free)` = the
  button's refusals (`PassingHere`, `OneTrackHere`, already has), the windows (`station_segment`, or `legacy_windows`
  when `free`), `station_add_ops`, then the platform ops (the tail of `passing_parts`) and `Op::Outer`;
  `passing_quote` calls `station_add_quote`; `outer_plat_ops`, `lay_old_passing`, `passing_batch`, `lay_one_passing`,
  `rail_lines_at` unchanged. New `legacy_windows`: T-6579's `legacy` branches verbatim, with the `passing_joint`, `fits`
  and zero-clearance `crowded` they need.
- **Where L2 can differ from T-6579:** T-6579 crosses only `passing_joint` nodes; `segment_step` crosses any plain joint
  into the same count and kind. They differ only where the tracks' ways swap sides at such a joint; there the station
  track carries its way on, as Add a track's does.
- **Docs:** R97 becomes Add a track's: "Add a track at a station lays it along the platform and on to R74's reach,
  stopping before a branch, crossover, track end, change of count or kind, another station's platform or a slope." R74's
  code column. docs/track-and-service.md's passing paragraph and the Add a track paragraph (:547) say the button is the
  station's Add a track on each way's side. Wiki unchanged (no rule a player reads changes).
- **Stop rule:** the t6579 tests, `t6551_add_passing_tracks_still_joins_line_at_both_ends`,
  `t6554_passing_tracks_keep_old_rails_and_quote_equals_charge` and held-saves.mjs pass unchanged.

## L3 changes
- **compile.rs `station_passing_state`:** for each way run on the station's platform tracks, two tracks running that way
  part (`side_meet`) on every side where track carries on out of the station. 2 counting built track only, 1 counting
  planned, else 0. Delete `fed_by`. Readers unchanged (table below).
- **New test** `t6672_tracks_that_part_count_as_passing_tracks` (wasm/tests/reach_tests.rs): a 4-track station on a
  4-track line with crossovers each side within `PASS_REACH`, laid the player's way. Today it counts as none (fed 4 =
  own 4); after, state 2 and the button refused. Copy the scene shape from `t6418_end_station_passing_tracks_count_once`.
- **Docs:** R82 rewritten: "A station has passing tracks, and takes no more, where on each way run at it two tracks part
  on every side where track carries on." wiki/read/station-upgrades.md is fine as it stands.
- **Stop rule:** t6418 and t6424 keep their expected results; the overtake tests pass. If either reach test would need
  its expectation changed, stop and ask (CLAUDE.md "A failing test").

## Readers (master, from a search)
- `passing_tracks` (owner passing.rs, deleted L1): passing.rs:34 (`passing_parting`), :172 (`passing_joint`), :255
  (`passing_quote`), :351 (`passing_parts`).
- `widen_piece`, `tight_for` (owner crossings.rs, to addtrack.rs): crossings.rs:272, :288, :345, :479.
- `track_segment` / `segments_of` (owner crossings.rs, to addtrack.rs): crossings.rs:46, :81, :127.
- `beside` / `beside_faced` (owner net/beside.rs): crossings.rs:336, rebuild.rs:811, passing.rs:235.
- `carry_platform_strip` / `_all` (owner net/beside.rs): crossings.rs:280, rebuild.rs:1081, passing.rs:357.
- `passing_sides` (owner passing.rs, stays): passing.rs:25, :213.
- `passing_joint` (owner passing.rs, old saves only after L2): passing.rs:117, :143; T-6579's `passing_stretch`.
- `passing_ops` (owner passing.rs): passing.rs:697, :718 (old saves); wasm/upgrades.rs:272 (button).
- `passing_quote` (owner passing.rs): wasm/upgrades.rs:132 → `station_upgrade_cost` :100 → app clockQueries.ts:33, :38.
- `station_passing_state` (owner compile.rs:1002): passing.rs:83; wasm/links.rs:213-214 (Construct moves lines out);
  wasm/upgrades.rs:142-143 → app clockQueries.ts:33, :38 → upgradeRules.ts, StationUpgrades.tsx, CrowdingUpgrades.tsx.
- `Op::Outer` (unchanged): passing.rs:311, links.rs:225, world/reroute.rs:187, :670, history.rs:1572, world/ops.rs:642.
- `lay_old_passing` (unchanged): world/load.rs:118.

## Old saves (about 2,227 passing stations in the 40 held saves, T-6579's count)
- The loader stays `lay_old_passing` → `passing_batch` / `lay_one_passing` → `passing_ops(n, free = true)`, in station
  id order, one batch.
- Its stretch stays T-6579's legacy one, frozen in `legacy_windows` (original cuts and allocation order), never
  `station_segment`.
- The laying is the same: `add_tracks_on` with `Laying::Station(n)` keeps `beside_faced`'s flags and the whole-run carry,
  the same keys, slots, ways, partners, Auto joins and `meet_across` pairing, in the same op order. `free` skips the new
  curve check, so no old station is newly refused.
- L3: `legacy_windows` keeps reading `station_passing_state`. If held-saves.mjs moves there, freeze the count as
  `legacy_has` in passing.rs beside `legacy_windows` and report it; R82 still goes from the rules.
- Every landing runs held-saves.mjs (the load path changes).

## What the player will see
L1: new passing tracks are refused on a curve too tight for an outer track, as Add a track is; the station panel then
doesn't offer the Passing tracks icon there. Today they are laid under the least radius (claude-reviews/t6571-code.md
finding 4). That is Add a track's existing refusal (goal Track 4), so it is in her ask; it changes what track can be
laid, so file it as an ack. L2: nothing, except the rare joint where tracks swap ways. L3: the Passing tracks icon shows
as already there wherever a stopped train can be passed each way, a hand-laid loop or a quad between crossovers
included, and isn't offered again there. No new player text. Changelog: one fix item each for L1 and L3.

## Not asked for
- Should Add a track offer "just this station" (click a station with the Add a track bar, or an icon in the station
  panel), laying one short platform track connected at both ends? After L2 it is one call to `station_add_ops`.
- At a station whose platforms have no faces, Add a track spaces a new track 10 m from the platform track and passing
  tracks keep 4 m. Make passing tracks use Add a track's spacing too? It would move old saves' rails there on load
  (routes unchanged); it deletes the `Laying` flag for spacing.
- Passing loops on single track (`extend_loop_op`, wasm/stations.rs) are a third way to lay station tracks. Make them
  the station's Add a track on a single too, in a later task?

## Edit time and derived state
- No whole-world scan added. `station_segment` walks at most the reach (not the whole segment, which can be many
  pieces), once per station quote. L2 removes the whole-world station loop from each quote, which the line grid runs
  per station. L3's check is `side_meet`, at most `PASS_REACH` nodes per way and side.
- **Derived state: none.** Nothing is stored; L3 replaces one derived count with the timetable's derived check.

## Production files
- **L1:** `sim/src/track/addtrack.rs#*`; `sim/src/track/mod.rs#addtrack`;
  `sim/src/track/wasm/crossings.rs#segments_of#track_segment#segment_ops#widen_piece#drawn_added_track#tight_for#kind_min_radius`;
  `sim/src/track/passing.rs#passing_tracks#passing_parting#passing_joint#passing_quote#passing_parts`;
  `sim/src/track/net/beside.rs#beside#beside_faced#beside_in#carry_platform_strip#carry_platform_strip_all`;
  `sim/src/track/wasm/rebuild.rs#widen#groups` (the two call sites);
  `sim/src/track/wasm/addtrack_tests.rs#t6672_passing_refused_where_add_a_track_is_tight`; docs/track-rules.md;
  docs/code-map.md.
- **L2:** `sim/src/track/addtrack.rs#station_reach#station_segment#station_add_ops#meet_across#station_add_quote`;
  `sim/src/track/passing.rs#*`; docs/track-rules.md; docs/track-and-service.md.
- **L3:** `sim/src/track/compile.rs#station_passing_state#fed_by`;
  `sim/src/track/wasm/tests/reach_tests.rs#t6672_tracks_that_part_count_as_passing_tracks`; docs/track-rules.md.
- No app file changes in any landing: the WASM interface stays.

## Done commands, fixtures, budget
- Each landing: `agent_cargo.py test`; `agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --new <tree
  WASM directory>`; `gates.mjs --change refactor` (L1, L2) or `--change fix` (L3).
- Fixtures: offset_tests.rs `passing_line`, `passing_station`, `lay_passing` (T-6579); addtrack_tests.rs t5240's curve;
  reach_tests.rs t6418's end station; spread_tests.rs t6554's passing scene.
- Budget: "Trip figures, sim", no `--full` (routes and capacity don't move); the NYC figure diff beside L1 and L3.

## Estimate
Similar: T-6554 (+661/-249) about 180 min, T-6571 about 120, T-6579 over 150 across three runs (launches.jsonl).
**L1 about 120 min, L2 about 90, L3 60-90: about 270-300 in all.** Builder: Astra (`codex_agent.py`).

VERDICT: simplest, for her model (one laying function, the button picks sides); it removes no rules rows, so if goal
8 is the aim, L3 can wait.
