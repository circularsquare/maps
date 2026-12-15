# T-6672 plan: the Passing tracks button is the station's Add a track

Call (orchestrator 13, 12-15, from her 13:48 call and goals Track 4 and 9): T-6579 as it lands no longer refuses a passing
track at an incompatible joint (track count, kind or ways); it stops before the joint, as before a branch or crossover. Where
this plan says such a joint "is still refused", read "stops there"; the build follows T-6579 as landed. The label (old L3) is
dropped: her 12-13 answer needs end stations marked, which the count already does.
Goal Track 8 (orchestrator 13, 12-15): T-6579 lands passing tracks with two reactions, so two rule rows: a branch, crossover or
track-count/kind change stops one side; another platform, a slope or a post-joint obstruction shortens both sides or refuses. When
add_tracks_on takes over, judge whether one reaction (stop that side) can cover every obstacle, so the two rows become one; say so
in the report with what a player would see differ.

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
- **"Already has passing tracks"** stays R82's count (`station_passing_state`, `fed_by`). The L3 idea of reading the
  timetable's `side_meet` is dropped after Neon's check: it can't mark a one-way double end station fed by single track
  (t6424), which her 12-13 answer keeps ("of course it should show the station as having passing tracks so it stops
  adding more", a-2026-12-13-56/60). It would need an end-station branch beside it; the count already covers both.

Why nothing simpler:
- Dropping the button: her call keeps it.
- Renaming passing.rs's functions: leaves two copies of laying a track beside others (`passing_tracks` vs
  `widen_piece`, `beside_faced` vs `beside`, `carry_platform_strip_all` vs `carry_platform_strip`, no curve check on
  passing). T-6570, T-6571 and T-6579 were each a track rule landing a second time for passing tracks.
- Letting the bar's Add a track stop at stations: changes the bar, which she didn't ask for.
- Two separate one-side calls: the second would see a widened piece (pitch, keys), and the two new tracks would lose
  their partner link, which return routes read (`partner_entry`, perdir.rs:608). So one call lays a list of sides.

## Rows, code, honestly
- **Track rules rows removed: 0.** R97 (added by T-6579) is rewritten as Add a track's, not removed; R82 is unchanged.
  R8 drops "which passing tracks inherit" (shortened,
  which goal 8 still counts). The gain is code: about 100-150 lines out, about 450 moved from passing.rs to addtrack.rs,
  and the next track rule lands once.

## Two landings, in this order
1. **T-6672 "Add a track and passing tracks lay track with one function"**, after T-6579 lands. About 120 min, Astra.
2. **L2 (new task) "The Passing tracks button runs the station's Add a track"** {after:T-6672}. About 90 min, Astra.
   Closes T-6672's goal.

## L1 changes (T-6672)
- **addtrack.rs (new):**
  - `NewTrack { left, way: Other | Same }` and `Laying { Segment, Station(n) }`. `Laying` picks `beside_in`'s
    faced/`only_node` flags and the strip carry (pieces under `EASE_M`, or the whole run), the two forks today.
  - `Network::add_tracks_on(run, nodes, news, ends, laying, planned, check_tight)`: the per-piece body of `segment_ops`
    and `widen_piece` for several new tracks at once. First unused keys in `news` order; left at slot 0, right appended;
    two new tracks of opposite ways are partners (as `passing_tracks` sets); `ends` at the run's ends, Auto between;
    `beside_in`; strip carry; `tight_for` unless `check_tight` is false. Each piece comes with the span `(a, b)` the
    tracks take: the whole piece for the bar and for cut parts, the cut window on the uncut piece for a quote.
    `tight_for` checks only corners inside that span, so the quote and the edit refuse the same stations (a tight curve
    outside the cut window refuses neither). Returns per piece the EdgeData, the new keys and slots, and the strip flags.
  - `Network::tight_for` (from `TrackApi::tight_for`, reading `edge_data` with `thru` as `TrackApi::editable` does),
    `kind_min_radius`, `Network::segment_step(node, from)` and `Network::track_segment(edge)` (from crossings.rs).
- **wasm/crossings.rs:** `segment_ops` keeps the single-made-double ways, `hold` and `clear_end` (single track only,
  which a station never takes) and calls `add_tracks_on`. `drawn_added_track` (R70) calls it with `Join::Link`.
  `widen_piece`, `tight_for`, `kind_min_radius`, `track_segment` move out; `segments_of` calls `net.track_segment`.
- **passing.rs:** `passing_parts` calls `add_tracks_on` (`Laying::Station(n)`, ends Auto, `check_tight = !free`).
  `passing_parting` and `passing_joint` read the new tracks' layout from it, dry, with `check_tight = false` (they
  read layout only, and old saves go through them). `passing_quote` calls it with each window's span and
  `check_tight = true`. Delete `passing_tracks`.
- **net/beside.rs:** `beside(e, old, tracks, laying)` and `carry_platform_strip(items, laying)`; delete `beside_faced`
  and `carry_platform_strip_all`. wasm/rebuild.rs:811 and :1081 pass `Laying::Segment` (no change there).
- **New test** `t6672_passing_refused_where_add_a_track_is_tight` (wasm/addtrack_tests.rs): on the curve of
  `t5240_add_track_beside_station_clears_platform_without_shifting`, Add a track on the inside is refused "Tight", and a
  station on that piece then has `passing_cost` NaN and `add_passing_tracks` refused with `AddTrack` "Tight". Second
  case: the same curve outside the station's cut window, where the quote is finite and the button lays.
- **Docs:** code columns of R8, R70, R89, R90, R97 in docs/track-rules.md; R8's clause. docs/code-map.md: addtrack.rs.
- **Stop rule:** held-saves.mjs passes against its pins with no re-pin. If a held save moves, stop and report the
  station and which field of the laid tracks differs from master's, in the same run.

## L2 changes
- **addtrack.rs:**
  - `Network::station_reach(n)`: T-6579's `passing_reach` with the spread lookup it moved in.
  - `Network::station_segment(n, reach)`: from each platform end, `segment_step` for the reach, crossing a joint only
    where `passing_joint` also holds (the new tracks keep their sides and ways across it). One walk for anchored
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
- **Same joints as T-6579:** the walk stops wherever T-6579's does. `segment_step` alone would cross a plain joint of
  equal count and kind with uneven ways (A A B into A A A), which Add a track's bar does cross, but there the B side's
  track would have no B track to run beside, so the station walk keeps `passing_joint` and the button stays refused
  (`joint_station_with_uneven_layouts_refused_passing_tracks`, overtake/tests.rs:500, keeps its expectation). The
  station walk differs from the bar's only by this check and the reach.
- **Docs:** R97 becomes Add a track's: "Add a track at a station lays it along the platform and on to R74's reach,
  stopping before a branch, crossover, track end, change of count, kind or the tracks' ways, another station's platform
  or a slope." R74's
  code column. docs/track-and-service.md's passing paragraph and the Add a track paragraph (:547) say the button is the
  station's Add a track on each way's side. Wiki unchanged (no rule a player reads changes).
- **Stop rule:** the t6579 tests, `t6551_add_passing_tracks_still_joins_line_at_both_ends`,
  `t6554_passing_tracks_keep_old_rails_and_quote_equals_charge`, `joint_station_with_uneven_layouts_refused_passing_tracks`
  and held-saves.mjs pass unchanged.

## Readers (master, from a search)
- `passing_tracks` (owner passing.rs, deleted L1): passing.rs:34 (`passing_parting`), :172 (`passing_joint`), :255
  (`passing_quote`), :351 (`passing_parts`).
- `widen_piece`, `tight_for` (owner crossings.rs, to addtrack.rs): crossings.rs:272, :288, :345, :479.
- `track_segment` / `segments_of` (owner crossings.rs, to addtrack.rs): crossings.rs:46, :81, :127.
- `beside` / `beside_faced` (owner net/beside.rs): crossings.rs:336, rebuild.rs:811, passing.rs:235.
- `carry_platform_strip` / `_all` (owner net/beside.rs): crossings.rs:280, rebuild.rs:1081, passing.rs:357.
- `passing_sides` (owner passing.rs, stays): passing.rs:25, :213.
- `passing_joint` (owner passing.rs, old saves only after L2): passing.rs:117, :143; T-6579's `passing_stretch`.
- `passing_ops` (owner passing.rs): passing.rs:697, :718 (old saves); wasm/upgrades.rs:272 (button); tests
  wasm/offset_tests.rs:2386, wasm/spread_tests.rs:6550.
- `passing_quote` (owner passing.rs): wasm/upgrades.rs:132 → `station_upgrade_cost` :100 → app clockQueries.ts:33, :38;
  tests overtake/tests.rs:513, wasm/spread_tests.rs:6487, :6518, :6548.
- `station_passing_state` (owner compile.rs:1002): passing.rs:83; wasm/links.rs:213-214 (Construct moves lines out);
  wasm/upgrades.rs:142-143 → app clockQueries.ts:33, :38 → upgradeRules.ts, StationUpgrades.tsx, CrowdingUpgrades.tsx.
  Unchanged by this plan; listed because `passing_ops` refuses on it.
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
- Every landing runs held-saves.mjs (the load path changes).

## What the player will see
L1: new passing tracks are refused on a curve too tight for an outer track, as Add a track is; the station panel then
doesn't offer the Passing tracks icon there. Today they are laid under the least radius (claude-reviews/t6571-code.md
finding 4). That is Add a track's existing refusal (goal Track 4), so it is in her ask; it changes what track can be
laid, so file it as an ack. L2: nothing; it refuses and lays where T-6579 does. The "already has passing tracks" state
is unchanged. No new player text. Changelog: one fix item for L1.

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
  per station.
- **Derived state: none.** Nothing is stored.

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
- No app file changes in any landing: the WASM interface stays.

## Done commands, fixtures, budget
- Each landing: `agent_cargo.py test`; `agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --new <tree
  WASM directory>`; `gates.mjs --change refactor`.
- Fixtures: offset_tests.rs `passing_line`, `passing_station`, `lay_passing` (T-6579); addtrack_tests.rs t5240's curve;
  spread_tests.rs t6554's passing scene; overtake/tests.rs:500's uneven joint.
- Budget: "Trip figures, sim", no `--full` (routes and capacity don't move); the NYC figure diff beside L1.

## Estimate
Similar: T-6554 (+661/-249) about 180 min, T-6571 about 120, T-6579 over 150 across three runs (launches.jsonl).
**L1 about 120 min, L2 about 90: about 210 in all.** Builder: Astra (`codex_agent.py`).

Revised 12-15 after Neon's check (notes/T-6672-check.md): tight check limited to the laid span; L2 keeps
`passing_joint`; L3 dropped (her 12-13 end-station answer); test readers added.

VERDICT: simplest, for her model (one laying function, the button picks sides); it removes no rules rows.
