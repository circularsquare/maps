# T-7186 plan: passing tracks at one-way single-track stations

**Call made mid-build, 12-19 20:28 (orchestrator, to t7186):** review findings: artifacts/trainworld/review/t7186-review.md. Its PLAN CHANGE is settled as a mid-build call at the top of notes/T-7186-plan.md on master: single-track quote from TrackWorld::trial; two-track quote unchanged. Fix every finding (lay_old_passing single-track filter, the one-way leg node station check, get test case 2 to run, the context.json translator note last), run your full tests and report. A failing test: fix your own code and keep going; ask (question.py) only before changing an expected result, loosening or skipping a check, or changing a rule.

**Call made mid-build, 12-19 20:44 (orchestrator, to t7186):** Heads-up: t7162 also changes app/src/i18n/context.json and lands first (within the hour). Before you report, run node trainworld/checks/agent-tree.mjs rebase t7186; on a conflict keep both changes (its removed keys stay removed, your note change stays) and run agent-tree.mjs continue t7186.

**Mid-build call (orch 20, 12-19 20:55, from the Opus code-written review artifacts/trainworld/review/t7186-review.md):**
for a single-track station, `passing_cost` quotes the blueprint change from `TrackWorld::trial` (as `flyover_cost` and
`platform_cost` do): `(cost_after - built_after) - (cost_before - built_before)`, fresh ids released, NaN on refusal. The
sketch-plus-base-price arithmetic goes for that branch. The two-track quote stays as it is (a follow-up, after an
edit_bench run shows the cost). No player rule changes (R36: the preview is a dry run of the edit).

Written 12-19 against master 47202a9f7, while T-7119 builds. Paths are under `trainworld/sim/src/track/` unless they
start with `trainworld/`. Nothing was run. Her answer (ask a-2026-12-19-60): "allow passing tracks at one way".

**No track-rules row bars this.** docs/track-rules.md has no row on one-track stations and passing tracks (R82 only says
when a station already has them). The bar lives in docs/track-and-service.md, "One-track stations" and the Passing tracks
bullet, and in two code checks. **Rows added 0, removed 0.** The sentence that changes, for her before the build:
- Old: "A one-track station has no terminal and no passing tracks (they go when it switches)."
- New (21 words): "A one-track station has no terminal, and has passing tracks only on one-way single track (elsewhere they go when it switches)."

## Cause: two checks refuse it today
- `passing.rs` `passing_candidate`: `d.one != 0` refuses with `OneTrackHere`. `StationData::one` is derived
  (`Network::station_one`): any station with exactly one platform is one-track, so every station on one-way single
  track is refused (on one-way single every template lays one platform, track-and-service.md, T-4675).
- `addtrack.rs` `fits`: a piece takes passing tracks only with two tracks or more. `station_reach` (anchors) and
  `joint_layout` (node stations, and every joint the walk crosses) both ask it.
- The app repeats the first check: `upgradeRules.ts` `upgradeCellState` hides the button when `ctx.oneTrack`
  (`oneTrackAny`), on top of the sim's NaN quote (`passingBarred`). A second copy of the sim's rule.

## Simplest model and invariant
- **Invariant: a station takes passing tracks where each way trains run through it can get one more track beside its
  own (`passing_sides`).** On one-way single track that is one track. A one-track station on double track still has
  none (its other way has no platform), and a one-platform stop on two-way single track still has none (switching it
  to both tracks lays its passing loop, T-3971).
- Nothing new is stored. After the click the station has two platforms, so `station_one` reads 0, and R82
  (`station_passing_state`) counts it as having passing tracks (two tracks fed by one), so the button shows it bought.
- The new short double with single track beyond both ends is what `loops::on_loop` calls a passing loop, so the station
  keeps a one-track station's price and upkeep (Anita 2026-11-30), as a two-way loop station does. Where it is no loop
  (longer than a loop, or ending at a double or a station), it is priced as a two-track station.
- **The quote must then carry the station's price change (Neon check, notes/T-7186-check.md, confirmed).**
  `station_add_quote` sums only track spans and the push delta. That was whole while it ran on 2+ tracks only:
  `cost::station_cost` changes only between 1 track and more (`SINGLE_TRACK_STATION`). Going 1 to 2, `priced_tracks`
  (net/store.rs) gives 2 unless `on_loop`, so the blueprint total rises by the station's base price change and the
  quote misses it. Whether the station will be on a loop depends on what lies beyond the new cuts, which exists only
  after the edit. So the quote reads it from a sketch of the real edit (R36: the preview is a dry run of the edit),
  rather than a second copy of `on_loop`'s walk over the planned windows. Only stations on single track are sketched;
  at 2+ tracks the base price can't change.
- Why nothing simpler: the passing button already lays tracks per way with platforms, cuts, the `Op::Outer` step that
  moves the stopping line out, and the overtake plan. Only the two refusals stand in the way. Reusing the loop laying
  (`with_loops`) instead would need a second way into the same physical result and no `Op::Outer`.

## Waits on, and what is shared
- **{after:T-7119}.** Without it an express may route onto the new passing track (the tie T-7119 fixes), so the local
  and express share one track. The new test's "express keeps the through track" assert reads T-7119's
  `Network::moves_from_bent`. No function is edited by both.
- **T-7185 need not land first.** It edits `overtake::passing_at`, the platform hold in `capacity.rs` and the
  `set_passing` test helper; this plan reads none of them (its test lays passing tracks with the button). Either order.
- **Doc overlap:** all three edit the Passing tracks bullet in track-and-service.md, different sentences (T-7119 the
  move-ordering sentence, T-7185 the `passing_at` clause, this one the first sentence). A rebase picks text, nothing more.

## What the player will see
1. A station on one-way single track (one platform: one leg of a pair of one-way singles, or a one-way loop). Its
   station panel now offers Passing tracks, with its price; until now the button wasn't shown there.
2. Click it: a second track is laid beside the station's track, running the same way, with a platform on it. It parts
   from the single track before the platform and rejoins it after, by the same lengths as passing tracks anywhere
   (turnback or curve reach past each platform end, shorter at a branch, crossover or another station). On built track
   it waits in the blueprint until Construct. One edit, undone by Undo. Where it doesn't fit, the button is not offered,
   as at other stations.
3. The map draws a two-platform station; the button shows as bought. Price and upkeep stay those of a one-track station
   while the new stretch is loop-length (the passing loop rule), else a two-track station's.
4. Trains: a line stopping there with its stop on Auto moves onto the new track when another line runs through without
   stopping. The non-stopping line keeps the through track at full speed (T-7119), and the stopping train waits there for
   it where the timetable has it catching up (the line view's time at passing tracks). With one stopping line and none
   through, that line moves to the new track, as at other stations.
- No new control or text. One changelog item, area track: "Stations on one-way single track can get passing tracks."

## Not asked for
1. A one-track station on double track (platform on one track of a double) still gets no passing tracks. Allow those
   too, with one passing track on the platform's way only?
2. On one-way single track, adding a platform on the other side in the station's platform picture could lay this same
   passing track, as it lays a loop on two-way single track. Want that?

## Changes
- **passing.rs `passing_candidate`**: refuse `OneTrackHere` only for a one-track station not on one-way single track.
  Read "on one-way single track" from existing predicates: `node_tracks(n) == 1` and `leg_stop(n)` (perdir.rs, the
  station on track all one way), so no new predicate. The other refusals stay as they are.
- **addtrack.rs `fits`**: a piece takes passing tracks with two tracks or more, or when it is one-way single
  (`Network::one_way_single`). Its doc line says so. The room check (`+ 2 <= MAX_TRACKS`) stays.
- **wasm/upgrades.rs `passing_cost`** becomes `&mut self` (its one caller, `station_upgrade_cost`, already is; the app
  calls only that). For each stop node with `node_tracks == 1` whose `passing_quote` is finite, it sketches
  `passing_ops(node, false)` as `passing_plan` does, adds `station_base_price` after minus before, unsketches, and
  releases the fresh ids (as `lay_one_passing` does). A comment gives the why: the base price moves only between 1 track
  and more, and loop-ness is read from the laid stretch. Nodes on 2+ tracks are unchanged.
- **net/store.rs `station_base_price`**: `fn` to `pub(crate) fn`, no other change. The spread part is already in the
  quote (`pushes_price` delta), so `station_base_price`, not `station_price`, avoids counting it twice.
- **app/src/game/upgradeRules.ts `upgradeCellState`**: the passing branch drops `ctx.oneTrack`; the sim's quote alone
  decides (`passingBarred`). The terminal branch keeps it. `upgradeEligibility.ts` `oneTrackAny`'s comment drops "and
  no passing tracks".
- **wasm/oneleg_tests.rs**, new `t7186_one_way_single_station_takes_passing_tracks`, on `pair_track(rh, 200.0)` (this
  file's scene: doubles at each end, two one-way single legs). Stations with `station_near`: A at 1200 and C at 4800 on
  the doubles, B at the middle of the leg that runs east. Lines with `new_line`: Local (A, B, C), Express (A, C).
  Both running sides. It must show, in order:
  - before: B is one-track and `station_upgrade_cost(b, PASSING)` is finite (NaN on master: run it there first);
  - the quote is `station_upgrade_cost(b, PASSING)`; `set_station_upgrade(&[b], PASSING, true)` returns 0 and the
    blueprint total (`costs()[0] - costs()[1]`) rises by the quote within 1e-6, then Construct charges at least it,
    as `passing_tracks_price` (overtake/tests.rs) checks;
  - that price assert holds in two cases, each first asserting which it is with `loops::on_loop(net, b, false)` after
    the click: B mid-leg (a loop: base price unchanged), and B2 placed within one passing reach of the leg's west joint
    with the double, so its passing track ends at the double (no loop: the two-track base price is in the quote). If no
    placement gives `on_loop` false, stop and report the shape;
  - B's piece has two tracks, both running the leg's way; B has two platforms, `station_one` 0,
    `station_passing_state` 2, and a second quote is NaN;
  - the local stops at B on the added track's key; the express passes B with no bent move (`moves_from_bent`);
  - the local has a hold at B (`stop_holds` > 0);
  - a one-track station on double track (A switched with `set_station_tracks(a, true)`) still quotes NaN.
- **trainworld/docs/track-and-service.md**: the One-track stations sentence (old and new above). Passing tracks bullet:
  "At any station on two or more tracks" becomes "At any station on two or more tracks or on one-way single track", and
  "refused on single track" becomes "refused on two-way single track".
- **trainworld/docs/track-rules.md** R82: Check column gains `wasm/oneleg_tests.rs` `t7186_one_way_single_station_takes_passing_tracks`. Wording unchanged.
- **trainworld/wiki/station-upgrades.md**: "Works at any station on two or more rail or off-street tram tracks (up to
  sixteen tracks)" gains "or on one-way single track". Regenerate read/ and html/ as wiki/RULES.md says.
- **trainworld/app/src/i18n/context.json** `issues.passingHere` (translator note, not player text): "single track"
  becomes "two-way single track".

## Readers, from a search
- `passing_cost`: wasm/upgrades.rs:113 (`station_upgrade_cost`), the wasm export (app/src/wasm/track/sim.d.ts:1904,
  generated); the app calls `station_upgrade_cost` only (app/src/workers/clockQueries.ts:51, :56). Owner wasm/upgrades.rs.
- `station_base_price`: net/store.rs:738, :781, :800. Owner net/store.rs.
- `passing_candidate`: passing.rs:47 (`passing_allowed`), :253 (`lay_old_passing`, which also requires
  `node_tracks(n) > 1`, so old v0.4 saves' bit on single track still lays nothing: no route change at load). Owner passing.rs.
- `passing_allowed`: passing.rs:74 (`passing_quote`), :81 (`passing_ops`). `passing_quote`: wasm/upgrades.rs:145;
  tests overtake/tests.rs:510, wasm/offset_tests.rs:874, :1039, wasm/spread_tests.rs:2287, :2322. `passing_ops`:
  passing.rs:330, :351, wasm/upgrades.rs:285, wasm/spread_tests.rs:2324.
- `fits`: addtrack.rs:236 (`joint_layout`, read by :254 and :266, so `station_joint` at addtrack.rs:355, :443 and
  passing.rs:57), :365 (`station_reach`, read by :378 `station_segment` and passing.rs:56). Owner addtrack.rs.
- `upgradeCellState`: app/src/ui/inspector/StationUpgrades.tsx:68, :126; CrowdingUpgrades.tsx:209, :240;
  game/upgradeEligibility.test.ts:65, :71, :109, :123, :145 (all pass `oneTrack: false`; no assert changes).
  `oneTrackAny`: StationUpgrades.tsx:61, :126; CrowdingUpgrades.tsx:198, :204. Owner upgradeRules.ts.
- `station_passing_state`'s own `d.one` check (compile.rs:1143) is unchanged: a station with passing tracks has two
  platforms.

## Deletes
- The `ctx.oneTrack` clause in `upgradeCellState`'s passing branch (the app's copy of the sim's refusal).
- "and no passing tracks" in `oneTrackAny`'s comment.

## Edit time and derived state
- Edit time ok: two cheap checks change; no scan, no skipped cache, no per-edit save work. The crowding panel's
  passing query now also includes one-track stations (`mayNeed`): one quote each, on opening it. A quote at a station
  on single track adds one sketch and unsketch of that station's passing edit (the work a click already does), each
  time an open panel re-asks; none at 2+ tracks.
- Derived state: none. `station_one` was already derived from the platforms.

## Production files
- trainworld/sim/src/track/passing.rs#passing_candidate
- trainworld/sim/src/track/addtrack.rs#fits
- trainworld/sim/src/track/wasm/upgrades.rs#passing_cost
- trainworld/sim/src/track/net/store.rs#station_base_price
- trainworld/sim/src/track/wasm/oneleg_tests.rs#t7186_one_way_single_station_takes_passing_tracks
- trainworld/app/src/game/upgradeRules.ts#upgradeCellState
- trainworld/app/src/game/upgradeEligibility.ts#oneTrackAny
- trainworld/app/src/i18n/context.json
- trainworld/docs/track-and-service.md
- trainworld/docs/track-rules.md
- trainworld/wiki/station-upgrades.md

## Done command, tests, stop rules
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7186 -- --nocapture`, before and after.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no `--full`: no stored route moves).
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change feature`.
- Budget row "Trip figures, sim"; no WASM build or game run. The NYC figure diff at landing can be skipped.
- **Stop and report** if the cut walk refuses at a joint of one-way single track for another reason than `fits` (name
  the check), or if a node station on the leg is refused where an anchor is laid.
- **Stop and report** if, in either price case, the blueprint total doesn't rise by the quote within 1e-6 (the
  test's own assert): name the case and both figures.
- **Stop and ask** before changing any existing test's expected result.

## Estimate
- About 30 lines of code, a 100-line test, the docs. Similar: t7117 (+37/-21) took 32 min launch to landing; t7122
  (+31/-3) landed the same evening (landings.jsonl).
- **50-65 min, Gemini Neon**, after T-7119 lands.

VERDICT: simplest
