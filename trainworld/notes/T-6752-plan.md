# T-6752 plan: Add a track runs through platforms across count and kind changes

**Call made mid-build, 12-16 17:33 (orchestrator, to t6752):** Orchestrator: review findings in artifacts/trainworld/review/T-6752-code-review.md; fix all three, then run your full tests and report. Mid-build call on finding 2 (PLAN CHANGE): a joint is under the platform out to the same extent platform_walk and check_anchor use (platform_clear), so read that one definition instead of plat / 2 in station_stretch; keep the full ease on the next piece as the review says. Finding 1: carry each new track's way in the node's axis frame through joint_layout and refuse opposite ways in keeps_neighbours, as the plan says. Finding 3: in conns.rs store_joins, run the side_fresh step over all port pairs before the second step (a general ordering fix; conns.rs is outside your launch list, name it in your report), and add one test with the review's three-port shape. Then agent_cargo.py test --full (joins move), the source gates, and report. A failing test: CLAUDE.md 'A failing test'. A rebase conflict: agent-tree.mjs continue t6752, never git add.

Written 12-16 against master 2322f431a, from the code only (nothing built or run). Paths are under
`trainworld/sim/src/track/` unless they start with `docs/`, `wiki/` or `app/`. Design round asked for at T-6729.

## Simplest model and invariant
**Invariant: under its platform, Add a track lays each new track on every piece the platform's own walk covers, beside
the same outer track it starts beside on the home piece. A joint there is storage (R1). Past the platform's ends the
stretch is today's.**
- **The platform is already stored once:** anchor piece, middle, track keys and length (R99; owner: the station edit).
  `platform_walk` derives the pieces it covers, track by track (`track_on`), the same walk the station check used to
  accept it. Today `station_stretch` re-derives the run a second way: `segment_step` (equal count and kind, 2-port node)
  plus `station_joint` (equal layout). That second derivation is what stops at a count or kind change under a platform
  the walk accepted (T-6727 kind, T-6729 count). Under the platform the stretch takes the walk's next hop instead.
- **The one thing left to check at a joint under the platform is the new tracks' neighbours**: for each side that gets
  a new track, the outermost track there carries on one to one (`track_on`) into the outermost track on that side
  across; both pieces put their new tracks on the same physical sides; the far piece takes them (`fits`). Then
  `store_joins` already pairs the new tracks one to one across the joint (its "fresh beside joined placed ends" step),
  and each new platform walks on with the others.
- **Where a count change puts another track on a new track's side** (a third track starting or ending beside the
  platform), the new track can't keep its neighbour: going on beside the other track changes its spacing beside a
  platform (R89); moving that track moves a rail that isn't the station's (R3). So the button is refused there with
  today's "Passing tracks can't be laid at this station." Today it lays tracks that end at the joint, merging into the
  tracks there, under the platform: the fault this task is for (the new platform's walk then meets a junction).
- **Kind changes, the orchestrator's examples:** regular | high-speed (or tram | tram, same family): continues; the
  new track takes each piece's kind. A count change between the platform's tracks, or on a side with no new track
  (one-way double, one new track): continues. Single | double under a platform: refused (`fits` wants 2+ tracks, and
  the double's other track ends there). One-way | two-way: `passing_sides` puts the new tracks on the same physical
  sides in normal running (both tie to the running side), so continues; where they'd differ (reversed running), refused.
- **Why nothing simpler:** dropping only the count and kind test from `segment_step` keeps a second walk that picks
  the next piece by "the other port of a 2-port node" (wrong where the third track branches off at that node) and lets
  `store_joins` join a new track to the nearest free rail with a jog beside the platform. Deciding the new tracks'
  sides once on the home piece and carrying them by the walk's `flip` is the purer store-once, but each window would
  then carry its orientation through `station_add_ops`' cuts (the `Windows` type has 6 readers, legacy conversion among
  them) for the reversed-running case alone; comparing per joint is what `station_joint` already does.
- **Node stations are unchanged** (no anchor, no walk; T-6485 makes them anchors).

## Track rules (docs/track-rules.md)
- **R97 changed.** Old: "Add a track at a station lays along the platform to R74's reach, stopping at a branch,
  crossover, track end, change of count, kind or ways, another platform or slope." New: "Add a track lays along a
  station's whole platform, then to R74's reach, stopping at a branch, crossover, track end, change of count, kind or
  ways, another platform or slope." (30 words.) Code column adds `keeps_neighbours`, `net/stations.rs`
  `platform_walk`; check column adds the three t6752 tests.
- The refusal where a track starts beside the platform is not a new clause: "whole platform" with R89 and R3 leaves no
  other reading.
- **Counts:** added 0, changed 1 (R97), removed 0.

## Changes (one landing)
- **addtrack.rs `station_segment`:** for an anchor, take `platform_walk(n)` once and hand each direction its side's
  hops to `station_stretch` (reused by every reach trial `best_windows` makes). None for node stations.
- **addtrack.rs `station_stretch`:** at each joint, "under the platform" is the joint lying nearer the middle than the
  platform's half length (`direct > reach` in its own terms). Under it, step onto the walk's next hop (its piece and
  end) when `keeps_neighbours` holds, else return no windows and no partial, so the station is refused. Past it, today's
  `segment_step` and `station_joint` step, unchanged. A missing hop under the platform (an old save's broken station)
  refuses too.
- **addtrack.rs `joint_layout` (new, moved out of `station_joint`'s closure):** where the new tracks go on one port of a
  node, in the node's frame. `station_joint` compares the whole layout as today; `keeps_neighbours` compares only which
  sides get new tracks. One owner of "the node's frame".
- **addtrack.rs `keeps_neighbours` (new):** the three checks of the invariant for the pieces either side of a joint.
- **Docs:** R97; docs/track-and-service.md "Passing tracks" (the sentence "A branch, crossover or change in track
  count, kind or compatible sides within reach of the platform ends the passing tracks on that side alone, even below
  the turnback distance." becomes "Under the platform they follow it across every joint, each beside the same track,
  and are refused where a track starts or ends beside the platform; past it, a branch, crossover or change in track
  count, kind or compatible sides within reach ends the passing tracks on that side alone, even below the turnback
  distance."); wiki/read/station-upgrades.md after "stop at a nearby branch or crossover.": "They run the whole
  platform where the track type changes along it, and can't be laid where a track starts or ends beside the
  platform."; DECISIONS.md Stations: "12-16 (T-6752): under its platform Add a track follows the platform's walk and
  keeps each new track beside the same track; refused where a count change puts another track there (R89, R3)."
- **Changelog (track, `--fix`):** "Passing tracks run the whole platform where the track type changes along it, and are
  refused where a track starts or ends beside the platform, instead of ending partway along it",
  `--note "fixes unreleased T-6727, T-6729"`. No new or changed player strings.

## Readers, from a search (owner first)
- `station_stretch` (owner addtrack.rs:343): addtrack.rs:326 only.
- `station_segment` (owner addtrack.rs:316): addtrack.rs:394 (`station_add_quote`); passing.rs:74 (`passing_ops`).
- `segment_step` (owner addtrack.rs:31): addtrack.rs:51 (`track_segment`, Add a track on a segment, unchanged), :374.
- `station_joint` (owner addtrack.rs:196): addtrack.rs:294 (`station_joint_pieces`), :374; passing.rs:49 (legacy
  conversion, unchanged); import passing.rs:5. Its layout closure (:198-212) becomes `joint_layout`.
- `station_layout` (owner addtrack.rs:222): addtrack.rs:167 (`station_parting`), :204 (the closure).
- `fits` (owner addtrack.rs:187): addtrack.rs:200, :304; new reader `keeps_neighbours`.
- `platform_walk` (owner net/stations.rs:1319, through `platform_walk_from` :1251): stations.rs:1402, :1425, :1587;
  new reader `station_segment`. `PlatformHop` (owner stations.rs:1736): new reader `station_stretch`.
- The stored platform (anchor, keys, length; owner the station edit, R99 `home_of`): read, never written here.
- R97 text: docs/track-rules.md:161; docs/track-and-service.md:1033-1036; wiki/read/station-upgrades.md:7.

## Deletes
- `station_stretch`'s use of `segment_step` and `station_joint` under the platform (they stay past it).
- `station_joint`'s inline layout closure (moved, not copied).
- In R97, "at a station ... along the platform"; in track-and-service.md, the stop at a count or kind change under the
  platform.

## What the player will see
At a station whose platform runs across a joint where the track type changes (regular to high-speed), or where the
number of tracks changes between the platform's tracks or on a side that gets no new track, Add passing tracks lays
them the whole length of the platform and on past its ends, as at any other station. Where a track starts or ends
beside the platform partway along it, on a side that gets a new track, the button is refused "Passing tracks can't be
laid at this station." instead of laying tracks that end partway along the platform. Past the platform's ends nothing
changes: a branch, crossover, slope, or change of count or type there still ends them early. Quote equals charge.

## Not asked for (out of the build; one question each)
- Where a track starts beside the platform partway along it, should Add passing tracks use that track as the passing
  track from there (joining the new track onto it) instead of being refused? Her Niigata save's stations across a count
  change are likely this shape. A separate task, with its own design (the mirror case, a track ending beside the
  platform on the home piece, changes the home piece's layout too).
- Ack (big design, "what track can be laid"): the refusal above. Her 12-16 "laid shorter rather than refused" was about
  stops past the platform, which stay; shorter here means ending under the platform.

## Edit time
One platform walk per `station_segment` call (bounded by the platform length plus 1 m, a few hops), shared by all
reach trials. `keeps_neighbours` runs per joint under the platform: two one-piece `station_layout` calls, as
`station_joint` does now, plus a `track_on` per new-track side. No whole-world scan in a loop, no skipped cache, no
whole-save work per edit or preview (`passing_quote` included).

## Derived state
None new. The windows are worked out on each call from the stored platform; the new platforms are stored on the home
piece as today (`passing_platforms`).

## Done command, fixture, tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `node trainworld/checks/gates.mjs --change fix`.
  Budget "Trip figures, sim", without `--full` (cuts only, no route or capacity change); no game run.
- Fixtures: offset_tests.rs `passing_line`, `passing_station`, `lay_passing` (asserts quote equals charge, rails kept,
  no I5 gaps), `assert_passing_spacing`; the third-track scene `scene(true)` of spread_tests.rs
  `t6661_count_joint_matches_track_beside` (a temporary type change limits Add a track to the east piece);
  docs/test-scenes.md for setting ways across a joint (both pieces in one `set_tracks_way`).
- New tests (wasm/offset_tests.rs, beside the t6579 ones). First run each on master and report what master does.
  - `t6752_passing_tracks_run_the_whole_platform_across_a_kind_change`: `passing_line` with a joint at 1560, the east
    piece high-speed; a 200 m side, then island, station at 1500: laid; four tracks at every 5 m of the platform at the
    template's spacing; each new platform key on both pieces; four tracks past both platform ends; kinds unchanged.
  - `t6752_passing_tracks_cross_a_count_change_on_their_far_side`: the third-track scene with both double tracks set
    one way, so the button adds one track, on the side away from the third track (pick the third track's side to make
    it so); island at 1450: laid the whole platform and past it; the third track's rails kept.
  - `t6752_passing_tracks_refused_where_a_track_starts_beside_the_platform`: the third-track scene two-way, island at
    1450: `passing_quote` NaN, refused `PassingHere`, network unchanged.
- Stop and report: any existing test whose passing cuts, verdict or piece count changes (likely a plain joint under a
  platform whose outer tracks don't join rank to rank); `t6579_platform_on_short_piece` (joint 1580 under its
  platform) and `t6579_passing_tracks_stop_at_a_change_of_count_or_kind` (change past the platform) must pass unchanged.

## Production files
- trainworld/sim/src/track/addtrack.rs#station_segment#station_stretch#station_joint#joint_layout#keeps_neighbours
- trainworld/docs/track-rules.md (R97), trainworld/docs/track-and-service.md (Passing tracks),
  trainworld/wiki/read/station-upgrades.md, trainworld/DECISIONS.md (Stations)

Tests (not declared at launch): trainworld/sim/src/track/wasm/offset_tests.rs.

## Overlap
No open tree named in notes/handoff.md holds addtrack.rs (t6625: reroute.rs, ends.rs, mend.rs; T-6491: crossings.rs,
conns.rs). The translator note for `issues.passingHere` (app/src/i18n/context.json) would gain the new reason, but
t6553 holds that file: left out. Re-grep at launch.

## Estimate and builder
About 50 production lines and 130 test lines. Similar: T-6727 (walk across type changes, +82/-53) 59 min; T-6672
(passing refusals, +241/-250) 64 min; T-6729 (+140/-63) 93 min with six questions. **About 65 min, Astra.**
Left: node stations at a count change (T-6485); the run-out past a far platform end on another track type uses the
home piece's turnback figure, as today.

VERDICT: simplest
