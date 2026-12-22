# T-7404 plan: an unpicked stop keeps off the track other lines run through on

**Calls made mid-build, 12-22 03:45-04:35 (orchestrator, to t7404):** tracing united Korea L105 found two faults. (1) `far_cand` quoted a turn beyond the crossover too cheap: it charged the crossover at full speed and left out the way from the stop to the platform's end and back. It now charges both, as ordinary plans do. (2) The new lean decided which crossover was laid. While track is laid the new lean is 0.002 s a stop, a tie-break; the older lean toward the running side stays as on master; the full 1.5 s applies afterwards, among platforms the line can reach. The approved rule wording is unchanged. L33 (day 324) is left unpinned: T-7426 fixes it.

**Call made mid-build, 12-22 05:50 (orchestrator, to t7404):** the 1% rule is about running time, which is what a pick can judge. Lines that only wait longer at shared single track are accepted, in converted saves (day 324, united Korea L21, Polska L59, sandbox L1): their joins and routes change again with T-7426, and waits are looked at then. Lines that run longer are traced, one run each: united Korea (L112, L82, L135, L136) and sandbox L25. A wrong quote is fixed; a right one is accepted and pinned. Day 324 L32, L33, L36, L55 and L125 are pinned with the waiting as the reason. This replaces the earlier call to leave L33 unpinned: it no longer runs longer than on master.

**Call made mid-build 12-21 22:45 (orchestrator):** a full-built, running local moved onto planned passing track and stopped (`rederive_ops` routes a `Bridged` line with `View::of_quickest`), which breaks R33. T-7337 removes exactly that, so it is built in this tree, after T-7404's own work, and lands with it. Also approved: a Bridged line's old route is priced on the pieces as they are after the edit, so a lean alone never moves it. A planned line may take drawn track; a running one never before Construct.

**Anita approved the proposed 22-word wording on 12-21 ("picking platform rule: yes", a-2026-12-21-44), rerouted lines included. Plan check: PASS (notes/T-7404-check.md). T-7403 is on master.**

Written 12-21 against T-7403's commit ba89adb8d (tree t7403), which is not on master yet. By reading only; nothing was run or saved. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.

## Read first: the rule wording goes to Anita before the build
- **On the rules page now** (her 12-21 yes): "An Auto stop leans 1.5 s toward the platform fewest other lines use, counting lines that pass through."
- **Proposed, 22 words:** "An Auto stop leans 1.5 s toward the platform fewest lines pass through without stopping, then the one fewest other lines use."
- **Why the approved wording falls short:** it only works for the second local. With two locals on the passing track and one express on the through track, the count is 2 against 1, so a third local goes in front of the express. The task's Goal rules that out.
- **In a player's words:** a stop you didn't pick a platform for avoids the track that other lines run through on. If that leaves a choice, it takes the emptier platform.
- **Wider than what she was told** ("only a line you draw or edit"): the game also routes a line again when track or a station under it changes (row R33), and the rule applies then too. No other line moves.
- **If she says no to the new wording:** build the approved one. It is the same code with one combined count, and the third local stays a known gap.

## Simplest model and invariant
- **Invariant: whenever a line is routed, each unpicked stop leans to the platform whose track the fewest other lines run through without stopping. Ties go to the fewest stopping lines, then the running side.**
- **"Counts trains that pass through", in one sentence:** for each platform, count the other lines whose stored route, out or back, runs along that platform's track in either direction without stopping that way.
- **No new stored list.** It reads the stored list of lines per piece (`lines_on_edge`), each line's path and return, and its stops.
- **The fault is in the router, not in `outer_plat_ops`.** `aimed_platform` chooses the platform for a drawn line, and it only counts lines that stop.
- **A kept stop moves too.** Today the 1.5 s applies only to a stop with no platform yet. The passing part must also apply to an unpicked stop that already has one, or an edited local never leaves the through track. The "fewest stopping lines" part still applies to new stops only, so lines don't swap platforms as others come and go.

**One owner for each question**

| Question | Owner |
|---|---|
| Which lines run through, and on which platform's track | new `through_places`, read by both rows below |
| Where a line being routed stops | `aimed_platform` |
| Which untouched lines move when passing tracks enter service | `outer_plat_ops`, rule unchanged |

**Do T-7403's two reasons fold into this one? No.**
- "Alone there" and "a faster line that also stops" don't involve a line passing through.
- They act on lines nobody is routing, which the router never sees.
- What folds is the measurement: `outer_plat_ops` loses its own copy of it.

**Why nothing simpler works**
- **Running `outer_plat_ops` after every line edit** needs a second route search. It would also move a line on a fare or frequency change, and it would bring in the both-lines-stop case she put on hold (T-7193).
- **Ranking by "faster line" in the router** crowds ordinary stations. Where every line stops, the one with the fewest stops would get a platform to itself.

**Track rules:** rows added 0, removed 0. One sentence in the page's opening section is reworded, and its "(target: T-7404)" mark goes. R33 already covers "a touched line is routed again".

## Cases

| Case | Result |
|---|---|
| Two locals, one express | Both locals on the passing track. A third joins them. |
| Expresses both ways on three tracks | A shared middle track counts expresses from both directions, so locals keep to the outer tracks. A way with only one platform has no choice, and the express waits. |
| Passing tracks, no express | As today: the first local takes the passing track, the second the through track. An express drawn later doesn't move the second until that local is edited. |
| A local that ends there | Same lean. A quicker turnback worth more than 1.5 s still wins. |
| One-way passing tracks | Same, for the one direction. See the gap below. |
| Metro and tram | Same rule for every kind of rail line. Stations whose platforms don't name tracks have no choice to make. |
| Every platform has lines passing | The one with the fewest, then the fewest stopping lines. |

**Gap, shared with T-7403:** the stored list covers only the track a line runs out on. At a station on track used only by returns (split one-way legs), passing lines aren't seen and today's choice stands. Scanning every return for each station would slow edits. Proposed follow-up: "The stored list of lines on a piece includes returns". It changes about 20 readers, so it is its own landing.

## Changes
- **platgoal.rs**
  - New `through_places(stations)`: for each station, the lines that run through it, the side they arrive from, and their platform (may be none). It is the "not stopping" half of `outer_plat_ops`' line loop, moved. It walks each line's route once for all the stations asked, not once per station.
  - `aimed_platform` keeps its name, because `reach-known.json` lists it. It answers two things about an arrival: whether another platform that way has fewer lines passing, and whether this is the best platform overall. The line being routed is never counted.
  - The unused `plat_users` goes.
- **net/cycle.rs**
  - `HopBounds` also keeps each station's counts, so all the positions tried for one click share them. `Pass::new` fills in missing stations, stand-ins included.
  - `Pass::stops` charges the 1.5 s when another platform has fewer lines passing, whether or not the stop has a platform. Otherwise it charges as today. Never both, so `slot_ties` still holds.
- **passing.rs `outer_plat_ops`** reads `through_places`. Same condition, same moves.
- **Two places compare the router's cost, leans included, with plain seconds.** A local stuck on the express's track at 24 stations would carry 72 s of leans, so both must use plain seconds (`cycle_rank`, `cycle_cost`):
  - **world/impact.rs `Frozen::capture`, `rederive_ops`:** otherwise a crossover the player draws could be ignored by a line it helps.
  - **wasm/detour.rs `check_detour_offer`:** otherwise the crossover offer could claim seconds nobody saves.
- **trainworld/docs/track-rules.md:** the sentence above. **trainworld/docs/track-and-service.md:** the "Platform picks" sentence that names `aimed_platform`.

## Readers, from a search (tree t7403)

| Thing (owner) | Readers |
|---|---|
| `aimed_platform` (platgoal.rs:181) | net/cycle.rs:944; comments platgoal.rs:1, net.rs:1257; docs/track-and-service.md:1806; checks/reach-known.json:687, :1020 |
| `plat_users` (platgoal.rs:162) | none |
| `outer_plat_ops` (passing.rs:129) | world/reroute.rs:271, wasm/saves.rs:143; comments world.rs:113, wasm/saves.rs:137 |
| `rail_lines_at` (passing.rs:355) | passing.rs:165, :318; new: `through_places` |
| `UNAIMED_S` (net/cycle.rs:504) | net/cycle.rs:512, :944 |
| `HopBounds` (net/cycle.rs:619) | net/cycle.rs:637, :658, :1217, :1235, :1362; wasm/platforms.rs:915; net/cycle_tests.rs:289, :315 |
| `Pass::new` (net/cycle.rs:804) | net/cycle.rs:1237, :1486; net/cycle_tests.rs:290, :316 |
| `cycle_s` (world/impact.rs:36) | world/impact.rs:59, :63, :365 |

**Router cost readers**
- **Change:** world/impact.rs:61, :370; wasm/detour.rs:98, :113.
- **Stay, both sides are router costs:** runs.rs:692; wasm/turns.rs:452, :606, :644; wasm/vias.rs:293, :364.
- **Stay, plain seconds already:** wasm/platforms.rs:948.
- **Stay, already mixed:** wasm/platforms.rs:962 and :992. Crossover proposals carry the same 1.5 s per stop today.

## Deletes
- `outer_plat_ops`' own reading of which lines pass through, and on which platform.
- `Network::plat_users`.
- The "(target: T-7404)" mark.
- No old path is kept, and there is no save change: the platform is stored on the stop as before.

## What the player will see
When you draw or edit a line, stops with no platform picked keep off the track that other lines run through on, if the station has another platform that way. A second or third local joins the first on the passing track, and the express gets by. This also works at ordinary four-track stations. Platforms you picked stay, and lines you didn't touch stay. There is no new control or in-game text.

A save older than T-7403 gets that task's one-time move on load through the same router, so a few more of its locals may move then.

Changelog (area track, `--fix`): "Lines you draw or edit stop on the passing track when other lines run through the station, so a second local no longer blocks the express."

## Not asked for (not built)
1. When you draw an express, should locals already on its track move to the passing track, listed as changed lines? It closes the "no express yet" case, but an edit would then move lines you didn't touch. I'd ask players first.
2. Should the line panel say "blocks IC1 at 3 stations" when a picked platform holds up an express?

## Edit time
- For each station a line stops at with a choice of platforms: the lines on its pieces, each route walked once per click. This grows with the lines sharing those stations, not with the save.
- The existing count of stopping lines scans every line for each platform at each arrival. It becomes one scan per station and side for each click.
- No whole-world scan is added, no cache is skipped, and there is no extra route search.

## Derived state
None stored. The counts live only for one click's searches, during which the network can't change.

## Production files
- trainworld/sim/src/track/platgoal.rs#aimed_platform#plat_users#through_places (last one new)
- trainworld/sim/src/track/net/cycle.rs#HopBounds#Pass#new#stops
- trainworld/sim/src/track/passing.rs#outer_plat_ops#rail_lines_at
- trainworld/sim/src/track/world/impact.rs#capture#rederive_ops
- trainworld/sim/src/track/wasm/detour.rs#check_detour_offer
- trainworld/sim/src/track/overtake/tests.rs#t7404_locals_keep_off_the_express_track (new)
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md

## Tests and done command
- **New `t7404_locals_keep_off_the_express_track`** in overtake/tests.rs. R21 and R33 already name five tests each, and this file needs no row. Fixture: the `straight_on` scene as `t7403_locals_use_passing_tracks_built_later` sets it up, right- and left-hand. It must show:
  - passing tracks, local, express, then a second and a third local: all three locals share the passing track both ways, wait there, and the express keeps the through track;
  - two locals, then the express: the second local stays put until it is edited, then moves, and the first local and the express are unchanged;
  - the same edit with the second local's platform picked: it stays;
  - no express: the second local takes the through track, as on master;
  - a local ending at the station stands off the express's track where both platforms let it turn back;
  - drawing the second local lays no crossovers that the same drawing without an express wouldn't.
- **Commands**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7404 --nocapture`, before the change (the third local and the edited local must fail) and after
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --landing`. T-7403's result: 10 saves, 382 running lines, 0 failures.
  - `node trainworld/checks/edit-work.mjs <tree>`, which compares with master in the same run
  - `node trainworld/checks/gates.mjs --change fix`
- **Budget row:** "Trip figures, sim", plus the one edit-work count because the router's inner step changes. The orchestrator runs the New York figure diff at landing.
- **Stop and report if:**
  - an existing test's expected result would change;
  - held-saves shows a stopped line, lost rail or changed stops;
  - edit-work's verdict is worse than master;
  - the fixture doesn't reproduce in 2 runs (say what shape is needed).

## T-7416: a likely cause, from reading only
`outer_plat_ops` sets the passing platform, then routes the line with only a 0.05 s lean to it. If that track is slower by more than 0.05 s, the router goes back to the through track, which looks like "searched but not moved". This plan raises the lean to about 1.5 s where a line passes through, so some of those lines may move when an older save loads. Check T-7416 again after this lands.

## Estimate
- About 80 lines of code and a 110-line test.
- Similar: T-7194 took 76 min and T-7119 about 100. T-7403's agent took 123, including a study of 40 saves that this task doesn't need.
- **80-90 min, Opus.** If it runs over, land `through_places` and its use in `outer_plat_ops` first as a refactor with no change in behaviour, then the lean.
- **Launch after T-7403 lands.** Tree t7396 has one uncommitted line in net/cycle.rs, a comment on `Pass`.

edit time ok
derived state: none
visible: as asked, once she has seen the wording
goals: none further away

**Ask Anita:** OK to reword the platform rule to "An Auto stop leans 1.5 s toward the platform fewest lines pass through without stopping, then the one fewest other lines use"? The version you approved stops working at the third local. It would also apply when the game routes a line again because track or a station under it changed.

VERDICT: simplest
